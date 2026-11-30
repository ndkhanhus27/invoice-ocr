"""Baseline tests use synthetic vectors/images; never download or load ViT weights."""
import ast
import copy
import csv
import importlib.util
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch
from unittest.mock import MagicMock
from types import ModuleType, SimpleNamespace
from contextlib import nullcontext, redirect_stdout
import io
import os

from invoice_ocr.templates import embed as embedding
from invoice_ocr.templates import evaluate as scoring
from invoice_ocr.storage.files import file_sha256, images_digest, write_jsonl
from invoice_ocr.templates.prepare import COLUMNS


def row(key,split,label):
    return {'document_id':key,'split':split,'template_id':label,
        'first_page':f'data/{split}/{key}/page_001.jpg',
        'images_sha256':'pages-'+key,'source_sha256':'pdf-'+key,'first_page_sha256':'image-'+key}


@unittest.skipUnless(importlib.util.find_spec('numpy'),'Optional numpy is not installed')
class RetrievalTests(unittest.TestCase):
    def setUp(self):
        import numpy as np
        self.rows=[row('a','train','A'),row('b','train','B'),row('q1','valid','A'),row('q2','valid','B'),row('held','test','B')]
        self.vectors=np.array([[1,0],[0,1],[1,.1],[1,.2],[1,0]],dtype=np.float32)

    def test_expected_recall_and_test_is_not_used(self):
        metrics,predictions,_=scoring.retrieve(self.rows,self.vectors)
        self.assertEqual(metrics['query_documents'],2)
        self.assertEqual(metrics['gallery_documents'],2)
        self.assertEqual(metrics['recall_at_1'],.5)
        self.assertEqual(metrics['recall_at_5'],1)
        self.assertEqual({p['document_id'] for p in predictions},{'q1','q2'})

    def test_top_five_contains_distinct_templates(self):
        rows=[row(str(i),'train','A') for i in range(6)]+[row('b','train','B'),row('q','valid','B')]
        vectors=[[1,0]]*6+[[0,1],[1,.1]]
        metrics,predictions,_=scoring.retrieve(rows,vectors)
        self.assertEqual(predictions[0]['top5_templates'],['A','B'])
        self.assertEqual(metrics['recall_at_5'],1)

    def test_train_gallery_cannot_contain_query_content(self):
        for field in ('source_sha256','images_sha256','first_page_sha256'):
            rows=copy.deepcopy(self.rows)
            rows[2][field]=rows[0][field]
            with self.assertRaisesRegex(ValueError,'duplicate content'):
                scoring.retrieve(rows,self.vectors)

    def test_closed_set_requires_all_query_templates_in_gallery(self):
        rows=copy.deepcopy(self.rows);rows[2]['template_id']='unknown'
        with self.assertRaisesRegex(ValueError,'absent from train'):
            scoring.retrieve(rows,self.vectors)

    def test_reference_cannot_be_main_query_split(self):
        with self.assertRaisesRegex(ValueError,'valid or test'):
            scoring.retrieve(self.rows,self.vectors,split='reference')

    def test_zero_nan_and_duplicate_ids_are_rejected(self):
        import numpy as np
        for vectors in ([[0,0]],[[float('nan'),0]],[[float('inf'),0]]):
            with self.assertRaises(ValueError): embedding.normalized(vectors)
        rows=copy.deepcopy(self.rows);rows[2]['document_id']='a'
        with self.assertRaisesRegex(ValueError,'unique'):
            scoring.retrieve(rows,self.vectors)

    def test_threshold_does_not_change_raw_recall(self):
        baseline,_,_=scoring.retrieve(self.rows,self.vectors)
        metrics,_,_=scoring.retrieve(self.rows,self.vectors,threshold=1)
        self.assertEqual(metrics['recall_at_1'],baseline['recall_at_1'])
        self.assertEqual(metrics['coverage'],0)
        self.assertIsNone(metrics['accepted_accuracy'])

    def test_artifact_roundtrip_and_complete_status_required(self):
        import numpy as np
        with tempfile.TemporaryDirectory() as temporary:
            path=Path(temporary)/'embeddings.npz'
            metadata={'format':'vit-baseline-v1','status':'complete'}
            embedding.save_embeddings(path,self.rows,self.vectors,metadata)
            rows,vectors,saved=embedding.load_embeddings(path)
            self.assertEqual(rows,self.rows)
            self.assertEqual(saved,metadata)
            np.testing.assert_allclose(np.linalg.norm(vectors,axis=1),1,atol=1e-6)
            metadata['status']='running'
            embedding.save_embeddings(path,self.rows,self.vectors,metadata)
            with self.assertRaisesRegex(ValueError,'complete'):
                embedding.load_embeddings(path)


@unittest.skipUnless(importlib.util.find_spec('numpy'),'Optional numpy is not installed')
class EmbeddingPipelineTests(unittest.TestCase):
    def setUp(self):
        from PIL import Image
        self.temporary=tempfile.TemporaryDirectory();self.addCleanup(self.temporary.cleanup)
        self.root=Path(self.temporary.name)
        self.manifest=self.root/'groundtruth/templates.csv'
        rows=[]
        for split,key,color in (('train','a','red'),('valid','b','blue'),('test','c','green')):
            path=self.root/f'data/{split}/{key}/page_001.jpg'
            path.parent.mkdir(parents=True,exist_ok=True)
            with Image.new('RGB',(40,80),color) as image: image.save(path)
            entries=[{'file':path.relative_to(self.root).as_posix(),'sha256':file_sha256(path)}]
            write_jsonl(self.root/f'groundtruth/annotations/{split}.jsonl',[{
                'document_id':key,'split':split,'images':entries,'source_sha256':'source-'+key}])
            rows.append(dict(zip(COLUMNS,(key,split,entries[0]['file'],'1','vendor','one_v1',images_digest(entries)))))
        with self.manifest.open('w',encoding='utf-8',newline='') as stream:
            writer=csv.DictWriter(stream,fieldnames=COLUMNS);writer.writeheader();writer.writerows(rows)

    def test_embed_calls_fake_encoder_with_images_only_and_evaluates_offline(self):
        observed=[]
        def factory(*args):
            def encode(images):
                observed.extend((image.mode,image.size) for image in images)
                return [[1,2,3] for _ in images]
            return encode,{'model':'mock','frozen':True}
        output=self.root/'run/embeddings.npz'
        with patch.object(embedding,'create_encoder',side_effect=factory):
            embedding.embed(self.root,self.manifest,output,batch_size=1)
        rows,_,_=embedding.load_embeddings(output)
        self.assertEqual([r['split'] for r in rows],['train','valid'])
        self.assertEqual(observed,[('RGB',(224,224)),('RGB',(224,224))])
        metrics=scoring.evaluate(output,self.root/'run/valid',root=self.root,manifest=self.manifest)
        self.assertEqual(metrics['recall_at_1'],1)
        report=(self.root/'run/valid/report.html').read_text(encoding='utf-8')
        self.assertIn('data:image/jpeg;base64,',report)
        self.assertNotIn('file:///',report)
        self.assertTrue((self.root/'run/valid/mistakes.csv').is_file())

    def test_missing_page_fails_before_model_load(self):
        (self.root/'data/valid/b/page_001.jpg').unlink()
        with patch.object(embedding,'create_encoder') as model:
            with self.assertRaisesRegex(ValueError,'missing'):
                embedding.embed(self.root,self.manifest,self.root/'out.npz')
        model.assert_not_called()

    def test_test_images_not_read_by_default(self):
        (self.root/'data/test/c/page_001.jpg').unlink()
        rows=embedding.read_inputs(self.root,self.manifest,('train','valid'))
        self.assertEqual(len(rows),2)

    def test_manifest_change_is_rejected_at_evaluation(self):
        rows=embedding.read_inputs(self.root,self.manifest,('train','valid'))
        path=self.root/'embed.npz'
        embedding.save_embeddings(path,rows,[[1,0],[1,0]],{
            'format':'vit-baseline-v1','status':'complete','manifest_sha256':file_sha256(self.manifest)})
        with self.manifest.open('a',encoding='utf-8') as stream: stream.write('\n')
        with self.assertRaisesRegex(ValueError,'Manifest changed'):
            scoring.evaluate(path,self.root/'report',manifest=self.manifest)

    def test_notebook_copies_only_first_pages_and_strips_worker_tokens(self):
        hub=ModuleType('huggingface_hub')
        hub.HfApi=MagicMock()
        hub.HfApi.return_value.repo_info.return_value=SimpleNamespace(sha='dataset-commit')
        hub.hf_hub_download=MagicMock(return_value=str(self.manifest))
        hub.snapshot_download=MagicMock(return_value=str(self.root))
        calls=[]
        def command(args,log,emit,**kwargs):
            self.assertNotIn('GITHUB_TOKEN',kwargs['env'])
            self.assertNotIn('HF_TOKEN',kwargs['env'])
            calls.append(args)
            log.write_text('mocked worker',encoding='utf-8')
            return 0
        captured=io.StringIO()
        with patch.dict('sys.modules',{'huggingface_hub':hub}), patch.dict(os.environ,{'GITHUB_TOKEN':'secret-gh','HF_TOKEN':'secret-hf'}), patch('invoice_ocr.benchmark.runtime.stream_command',side_effect=command), redirect_stdout(captured):
            archive=embedding.run_notebook(self.root/'code',self.root/'results',dataset='private/data',
                hf_token='secret-hf',code_commit='code-commit')
        self.assertTrue(archive.exists())
        self.assertTrue((self.root/'code/data/train/a/page_001.jpg').exists())
        self.assertFalse((self.root/'code/data/test').exists())
        self.assertFalse((self.root/'code/groundtruth/annotations/test.jsonl').exists())
        self.assertEqual(len(calls),2)
        self.assertIn('secret-hf',str(hub.hf_hub_download.call_args))
        self.assertNotIn('secret-hf',captured.getvalue())
        self.assertNotIn('secret-gh',captured.getvalue())

    def test_encoder_uses_frozen_cls_and_pins_processor_to_model_commit(self):
        torch=ModuleType('torch')
        torch.cuda=SimpleNamespace(is_available=lambda:False)
        torch.manual_seed=MagicMock()
        torch.float32='float32'
        torch.__version__='mock'
        torch.inference_mode=nullcontext
        transformers=ModuleType('transformers')
        transformers.__version__='mock'
        model=MagicMock()
        model.config=SimpleNamespace(_commit_hash='pinned',image_size=224)
        model.to.return_value=model
        model.eval.return_value=model
        model.requires_grad_.return_value=model
        processor=MagicMock()
        processor.return_value={'pixel_values':MagicMock()}
        processor.to_dict.return_value={}
        transformers.ViTModel=SimpleNamespace(from_pretrained=MagicMock(return_value=model))
        transformers.ViTImageProcessor=SimpleNamespace(from_pretrained=MagicMock(return_value=processor))
        with patch.dict('sys.modules',{'torch':torch,'transformers':transformers}):
            encode,info=embedding.create_encoder('public/model','main','auto',224)
            encode(['image'])
        model.eval.assert_called_once()
        model.requires_grad_.assert_called_once_with(False)
        model.train.assert_not_called()
        transformers.ViTImageProcessor.from_pretrained.assert_called_once_with('public/model',revision='pinned',local_files_only=False)
        model.return_value.last_hidden_state.__getitem__.assert_called_once_with((slice(None),0,slice(None)))
        self.assertEqual(info['model_commit'],'pinned')
        self.assertTrue(info['frozen'])


class NotebookTests(unittest.TestCase):
    def test_private_repo_tokens_read_environment_without_prompts_and_cells_parse(self):
        root=Path(__file__).resolve().parents[2]
        notebook=json.loads((root/'notebooks/vit_baseline.ipynb').read_text(encoding='utf-8'))
        sources=[]
        for cell in notebook['cells']:
            if cell['cell_type']=='code':
                self.assertIsNone(cell['execution_count'])
                self.assertEqual(cell['outputs'],[])
                source=''.join(cell['source']);ast.parse(source);sources.append(source)
        source='\n'.join(sources)
        self.assertIn('GITHUB_PRIVATE = True',source)
        self.assertIn('GITHUB_TOKEN = os.environ.get("GITHUB_TOKEN"',source)
        self.assertIn('HF_TOKEN = os.environ.get("HF_TOKEN"',source)
        self.assertIn('"Bearer " + GITHUB_TOKEN',source)
        self.assertNotIn('getpass',source)
        self.assertIn('run_notebook(',source)
        self.assertNotIn('ghp_',source)
        self.assertNotIn('def retrieve(',source)
        config=sources[0]
        scope={}
        with patch.dict(os.environ,{'GITHUB_TOKEN':' mock-github ','HF_TOKEN':' mock-hf '},clear=True):
            exec(compile(config,'notebook-config','exec'),scope)
        self.assertEqual(scope['GITHUB_TOKEN'],'mock-github')
        self.assertEqual(scope['HF_TOKEN'],'mock-hf')
        with patch.dict(os.environ,{},clear=True), self.assertRaisesRegex(ValueError,'GITHUB_TOKEN'):
            exec(compile(config,'notebook-config','exec'),{})
        with patch.dict(os.environ,{'GITHUB_TOKEN':'mock-github'},clear=True), self.assertRaisesRegex(ValueError,'HF_TOKEN'):
            exec(compile(config,'notebook-config','exec'),{})
