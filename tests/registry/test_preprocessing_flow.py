"""Cloud orchestration passes the same corrected pixels to retrieval and extraction."""
import json
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from PIL import Image

from invoice_ocr.cloud.demo import main
from tests.fixtures import typed_invoice


class PreprocessingFlowTests(unittest.TestCase):
    def test_corrected_query_shared_by_models_and_uncertainty_bypasses_registry(self):
        for uncertain,upload in ((False,False),(True,False),(False,True),(True,True)):
            with self.subTest(uncertain=uncertain,upload=upload), tempfile.TemporaryDirectory() as td:
                root=Path(td)/'run'; doc='a'*20
                upload_paths=[]
                if upload:
                    for i in (2,1):
                        path=Path(td)/f'photo_{i}.png'
                        with Image.new('RGB',(100,200),'red') as image:image.save(path)
                        upload_paths.append(path)
                def prepare(dataset,*args,**kwargs):
                    self.assertEqual(args[3],None if upload else doc)
                    source=dataset/f'data/documents/{doc}/page_001.jpg'
                    source.parent.mkdir(parents=True)
                    with Image.new('RGB',(100,200),'red') as image: image.save(source)
                    query={'page_count':1,'overlaps_train':None if upload else False,
                           'evaluation_type':'external_upload_unscored' if upload else 'independent_test',
                           'template_id':'sample_v1','first_page':f'data/documents/{doc}/page_001.jpg'}
                    return [],query,dataset/'registry','dataset-sha'
                warnings=['orientation_ambiguous'] if uncertain else []
                geometry={'operations':[],'warnings':warnings,'review_required':uncertain}
                def normalize(image,**kwargs):
                    return Image.new('RGB',(200,100),'blue'),geometry.copy()
                def retrieve(dataset,gallery,query,**kwargs):
                    self.assertEqual(query,root/'results/input/page_001.png')
                    with Image.open(query) as image:
                        self.assertEqual(image.size,(200,100))
                        self.assertEqual(image.getpixel((0,0)),(0,0,255))
                    return {'accepted':True,'ranking':[]}
                def process(pages,ranking,*args,**kwargs):
                    self.assertEqual(len(pages),2 if upload else 1)
                    self.assertEqual(pages[0].size,(200,100))
                    self.assertEqual(pages[0].getpixel((0,0)),(0,0,255))
                    self.assertEqual(ranking['accepted'],not uncertain)
                    return typed_invoice(),{'review_required':False,'unresolved_fields':[]}
                torch=SimpleNamespace(cuda=SimpleNamespace(is_available=lambda:True,
                    mem_get_info=lambda _: (20*2**30,24*2**30),get_device_name=lambda _: 'fake GPU'))
                hub=SimpleNamespace(HfApi=lambda **kw:SimpleNamespace(
                    model_info=lambda *a,**kw:SimpleNamespace(sha='model-sha')))
                with patch.dict('sys.modules',{'torch':torch,'huggingface_hub':hub}), \
                     patch('invoice_ocr.cloud.demo.prepare_cloud',side_effect=prepare), \
                     patch('invoice_ocr.cloud.demo.normalize_page',side_effect=normalize), \
                     patch('invoice_ocr.cloud.demo.retrieve',side_effect=retrieve), \
                     patch('invoice_ocr.cloud.demo.process',side_effect=process), \
                     patch('invoice_ocr.cloud.demo.TransformersBackend'), \
                     patch('invoice_ocr.cloud.demo.PaddleWords',return_value=SimpleNamespace(read=lambda im:[],provenance={})):
                    source_args=['--images',*[str(p) for p in upload_paths]] if upload else ['--document',doc]
                    main([*source_args,'--output',str(root)])
                trace=json.loads((root/'results/trace.json').read_text())
                self.assertEqual(trace['review_required'],uncertain)
                self.assertTrue((root/'results/original/page_001.png').is_file())
                self.assertTrue((root/'results.zip').is_file())
                if upload:
                    manifest=json.loads((root/'results/input_manifest.json').read_text())
                    self.assertEqual([r['source_name'] for r in manifest['pages']],['photo_2.png','photo_1.png'])
                    self.assertEqual(trace['evaluation_mode'],'external_upload_unscored')
