"""HF preparation integration with a fake Hub, no downloads or inference."""
import csv
import hashlib
import json
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

from PIL import Image
from scripts.demo_registry import prepare_cloud


class CloudPreparationTests(unittest.TestCase):
    def test_multiframe_sources_downloaded_and_verified_at_pinned_commit(self):
        with tempfile.TemporaryDirectory() as td:
            root=Path(td); remote=root/'remote'; dest=root/'download'
            remote.mkdir(); manifest=remote/'templates.csv'
            train='a'*20; valid='b'*20
            rows=[dict(document_id=doc,split=split,template_id='sample_v1',page_count='3',
                       first_page=f'data/{split}/{doc}/page_001.jpg') for doc,split in [(train,'train'),(valid,'valid')]]
            with manifest.open('w',newline='') as stream:
                writer=csv.DictWriter(stream,fieldnames=list(rows[0]));writer.writeheader();writer.writerows(rows)
            path='groundtruth/registry_full/registry'; sources={}; entries=[]
            for number,role in [(1,'first'),(2,'middle'),(3,'last')]:
                source=f'data/train/{train}/page_{number:03}.jpg'
                sources[source]=f'source-{number}'.encode()
                image=dest/path/'sample_v1'/f'{number}.png';image.parent.mkdir(parents=True,exist_ok=True)
                with Image.new('RGB',(100,100),'white') as frame: frame.save(image)
                entries.append(dict(reference_id=f'r{number}',image=image.name,fields={},
                    stored_image_sha256=hashlib.sha256(image.read_bytes()).hexdigest(),
                    reference=dict(document_id=train,split='train',source_image=source,
                        reference_page_role=role,page_number=number,page_count=3,
                        image_sha256=hashlib.sha256(sources[source]).hexdigest())))
            (dest/path/'sample_v1/config.json').write_text(json.dumps(dict(schema_version=2,
                method='correlation_word_localization',bbox_format='xywh_normalized',
                template_id='sample_v1',references=entries)))
            def download(*args,**kwargs):
                for relative in kwargs['allow_patterns']:
                    if relative in sources:
                        file=dest/relative;file.parent.mkdir(parents=True,exist_ok=True);file.write_bytes(sources[relative])
            snapshot=Mock(side_effect=download)
            api=Mock();api.repo_info.return_value=SimpleNamespace(sha='pinned-data-sha')
            fake=SimpleNamespace(HfApi=Mock(return_value=api),hf_hub_download=Mock(return_value=str(manifest)),snapshot_download=snapshot)
            with patch.dict('sys.modules',{'huggingface_hub':fake}):
                gallery,query,registry,sha=prepare_cloud(dest,'private/data','main','not-a-real-token',valid,path)
            self.assertEqual(sha,'pinned-data-sha');self.assertEqual(len(gallery),1)
            self.assertEqual(query['document_id'],valid)
            self.assertEqual(snapshot.call_count,2)
            self.assertEqual(snapshot.call_args.kwargs['allow_patterns'],sorted(sources))
            self.assertTrue((dest/f'data/train/{train}/page_003.jpg').is_file())
            for call in snapshot.call_args_list:
                self.assertEqual(call.kwargs['revision'],'pinned-data-sha')
            # Reference self-test is opt-in and must have the actual registered support.
            rows[0].update(split='reference',page_count='1',first_page=f'data/reference/{train}/page_001.jpg')
            with manifest.open('w',newline='') as stream:
                writer=csv.DictWriter(stream,fieldnames=list(rows[0]));writer.writeheader();writer.writerows(rows)
            single=entries[0]
            single['reference'].update(split='reference',page_count=1,reference_page_role='single',
                source_image=f'data/reference/{train}/page_001.jpg')
            sources[single['reference']['source_image']]=sources[f'data/train/{train}/page_001.jpg']
            config_path=dest/path/'sample_v1/config.json'
            config=json.loads(config_path.read_text());config['references']=[single]
            config_path.write_text(json.dumps(config))
            with patch.dict('sys.modules',{'huggingface_hub':fake}):
                smoke_gallery,smoke_query,_,_=prepare_cloud(dest,'private/data','main','fake',train,path,reference_smoke=True)
            self.assertEqual(smoke_query['split'],'reference')
            self.assertEqual(smoke_gallery,[rows[0]])
