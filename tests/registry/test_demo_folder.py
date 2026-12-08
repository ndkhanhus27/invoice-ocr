"""Named demo pages are grouped by invoice; no model/download is run."""
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from PIL import Image

from invoice_ocr.cloud.demo_inputs import read_folder
from invoice_ocr.dataset import demo
from invoice_ocr.storage.files import file_sha256


class DemoFolderTests(unittest.TestCase):
    def image(self,path):
        path.parent.mkdir(parents=True,exist_ok=True)
        with Image.new('RGB',(40,60),'white') as image:image.save(path)

    def test_natural_order_and_invoice_grouping(self):
        with tempfile.TemporaryDirectory() as td:
            root=Path(td)
            for name in ('02_sample_1.jpg','01_sample_3.jpg','01_sample_1.jpg','01_sample_2.jpg'):
                self.image(root/name)
            cases=read_folder(root)
            self.assertEqual([c['case_id'] for c in cases],['01_sample','02_sample'])
            self.assertEqual([p.name for p in cases[0]['images']],['01_sample_1.jpg','01_sample_2.jpg','01_sample_3.jpg'])
            self.assertEqual(len(cases[1]['images']),1)

    def test_gaps_duplicate_pages_and_invalid_names_are_rejected(self):
        for names in [('01_x_1.jpg','01_x_3.jpg'),('01_x_1.jpg','01_x_1.png'),('page.jpg',)]:
            with self.subTest(names=names),tempfile.TemporaryDirectory() as td:
                for name in names:self.image(Path(td)/name)
                with self.assertRaises(ValueError):read_folder(td)

    def test_hf_blob_target_names_do_not_replace_snapshot_page_names(self):
        with tempfile.TemporaryDirectory() as td:
            root=Path(td);pages=[]
            for number in (1,2):
                path=root/f'01_sample_{number}.jpg';self.image(path)
                pages.append({'file':path.name,'sha256':file_sha256(path)})
            (root/'manifest.json').write_text(json.dumps({'cases':[{'case_id':'01_sample','pages':pages}]}))
            # validate_images resolves HF symlinks to cache/blobs/<hash>.
            with patch('invoice_ocr.cloud.demo_inputs.validate_images',return_value=[root/'blobs/hash1',root/'blobs/hash2']) as validate:
                cases=read_folder(root)
            validate.assert_called_once_with([root/p['file'] for p in pages])
            self.assertEqual([p.name for p in cases[0]['images']],[p['file'] for p in pages])
            pages[0]['sha256']='wrong'
            (root/'manifest.json').write_text(json.dumps({'cases':[{'case_id':'01_sample','pages':pages}]}))
            with self.assertRaisesRegex(ValueError,'digest mismatch'):read_folder(root)

    def test_prepare_preserves_pixels_and_flags_train_overlap(self):
        import csv
        with tempfile.TemporaryDirectory() as td:
            root=Path(td);doc='a'*20
            for i in (1,2,3):self.image(root/f'data/documents/{doc}/page_{i:03}.jpg')
            row={'document_id':doc,'split':'train','first_page':f'data/documents/{doc}/page_001.jpg','page_count':'3',
                 'vendor':'Sample','template_id':'sample_v1','images_sha256':'not-used-here'}
            with (root/'data/manifest.csv').open('w',newline='') as stream:
                writer=csv.DictWriter(stream,fieldnames=list(row));writer.writeheader();writer.writerow(row)
            membership=root/'data/splits/test.jsonl';membership.parent.mkdir()
            membership.write_text(json.dumps({'document_id':doc,'overlaps_train':True,'evaluation_type':'leaked_smoke_test'})+'\n')
            with patch.object(demo,'SELECTION',(('01_sample',doc),)):demo.prepare(root)
            names,manifest=demo.validate(root)
            self.assertEqual(len(names),4)
            self.assertTrue(manifest['cases'][0]['overlaps_train'])
            cases=read_folder(root/'demo')
            self.assertTrue(cases[0]['overlaps_train'])
            self.assertEqual(file_sha256(root/'demo/01_sample_2.jpg'),file_sha256(root/f'data/documents/{doc}/page_002.jpg'))
            (root/'demo/unlisted.txt').write_text('do not upload')
            self.image(root/'demo/user-picture.jpg')
            files,_=demo.validate(root)
            self.assertNotIn('demo/unlisted.txt',files)
            self.assertNotIn('demo/user-picture.jpg',files)
            self.assertEqual(len(read_folder(root/'demo')),1)
            self.assertTrue((root/'demo/user-picture.jpg').is_file())
            import copy
            phone=copy.deepcopy(manifest['cases'][0])
            phone.update(case_id='01_sample_phone',variant='phone',paired_with='01_sample')
            for i,page in enumerate(phone['pages'],1):
                page['original_sha256']=page['sha256'];page['file']=f'01_sample_phone_{i}.jpg'
                self.image(root/'demo'/page['file'])
                page['sha256']=file_sha256(root/'demo'/page['file'])
            manifest['cases'].append(phone)
            (root/'demo/manifest.json').write_text(json.dumps(manifest))
            with patch.object(demo,'SELECTION',(('01_sample',doc),)):demo.prepare(root)
            _,retained=demo.validate(root)
            self.assertEqual(len(retained['cases']),2)
            self.assertEqual(read_folder(root/'demo')[1]['paired_with'],'01_sample')
            self.assertEqual(read_folder(root/'demo')[1]['variant'],'phone')
