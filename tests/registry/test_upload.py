"""Ordered uploads and validation without notebooks, GPU or remote services."""
import io
import json
from pathlib import Path
import tempfile
import unittest

from PIL import Image

from invoice_ocr.cloud.upload import save_uploads, validate_images, entries


def image_bytes(color='red'):
    with Image.new('RGB',(40,60),color) as image:
        stream=io.BytesIO();image.save(stream,format='PNG');return stream.getvalue()


class UploadTests(unittest.TestCase):
    def test_explicit_order_and_original_names_preserved(self):
        value=[{'name':'page_2.png','content':memoryview(image_bytes('blue'))},
               {'name':'page_1.png','content':memoryview(image_bytes('red'))}]
        with tempfile.TemporaryDirectory() as td:
            folder=Path(td)/'uploads'
            paths=save_uploads(value,['page_1.png','page_2.png'],folder)
            self.assertEqual(validate_images(paths),paths)
            for path,color in zip(paths,[(255,0,0),(0,0,255)]):
                with Image.open(path) as image:self.assertEqual(image.getpixel((0,0)),color)
            manifest=json.loads((folder/'upload_manifest.json').read_text())
            self.assertEqual([r['original_name'] for r in manifest],['page_1.png','page_2.png'])

    def test_unsafe_original_name_cannot_escape_upload_folder(self):
        with tempfile.TemporaryDirectory() as td:
            folder=Path(td)/'uploads'
            paths=save_uploads([{'name':'../../evil.png','content':image_bytes()}],['../../evil.png'],folder)
            self.assertEqual(paths,[folder.resolve()/'page_001.png'])
            self.assertFalse((Path(td)/'evil.png').exists())

    def test_corrupt_image_rejected_before_any_files_are_written(self):
        with tempfile.TemporaryDirectory() as td:
            folder=Path(td)/'uploads'
            with self.assertRaises((ValueError,OSError)):
                save_uploads([{'name':'bad.png','content':b'not an image'}],['bad.png'],folder)
            self.assertFalse(folder.exists())

    def test_empty_or_duplicate_or_missing_order_rejected(self):
        records=[{'name':'a.png','content':image_bytes()},{'name':'b.png','content':image_bytes()}]
        with tempfile.TemporaryDirectory() as td:
            for order in ([],['a.png'],['a.png','a.png'],['a.png','c.png']):
                with self.subTest(order=order),self.assertRaises(ValueError):
                    save_uploads(records,order,Path(td)/'uploads')

    def test_duplicate_filenames_and_too_many_pages_rejected(self):
        with tempfile.TemporaryDirectory() as td:
            record={'name':'a.png','content':image_bytes()}
            with self.assertRaisesRegex(ValueError,'Duplicate'):
                save_uploads([record,record],['a.png','a.png'],Path(td)/'uploads')
            with self.assertRaises(ValueError):validate_images(['x']*21)

    def test_local_paths_preserve_order_and_duplicates_are_rejected(self):
        with tempfile.TemporaryDirectory() as td:
            a,b=Path(td)/'z.png',Path(td)/'a.png'
            a.write_bytes(image_bytes());b.write_bytes(image_bytes('blue'))
            self.assertEqual(validate_images([a,b]),[a.resolve(),b.resolve()])
            with self.assertRaisesRegex(ValueError,'more than once'):validate_images([a,a])

    def test_both_widget_value_versions(self):
        data=image_bytes()
        self.assertEqual(entries({'a.png':{'content':data}}),[{'name':'a.png','content':data}])
        self.assertEqual(entries(({'name':'a.png','content':data},)),[{'name':'a.png','content':data}])

    def test_notebook_requires_confirmed_order_before_inference(self):
        nb=json.loads((Path(__file__).resolve().parents[2]/'notebooks/registry_demo.ipynb').read_text())
        text=''.join(''.join(c['source']) for c in nb['cells'] if c['cell_type']=='code')
        self.assertIn('create_upload_ui(RUN / "uploads")',text)
        self.assertIn('not UPLOAD_STATE["paths"]',text)
        self.assertIn('"images":UPLOAD_STATE["paths"]',text)
        self.assertIn('run_cases(RUN, cases',text)
