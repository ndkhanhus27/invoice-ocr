"""Viewer links and packaged templates remain usable after data cleanup."""
from pathlib import Path
import tempfile
import unittest

from invoice_ocr.viewers import ASSETS, write_page
from invoice_ocr.dataset.review import render


class ViewerTests(unittest.TestCase):
    def test_pages_share_index_and_unsafe_names_are_rejected(self):
        with tempfile.TemporaryDirectory() as td:
            root=Path(td)
            write_page(root,'registry','<p>registry</p>')
            write_page(root,'annotation','<p>annotation</p>')
            index=(root/'viewers/index.html').read_text(encoding='utf-8')
            self.assertIn('href="registry.html"',index)
            self.assertIn('href="annotation.html"',index)
            with self.assertRaises(ValueError):write_page(root,'../outside','bad')
            self.assertFalse((root/'outside.html').exists())

    def test_dataset_viewer_uses_sibling_data_and_no_html_in_data(self):
        with tempfile.TemporaryDirectory() as td:
            root=Path(td);data=root/'data';data.mkdir()
            (data/'manifest.csv').write_text('document_id,first_page\na,data/documents/a/page_001.jpg\n')
            target=render(data)
            self.assertEqual(target,root/'viewers/dataset.html')
            text=target.read_text(encoding='utf-8')
            self.assertIn("return '../'+row.first_page",text)
            self.assertIn('data/documents/a/page_001.jpg',text)
            self.assertFalse(list(data.glob('*.html')))

    def test_all_static_html_templates_are_packaged_in_viewer_assets(self):
        self.assertTrue((ASSETS/'dataset.html').is_file())
        for name in ('index.html','review.css','review.js'):
            self.assertTrue((ASSETS/'labeling'/name).is_file())
