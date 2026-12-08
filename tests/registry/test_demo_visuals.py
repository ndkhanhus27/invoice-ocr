"""Visuals show actual evidence; no fabricated values or content-accuracy claims."""
import json
from pathlib import Path
import tempfile
import unittest

from PIL import Image

from invoice_ocr.viewers.demo import render_step, render_report


class DemoVisualTests(unittest.TestCase):
    def test_final_separates_items_totals_sources_and_format_validation(self):
        with tempfile.TemporaryDirectory() as td:
            root=Path(td)
            invoice={'company_name':'Actual supplier','invoice_id':'REAL-ABC','date':'2025-01-03',
                     'items':[{'description':'REAL ITEM','quantity':2,'unit_price':10,'line_total':20}],
                     'totals':{'subtotal':20,'taxes':[{'label':'HST','amount':2.6,'rate':None}],'total_payment':22.6}}
            (root/'result.json').write_text(json.dumps(invoice))
            (root/'field_sources.json').write_text(json.dumps([{'field':'invoice_id','source':'roi'},
                {'field':'totals.total_payment','source':'supplement'}]))
            (root/'crop_manifest.json').write_text(json.dumps([{'field':'invoice_id','page':2}]))
            (root/'trace.json').write_text(json.dumps({'status':'needs_review','unresolved_fields':[],
                'calls':[{'stage':'registry'}],'fields':{'invoice_id':{'conflict':True}}}))
            rendered=render_step(root,'final')
            for text in ('REAL-ABC','REAL ITEM','22.6','Registry crop','VLM bổ sung','crop mâu thuẫn','Đúng định dạng'):
                self.assertIn(text,rendered)
            self.assertIn('không có nghĩa nội dung',rendered)
            self.assertIn('<table>',rendered)

    def test_crop_card_has_its_own_value_and_page(self):
        with tempfile.TemporaryDirectory() as td:
            root=Path(td);(root/'crops').mkdir()
            with Image.new('RGB',(40,20),'white') as image:image.save(root/'crops/invoice_id__1.png')
            (root/'crop_manifest.json').write_text(json.dumps([{'field':'invoice_id','region':1,'page':3,'role':'last'}]))
            (root/'registry_values.json').write_text(json.dumps({'fields':{'invoice_id':{'regions':[{'value':'CROP-XYZ'}],
                'source':'roi','conflict':False}}}))
            rendered=render_step(root,'registry_values')
            self.assertIn('CROP-XYZ',rendered);self.assertIn('Trang 3',rendered)
            self.assertIn('src="data:image/png;base64,',rendered)

    def test_visual_path_traversal_is_rejected_and_values_are_escaped(self):
        with tempfile.TemporaryDirectory() as td:
            root=Path(td)
            (root/'input_manifest.json').write_text(json.dumps({'pages':[{'page':1,'image':'../outside.png'}]}))
            with self.assertRaisesRegex(ValueError,'Unsafe'):render_step(root,'input')
            (root/'input_manifest.json').write_text(json.dumps({'pages':[]}))
            (root/'result.json').write_text(json.dumps({'invoice_id':'<script>bad</script>','items':[],'totals':{}}))
            rendered=render_report(root)
            self.assertNotIn('<script>',rendered);self.assertIn('&lt;script&gt;',rendered)

    def test_similarity_is_not_presented_as_probability(self):
        with tempfile.TemporaryDirectory() as td:
            root=Path(td)
            (root/'retrieval.json').write_text(json.dumps({'ranking':[{'template_id':'real_group','score':.72}],
                'accepted':False,'margin':.01,'threshold':None}))
            rendered=render_step(root,'retrieval')
            self.assertIn('0.7200',rendered)
            self.assertIn('không phải xác suất',rendered)
            self.assertIn('scorebar',rendered)
