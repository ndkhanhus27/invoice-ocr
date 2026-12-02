"""Registry demo tests: no torch, model downloads or GPU workloads."""
import ast
import importlib.util
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import Mock, patch

from PIL import Image
from invoice_ocr.templates.pipeline import process, get_field, FIELDS, call_vlm
from invoice_ocr.templates.registry import load_reference
from invoice_ocr.templates.roi import crop_regions
from tests.fixtures import typed_invoice


def response(value):
    return {'done':True,'done_reason':'stop','message':{'content':json.dumps(value)}}


class RegistryTests(unittest.TestCase):
    def test_normalized_crop_and_multiple_regions(self):
        with Image.new('RGB',(100,200)) as image:
            regions=crop_regions(image,{'invoice_id':[{'bbox':[.1,.2,.3,.1]},{'bbox':[0,0,.2,.2]}]})
            self.assertEqual([i.size for i in regions['invoice_id']],[(30,20),(20,40)])
            for i in regions['invoice_id']: i.close()
            with self.assertRaises(ValueError):
                crop_regions(image,{'bad':[{'bbox':[.9,0,.2,.2]}]})

    def test_missing_and_multi_page_registry(self):
        with tempfile.TemporaryDirectory() as td:
            self.assertEqual(load_reference(Path(td),'expressway_v1',3)[1], 'multi_page_reference_not_registered')
            self.assertEqual(load_reference(Path(td),'missing_v1',1)[1], 'template_not_registered')
            with self.assertRaises(ValueError): load_reference(Path(td),'../bad',1)

    def run_pipeline(self, values, *, rejected=False, failed_alignment=False,
                     field='invoice_id', full=None, roi_object=None):
        with tempfile.TemporaryDirectory() as td:
            root=Path(td); template=root/'registry'/'sample_v1'; template.mkdir(parents=True)
            image=Image.new('RGB',(100,100),'white'); image.save(template/'reference.jpg')
            config={'schema_version':1,'method':'roi_ocr','bbox_format':'xywh_normalized',
                    'template_id':'sample_v1','reference':{'reference_page_role':'single'},
                    'fields':{field:[{'bbox':[0,0,.3,.3]} for _ in values]}}
            (template/'config.json').write_text(json.dumps(config))
            backend=Mock()
            fallback=rejected or failed_alignment
            roi=[] if fallback else [response(roi_object if roi_object is not None else {field:values})]
            default=typed_invoice()
            # Provide every possible field: unrequested values must be ignored.
            flat={key:get_field(default,key) for key in FIELDS}
            backend.generate.side_effect=roi+[response(full if full is not None else (default if fallback else flat))]
            ranking={'accepted':not rejected,'ranking':[{'template_id':'sample_v1'}]}
            aligner=Mock(return_value=(None,{'reason':'low_support'}) if failed_alignment else (image.copy(),{'reason':None}))
            try:
                result,trace=process([image],ranking,root/'registry',backend,'prompt',root/'out',aligner=aligner)
                if roi:
                    self.assertIn('ordered manifest',backend.generate.call_args_list[0].args[1])
                    self.assertEqual(len(backend.generate.call_args_list[0].args[0]),len(values))
                    self.assertIn('unresolved fields',backend.generate.call_args_list[1].args[1])
                self.assertEqual(backend.generate.call_count,1 if fallback else 2)
                return result,trace,backend.generate.call_count
            finally: image.close()

    def test_grouped_roi_values_are_locked_and_not_overwritten(self):
        result,trace,calls=self.run_pipeline(['NEW-ID'])
        self.assertEqual(result['invoice_id'],'NEW-ID')
        self.assertEqual(trace['fields']['invoice_id']['source'],'roi')
        self.assertNotIn('invoice_id',trace['supplement_fields'])
        self.assertEqual(calls,2)

    def test_multiple_regions_use_one_roi_call(self):
        result,trace,calls=self.run_pipeline(['SAME','SAME'])
        self.assertEqual(result['invoice_id'],'SAME')
        self.assertEqual(calls,2)
        self.assertEqual(trace['calls'][0]['images'],2)

    def test_conflicting_regions_fall_back_to_supplement(self):
        full={key:get_field(typed_invoice(),key) for key in FIELDS}; full['invoice_id']='FULL'
        result,trace,calls=self.run_pipeline(['A','B'],full=full)
        self.assertEqual(result['invoice_id'],'FULL')
        self.assertTrue(trace['fields']['invoice_id']['conflict'])
        self.assertIn('invoice_id',trace['supplement_fields'])
        self.assertEqual(calls,2)

    def test_invalid_roi_date_is_supplied_by_full_page(self):
        full={key:get_field(typed_invoice(),key) for key in FIELDS}; full['date']='2025-02-18'
        result,trace,calls=self.run_pipeline(['18/02/25'],field='date',full=full)
        self.assertEqual(result['date'],'2025-02-18')
        self.assertEqual(trace['fields']['date']['source'],'supplement')
        self.assertEqual(calls,2)

    def test_model_formatted_iso_date_is_locked_without_supplement_request(self):
        result,trace,_=self.run_pipeline(['2031-02-17'],field='date')
        self.assertEqual(result['date'],'2031-02-17')
        self.assertEqual(trace['fields']['date']['source'],'roi')
        self.assertNotIn('date',trace['supplement_fields'])

    def test_named_month_output_is_not_converted_by_python(self):
        full={key:get_field(typed_invoice(),key) for key in FIELDS};full['date']='17 February 2031'
        result,trace,_=self.run_pipeline(['17 February 2031'],field='date',full=full)
        self.assertIsNone(result['date'])
        self.assertEqual(trace['unresolved_fields'],['date'])

    def test_persistent_bad_date_null_without_retry_or_abort(self):
        full={key:get_field(typed_invoice(),key) for key in FIELDS}; full['date']='2025-02-30'
        result,trace,calls=self.run_pipeline(['bad'],field='date',full=full)
        self.assertIsNone(result['date'])
        self.assertEqual(result['totals']['subtotal'],529)
        self.assertEqual(trace['unresolved_fields'],['date'])
        self.assertEqual(calls,2)

    def test_invalid_numeric_string_not_silently_coerced(self):
        full={key:get_field(typed_invoice(),key) for key in FIELDS}; full['totals.subtotal']='529.00'
        result,trace,calls=self.run_pipeline(['ID'],full=full)
        self.assertIsNone(result['totals']['subtotal'])
        self.assertEqual(result['invoice_id'],'ID')
        self.assertEqual(trace['unresolved_fields'],['totals.subtotal'])
        self.assertEqual(calls,2)

    def test_missing_roi_field_is_supplied_by_full_page(self):
        full={key:get_field(typed_invoice(),key) for key in FIELDS}; full['purchase_order']='PO123'
        result,trace,_=self.run_pipeline(['ID'],full=full)
        self.assertEqual(result['purchase_order'],'PO123')
        self.assertEqual(trace['fields']['purchase_order']['source'],'supplement')

    def test_bad_roi_shape_falls_back_without_crash(self):
        result,trace,calls=self.run_pipeline(['A'],roi_object={'invoice_id':'NOT-AN-ARRAY'})
        self.assertIsNone(result['invoice_id'])
        self.assertIn('invoice_id',trace['supplement_fields'])
        self.assertTrue(trace['review_required'])

    def test_missing_supplement_field_does_not_erase_roi(self):
        result,trace,_=self.run_pipeline(['ID'],full={})
        self.assertEqual(result['invoice_id'],'ID')
        self.assertIn('items',trace['unresolved_fields'])
        self.assertTrue(trace['review_required'])

    def test_incomplete_and_malformed_output_saved_without_automatic_retry(self):
        with tempfile.TemporaryDirectory() as td:
            out=Path(td)
            for reply in ({'done':True,'message':{'content':'not-json'}},
                          {'done':True,'done_reason':'length','message':{'content':'{"partial":'}}):
                backend=Mock(); backend.generate.return_value=reply
                trace={'calls':[],'validation_issues':[],'review_required':False}
                self.assertIsNone(call_vlm(backend,[], 'prompt',out,'registry',trace))
                backend.generate.assert_called_once()
                self.assertTrue(trace['review_required'])
                self.assertEqual((out/'registry_raw.txt').read_text(),reply['message']['content'])

    def test_structured_backend_receives_schema_and_raw_output_is_preserved(self):
        from invoice_ocr.templates.pipeline import stage_schema
        with tempfile.TemporaryDirectory() as td:
            output=Path(td);backend=Mock();backend.structured_output=True
            raw='{"date":"2025-03-28"}'
            backend.generate_json.return_value={'done':True,'message':{'content':raw}}
            trace={'calls':[],'validation_issues':[],'review_required':False}
            schema=stage_schema(['date'])
            result=call_vlm(backend,[],'prompt',output,'supplement',trace,schema=schema)
            self.assertEqual(result,{'date':'2025-03-28'})
            backend.generate_json.assert_called_once_with([],'prompt',schema)
            backend.generate.assert_not_called()
            self.assertEqual(json.loads((output/'supplement_schema.json').read_text()),schema)
            self.assertEqual((output/'supplement_raw.txt').read_text(),raw)

    def test_rejection_and_failed_alignment_use_full_page(self):
        for options,reason in [({'rejected':True},'retrieval_rejected'),({'failed_alignment':True},'alignment_rejected')]:
            _,trace,calls=self.run_pipeline(['A'],**options)
            self.assertEqual(trace['fallback_reason'],reason)
            self.assertEqual(calls,1)
            self.assertEqual(trace['calls'][0]['stage'],'full_page')

    def test_notebook_has_clean_syntax_and_no_saved_outputs(self):
        notebook=Path(__file__).resolve().parents[2]/'notebooks/registry_demo.ipynb'
        for cell in json.loads(notebook.read_text(encoding='utf-8'))['cells']:
            if cell['cell_type']=='code':
                ast.parse(''.join(cell['source']))
                self.assertEqual(cell['outputs'],[])

    def test_notebook_public_ignores_stale_token_private_reads_it(self):
        notebook=Path(__file__).resolve().parents[2]/'notebooks/registry_demo.ipynb'
        source=''.join(json.loads(notebook.read_text(encoding='utf-8'))['cells'][1]['source'])
        with patch.dict('os.environ',{'HF_TOKEN':'mock-hf','GITHUB_TOKEN':'stale-github'},clear=True):
            public={}; exec(compile(source,'config','exec'),public)
            self.assertEqual(public['GITHUB_TOKEN'],'')
            private={}; exec(compile(source.replace('GITHUB_ACCESS = "public"','GITHUB_ACCESS = "private"'),'config','exec'),private)
            self.assertEqual(private['GITHUB_TOKEN'],'stale-github')


@unittest.skipUnless(importlib.util.find_spec('cv2'),'OpenCV optional, not installed locally')
class AlignmentTests(unittest.TestCase):
    def test_blank_page_rejected(self):
        from invoice_ocr.templates.alignment import align_image
        with Image.new('RGB',(300,400),'white') as image:
            aligned,info=align_image(image,image)
            self.assertIsNone(aligned)
            self.assertEqual(info['reason'],'insufficient_features')

    def test_translated_synthetic_page(self):
        import cv2
        import numpy as np
        from invoice_ocr.templates.alignment import align_image
        rng=np.random.default_rng(42)
        reference=rng.integers(0,256,(600,400,3),dtype=np.uint8)
        shifted=cv2.warpAffine(reference,np.float32([[1,0,8],[0,1,10]]),(400,600),borderValue=(255,255,255))
        with Image.fromarray(reference) as ref, Image.fromarray(shifted) as query:
            aligned,info=align_image(query,ref)
            self.assertIsNotNone(aligned,info)
            try:
                self.assertGreater(info['inlier_ratio'],.8)
                self.assertLess(np.abs(np.asarray(aligned)[30:-30,30:-30].astype(float)-reference[30:-30,30:-30]).mean(),10)
            finally:
                if aligned: aligned.close()
