"""Registry demo tests: no torch, model downloads or GPU workloads."""
import ast
import importlib.util
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import Mock, patch

from PIL import Image
from invoice_ocr.templates.pipeline import process, supplement, empty_invoice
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
                     field='invoice_id', full=None, retry=None):
        with tempfile.TemporaryDirectory() as td:
            root=Path(td); template=root/'registry'/'sample_v1'; template.mkdir(parents=True)
            image=Image.new('RGB',(100,100),'white'); image.save(template/'reference.jpg')
            config={'schema_version':1,'method':'roi_ocr','bbox_format':'xywh_normalized',
                    'template_id':'sample_v1','reference':{'reference_page_role':'single'},
                    'fields':{field:[{'bbox':[0,0,.3,.3]} for _ in values]}}
            (template/'config.json').write_text(json.dumps(config))
            backend=Mock()
            roi_responses=[] if rejected or failed_alignment else [response({'value':v}) for v in values]
            backend.generate.side_effect=roi_responses+[response(full if full is not None else typed_invoice())]+([response(retry)] if retry is not None else [])
            ranking={'accepted':not rejected,'ranking':[{'template_id':'sample_v1'}]}
            aligner=Mock(return_value=(None,{'reason':'low_support'}) if failed_alignment else (image.copy(),{'reason':None}))
            try:
                result,trace=process([image],ranking,root/'registry',backend,'prompt',root/'out',aligner=aligner)
                if roi_responses:
                    self.assertIn('crop for invoice field',backend.generate.call_args_list[0].args[1])
                self.assertIn('REGISTRY SUPPLEMENT MODE',backend.generate.call_args_list[len(roi_responses)].args[1])
                return result,trace,backend.generate.call_count
            finally: image.close()

    def test_roi_updates_value(self):
        full=typed_invoice(); full['invoice_id']='DO-NOT-OVERWRITE'
        result,trace,calls=self.run_pipeline(['NEW-ID'],full=full)
        self.assertEqual(result['invoice_id'],'NEW-ID'); self.assertEqual(calls,2)
        self.assertEqual(trace['fields']['invoice_id']['source'],'roi')
        self.assertNotIn('invoice_id',trace['supplement_fields'])

    def test_invalid_full_date_cannot_override_locked_roi(self):
        full=typed_invoice(); full['date']='03/04/2025'
        result,trace,calls=self.run_pipeline(['2025-04-03'],field='date',full=full)
        self.assertEqual(result['date'],'2025-04-03')
        self.assertEqual(calls,2)
        self.assertFalse(trace['validation_issues'])

    def test_bad_date_falls_back_then_repairs_only_invalid_fields(self):
        full=typed_invoice(); full['date']='03/04/2025'
        retry=typed_invoice(); retry['date']='2025-04-03'; retry['invoice_id']='IGNORE'
        result,trace,calls=self.run_pipeline(['03/04/2025'],field='date',full=full,retry=retry)
        self.assertEqual(result['date'],'2025-04-03')
        self.assertIsNone(result['invoice_id'])
        self.assertEqual(calls,3)
        self.assertTrue(trace['validation_issues'])
        self.assertEqual(trace['unresolved_fields'],[])

    def test_persistent_bad_date_null_with_review_no_document_abort(self):
        full=typed_invoice(); full['date']='2025-02-30'
        result,trace,calls=self.run_pipeline(['bad'],field='date',full=full,retry=full)
        self.assertIsNone(result['date'])
        self.assertEqual(result['totals']['subtotal'],529)
        self.assertEqual(trace['unresolved_fields'],['date'])
        self.assertTrue(trace['review_required'])

    def test_missing_roi_field_is_supplied_by_full_page(self):
        full=typed_invoice(); full['purchase_order']='PO123'
        result,trace,_=self.run_pipeline(['ID'],full=full)
        self.assertEqual(result['purchase_order'],'PO123')
        self.assertEqual(trace['fields']['purchase_order']['source'],'full_page')

    def test_malformed_full_json_retries_without_losing_roi(self):
        with tempfile.TemporaryDirectory() as td:
            invoice=empty_invoice(); invoice['invoice_id']='LOCKED'
            backend=Mock(); backend.generate.side_effect=[
                {'done':True,'message':{'content':'not json'}}, response(typed_invoice())]
            trace={'fields':{'invoice_id':{'source':'roi'}},'review_required':False}
            result,trace=supplement(invoice,{'invoice_id'},[],backend,'prompt',Path(td),trace)
            self.assertEqual(result['invoice_id'],'LOCKED')
            self.assertEqual(backend.generate.call_count,2)
            self.assertEqual(trace['unresolved_fields'],[])
            self.assertEqual(trace['validation_issues'][0]['field'],'response')

    def test_invalid_numeric_field_does_not_erase_other_fields(self):
        full=typed_invoice(); full['totals']['subtotal']='529.00'
        result,trace,_=self.run_pipeline(['ID'],full=full,retry=full)
        self.assertIsNone(result['totals']['subtotal'])
        self.assertEqual(result['invoice_id'],'ID')
        self.assertEqual(result['totals']['total_payment'].as_tuple().exponent,-2)
        self.assertEqual(trace['unresolved_fields'],['totals.subtotal'])

    def test_conflicting_regions_keep_full_page_and_flag(self):
        result,trace,calls=self.run_pipeline(['A','B'])
        self.assertIsNone(result['invoice_id']); self.assertTrue(trace['review_required'])
        self.assertTrue(trace['fields']['invoice_id']['conflict'])
        self.assertEqual(calls,3)

    def test_invalid_roi_value_keeps_full_page(self):
        result,trace,_=self.run_pipeline([123])
        self.assertIsNone(result['invoice_id']); self.assertTrue(trace['review_required'])

    def test_rejection_and_failed_alignment_use_full_page(self):
        for options,reason in [({'rejected':True},'retrieval_rejected'),({'failed_alignment':True},'alignment_rejected')]:
            _,trace,calls=self.run_pipeline(['A'],**options)
            self.assertEqual(trace['fallback_reason'],reason); self.assertEqual(calls,1)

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
