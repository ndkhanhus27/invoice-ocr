"""Bootstrap and stage schemas, without changing the local Python environment."""
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from invoice_ocr.cloud.environment import optional_rag_packages, check_decoder
from invoice_ocr.extraction.pipeline import stage_schema
import importlib.util


class RegistryEnvironmentTests(unittest.TestCase):
    def test_only_optional_langchain_family_selected_for_cloud_removal(self):
        distributions=[SimpleNamespace(metadata={'Name':name}) for name in
            ['torch','langchain','langchain-core','langchain_community','PaddleOCR','langsmith']]
        with patch('invoice_ocr.cloud.environment.importlib.metadata.distributions',return_value=distributions):
            self.assertEqual(optional_rag_packages(),['langchain','langchain-core','langchain_community'])

    def test_stage_schemas_keep_numeric_types_and_iso_dates(self):
        full=stage_schema()
        self.assertEqual(full['properties']['totals']['properties']['subtotal']['anyOf'],[{'type':'number'},{'type':'null'}])
        flat=stage_schema(['date','totals.taxes','items'])
        self.assertNotIn('totals',flat['properties'])
        self.assertEqual(flat['properties']['date']['anyOf'],[{'type':'string','pattern':r'^\d{4}-\d{2}-\d{2}$'},{'type':'null'}])
        self.assertEqual(flat['properties']['items']['items']['properties']['quantity']['anyOf'],[{'type':'number'},{'type':'null'}])
        roi=stage_schema(['totals.total_payment','totals.taxes'],{'totals.total_payment':2,'totals.taxes':1})
        amount=roi['properties']['totals.total_payment']
        self.assertEqual((amount['minItems'],amount['maxItems']),(2,2))
        self.assertEqual(amount['items']['anyOf'],[{'type':'number'},{'type':'null'}])
        self.assertFalse(roi['additionalProperties'])

    def test_full_and_crop_date_constraints_keep_pattern_with_null_branch(self):
        from invoice_ocr.contracts.invoice import invoice_json_schema
        original=invoice_json_schema()
        full=stage_schema()
        roi=stage_schema(['date'],{'date':1})
        self.assertEqual(full['properties']['date'],roi['properties']['date']['items'])
        self.assertEqual(full['properties']['currency']['anyOf'][0]['pattern'],'^[A-Z]{3}$')
        # Shared API schema stays unchanged; this is a decoder adapter only.
        self.assertEqual(invoice_json_schema(),original)
        self.assertEqual(original['properties']['date']['type'],['string','null'])

    @unittest.skipUnless(importlib.util.find_spec('lmformatenforcer'),'Real decoder regression runs in the cloud installation cell')
    def test_real_decoder_rejects_named_month_output_and_numeric_strings(self):
        check_decoder()
