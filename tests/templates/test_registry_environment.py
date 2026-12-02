"""Bootstrap and stage schemas, without changing the local Python environment."""
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from scripts.registry_environment import optional_rag_packages
from invoice_ocr.templates.pipeline import stage_schema


class RegistryEnvironmentTests(unittest.TestCase):
    def test_only_optional_langchain_family_selected_for_cloud_removal(self):
        distributions=[SimpleNamespace(metadata={'Name':name}) for name in
            ['torch','langchain','langchain-core','langchain_community','PaddleOCR','langsmith']]
        with patch('scripts.registry_environment.importlib.metadata.distributions',return_value=distributions):
            self.assertEqual(optional_rag_packages(),['langchain','langchain-core','langchain_community'])

    def test_stage_schemas_keep_numeric_types_and_iso_dates(self):
        full=stage_schema()
        self.assertEqual(full['properties']['totals']['properties']['subtotal']['type'],['number','null'])
        flat=stage_schema(['date','totals.taxes','items'])
        self.assertNotIn('totals',flat['properties'])
        self.assertEqual(flat['properties']['date']['pattern'],r'^\d{4}-\d{2}-\d{2}$')
        self.assertEqual(flat['properties']['items']['items']['properties']['quantity']['type'],['number','null'])
        roi=stage_schema(['totals.total_payment','totals.taxes'],{'totals.total_payment':2,'totals.taxes':1})
        amount=roi['properties']['totals.total_payment']
        self.assertEqual((amount['minItems'],amount['maxItems']),(2,2))
        self.assertEqual(amount['items']['type'],['number','null'])
        self.assertFalse(roi['additionalProperties'])
