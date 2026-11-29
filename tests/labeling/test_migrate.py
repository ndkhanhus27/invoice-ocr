"""Schema migration must not alter money, document identity or human approvals."""
import copy
from decimal import Decimal
from pathlib import Path
import tempfile
import unittest

from invoice_ocr.contracts.invoice import validate_invoice, invoice_json_schema
from invoice_ocr.labeling.comparison import annotation_hash
from invoice_ocr.labeling.migrate import migrate_record, migrate_directory
from invoice_ocr.storage.files import dumps_exact, loads_exact, read_jsonl, write_jsonl, images_digest
from tests.fixtures import typed_invoice


def legacy():
    annotation = loads_exact(dumps_exact(typed_invoice()))
    annotation['items'] = [{'item_code':'0001', 'description':'a\nb', 'quantity':1,
        'unit_price':Decimal('123456789012.123456'), 'line_total':Decimal('12345678901234.1234')}]
    annotation['vehicle_information'] = {'vin':'obsolete', 'odometer_unit':'KM'}
    images = [{'file':'data/valid/doc/page_001.jpg', 'sha256':'a'*64}]
    return {'label_format':'invoice-v3', 'document_id':'doc', 'images':images,
        'review_status':'reviewed', 'annotation':annotation,
        'review':{'action':'automatic_agreement', 'reviewed_at':'unchanged', 'prompt_sha256':'old'},
        'verification':{'status':'agreed', 'images_sha256':images_digest(images),
            'candidate':copy.deepcopy(annotation), 'annotation_sha256':'old', 'differences':[]}}


class MigrationTests(unittest.TestCase):
    def test_project_all_annotations_without_changing_values_or_review(self):
        original = legacy()
        original['editor_draft'] = dumps_exact(original['annotation'])
        migrated = migrate_record(original)
        expected = copy.deepcopy(original['annotation'])
        del expected['vehicle_information']
        self.assertEqual(migrated['annotation'], expected)
        self.assertEqual(migrated['verification']['candidate'], expected)
        self.assertEqual(migrated['verification']['annotation_sha256'], annotation_hash(expected))
        self.assertEqual(migrated['review'], original['review'])
        self.assertEqual(migrated['review_status'], 'reviewed')
        self.assertEqual(migrated['images'], original['images'])
        self.assertNotIn('vehicle_information', migrated['editor_draft'])
        self.assertEqual(migrate_record(migrated), migrated)
        self.assertIn('vehicle_information', original['annotation'])

    def test_removed_only_difference_does_not_auto_review_pending_invoice(self):
        original = legacy()
        original['review_status'] = 'needs_review'
        original['review']['action'] = 'checker_disagreement'
        original['verification']['candidate']['vehicle_information']['vin'] = 'different'
        migrated = migrate_record(original)
        self.assertEqual(migrated['verification']['differences'], [])
        self.assertEqual(migrated['verification']['status'], 'agreed')
        self.assertEqual(migrated['review_status'], 'needs_review')

    def test_invalid_draft_prevents_every_file_write(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            a = root/'annotations/train.jsonl'
            b = root/'annotations/valid.jsonl'
            write_jsonl(a, [legacy()])
            broken = legacy(); broken['editor_draft'] = '{unfinished'
            write_jsonl(b, [broken])
            before = (a.read_bytes(), b.read_bytes())
            with self.assertRaises(ValueError):
                migrate_directory(root)
            self.assertEqual((a.read_bytes(), b.read_bytes()), before)

    def test_v4_validator_and_structured_output_exclude_vehicle(self):
        self.assertNotIn('vehicle_information', invoice_json_schema()['properties'])
        with self.assertRaises(ValueError):
            validate_invoice(legacy()['annotation'])

    def test_directory_migrates_in_place_without_backup(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            path = root/'annotations/valid.jsonl'
            write_jsonl(path, [legacy()])
            self.assertEqual(migrate_directory(root), {str(Path('annotations/valid.jsonl')):1})
            self.assertEqual(read_jsonl(path)[0]['label_format'], 'invoice-v4')
            self.assertEqual([p.name for p in path.parent.iterdir()], ['valid.jsonl'])
