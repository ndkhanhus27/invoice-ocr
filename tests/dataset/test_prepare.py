import csv
from pathlib import Path
import tempfile
import unittest

from invoice_ocr.storage.files import file_sha256, read_jsonl, write_jsonl
from invoice_ocr.dataset.prepare import COLUMNS, SPLITS, prepare


class PrepareTests(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory()
        self.addCleanup(self.temporary.cleanup)
        self.root = Path(self.temporary.name)
        self.groundtruth = self.root/'data'
        self.output = self.groundtruth/'manifest.csv'
        for split in SPLITS:
            write_jsonl(self.groundtruth/'annotations'/(split+'.jsonl'), [])
        self.add_document('doc1', 'train', 3)
        self.add_document('doc2', 'test', 1)

    def annotations(self, split):
        return self.groundtruth/'annotations'/(split+'.jsonl')

    def add_document(self, document_id, split, pages):
        images = []
        for index in range(1, pages+1):
            path = self.root/f'data/documents/{document_id}/page_{index:03}.jpg'
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_bytes(f'{document_id}-page-{index}'.encode())
            images.append({'file':path.relative_to(self.root).as_posix(), 'sha256':file_sha256(path)})
        source = self.annotations(split)
        write_jsonl(source, read_jsonl(source)+[{'document_id':document_id, 'split':split,
            'vendor_folder':'Nhà cung cấp, ABC', 'images':images,
            'annotation':{'untouched':True}, 'review_status':'reviewed'}])

    def build(self):
        return prepare(root=self.root)

    def assign(self, rows):
        rows[0]['template_id'] = 'parts_v1'
        with self.output.open('w', encoding='utf-8-sig', newline='') as stream:
            writer = csv.DictWriter(stream, fieldnames=COLUMNS)
            writer.writeheader()
            writer.writerows(rows)

    def test_one_row_per_document_with_only_first_page_and_no_automatic_template(self):
        before = {p:p.read_bytes() for p in self.root.rglob('*') if p.is_file()}
        rows = self.build()
        self.assertEqual(len(rows), 2)
        self.assertEqual([r['page_count'] for r in rows], ['3', '1'])
        self.assertTrue(all(r['first_page'].endswith('/page_001.jpg') for r in rows))
        self.assertTrue(all(r['template_id'] == '' for r in rows))
        self.assertEqual(rows[0]['vendor'], 'Nhà cung cấp, ABC')
        self.assertEqual(rows[1]['split'], 'test')
        self.assertTrue(all(p.read_bytes() == value for p,value in before.items()))
        with self.output.open(encoding='utf-8-sig', newline='') as stream:
            self.assertEqual(list(csv.DictReader(stream)), rows)

    def test_rerun_preserves_manual_labels_and_adds_new_documents(self):
        self.assign(self.build())
        self.add_document('doc3', 'test', 2)
        rows = self.build()
        self.assertEqual(rows[0]['template_id'], 'parts_v1')
        self.assertEqual(rows[-1]['template_id'], '')
        before = self.output.read_bytes()
        self.build()
        self.assertEqual(self.output.read_bytes(), before)

    def test_changed_image_is_rejected_even_when_annotation_hash_is_updated(self):
        self.assign(self.build())
        before = self.output.read_bytes()
        image = self.root/'data/documents/doc1/page_002.jpg'
        image.write_bytes(b'changed')
        with self.assertRaisesRegex(ValueError, 'hash changed'):
            self.build()
        source = self.annotations('train')
        records = read_jsonl(source)
        records[0]['images'][1]['sha256'] = file_sha256(image)
        write_jsonl(source, records)
        with self.assertRaisesRegex(ValueError, 'identity or image list changed'):
            self.build()
        self.assertEqual(self.output.read_bytes(), before)

    def test_missing_first_page_does_not_fall_back_to_second_page(self):
        (self.root/'data/documents/doc1/page_001.jpg').unlink()
        with self.assertRaisesRegex(ValueError, 'image missing'):
            self.build()
        self.assertFalse(self.output.exists())

    def test_unlisted_page_is_rejected(self):
        (self.root/'data/documents/doc1/page_004.jpg').write_bytes(b'extra')
        with self.assertRaisesRegex(ValueError, 'every invoice image'):
            self.build()

    def test_reordered_pages_are_rejected(self):
        source = self.annotations('train')
        records = read_jsonl(source)
        records[0]['images'].reverse()
        write_jsonl(source, records)
        with self.assertRaisesRegex(ValueError, 'ordered JPEG'):
            self.build()

    def test_removed_document_does_not_silently_drop_its_template_label(self):
        self.assign(self.build())
        before = self.output.read_bytes()
        write_jsonl(self.annotations('train'), [])
        with self.assertRaisesRegex(ValueError, 'Invoices disappeared'):
            self.build()
        self.assertEqual(self.output.read_bytes(), before)

    def test_duplicate_document_across_splits_is_rejected(self):
        records=read_jsonl(self.annotations('train'))
        records[0]['split']='test'
        write_jsonl(self.annotations('test'),records)
        with self.assertRaisesRegex(ValueError, 'Duplicate document_id'):
            self.build()

    def test_missing_split_is_rejected_before_writing(self):
        self.annotations('test').unlink()
        with self.assertRaisesRegex(ValueError, 'Missing annotations'):
            self.build()
        self.assertFalse(self.output.exists())
