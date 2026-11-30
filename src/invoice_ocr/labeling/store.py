"""Atomic label persistence, locking and optimistic revisions."""
from contextlib import contextmanager
import os
import time
import hashlib
import secrets
import threading
from invoice_ocr.dataset import SPLITS
from invoice_ocr.storage.files import dumps_exact as dumps, read_jsonl, write_jsonl, images_digest
from invoice_ocr.contracts.invoice import validate_invoice
from .export import reviewed_records
from .comparison import refresh_verification, reset_for_verification

def revision(record):
    return hashlib.sha256(dumps(record).encode('utf-8')).hexdigest()


class Store:
    def __init__(self, directory):
        self.directory = directory.resolve()
        self.lock = threading.Lock()
        self.token = secrets.token_urlsafe(32)

    @contextmanager
    def disk_lock(self):
        # Serialize read-modify-write across the browser server and model scripts.
        self.directory.mkdir(parents=True, exist_ok=True)
        with (self.directory/'.review.lock').open('a+b') as stream:
            if stream.seek(0, 2) == 0:
                stream.write(b'0')
                stream.flush()
            if os.name == 'nt':
                import msvcrt
                deadline = time.monotonic() + 15
                while True:
                    stream.seek(0)
                    try:
                        msvcrt.locking(stream.fileno(), msvcrt.LK_NBLCK, 1)
                        break
                    except OSError:
                        if time.monotonic() >= deadline:
                            raise TimeoutError('Review dataset is busy; retry shortly')
                        time.sleep(0.05)
            else:
                import fcntl
                fcntl.flock(stream.fileno(), fcntl.LOCK_EX)
            try:
                yield
            finally:
                if os.name == 'nt':
                    stream.seek(0)
                    msvcrt.locking(stream.fileno(), msvcrt.LK_UNLCK, 1)
                else:
                    fcntl.flock(stream.fileno(), fcntl.LOCK_UN)

    def reset(self, splits):
        with self.lock, self.disk_lock():
            changed = {}
            # Validate before modifying any split.
            datasets = {split:self.read(split) for split in splits}
            for records in datasets.values():
                for record in records:
                    validate_invoice(record['annotation'])
            for split, records in datasets.items():
                for record in records:
                    reset_for_verification(record)
                write_jsonl(self.directory/'annotations'/(split+'.jsonl'), records)
                write_jsonl(self.directory/'reviewed'/(split+'.jsonl'), [])
                changed[split] = len(records)
            return changed

    def read(self, split):
        if split not in SPLITS:
            raise ValueError('Invalid split')
        path = self.directory/'annotations'/(split+'.jsonl')
        return [] if split == 'reference' and not path.exists() else read_jsonl(path)

    def dataset(self):
        with self.lock, self.disk_lock():
            records = []
            for split in SPLITS:
                for record in self.read(split):
                    record['_disk_revision'] = revision(record)
                    records.append(record)
        return {'records': records, 'server_token': self.token}

    def update(self, incoming):
        record = dict(incoming)
        for key in ('field_review','legacy_pages','migration_note','preparation'):
            record.pop(key, None)
        expected = record.pop('_disk_revision', None)
        with self.lock, self.disk_lock():
            records = self.read(record.get('split'))
            index = next((i for i,r in enumerate(records) if r['document_id']==record.get('document_id')), None)
            if index is None:
                raise ValueError('Unknown document')
            old = records[index]
            if expected != revision(old):
                raise ValueError('File đã thay đổi ở phiên khác. Xuất bản sửa, tải lại rồi nhập bản muốn giữ.')
            for field in ('document_id','source','source_sha256','split','images'):
                if record.get(field) != old.get(field):
                    raise ValueError('Document identity changed: '+field)
            if record.get('label_format') != 'invoice-v4':
                raise ValueError('Expected invoice-v4: one annotation per invoice')
            validate_invoice(record['annotation'])
            if record.get('review_status') not in ('reviewed','needs_review'):
                raise ValueError('Invalid review status')
            if record['review_status']=='reviewed' and 'editor_draft' in record:
                raise ValueError('Incomplete draft cannot be reviewed')
            record['images_sha256'] = images_digest(record['images'])
            refresh_verification(record)
            records[index] = record
            selected = reviewed_records(records)
            write_jsonl(self.directory/'annotations'/(record['split']+'.jsonl'), records)
            write_jsonl(self.directory/'reviewed'/(record['split']+'.jsonl'), selected)
            return {'revision': revision(record), 'file': record['split']+'.jsonl', 'review_status': record['review_status'], 'verification': record.get('verification')}


