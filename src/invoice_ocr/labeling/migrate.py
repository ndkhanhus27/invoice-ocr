"""Remove the retired vehicle group from active labels, without backups."""
import argparse
import copy
import hashlib
from pathlib import Path

from invoice_ocr.config import ROOT
from invoice_ocr.contracts.invoice import validate_invoice
from invoice_ocr.dataset import SPLITS
from invoice_ocr.storage.files import read_jsonl, write_jsonl, loads_exact, dumps_exact
from .comparison import annotation_hash, refresh_verification


def migrate_record(original):
    """Keep document identity, exact numbers and review metadata while projecting v4."""
    record = copy.deepcopy(original)
    if record.get('label_format', 'invoice-v3') not in ('invoice-v3', 'invoice-v4'):
        raise ValueError('Unsupported label format: '+str(record.get('label_format')))

    def project(annotation):
        if not isinstance(annotation, dict):
            raise ValueError('Annotation must be an object')
        annotation.pop('vehicle_information', None)
        return validate_invoice(annotation)

    legacy = record.get('label_format') == 'invoice-v3' or 'vehicle_information' in record['annotation']
    project(record['annotation'])
    if 'label_format' in record:
        record['label_format'] = 'invoice-v4'
    if legacy and 'review' in record:
        prompt = ROOT/'prompts/invoice.txt'
        record['schema_migration'] = {
            'from': 'invoice-v3', 'to': 'invoice-v4',
            'source_prompt_sha256': (record.get('review') or {}).get('prompt_sha256'),
            'target_prompt_sha256': hashlib.sha256(prompt.read_bytes()).hexdigest(),
        }
    verification = record.get('verification')
    if isinstance(verification, dict):
        if verification.get('candidate') is not None:
            project(verification['candidate'])
        elif 'differences' in verification:
            verification['differences'] = [d for d in verification['differences']
                if not any(str(d.get(k, '')).startswith('vehicle_information')
                           for k in ('field', 'checker_field'))]
        if 'annotation_sha256' in verification:
            verification['annotation_sha256'] = annotation_hash(record['annotation'])
        refresh_verification(record)
    if 'editor_draft' in record:
        draft = record['editor_draft']
        parsed = loads_exact(draft) if isinstance(draft, str) else draft
        project(parsed)
        record['editor_draft'] = dumps_exact(parsed) if isinstance(draft, str) else parsed
    return record


def migrate_directory(directory):
    """Validate every active JSONL before replacing any; atomic writes, no backups."""
    from .store import Store
    directory = Path(directory).resolve()
    store = Store(directory)
    with store.lock, store.disk_lock():
        converted = {}
        for folder in ('annotations', 'reviewed'):
            for split in SPLITS:
                path = directory / folder / (split+'.jsonl')
                if not path.is_file():
                    continue
                result = []
                for row in read_jsonl(path):
                    try:
                        result.append(migrate_record(row))
                    except (ValueError, KeyError, TypeError) as error:
                        raise ValueError(f'{path} / {row.get("document_id")}: {error}') from error
                converted[path] = result
        for path, rows in converted.items():
            write_jsonl(path, rows)
    return {str(path.relative_to(directory)):len(rows) for path, rows in converted.items()}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--groundtruth', type=Path, default=ROOT/'groundtruth')
    args = parser.parse_args(argv)
    for path, count in migrate_directory(args.groundtruth).items():
        print(f'{path}: {count} records -> invoice-v4 (no backup)', flush=True)


if __name__ == '__main__':
    main()
