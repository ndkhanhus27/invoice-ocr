"""Prepare a first-page template manifest without moving or relabeling invoices."""
import argparse
import csv
import io
from pathlib import Path, PurePosixPath

from invoice_ocr.config import ROOT
from invoice_ocr.dataset import SPLITS
from invoice_ocr.storage.files import (
    _write_atomic, file_sha256, image_paths, images_digest, read_jsonl,
)

COLUMNS = ('document_id', 'split', 'first_page', 'page_count', 'vendor',
           'template_id', 'images_sha256')
IDENTITY = ('document_id', 'split', 'first_page', 'page_count', 'images_sha256')


def document_row(record, split, root):
    document_id = record.get('document_id')
    if (not isinstance(document_id, str) or not document_id
            or document_id in ('.', '..') or '/' in document_id or '\\' in document_id):
        raise ValueError('Invalid document_id')
    if record.get('split') != split:
        raise ValueError(f'{document_id}: annotation split does not match {split}')
    entries = record.get('images')
    if not isinstance(entries, list) or not entries:
        raise ValueError(f'{document_id}: missing ordered image entries')
    folder = (root/'data'/split/document_id).resolve()
    if not folder.is_relative_to((root/'data'/split).resolve()) or not folder.is_dir():
        raise ValueError(f'{document_id}: invalid image folder')
    paths = []
    for index, entry in enumerate(entries, 1):
        if not isinstance(entry, dict) or not isinstance(entry.get('file'), str):
            raise ValueError(f'{document_id}: expected image path and sha256')
        relative = PurePosixPath(entry['file'])
        expected = f'data/{split}/{document_id}/page_{index:03}.jpg'
        if entry['file'] != expected or relative.is_absolute() or '..' in relative.parts:
            raise ValueError(f'{document_id}: expected ordered JPEG {expected}')
        path = (root/entry['file']).resolve()
        if path.parent != folder or not path.is_file():
            raise ValueError(f'{document_id}: image missing or outside document: {entry["file"]}')
        if file_sha256(path) != entry.get('sha256'):
            raise ValueError(f'{document_id}: image hash changed: {entry["file"]}')
        paths.append(path)
    if set(paths) != {path.resolve() for path in image_paths(folder)}:
        raise ValueError(f'{document_id}: annotation must include every invoice image')
    vendor = record.get('vendor_folder') or ''
    if not isinstance(vendor, str):
        raise ValueError(f'{document_id}: vendor_folder must be text')
    return dict(zip(COLUMNS, (document_id, split, entries[0]['file'], str(len(entries)),
                              vendor, '', images_digest(entries))))


def read_existing(path):
    if not path.exists():
        return {}
    with path.open(encoding='utf-8-sig', newline='') as stream:
        reader = csv.DictReader(stream)
        if reader.fieldnames != list(COLUMNS):
            raise ValueError('Unexpected template CSV columns; refusing to overwrite')
        rows = {}
        for row in reader:
            document_id = row.get('document_id')
            if None in row or any(value is None for value in row.values()):
                raise ValueError('Malformed template CSV row')
            if not document_id or document_id in rows:
                raise ValueError('Duplicate or empty document_id in template CSV')
            rows[document_id] = row
        return rows


def prepare(groundtruth=None, output=None, *, root=None):
    root = Path(root or ROOT).resolve()
    groundtruth = Path(groundtruth or root/'groundtruth').resolve()
    output = Path(output or groundtruth/'templates.csv').resolve()
    if output.suffix.lower() != '.csv':
        raise ValueError('Template manifest output must be a CSV file')
    rows = []
    seen = set()
    for split in SPLITS:
        source = groundtruth/'annotations'/(split+'.jsonl')
        if not source.is_file():
            if split == 'reference':
                continue  # Also read datasets prepared before the reference role existed.
            raise ValueError('Missing annotations: '+str(source))
        for record in read_jsonl(source):
            row = document_row(record, split, root)
            if row['document_id'] in seen:
                raise ValueError('Duplicate document_id across annotations: '+row['document_id'])
            seen.add(row['document_id'])
            rows.append(row)
    if not rows:
        raise ValueError('No invoices found in annotations')
    existing = read_existing(output)
    removed = set(existing)-seen
    if removed:
        raise ValueError('Invoices disappeared; refusing to drop template labels: '+', '.join(sorted(removed)))
    for row in rows:
        previous = existing.get(row['document_id'])
        if previous:
            if any(row[key] != previous[key] for key in IDENTITY):
                raise ValueError(row['document_id']+': identity or image list changed; manifest not written')
            row['template_id'] = previous['template_id']
    text = io.StringIO(newline='')
    writer = csv.DictWriter(text, fieldnames=COLUMNS, lineterminator='\n')
    writer.writeheader()
    writer.writerows(rows)
    _write_atomic(output, '\ufeff'+text.getvalue())
    return rows


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--groundtruth', type=Path, default=ROOT/'groundtruth')
    parser.add_argument('--output', type=Path, help='Default: <groundtruth>/templates.csv')
    args = parser.parse_args(argv)
    rows = prepare(args.groundtruth, args.output)
    for split in SPLITS:
        selected = [row for row in rows if row['split'] == split]
        pages = sum(int(row['page_count']) for row in selected)
        assigned = sum(bool(row['template_id'].strip()) for row in selected)
        print(f'{split}: {len(selected)} invoices, {pages} pages, '
              f'{len(selected)} recognition images, {assigned} template labels', flush=True)
    print('Manifest:', (args.output or args.groundtruth/'templates.csv').resolve(), flush=True)


if __name__ == '__main__':
    main()
