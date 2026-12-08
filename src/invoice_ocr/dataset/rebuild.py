"""Build the agreed five-group demo from the archived original corpus, without inference."""
import copy
import csv
import json
from pathlib import Path
import shutil

from invoice_ocr.config import ROOT
from invoice_ocr.dataset import SPLITS, GROUPS
from invoice_ocr.labeling.export import reviewed_records
from invoice_ocr.storage.files import file_sha256, read_jsonl, write_jsonl
from .prepare import COLUMNS



def rewrite_paths(value, mapping):
    if isinstance(value, str):
        return mapping.get(value, value)
    if isinstance(value, list):
        return [rewrite_paths(item, mapping) for item in value]
    if isinstance(value, dict):
        return {key: rewrite_paths(item, mapping) for key, item in value.items()}
    return value


def build(source, destination):
    """Source is the original project tree. Destination must be a fresh staging root."""
    source, destination = Path(source).resolve(), Path(destination).resolve()
    if destination.exists():
        raise ValueError('Use a fresh staging directory')
    with (source/'groundtruth/templates.csv').open(encoding='utf-8-sig', newline='') as stream:
        rows = [row for row in csv.DictReader(stream) if row['template_id'] in GROUPS]
    if {row['template_id'] for row in rows} != set(GROUPS):
        raise ValueError('The five demo groups must all exist')
    ids = {row['document_id'] for row in rows}
    records = [record for split in ('train','valid','test','reference')
               if (source/f'groundtruth/annotations/{split}.jsonl').is_file()
               for record in read_jsonl(source/f'groundtruth/annotations/{split}.jsonl')
               if record['document_id'] in ids]
    if len(records) != len(ids) or len(rows) != len(ids):
        raise ValueError('Duplicate or missing demo documents')
    # Validate all originals before copying or changing any label.
    paths = {}
    originals = {}
    archived_sources = None
    for record in records:
        doc = record['document_id']
        if not doc or any(c not in '0123456789abcdef' for c in doc):
            raise ValueError('Invalid document ID')
        entries = [(record['source'], record['source_sha256'],
                    f'data/raw/{doc}'+Path(record['source']).suffix.lower())]
        entries += [(item['file'], item['sha256'], f'data/documents/{doc}/page_{i:03}.jpg')
                    for i, item in enumerate(record['images'], 1)]
        for old, sha, new in entries:
            original = (source/old).resolve()
            if not original.is_file() and old.startswith('data_split/'):
                if archived_sources is None:
                    archived_sources = {}
                    for path in (source/'Invoice High Accuracy v2').rglob('*'):
                        if path.is_file(): archived_sources.setdefault(file_sha256(path), path)
                original = archived_sources.get(sha, original)
            if not original.is_relative_to(source) or file_sha256(original) != sha:
                raise ValueError('Original missing or changed: '+old)
            paths[old] = new
            originals[old] = original
    for old, new in paths.items():
        target = destination/new
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(originals[old], target)
        if file_sha256(target) != file_sha256(originals[old]):
            raise ValueError('Copy verification failed: '+new)
    updated = rewrite_paths(copy.deepcopy(records), paths)
    for split in ('train','valid','test','reference'):
        selected = sorted((r for r in updated if r['split']==split), key=lambda r:r['document_id'])
        write_jsonl(destination/f'data/annotations/{split}.jsonl', selected)
        write_jsonl(destination/f'data/reviewed/{split}.jsonl', reviewed_records(selected))
    for row in rows:
        row['first_page'] = paths[row['first_page']]
    manifest = destination/'data/manifest.csv'
    with manifest.open('w', encoding='utf-8-sig', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=COLUMNS)
        writer.writeheader(); writer.writerows(rows)
    exports = destination/'data/registry/exports'
    exports.mkdir(parents=True)
    tasks = []
    sources = [source/'groundtruth/registry_pilot/exports/annotations_with_metadata_v2.json',
               source/'groundtruth/registry_full/single_demo/annotations_with_metadata.json']
    for path in sources:
        original_tasks = json.loads(path.read_text(encoding='utf-8-sig'))
        shutil.copyfile(path, exports/('pilot_original.json' if path==sources[0] else 'als_original.json'))
        for task in original_tasks:
            if task['data'].get('template_id') in GROUPS:
                tasks.append(rewrite_paths(task, paths))
    if len(tasks)!=5:
        raise ValueError('Expected five existing annotated reference pages')
    (exports/'annotations.json').write_text(json.dumps(tasks, ensure_ascii=False, indent=2)+'\n',encoding='utf-8')
    from .split import build_plan,apply_plan
    plan=build_plan(destination)
    apply_plan(destination,plan)
    return {'documents':len(rows), 'pages':sum(int(r['page_count']) for r in rows),
            'templates':len(GROUPS), 'annotated_reference_pages':len(tasks)}


def main(argv=None):
    import argparse
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--source',type=Path,default=ROOT/'archive/full_dataset')
    parser.add_argument('--output',type=Path,required=True,help='Fresh root for the rebuilt data folder')
    args=parser.parse_args(argv)
    print(json.dumps(build(args.source,args.output),indent=2))


if __name__=='__main__': main()
