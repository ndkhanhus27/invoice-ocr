"""One deterministic template split for recognition, registry and extraction."""
import argparse
import copy
import csv
import hashlib
import io
import json
import os
import random
from collections import Counter, defaultdict
from pathlib import Path, PurePosixPath

from invoice_ocr.config import ROOT
from invoice_ocr.dataset import SPLITS
from invoice_ocr.labeling.export import reviewed_records
from invoice_ocr.labeling.store import Store
from invoice_ocr.storage.files import (
    _write_atomic, dumps_exact, file_sha256, images_digest, read_jsonl, write_json,
)
from .prepare import COLUMNS, document_row, read_existing
from .review import render_text

PENDING = 'groundtruth/.template-split.pending.json'


def text_hash(text):
    # Match _write_atomic's native newline handling, including Windows CRLF.
    return hashlib.sha256(text.replace('\n', os.linesep).encode('utf-8')).hexdigest()


def safe_path(root, relative):
    path = PurePosixPath(relative)
    if path.is_absolute() or '..' in path.parts or '\\' in relative or not path.parts:
        raise ValueError('Unsafe dataset path: '+relative)
    resolved = (root/relative).resolve()
    if not resolved.is_relative_to(root):
        raise ValueError('Dataset path escapes root: '+relative)
    return resolved


def csv_text(rows, columns):
    stream = io.StringIO(newline='')
    writer = csv.DictWriter(stream, fieldnames=columns, lineterminator='\n')
    writer.writeheader()
    writer.writerows(rows)
    return '\ufeff'+stream.getvalue()


def load_records(root):
    records = {}
    for split in SPLITS:
        path = root/'groundtruth/annotations'/(split+'.jsonl')
        if not path.is_file():
            if split == 'reference':
                continue
            raise ValueError('Missing annotations: '+str(path))
        for record in read_jsonl(path):
            document_id = record['document_id']
            if document_id in records:
                raise ValueError('Duplicate document_id: '+document_id)
            document_row(record, split, root)
            records[document_id] = record
    return records


def assign(records, templates, seed, protected=()):
    """Deduplicate source OR complete page content before splitting each template."""
    parent = {key:key for key in records}
    def find(key):
        while parent[key] != key:
            parent[key] = parent[parent[key]]
            key = parent[key]
        return key
    hashes = {}
    for key in sorted(records):
        record = records[key]
        for identity in ('source:'+record['source_sha256'].lower(),
                         'pages:'+images_digest(record['images'])):
            if identity in hashes:
                parent[find(key)] = find(hashes[identity])
            hashes[identity] = key
    components = defaultdict(list)
    for key in sorted(records):
        components[find(key)].append(key)
    units = defaultdict(list)
    for keys in components.values():
        labels = {templates[key]['template_id'].strip() for key in keys}
        if len(labels) != 1 or not next(iter(labels)):
            raise ValueError('Duplicate content has conflicting or empty template IDs: '+', '.join(keys))
        units[next(iter(labels))].append(sorted(keys))
    assignment, groups = {}, {}
    for template in sorted(units):
        batches = sorted(units[template])
        random.Random(f'{seed}:{template}').shuffle(batches)
        count = len(batches)
        if count < 4:
            roles = ['reference']*count
        else:
            evaluation = max(1, int(count*.15+.5))
            roles = ['train']*(count-2*evaluation)+['valid']*evaluation+['test']*evaluation
        # Cover observed single/multi variants using train/valid swaps only.
        # A duplicate-content unit is indivisible; test and reference stay fixed.
        variants = [{('single' if len(records[key]['images']) == 1 else 'multi')
                     for key in batch} for batch in batches]
        swaps = []
        if count >= 4:
            required = set().union(*variants)
            covered = set().union(*(variants[i] for i,r in enumerate(roles) if r == 'train'))
            for variant in sorted(required-covered):
                incoming = [i for i,r in enumerate(roles) if r == 'valid' and variant in variants[i]]
                for i in incoming:
                    donors = []
                    for j,r in enumerate(roles):
                        if r != 'train' or len(batches[j]) != len(batches[i]) or set(batches[j]) & set(protected):
                            continue
                        remaining = set().union(*(variants[k] for k,s in enumerate(roles) if s == 'train' and k != j))
                        if covered <= remaining | variants[i]:
                            donors.append(j)
                    if donors:
                        j = donors[0]
                        roles[i],roles[j] = 'train','valid'
                        swaps.append({'variant':variant,'to_train':batches[i],'to_valid':batches[j]})
                        covered |= variants[i]
                        break
        for batch, role in zip(batches, roles):
            assignment.update(dict.fromkeys(batch, role))
        train_variants = set().union(*(variants[i] for i,r in enumerate(roles) if r == 'train'))
        groups[template] = {'independent_invoices':count, 'documents':sum(map(len,batches)),
                            'units_by_split':dict(Counter(roles)), 'variant_swaps':swaps,
                            'train_variants':sorted(train_variants),
                            'variants_missing_from_train':sorted(set().union(*variants)-train_variants)}
    return assignment, groups


def relocate(record, role):
    changed = copy.deepcopy(record)
    old = record['split']
    changed['split'] = role
    source = PurePosixPath(record['source'])
    if source.parts[:2] != ('data_split', old):
        raise ValueError('Unexpected PDF source path: '+record['source'])
    changed['source'] = PurePosixPath('data_split', role, *source.parts[2:]).as_posix()
    for entry in changed['images']:
        path = PurePosixPath(entry['file'])
        if path.parts[:3] != ('data', old, record['document_id']):
            raise ValueError('Unexpected image path: '+entry['file'])
        entry['file'] = PurePosixPath('data', role, *path.parts[2:]).as_posix()
    for field in ('review', 'verification'):
        metadata = changed.get(field)
        if isinstance(metadata, dict) and metadata.get('source') == record['source']:
            metadata['source'] = changed['source']
    return changed


def build_plan(root, seed=42):
    root = Path(root).resolve()
    records = load_records(root)
    templates = read_existing(root/'groundtruth/templates.csv')
    if not records or set(records) != set(templates):
        raise ValueError('Template CSV must contain exactly the annotation document IDs')
    for key, record in records.items():
        actual = document_row(record, record['split'], root)
        if any(actual[k] != templates[key][k] for k in ('split','first_page','page_count','images_sha256')):
            raise ValueError('Template manifest is stale: '+key)
    # Preserve already annotated reference invoices in train.
    protected = set()
    mapping = root/'groundtruth/registry_pilot/mapping.json'
    if mapping.is_file():
        protected.update(r['document_id'] for r in json.loads(mapping.read_text(encoding='utf-8-sig')))
    for path in (root/'groundtruth/registry_pilot').glob('registry*/*/config.json'):
        protected.add(json.loads(path.read_text(encoding='utf-8-sig'))['reference']['document_id'])
    assignment, groups = assign(records, templates, seed, protected)
    updated = {key:relocate(record, assignment[key]) for key,record in records.items()}
    rows = []
    for key in sorted(records, key=lambda k:(SPLITS.index(assignment[k]), k)):
        row = dict(templates[key])
        row.update(split=assignment[key], first_page=updated[key]['images'][0]['file'])
        rows.append(row)
    summary = {'strategy':'template-stratified unique-content split with train single/multi coverage', 'seed':seed,
        'ratios':{'train':.70,'valid':.15,'test':.15},
        'minimum_independent_invoices':{'train':2,'valid':1,'test':1},
        'total_files':len(records), 'unique_contents':sum(g['independent_invoices'] for g in groups.values()),
        'splits':{s:sum(role==s for role in assignment.values()) for s in SPLITS},
        'templates':groups}
    files, metadata = {}, {}
    def stage_text(relative, text):
        path = safe_path(root, relative)
        metadata[relative] = {'before':file_sha256(path) if path.is_file() else None, 'text':text}
    def stage_file(prefix, source, destination, sha):
        old = prefix+source
        new = prefix+destination
        path = safe_path(root, old)
        target = safe_path(root, new)
        if not path.is_file() or file_sha256(path).lower() != sha.lower():
            raise ValueError('File missing or changed: '+old)
        if old != new and target.exists():
            raise ValueError('Destination already exists: '+new)
        if old in files and files[old]['destination'] != new:
            raise ValueError('One source assigned to multiple destinations: '+old)
        files[old] = {'source':old,'destination':new,'sha256':sha.lower()}

    manifest_rows = []
    duplicates = Counter(record['source_sha256'].lower() for record in records.values())
    for key in sorted(records):
        old, new = records[key], updated[key]
        source = safe_path(root, old['source'])
        manifest_rows.append({'document_id':key,'template_id':templates[key]['template_id'],
            'source_relative_path':PurePosixPath(*PurePosixPath(new['source']).parts[2:]).as_posix(),
            'split':new['split'], 'output_relative_path':new['source'].split('/',1)[1],
            'vendor_folder':old.get('vendor_folder',''), 'sha256':old['source_sha256'],
            'duplicate_group_size':duplicates[old['source_sha256'].lower()],
            'bytes':source.stat().st_size, 'seed':seed})
    manifest_columns = tuple(manifest_rows[0])

    prefixes = ['']
    staging = root/'tmp/hf-dataset'
    if staging.is_dir():
        staged_records = load_records(staging)
        if set(staged_records) != set(records):
            raise ValueError('HF staging contains different document IDs; refusing partial synchronization')
        for key, old in staged_records.items():
            current = records[key]
            if any(old.get(k) != current.get(k) for k in ('source','source_sha256','images')):
                raise ValueError('HF staging identity differs: '+key)
        prefixes.append('tmp/hf-dataset/')
    for prefix in prefixes:
        for key in sorted(records):
            old, new = records[key], updated[key]
            stage_file(prefix, old['source'], new['source'], old['source_sha256'])
            for before, after in zip(old['images'],new['images']):
                stage_file(prefix, before['file'], after['file'], before['sha256'])
        for role in SPLITS:
            selected = [updated[key] for key in sorted(updated) if assignment[key]==role]
            stage_text(prefix+f'groundtruth/annotations/{role}.jsonl', ''.join(dumps_exact(r)+'\n' for r in selected))
            stage_text(prefix+f'groundtruth/reviewed/{role}.jsonl', ''.join(dumps_exact(r)+'\n' for r in reviewed_records(selected)))
        stage_text(prefix+'groundtruth/templates.csv', csv_text(rows,COLUMNS))
        stage_text(prefix+'groundtruth/templates.html', render_text(rows))
        stage_text(prefix+'data_split/split_manifest.csv',csv_text(manifest_rows,manifest_columns))
        stage_text(prefix+'data_split/split_summary.json',json.dumps(summary,ensure_ascii=False,indent=2)+'\n')

    # Applied labeling caches follow their invoice; historical benchmark outputs stay intact.
    for kind in ('generate','verify'):
        cache = root/'outputs/labeling'/kind
        for path in sorted(cache.glob('*/*.json')):
            key = path.stem
            if key not in records:
                continue
            old, new = records[key], updated[key]
            if path.parent.name != old['split']:
                raise ValueError('Label cache is in a different split: '+str(path))
            from invoice_ocr.storage.files import loads_exact
            result = loads_exact(path.read_text(encoding='utf-8-sig'))
            if result.get('document_id') != key:
                raise ValueError('Cache document_id differs: '+str(path))
            if result.get('source') == old['source']:
                result['source'] = new['source']
            if result.get('images') == old['images']:
                result['images'] = copy.deepcopy(new['images'])
            if result.get('split') == old['split']:
                result['split'] = new['split']
            target = f'outputs/labeling/{kind}/{new["split"]}/{path.name}'
            relative = path.relative_to(root).as_posix()
            stage_file('',relative,target,file_sha256(path))
            stage_text(target,dumps_exact(result))
            # Until moved, the destination does not exist. Track its expected bytes after moving.
            metadata[target]['before'] = file_sha256(path)
    return {'seed':seed, 'summary':summary, 'files':list(files.values()), 'metadata':metadata,
            'inputs':{p.relative_to(root).as_posix():file_sha256(p)
                      for p in [root/'groundtruth/templates.csv',
                                *sorted((root/'groundtruth/annotations').glob('*.jsonl'))]}}


def apply_plan(root, plan, *, resume=False):
    """Validate all inputs first. A pending journal allows roll-forward after interruption."""
    root = Path(root).resolve()
    pending = safe_path(root, PENDING)
    if not resume:
        for relative, sha in plan['inputs'].items():
            path = safe_path(root,relative)
            if not path.is_file() or file_sha256(path) != sha:
                raise ValueError('Input changed since planning: '+relative)
    for item in plan['files']:
        source = safe_path(root,item['source'])
        target = safe_path(root,item['destination'])
        actual = source if source.exists() else target
        new_text = plan['metadata'].get(item['destination'],{}).get('text')
        allowed = {item['sha256']}
        if resume and new_text is not None:
            allowed.add(text_hash(new_text))
        if not actual.is_file() or file_sha256(actual) not in allowed:
            raise ValueError('File changed before applying: '+item['source'])
        if source != target and source.exists() and target.exists():
            raise ValueError('Both old and new file exist: '+item['destination'])
    moved_targets = {f['destination']:f['sha256'] for f in plan['files'] if f['source']!=f['destination']}
    for relative, item in plan['metadata'].items():
        path = safe_path(root,relative)
        actual = file_sha256(path) if path.exists() else None
        allowed = {item['before']}
        if relative in moved_targets:
            allowed.add(None)
        if resume:
            allowed.add(text_hash(item['text']))
        if actual not in allowed:
            raise ValueError('Metadata changed before applying: '+relative)
    if not resume:
        write_json(pending,plan)
    for item in plan['files']:
        source = safe_path(root,item['source'])
        target = safe_path(root,item['destination'])
        if source != target and source.exists():
            target.parent.mkdir(parents=True,exist_ok=True)
            source.rename(target)
            parent = source.parent
            while parent != root:
                try:
                    parent.rmdir()  # Only removes empty directories, always inside root.
                except OSError:
                    break
                parent = parent.parent
    for relative, item in plan['metadata'].items():
        _write_atomic(safe_path(root,relative),item['text'])
    for prefix in ('', 'tmp/hf-dataset/'):
        base = root/prefix
        if prefix and not base.is_dir():
            continue
        for role in SPLITS:
            (base/'data'/role).mkdir(parents=True,exist_ok=True)
            (base/'data_split'/role).mkdir(parents=True,exist_ok=True)
    pending.unlink()


def main(argv=None):
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root',type=Path,default=ROOT)
    parser.add_argument('--seed',type=int,default=42)
    parser.add_argument('--apply',action='store_true',help='Move files and synchronize labels, staging and HTML')
    args=parser.parse_args(argv)
    root=args.root.resolve()
    with Store(root/'groundtruth').disk_lock():
        pending=safe_path(root,PENDING)
        resume=pending.exists()
        if resume:
            if not args.apply:
                raise ValueError('Interrupted split exists; run template split --apply to resume')
            from invoice_ocr.storage.files import loads_exact
            plan=loads_exact(pending.read_text(encoding='utf-8'))
        else:
            plan=build_plan(root,args.seed)
        summary=plan['summary']
        print('Seed:',plan['seed'],'|',summary['total_files'],'documents |',len(summary['templates']),'templates',flush=True)
        for role in SPLITS:
            groups=sum(role in row['units_by_split'] for row in summary['templates'].values())
            print(f'{role}: {summary["splits"][role]} invoices / {groups} templates',flush=True)
        print('Files to move:',sum(f['source']!=f['destination'] for f in plan['files']),flush=True)
        if args.apply:
            apply_plan(root,plan,resume=resume)
            print('Applied unified split. Labels and review status preserved; HF staging synchronized.',flush=True)
        else:
            print('Plan only; no data changed. Add --apply to apply this split.',flush=True)


if __name__=='__main__':
    main()
