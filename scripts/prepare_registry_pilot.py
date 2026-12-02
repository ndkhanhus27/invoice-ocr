"""Prepare train references with automatic page roles and enrich LS exports."""
import argparse
import csv
import hashlib
import html
import json
from pathlib import Path
import shutil
from urllib.parse import unquote, urlsplit

ROOT = Path(__file__).resolve().parents[1]
LABELING_CONFIG = ROOT/'configs/registry_labeling.xml'
SELECTION = {
    'expressway_v1': '0a4d30d7aad463d6f956',
    'altruck_v1': '7be0529bd06c48a0eaa6',
    'always_on_call_v1': '3c12916828fc5ec32767',
    'anderson_rapid_truck_v1': '5ce0684b1504ecb79d65',
    'advance_warning_v1': 'd87a34372606ecca775f',
}
FIELDS = ('company_name', 'bill_to', 'ship_to', 'invoice_id', 'date',
          'purchase_order', 'currency', 'totals.subtotal', 'totals.taxes',
          'totals.total_payment')


def write_json(path, value):
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2) + '\n', encoding='utf-8')


def page_role(number, count):
    if count < 1 or not 1 <= number <= count:
        raise ValueError('Invalid page number/count')
    return 'single' if count == 1 else 'first' if number == 1 else 'last' if number == count else 'middle'


def prepare(output, documents=None, *, include_reference=False):
    with (ROOT / 'groundtruth/templates.csv').open(encoding='utf-8-sig', newline='') as stream:
        rows = list(csv.DictReader(stream))
    records = []
    if documents is not None and len(set(documents)) != len(documents):
        raise ValueError('Duplicate document selection')
    selection = [(None, doc) for doc in documents] if documents else list(SELECTION.items())
    for template, document in selection:
        matches = [r for r in rows if r['document_id'] == document]
        if len(matches) != 1:
            raise ValueError(f'Missing/duplicate document: {document}')
        row = matches[0]
        allowed = ('train','reference') if include_reference else ('train',)
        if row['split'] not in allowed or template is not None and row['template_id'] != template:
            raise ValueError(f'Reference identity changed: {document}')
        template = row['template_id']
        if not template or any(c not in 'abcdefghijklmnopqrstuvwxyz0123456789_' for c in template):
            raise ValueError('Invalid template ID')
        count = int(row['page_count'])
        for number in range(1,count+1):
            role = page_role(number,count)
            relative = f'data/{row["split"]}/{document}/page_{number:03}.jpg'
            source = (ROOT / relative).resolve()
            if not source.is_relative_to((ROOT / 'data' / row['split']).resolve()) or not source.is_file():
                raise ValueError(f'Invalid train image: {source}')
            records.append({
                'upload_filename': f'{template}__{document}__page_{number:03}__{role}.jpg' if count > 1 else f'{template}__{document}__single.jpg',
                'template_id': template, 'document_id': document,
                'source_image': relative, 'reference_page_role': role,
                'page_number': number, 'page_count': count, 'split': row['split'],
                'image_sha256': hashlib.sha256(source.read_bytes()).hexdigest(),
            })
    existing = output/'mapping.json'
    if existing.exists() and json.loads(existing.read_text(encoding='utf-8-sig')) != records:
        raise ValueError('Output has a different selection. Choose a fresh --output-dir')
    output.mkdir(parents=True, exist_ok=True)
    images = output / 'images'
    images.mkdir(exist_ok=True)
    for record in records:
        shutil.copyfile(ROOT / record['source_image'], images / record['upload_filename'])
    write_json(output / 'mapping.json', records)
    valid = [{**r, 'reviewed': False} for r in rows
             if r['template_id'] in {r['template_id'] for r in records} and r['split'] == 'valid']
    reviewed_file = ROOT / 'groundtruth/reviewed/valid.jsonl'
    reviewed = {json.loads(line)['document_id'] for line in reviewed_file.read_text(encoding='utf-8-sig').splitlines() if line.strip()}
    for row in valid:
        row['reviewed'] = row['document_id'] in reviewed
    write_json(output / 'validation_documents.json', valid)
    (output / 'labeling.xml').write_text(LABELING_CONFIG.read_text(encoding='utf-8'),encoding='utf-8')
    print(f'Prepared {len(records)} references: {images}')
    print(f'Labeling setup: {output / "labeling.xml"}')


def select_full(rows, include_reference=False):
    """Deterministic representative per template and exact page count; never valid/test."""
    groups = {}
    allowed = {'train','reference'} if include_reference else {'train'}
    for row in rows:
        if row['split'] in allowed:
            groups.setdefault((row['template_id'],int(row['page_count'])), []).append(row)
    selected = []
    for (template,count), candidates in sorted(groups.items()):
        preferred = SELECTION.get(template) if count == 1 else None
        selected.append(min(candidates,key=lambda r:(r['document_id']!=preferred,r['document_id']))['document_id'])
    return selected


def prepare_full(output, *, include_reference=False, fresh=False):
    from collections import Counter
    with (ROOT/'groundtruth/templates.csv').open(encoding='utf-8-sig',newline='') as stream:
        rows = list(csv.DictReader(stream))
    selected = select_full(rows,include_reference)
    if not selected:
        raise ValueError('No train/reference invoices available')
    prepare(output,selected,include_reference=include_reference)
    records = json.loads((output/'mapping.json').read_text(encoding='utf-8-sig'))
    if fresh:
        # Return previously completed *bundle copies* to the upload folder.
        for record in records:
            old = (output/'completed_images'/record['upload_filename']).resolve()
            target = (output/'images'/record['upload_filename']).resolve()
            if not old.is_relative_to(output.resolve()) or not target.is_relative_to(output.resolve()):
                raise ValueError('Unsafe bundle path')
            if old.is_file():
                if hashlib.sha256(old.read_bytes()).hexdigest()!=record['image_sha256']:
                    raise ValueError('Completed image changed; refusing to overwrite')
                old.replace(target)
        old_folder = output/'completed_images'
        if old_folder.is_dir() and not any(old_folder.iterdir()):
            old_folder.rmdir()
    previous = ROOT/'groundtruth/registry_pilot/exports/annotations_with_metadata_v2.json'
    existing = {}
    if previous.is_file() and not fresh:
        for task in json.loads(previous.read_text(encoding='utf-8-sig')):
            data = task['data']
            if any(not a.get('was_cancelled') and any(r.get('type')=='rectanglelabels' for r in a.get('result',[]))
                   for a in task.get('annotations',[])):
                existing[(data.get('source_image'),data.get('image_sha256'))] = task
    completed, preview = [], []
    for record in records:
        task = existing.get((record['source_image'],record['image_sha256']))
        source = (output/'images'/record['upload_filename']).resolve()
        target = (output/('completed_images' if task else 'images')/record['upload_filename']).resolve()
        if not source.is_relative_to(output.resolve()) or not target.is_relative_to(output.resolve()):
            raise ValueError('Bundle path escapes output')
        if task:
            completed.append(task)
            target.parent.mkdir(exist_ok=True)
            source.replace(target)
        preview.append((record,target.relative_to(output.resolve()).as_posix(),bool(task)))
    write_json(output/'completed_annotations.json',completed)
    summary = {'templates':len({r['template_id'] for r in records}),
               'documents':len({r['document_id'] for r in records}), 'pages':len(records),
               'pages_to_annotate':len(records)-len(completed), 'already_annotated_pages':len(completed),
               'templates_by_split':{s:len({r['template_id'] for r in records if r['split']==s}) for s in ('train','reference')},
               'pages_by_role':dict(Counter(r['reference_page_role'] for r in records)),
               'selection':'One invoice per template and exact page count. Visual review is needed for layout variants.'}
    write_json(output/'summary.json',summary)
    inventory = []
    for record,path,done in preview:
        inventory.append({**record,'already_annotated':done,'bundle_image':path})
    with (output/'inventory.csv').open('w',encoding='utf-8-sig',newline='') as stream:
        writer=csv.DictWriter(stream,fieldnames=list(inventory[0]));writer.writeheader();writer.writerows(inventory)
    parts=['<!doctype html><meta charset="utf-8"><title>Full registry annotation set</title>',
           '<style>body{font:16px sans-serif;margin:24px}img{width:230px;height:310px;object-fit:contain}article{display:inline-block;vertical-align:top;width:270px;padding:10px;overflow-wrap:anywhere}</style>',
           '<h1>Registry annotation set</h1><pre>'+html.escape(json.dumps(summary,indent=2))+'</pre>',
           '<p>Upload images/. Page roles are automatic from filenames. Reference groups are outside the main benchmark. Selection covers page counts; review layout variations visually.</p>']
    current=None
    for record,path,done in preview:
        if current != record['template_id']:
            current=record['template_id'];parts.append('<h2>'+html.escape(current)+'</h2>')
        parts.append('<article><b>'+html.escape(record['reference_page_role'])+'</b> | '+record['split']+
            (' | DONE' if done else ' | TO ANNOTATE')+'<p>'+html.escape(record['document_id'])+
            f' — {record["page_number"]}/{record["page_count"]}</p><a href="'+html.escape(path,quote=True)+
            '"><img loading="lazy" src="'+html.escape(path,quote=True)+'"></a></article>')
    (output/'index.html').write_text('\n'.join(parts),encoding='utf-8')
    print(json.dumps(summary),flush=True)


def attach(export, output, mapping, assignments):
    records = json.loads(mapping.read_text(encoding='utf-8-sig'))
    tasks = json.loads(export.read_text(encoding='utf-8-sig'))
    if not isinstance(tasks, list):
        raise ValueError('Expected Label Studio JSON list, not JSON_MIN/CSV')
    overrides = {}
    for assignment in assignments:
        task_id, document = assignment.split('=', 1)
        if task_id in overrides:
            raise ValueError(f'Duplicate task assignment: {task_id}')
        overrides[task_id] = document
    used = set()
    for task in tasks:
        data = task['data']
        name = unquote(urlsplit(data['image']).path).rsplit('/', 1)[-1]
        document = overrides.get(str(task['id']))
        matches = [r for r in records if (r['document_id'] == document if document else
                   name == r['upload_filename'] or name.endswith('-' + r['upload_filename']))]
        if len(matches) != 1:
            raise ValueError(f'Task {task["id"]}: ambiguous image. Use --assign TASK_ID=DOCUMENT_ID')
        record = matches[0]
        if record['source_image'] in used:
            raise ValueError('Multiple tasks for the same reference; export only the selected tasks')
        used.add(record['source_image'])
        for key, value in record.items():
            if key != 'upload_filename':
                if key in data and data[key] != value:
                    raise ValueError(f'Task {task["id"]}: metadata conflict: {key}')
                data[key] = value
        for annotation in task.get('annotations', []):
            for region in annotation.get('result', []):
                if region.get('from_name') == 'page_role' and region.get('value', {}).get('choices') != [record['reference_page_role']]:
                    raise ValueError('Manual page role conflicts with automatic metadata')
        # Existing rectangles, annotations and upload URLs are preserved.
    if set(overrides) - {str(t['id']) for t in tasks}:
        raise ValueError('Assignment refers to a task absent from export')
    if output.resolve() == export.resolve():
        raise ValueError('Output must differ from original export')
    output.parent.mkdir(parents=True, exist_ok=True)
    write_json(output, tasks)
    print(f'Attached metadata to {len(tasks)} tasks: {output}')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output-dir', type=Path, default=ROOT / 'groundtruth/registry_pilot')
    parser.add_argument('--export', type=Path)
    parser.add_argument('--output', type=Path)
    parser.add_argument('--assign', action='append', default=[], metavar='TASK_ID=DOCUMENT_ID')
    parser.add_argument('--documents', nargs='+', help='Train document IDs; include all ordered pages automatically')
    parser.add_argument('--all-templates',action='store_true',help='One reference invoice per template/page count')
    parser.add_argument('--include-reference',action='store_true',help='Include rare reference groups; never valid/test')
    parser.add_argument('--fresh',action='store_true',help='Prepare all pages for new annotation, without reusing old labels')
    args = parser.parse_args()
    if args.export:
        attach(args.export, args.output or args.output_dir / 'export_with_metadata.json',
               args.output_dir / 'mapping.json', args.assign)
    elif args.all_templates:
        if args.documents:
            parser.error('Use either --all-templates or --documents')
        prepare_full(args.output_dir,include_reference=args.include_reference,fresh=args.fresh)
    else:
        prepare(args.output_dir,args.documents,include_reference=args.include_reference)


if __name__ == '__main__':
    main()
