"""Prepare five train references, or attach their metadata to an LS export."""
import argparse
import csv
import hashlib
import json
from pathlib import Path
import shutil
from urllib.parse import unquote, urlsplit

ROOT = Path(__file__).resolve().parents[1]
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


def prepare(output):
    with (ROOT / 'groundtruth/templates.csv').open(encoding='utf-8-sig', newline='') as stream:
        rows = list(csv.DictReader(stream))
    records = []
    for template, document in SELECTION.items():
        matches = [r for r in rows if r['document_id'] == document]
        if len(matches) != 1:
            raise ValueError(f'Missing/duplicate document: {document}')
        row = matches[0]
        if (row['template_id'], row['split'], row['page_count']) != (template, 'train', '1'):
            raise ValueError(f'Reference identity changed: {document}')
        source = (ROOT / row['first_page']).resolve()
        if not source.is_relative_to((ROOT / 'data/train').resolve()) or not source.is_file():
            raise ValueError(f'Invalid train image: {source}')
        records.append({
            'upload_filename': f'{template}__{document}__single.jpg',
            'template_id': template, 'document_id': document,
            'source_image': row['first_page'], 'reference_page_role': 'single',
            'page_number': 1, 'page_count': 1, 'split': 'train',
            'image_sha256': hashlib.sha256(source.read_bytes()).hexdigest(),
        })
    output.mkdir(parents=True, exist_ok=True)
    images = output / 'images'
    images.mkdir(exist_ok=True)
    for record in records:
        shutil.copyfile(ROOT / record['source_image'], images / record['upload_filename'])
    write_json(output / 'mapping.json', records)
    valid = [{**r, 'reviewed': False} for r in rows
             if r['template_id'] in SELECTION and r['split'] == 'valid']
    reviewed_file = ROOT / 'groundtruth/reviewed/valid.jsonl'
    reviewed = {json.loads(line)['document_id'] for line in reviewed_file.read_text(encoding='utf-8-sig').splitlines() if line.strip()}
    for row in valid:
        row['reviewed'] = row['document_id'] in reviewed
    write_json(output / 'validation_documents.json', valid)
    labels = '\n'.join(f'    <Label value="{field}"/>' for field in FIELDS)
    (output / 'labeling.xml').write_text(
        '<View>\n  <Header value="Reference page role"/>\n'
        '  <Choices name="page_role" toName="image" choice="single" required="true">\n'
        '    <Choice value="single"/><Choice value="first"/>\n'
        '    <Choice value="middle"/><Choice value="last"/>\n'
        '  </Choices>\n  <Image name="image" value="$image" zoomControl="true"/>\n'
        '  <RectangleLabels name="field" toName="image">\n' + labels +
        '\n  </RectangleLabels>\n</View>\n', encoding='utf-8')
    print(f'Prepared {len(records)} references: {images}')
    print(f'Labeling setup: {output / "labeling.xml"}')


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
        if record['document_id'] in used:
            raise ValueError('Multiple tasks for the same reference; export only the selected tasks')
        used.add(record['document_id'])
        for key, value in record.items():
            if key != 'upload_filename':
                if key in data and data[key] != value:
                    raise ValueError(f'Task {task["id"]}: metadata conflict: {key}')
                data[key] = value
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
    args = parser.parse_args()
    if args.export:
        attach(args.export, args.output or args.output_dir / 'export_with_metadata.json',
               args.output_dir / 'mapping.json', args.assign)
    else:
        prepare(args.output_dir)


if __name__ == '__main__':
    main()
