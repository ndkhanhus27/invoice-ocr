"""Convert mapped Label Studio ROI annotations into a draft registry and crop preview."""
import argparse
import base64
import hashlib
import html
import json
from pathlib import Path

from PIL import Image, ImageOps

from prepare_registry_pilot import FIELDS, ROOT, write_json


def build(export, output):
    tasks = json.loads(export.read_text(encoding='utf-8-sig'))
    prepared = []
    identities = set()
    for task in tasks:
        data = task['data']
        template = data['template_id']
        if not template or any(c not in 'abcdefghijklmnopqrstuvwxyz0123456789_' for c in template):
            raise ValueError('Invalid template ID')
        role = data['reference_page_role']
        if role != 'single' or data['split'] != 'train':
            raise ValueError('This pilot currently expects single-page train references')
        identity = (template, role)
        if identity in identities:
            raise ValueError(f'Duplicate reference: {identity}')
        identities.add(identity)
        source = (ROOT / data['source_image']).resolve()
        if not source.is_relative_to((ROOT / 'data/train').resolve()):
            raise ValueError('Reference outside train')
        if hashlib.sha256(source.read_bytes()).hexdigest() != data['image_sha256']:
            raise ValueError('Reference image hash changed')
        annotations = [a for a in task.get('annotations', []) if not a.get('was_cancelled')]
        if len(annotations) != 1:
            raise ValueError('Expected exactly one completed annotation per task')
        image = ImageOps.exif_transpose(Image.open(source)).convert('RGB')
        fields = {}
        roles = []
        for region in annotations[0]['result']:
            v = region['value']
            if region.get('from_name') == 'page_role':
                roles.extend(v['choices'])
            if region['type'] != 'rectanglelabels':
                continue
            labels = v['rectanglelabels']
            if len(labels) != 1 or labels[0] not in FIELDS:
                raise ValueError('Unknown or ambiguous field')
            if (region['original_width'], region['original_height']) != image.size:
                raise ValueError('Annotation dimensions do not match reference')
            if region.get('image_rotation', 0) or v.get('rotation', 0):
                raise ValueError('Rotated annotations require separate handling')
            x, y, w, h = [float(v[k]) / 100 for k in ('x', 'y', 'width', 'height')]
            if not (0 <= x < 1 and 0 <= y < 1 and w > 0 and h > 0 and x+w <= 1.000001 and y+h <= 1.000001):
                raise ValueError('Invalid bounding box')
            fields.setdefault(labels[0], []).append({'region_id': region['id'], 'bbox': [x,y,w,h]})
        if roles != [role] or not fields:
            raise ValueError('Missing/inconsistent page role or empty fields')
        prepared.append((data, fields, image))
    if output.exists() and any(output.iterdir()):
        raise ValueError('Use an empty output directory to avoid overwriting a registry')
    output.mkdir(parents=True, exist_ok=True)
    sections = ['<!doctype html><meta charset="utf-8"><title>Registry crop review</title>',
                '<style>body{font:16px sans-serif;margin:24px}img{max-width:95%;border:1px solid #aaa}article{padding:12px;border-bottom:1px solid #ddd}</style>',
                '<h1>Draft ROI registry — review before OCR</h1>',
                '<p>Crop previews are from TRAIN reference images, not validation results. Multiple regions are preserved; no automatic merge or OCR yet.</p>']
    for data, fields, image in prepared:
        folder = output / data['template_id']
        folder.mkdir()
        image.save(folder / 'reference.jpg')
        config = {'schema_version': 1, 'status': 'draft', 'method': 'roi_ocr',
                  'bbox_format': 'xywh_normalized', 'template_id': data['template_id'],
                  'reference': {k:data[k] for k in ('document_id','source_image','reference_page_role','image_sha256')},
                  'reference_size': list(image.size), 'fields': fields}
        write_json(folder / 'config.json', config)
        sections.append('<h2>' + html.escape(data['template_id']) + '</h2>')
        width, height = image.size
        for field, regions in fields.items():
            for index, region in enumerate(regions, 1):
                x,y,w,h = region['bbox']
                import math
                box = (math.floor(x*width), math.floor(y*height), min(width,math.ceil((x+w)*width)), min(height,math.ceil((y+h)*height)))
                crop = image.crop(box)
                filename = f'{field}__{index}.png'
                crop.save(folder / filename)
                encoded = base64.b64encode((folder/filename).read_bytes()).decode('ascii')
                sections.append(f'<article><b>{html.escape(field)} — region {index}</b><p><img src="data:image/png;base64,{encoded}"></p></article>')
    (output/'review.html').write_text('\n'.join(sections), encoding='utf-8')
    print(f'Built {len(prepared)} draft templates: {output}')
    print(f'Crop preview: {output / "review.html"}')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('export', type=Path)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    build(args.export, args.output)
