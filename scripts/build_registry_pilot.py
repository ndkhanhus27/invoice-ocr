"""Convert mapped Label Studio ROI annotations into a draft registry and crop preview."""
import argparse
import base64
import hashlib
import html
import json
import math
from pathlib import Path

from PIL import Image, ImageOps

try:
    from .prepare_registry_pilot import FIELDS, ROOT, write_json
except ImportError:  # Direct script invocation
    from prepare_registry_pilot import FIELDS, ROOT, write_json


def parse_regions(results, image_size):
    """Separate anchors from values; legacy rectangles default to value regions."""
    rectangles, kinds, texts, links, link_types = {}, {}, {}, {}, {}
    roles = []
    for result in results:
        name = result.get('from_name')
        value = result.get('value', {})
        rid = result.get('id')
        if name == 'page_role':
            roles.extend(value['choices'])
        elif result.get('type') == 'rectanglelabels':
            if name != 'field' or not rid or rid in rectangles:
                raise ValueError('Unknown or duplicate rectangle')
            rectangles[rid] = result
        elif name == 'region_kind':
            if rid in kinds or value.get('choices') not in (['value'], ['anchor'], ['context']):
                raise ValueError('Invalid/duplicate region kind')
            kinds[rid] = value['choices'][0]
        elif name == 'anchor_text':
            entries = value.get('text', [])
            if rid in texts or not isinstance(entries,list) or len(entries)>1 or any(not isinstance(t,str) for t in entries):
                raise ValueError('Invalid/duplicate anchor text')
            texts[rid] = entries[0].strip() if entries else ''
        elif result.get('type') == 'relation':
            if result.get('labels') not in (['anchor_for'], ['context_for']):
                raise ValueError('Unknown relation; use anchor_for/context_for')
            anchor, target = result['from_id'], result['to_id']
            if anchor in links and links[anchor] != target:
                raise ValueError('One anchor cannot link to multiple value regions')
            links[anchor] = target
            link_types[anchor] = result['labels'][0]
    # Label Studio may export a default choice before any rectangle is selected.
    orphan = (set(kinds)|set(texts))-set(rectangles)
    if any(kinds.get(rid,'value') != 'value' or texts.get(rid) for rid in orphan):
        raise ValueError('Non-default metadata refers to a missing rectangle')
    fields, anchors, contexts, by_id = {}, {}, {}, {}
    for rid,result in rectangles.items():
        value = result['value']
        labels = value['rectanglelabels']
        if len(labels)!=1 or labels[0] not in FIELDS:
            raise ValueError('Unknown or ambiguous field')
        if (result['original_width'],result['original_height']) != image_size:
            raise ValueError('Annotation dimensions do not match reference')
        if result.get('image_rotation',0) or value.get('rotation',0):
            raise ValueError('Rotated annotations require separate handling')
        x,y,w,h = [float(value[k])/100 for k in ('x','y','width','height')]
        if not (0<=x<1 and 0<=y<1 and w>0 and h>0 and x+w<=1.000001 and y+h<=1.000001):
            raise ValueError('Invalid bounding box')
        field = labels[0]; kind = kinds.get(rid,'value')
        entry = {'region_id':rid,'bbox':[x,y,w,h]}
        by_id[rid] = (field,kind)
        if kind == 'anchor':
            entry['text'] = texts.get(rid,'')
            anchors.setdefault(field,[]).append(entry)
        elif kind == 'context':
            contexts.setdefault(field,[]).append(entry)
        else:
            if texts.get(rid):
                raise ValueError(f'Region {rid} has anchor text but is still marked value')
            fields.setdefault(field,[]).append(entry)
    for source,target in links.items():
        if source not in by_id or target not in by_id or by_id[source][1] not in ('anchor','context') or by_id[target][1]!='value' or by_id[source][0]!=by_id[target][0]:
            raise ValueError('Relation must connect anchor/context -> value of the same field')
        if link_types[source] != ('anchor_for' if by_id[source][1]=='anchor' else 'context_for'):
            raise ValueError('Use anchor_for for anchors and context_for for contexts')
    for field,entries in {k:anchors.get(k,[])+contexts.get(k,[]) for k in anchors.keys()|contexts.keys()}.items():
        candidates = fields.get(field,[])
        for entry in entries:
            target = links.get(entry['region_id'])
            if target is None:
                if len(candidates)!=1:
                    raise ValueError(f'{field}: link anchor/context to its value using anchor_for/context_for')
                target = candidates[0]['region_id']
            entry['value_region_id'] = target
            if by_id[entry['region_id']][1] == 'context':
                selected = next(v for v in candidates if v['region_id']==target)
                if 'context' in selected:
                    raise ValueError('Multiple contexts for one value')
                x,y,w,h = selected['bbox']; cx,cy,cw,ch = entry['bbox']
                if not (cx<=x and cy<=y and cx+cw>=x+w-1e-6 and cy+ch>=y+h-1e-6):
                    raise ValueError('Context must contain its value')
                selected['context'] = entry['bbox']
    return fields,anchors,roles


def build(export, output):
    """Build schema 2: every annotated page is a separate immutable reference."""
    from collections import defaultdict
    tasks = json.loads(export.read_text(encoding='utf-8-sig'))
    if not isinstance(tasks,list) or not tasks:
        raise ValueError('Expected a nonempty Label Studio JSON list with attached metadata')
    prepared, identities = [], set()
    for task in tasks:
        data = task['data']
        template = data['template_id']
        if not template or any(c not in 'abcdefghijklmnopqrstuvwxyz0123456789_' for c in template):
            raise ValueError('Invalid template ID')
        if not data['document_id'] or any(c not in 'abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789_-' for c in data['document_id']):
            raise ValueError('Invalid document ID')
        role, split = data['reference_page_role'], data['split']
        if role not in ('single','first','middle','last') or split not in ('train','reference'):
            raise ValueError('Use train/reference support pages, never valid/test')
        number, count = int(data.get('page_number',1)), int(data.get('page_count',1))
        try:
            from .prepare_registry_pilot import page_role
        except ImportError:
            from prepare_registry_pilot import page_role
        if page_role(number,count) != role:
            raise ValueError('Inconsistent automatic page role')
        identity = (template,data['document_id'],number)
        if identity in identities:
            raise ValueError(f'Duplicate reference: {identity}')
        identities.add(identity)
        source = (ROOT / data['source_image']).resolve()
        expected = (ROOT / f'data/{split}/{data["document_id"]}/page_{number:03}.jpg').resolve()
        if source != expected or not source.is_relative_to((ROOT/'data'/split).resolve()):
            raise ValueError('Reference source disagrees with metadata')
        if hashlib.sha256(source.read_bytes()).hexdigest() != data['image_sha256']:
            raise ValueError('Reference image hash changed')
        annotations = [a for a in task.get('annotations',[]) if not a.get('was_cancelled')]
        if len(annotations)!=1:
            raise ValueError('Expected exactly one completed annotation per page')
        with Image.open(source) as original:
            image = ImageOps.exif_transpose(original).convert('RGB')
        try:
            fields,anchors,roles = parse_regions(annotations[0].get('result',[]),image.size)
            if roles and roles != [role]:
                raise ValueError('Manual page role conflicts with metadata')
            # Empty middle pages are legitimate; items are extracted by full-document VLM.
            prepared.append((dict(data,page_number=number,page_count=count),fields,anchors,source))
        finally:
            image.close()
    if output.exists() and any(output.iterdir()):
        raise ValueError('Use an empty output directory')
    output.mkdir(parents=True,exist_ok=True)
    configs = defaultdict(list)
    sections = ['<!doctype html><meta charset="utf-8"><title>Registry review</title>',
        '<style>body{font:16px sans-serif;margin:24px}img{max-width:95%}article{padding:12px;border-bottom:1px solid #ddd}</style>',
        '<h1>Draft registry: review value crops</h1>',
        '<p>Support references only. OCR is cached lazily on cloud; no local model is run.</p>']
    for data,fields,anchors,source in prepared:
        with Image.open(source) as original:
            image = ImageOps.exif_transpose(original).convert('RGB')
        template = data['template_id']
        refid = f'{data["document_id"]}__page_{data["page_number"]:03}'
        folder = output/template/refid
        folder.mkdir(parents=True)
        try:
            image.save(folder/'reference.png')
            reference = {k:data[k] for k in ('document_id','source_image','reference_page_role',
                'image_sha256','page_number','page_count','split')}
            entry = dict(reference=reference,reference_id=refid,image=f'{refid}/reference.png',
                reference_size=list(image.size),fields=fields,anchors=anchors,
                stored_image_sha256=hashlib.sha256((folder/'reference.png').read_bytes()).hexdigest())
            configs[template].append(entry)
            sections.append('<h2>'+html.escape(template+' / '+refid+' / '+data['reference_page_role'])+'</h2>')
            for kind,mapping in [('value',fields),('anchor',anchors)]:
                for field,regions in mapping.items():
                    for index,region in enumerate(regions,1):
                        x,y,w,h = region['bbox']; width,height=image.size
                        with image.crop((math.floor(x*width),math.floor(y*height),min(width,math.ceil((x+w)*width)),min(height,math.ceil((y+h)*height)))) as crop:
                            filename=f'{kind}__{field}__{index}.png';crop.save(folder/filename)
                        encoded=base64.b64encode((folder/filename).read_bytes()).decode('ascii')
                        sections.append('<article><b>'+html.escape(kind+' '+field)+'</b><p><img src="data:image/png;base64,'+encoded+'"></p></article>')
        finally:
            image.close()
    for template,entries in configs.items():
        write_json(output/template/'config.json',dict(schema_version=2,status='draft',
            method='correlation_word_localization',bbox_format='xywh_normalized',
            template_id=template,references=entries))
    (output/'review.html').write_text('\n'.join(sections),encoding='utf-8')
    print(f'Built {len(configs)} templates, {len(prepared)} reference pages: {output}')
    print(f'Crop preview: {output / "review.html"}')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('export', type=Path)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    build(args.export, args.output)
