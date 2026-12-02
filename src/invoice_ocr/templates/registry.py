"""Validated single/multi-page references; no query labels are consulted."""
import hashlib
import json
from pathlib import Path

from invoice_ocr.contracts.invoice import TEXT_KEYS
from .localization import pixel_box

ALLOWED = {*TEXT_KEYS,'totals.subtotal','totals.taxes','totals.total_payment'}


def page_role(number,count):
    if count<1 or not 1<=number<=count:
        raise ValueError('Invalid page number/count')
    return 'single' if count==1 else 'first' if number==1 else 'last' if number==count else 'middle'


def load_references(root,template):
    if not template or any(c not in 'abcdefghijklmnopqrstuvwxyz0123456789_' for c in template):
        raise ValueError('Invalid template ID')
    folder = Path(root)/template
    path = folder/'config.json'
    if not path.is_file():
        return []
    config = json.loads(path.read_text(encoding='utf-8'))
    if config.get('template_id')!=template or config.get('bbox_format')!='xywh_normalized':
        raise ValueError('Invalid registry identity/coordinate format')
    schema = config.get('schema_version')
    if schema==1 and config.get('method')=='roi_ocr':
        entries = [dict(config,image='reference.jpg',reference_id='legacy_single')]
    elif schema==2 and config.get('method')=='correlation_word_localization':
        entries = config['references']
    else:
        raise ValueError('Unsupported registry schema/method')
    seen = set(); output = []
    for entry in entries:
        rid = entry['reference_id']
        if rid in seen:
            raise ValueError('Duplicate reference ID')
        seen.add(rid)
        ref = entry['reference']; role = ref['reference_page_role']
        if role not in ('single','first','middle','last'):
            raise ValueError('Invalid reference role')
        if schema==2 and (ref['split'] not in ('train','reference') or
                page_role(int(ref['page_number']),int(ref['page_count']))!=role):
            raise ValueError('Invalid reference split/page metadata')
        image_path = (folder/entry['image']).resolve()
        if not image_path.is_relative_to(folder.resolve()) or not image_path.is_file():
            raise ValueError('Missing or unsafe reference image')
        expected = entry.get('stored_image_sha256')
        if schema==2 and (not expected or hashlib.sha256(image_path.read_bytes()).hexdigest()!=expected):
            raise ValueError('Stored reference image hash mismatch')
        fields = entry.get('fields',{})
        if set(fields)-ALLOWED or set(entry.get('anchors',{}))-ALLOWED:
            raise ValueError('Unknown registry field')
        for regions in fields.values():
            for region in regions:
                pixel_box(region['bbox'],(1,1))
                if region.get('context'): pixel_box(region['context'],(1,1))
        output.append((entry,image_path))
    return output


def load_reference(root, template, page_count):
    if not template or any(c not in 'abcdefghijklmnopqrstuvwxyz0123456789_' for c in template):
        raise ValueError('Invalid template ID')
    if page_count != 1:
        return None, 'multi_page_reference_not_registered'
    entries = load_references(root,template)
    singles = [entry for entry in entries if entry[0]['reference']['reference_page_role']=='single']
    return (singles[0],None) if singles else (None,'template_not_registered')
