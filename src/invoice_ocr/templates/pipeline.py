"""Two-pass extraction: grouped registry crops, then unresolved full-page fields."""
import hashlib
import re
from string import Template

from PIL import Image, ImageOps

from invoice_ocr.config import ROOT
from invoice_ocr.contracts.invoice import TEXT_KEYS, validate_invoice, invoice_json_schema
from invoice_ocr.storage.files import loads_exact, dumps_exact, write_json
from .alignment import align_image
from .registry import load_reference
from .roi import crop_regions
from .registry import load_references
from .localization import collect_crops
from .ocr import PaddleWords

FIELDS = (*TEXT_KEYS, 'items', 'totals.subtotal', 'totals.total_payment', 'totals.taxes')


def empty_invoice():
    return {**dict.fromkeys(TEXT_KEYS), 'items': [],
            'totals': {'subtotal': None, 'total_payment': None, 'taxes': []}}


def set_field(invoice, field, value):
    if field.startswith('totals.'):
        invoice['totals'][field.split('.')[1]] = value
    else:
        invoice[field] = value


def get_field(invoice, field):
    return invoice['totals'][field.split('.')[1]] if field.startswith('totals.') else invoice[field]


def decode_object(raw):
    cleaned = re.sub(r'^```(?:json)?\s*', '', raw.strip(), count=1)
    cleaned = re.sub(r'\s*```$', '', cleaned, count=1)
    obj = loads_exact(cleaned)
    if not isinstance(obj, dict):
        raise ValueError('Expected a JSON object')
    return obj


def validate_field(field, value):
    candidate = empty_invoice()
    set_field(candidate, field, value)
    validate_invoice(candidate)


def render_prompt(folder, name, **values):
    return Template((folder/name).read_text(encoding='utf-8')).substitute(values)


def decoder_schema(value):
    """LMFE 0.11.3 drops sibling constraints for type lists; use explicit branches.

    Keep the shared API schema/validator unchanged. Each non-null branch retains
    pattern/minimum/etc. No model values are transformed here.
    """
    if isinstance(value,list): return [decoder_schema(item) for item in value]
    if not isinstance(value,dict): return value
    converted={key:decoder_schema(item) for key,item in value.items()}
    if isinstance(converted.get('type'),list):
        kinds=converted.pop('type')
        return {'anyOf':[{'type':kind,**converted} if kind!='null' else {'type':'null'} for kind in kinds]}
    return converted


def stage_schema(fields=None, counts=None):
    full=decoder_schema(invoice_json_schema())
    if fields is None: return full
    properties={}
    for field in fields:
        spec=(full['properties']['totals']['properties'][field.split('.')[1]]
              if field.startswith('totals.') else full['properties'][field])
        properties[field]=({'type':'array','items':spec,'minItems':counts[field],'maxItems':counts[field]}
                           if counts is not None else spec)
    return {'type':'object','properties':properties,'required':list(properties),'additionalProperties':False}


def call_vlm(backend, images, prompt, output, name, trace, *, schema=None):
    """One inference only. Preserve raw output even when JSON or generation is incomplete."""
    (output/(name+'_prompt.txt')).write_text(prompt, encoding='utf-8')
    trace['calls'].append({'stage': name, 'images': len(images),
                           'structured_output':getattr(backend,'structured_output',False) is True,
                           'prompt_sha256': hashlib.sha256(prompt.encode()).hexdigest()})
    write_json(output/'pipeline_trace.json', trace)
    if getattr(backend,'structured_output',False) is True:
        if schema is None: raise ValueError('Structured output requires an explicit stage schema')
        write_json(output/(name+'_schema.json'),schema)
        response = backend.generate_json(images,prompt,schema)
    else:
        response = backend.generate(images, prompt)
    raw = response.get('message', {}).get('content', '')
    (output/(name+'_raw.txt')).write_text(raw, encoding='utf-8')
    if not response.get('done') or response.get('done_reason') == 'length':
        trace['validation_issues'].append({'stage': name, 'field': 'response',
                                            'error': 'Incomplete generation; review token budget'})
        trace['review_required'] = True
        return None
    try:
        return decode_object(raw)
    except (ValueError, TypeError) as error:
        trace['validation_issues'].append({'stage': name, 'field': 'response', 'error': str(error)})
        trace['review_required'] = True
        return None


def supplement(invoice, locked, pages, backend, prompt, output, trace, *, prompt_dir=None, on_step=None):
    """One full-page call for unresolved fields; no repair/retry and no overwrite."""
    prompt_dir = prompt_dir or ROOT/'prompts'
    pending = [field for field in FIELDS if field not in locked]
    trace['locked_roi_fields'] = sorted(locked)
    trace['supplement_fields'] = pending.copy()
    fallback = trace['fallback_reason'] is not None
    if fallback:
        request = prompt
        stage = 'full_page'
    else:
        request = render_prompt(prompt_dir, 'registry_supplement.txt',
            requested_fields=dumps_exact(pending),
            locked_fields=dumps_exact({field:get_field(invoice, field) for field in sorted(locked)}),
            invoice_rules=prompt.split('OUTPUT SCHEMA')[0])
        stage = 'supplement'
    print(f'VLM: {stage} ({len(pending)} unresolved fields, no retry)', flush=True)
    obj = call_vlm(backend, pages, request, output, stage, trace,
                   schema=stage_schema(None if fallback else pending))
    unresolved = []
    if obj is not None:
        expected = set(pending) if not fallback else {*TEXT_KEYS, 'items', 'totals'}
        extras = set(obj)-expected
        if extras:
            trace['validation_issues'].append({'stage':stage,'field':'response',
                'error':'Unrequested keys ignored: '+', '.join(sorted(extras))})
            trace['review_required'] = True
    for field in pending:
        try:
            if obj is None:
                raise ValueError('No valid JSON response')
            value = get_field(obj, field) if fallback else obj[field]
            validate_field(field, value)
            set_field(invoice, field, value)
            trace['fields'].setdefault(field, {})['source'] = stage
        except (ValueError, TypeError, KeyError) as error:
            unresolved.append(field)
            trace['fields'].setdefault(field, {})['source'] = 'unresolved'
            trace['validation_issues'].append({'stage':stage, 'field':field, 'error':str(error)})
    trace['unresolved_fields'] = unresolved
    trace['review_required'] |= bool(unresolved)
    write_json(output/'pipeline_trace.json', trace)
    write_json(output/'field_sources.json',[{'field':field,'value':get_field(invoice,field),
        'source':trace['fields'].get(field,{}).get('source','unresolved')} for field in FIELDS])
    if on_step: on_step(stage)
    return validate_invoice(invoice), trace


def process(pages, ranking, registry_root, backend, prompt, output, *, aligner=None, prompt_dir=None, ocr=None, localizer=None, max_roi_images=10, on_step=None):
    if not 1<=max_roi_images<=10:
        raise ValueError('max_roi_images must be 1..10 for the demo token budget')
    output.mkdir(parents=True, exist_ok=True)
    prompt_dir = prompt_dir or ROOT/'prompts'
    trace = {'retrieval':ranking, 'fallback_reason':None, 'fields':{},
             'review_required':False, 'validation_issues':[], 'calls':[]}
    invoice = empty_invoice()
    locked = set()
    def finish():
        return supplement(invoice, locked, pages, backend, prompt, output, trace, prompt_dir=prompt_dir,on_step=on_step)
    if not ranking['accepted']:
        trace['fallback_reason'] = 'retrieval_rejected'
        return finish()
    template = ranking['ranking'][0]['template_id']
    labels = {}
    if aligner is not None:
        # Explicit compatibility hook used by old alignment tests/callers only.
        reference, reason = load_reference(registry_root, template, len(pages))
        if reference is None:
            trace['fallback_reason'] = reason
            return finish()
        config,path = reference
        with Image.open(path) as original:
            ref = ImageOps.exif_transpose(original).convert('RGB')
        try:
            aligned,info = aligner(pages[0],ref)
        except Exception as error:
            aligned,info = None,{'reason':f'{type(error).__name__}: {error}'}
        finally:
            ref.close()
        trace['alignment'] = info
        if aligned is None:
            trace['fallback_reason'] = 'alignment_rejected'
            return finish()
        try:
            aligned.save(output/'aligned.jpg')
            crops = crop_regions(aligned,config['fields'])
        finally:
            aligned.close()
    else:
        references = load_references(registry_root,template)
        if not references:
            trace['fallback_reason'] = 'template_not_registered'
            return finish()
        preview=output/'references';preview.mkdir(exist_ok=True)
        manifest=[]
        from PIL import ImageDraw
        from .localization import pixel_box
        for index,(config,path) in enumerate(references,1):
            filename=f'reference_{index:03}.png'
            with Image.open(path) as original:
                image=original.convert('RGB')
            try:
                drawing=ImageDraw.Draw(image)
                for field,regions in config['fields'].items():
                    for region in regions:
                        box=pixel_box(region['bbox'],image.size)
                        drawing.rectangle(box,outline='red',width=3)
                        drawing.text((box[0],max(0,box[1]-12)),field,fill='red')
                        if region.get('context'):
                            drawing.rectangle(pixel_box(region['context'],image.size),outline='orange',width=2)
                for regions in config.get('anchors',{}).values():
                    for region in regions:
                        drawing.rectangle(pixel_box(region['bbox'],image.size),outline='blue',width=2)
                image.save(preview/filename)
            finally:
                image.close()
            manifest.append({**config,'preview':'references/'+filename})
        write_json(output/'registry_manifest.json',manifest)
        if on_step: on_step('registry')
        kwargs = {'locate':localizer} if localizer is not None else {}
        crops,labels = collect_crops(pages,references,output,trace,
            ocr if ocr is not None else PaddleWords(output.parent/'ocr-cache'),on_step=on_step,**kwargs)
        if not crops:
            trace['fallback_reason'] = 'no_reliable_registry_regions'
            return finish()
    # Keep complete field groups. Skipped fields go to the full-page pass rather
    # than silently treating the first few regions as the entire evidence set.
    budget = max_roi_images
    trace['roi_budget_skipped_fields'] = []
    for field in list(crops):
        if len(crops[field])>budget:
            trace['roi_budget_skipped_fields'].append(field)
            for crop in crops.pop(field): crop.close()
        else:
            budget -= len(crops[field])
    if not crops:
        trace['fallback_reason'] = 'registry_crop_budget_exceeded'
        return finish()
    folder = output/'crops'; folder.mkdir(exist_ok=True)
    images, manifest = [], []
    try:
        for field, regions in crops.items():
            for index, crop in enumerate(regions, 1):
                crop.save(folder/f'{field}__{index}.png')
                images.append(crop)
                manifest.append({'image':len(images), 'field':field, 'region':index,
                    **({k:v for k,v in labels[field][index-1].items() if k in ('page','role','reference_id','final_bbox','method')} if field in labels else {})})
        write_json(output/'crop_manifest.json', manifest)
        if on_step: on_step('crops')
        request = render_prompt(prompt_dir, 'registry_extract.txt',
            crop_manifest=dumps_exact(manifest), requested_fields=dumps_exact(list(crops)))
        print(f'VLM: registry crops ({len(images)} images in ONE call)', flush=True)
        obj = call_vlm(backend, images, request, output, 'registry', trace,
                       schema=stage_schema(list(crops),{field:len(regions) for field,regions in crops.items()}))
        if obj is not None and set(obj)-set(crops):
            trace['validation_issues'].append({'stage':'registry','field':'response','error':'Unrequested ROI keys ignored'})
            trace['review_required'] = True
        for field, regions in crops.items():
            evidence = []
            values = obj.get(field) if obj is not None else None
            if not isinstance(values, list) or len(values) != len(regions):
                evidence.append({'error':'Expected one value per region'})
            else:
                for value in values:
                    try:
                        validate_field(field, value)
                        evidence.append({'value':value})
                    except (ValueError, TypeError) as error:
                        evidence.append({'error':str(error), 'raw_value':value})
            valid = [e['value'] for e in evidence if 'value' in e and e['value'] is not None and e['value'] != []]
            conflict = bool(valid) and any(v != valid[0] for v in valid[1:])
            if valid and not conflict:
                set_field(invoice, field, valid[0])
                locked.add(field)
            trace['fields'][field] = {'source':'roi' if field in locked else 'pending_supplement',
                                     'regions':evidence, 'conflict':conflict}
            trace['review_required'] |= conflict or any('error' in e for e in evidence)
    finally:
        for regions in crops.values():
            for crop in regions:
                crop.close()
    write_json(output/'registry_values.json',{'fields':trace['fields'],'locked_fields':sorted(locked)})
    write_json(output/'pipeline_trace.json',trace)
    if on_step: on_step('registry_values')
    return finish()
