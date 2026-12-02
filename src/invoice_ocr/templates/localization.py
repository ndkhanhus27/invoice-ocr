"""Paper-inspired region proposal + common-word displacement on original pixels.

Engineering variations: normalized correlation, uniqueness gates and padding.
This is localization only; OCR text is never used as the extracted field value.
"""
import math
import re

from PIL import Image, ImageDraw


def pixel_box(bbox, size):
    x,y,w,h = map(float,bbox)
    if not all(math.isfinite(v) for v in (x,y,w,h)) or not (
            0<=x<1 and 0<=y<1 and w>0 and h>0 and x+w<=1.000001 and y+h<=1.000001):
        raise ValueError('Invalid normalized bbox')
    return [x*size[0],y*size[1],min(size[0],(x+w)*size[0]),min(size[1],(y+h)*size[1])]


def center(box):
    return ((box[0]+box[2])/2,(box[1]+box[3])/2)


def within(word, box):
    x,y = center(word['bbox'])
    return box[0]<=x<=box[2] and box[1]<=y<=box[3] and word.get('score',1)>=.5


def token(text):
    return re.sub(r'[^\w]','',text.casefold())


def select_common(ref_words, query_words, value_box, ref_context, query_context):
    """Exclude changing values, numeric tokens, and ambiguous repeated words."""
    def grouped(words, area, exclude=None):
        out = {}
        for word in words:
            key = token(word['text'])
            if (len(key)>=2 and any(c.isalpha() for c in key) and within(word,area)
                    and not (exclude is not None and within(word,exclude))):
                out.setdefault(key,[]).append(word)
        return out
    refs = grouped(ref_words, ref_context, value_box)
    queries = grouped(query_words, query_context)
    candidates = [(key,refs[key][0],queries[key][0]) for key in refs.keys() & queries.keys()
                  if len(refs[key])==len(queries[key])==1]
    cx,cy = center(value_box)
    return min(candidates,key=lambda c:(math.dist(center(c[1]['bbox']),(cx,cy)),c[0])) if candidates else None


def propose(reference, query, context, *, max_side=1200):
    """Resize both pages to reference aspect/size, then normalized image correlation."""
    import cv2
    import numpy as np
    scale = min(1.,max_side/max(reference.size))
    size = (max(1,round(reference.width*scale)),max(1,round(reference.height*scale)))
    with reference.resize(size) as small_ref, query.resize(size) as small_query:
        ref = cv2.cvtColor(np.asarray(small_ref),cv2.COLOR_RGB2GRAY)
        img = cv2.cvtColor(np.asarray(small_query),cv2.COLOR_RGB2GRAY)
    sx,sy = size[0]/reference.width,size[1]/reference.height
    x1,y1,x2,y2 = [math.floor(context[0]*sx),math.floor(context[1]*sy),
                    min(size[0],math.ceil(context[2]*sx)),min(size[1],math.ceil(context[3]*sy))]
    patch = ref[y1:y2,x1:x2]
    if min(patch.shape,default=0)<3 or float(patch.std())<2:
        return None, {'reason':'blank_or_tiny_context'}
    scores = cv2.matchTemplate(img,patch,cv2.TM_CCOEFF_NORMED)
    if not np.isfinite(scores).all():
        return None, {'reason':'non_finite_correlation'}
    _,best,_,loc = cv2.minMaxLoc(scores)
    # Suppress adjacent pixels around this peak; compare distinct possible placements.
    other = scores.copy()
    dx,dy = max(3,patch.shape[1]//4),max(3,patch.shape[0]//4)
    other[max(0,loc[1]-dy):loc[1]+dy+1,max(0,loc[0]-dx):loc[0]+dx+1] = -1
    second = float(other.max())
    qx,qy = query.width/size[0],query.height/size[1]
    box = [loc[0]*qx,loc[1]*qy,(loc[0]+patch.shape[1])*qx,(loc[1]+patch.shape[0])*qy]
    return box, {'correlation':float(best),'peak_margin':float(best-second), 'reason':None,
                 'algorithm':'TM_CCOEFF_NORMED', 'thresholds_uncalibrated':True}


def localize(reference, query, region, ref_words, query_words, *, anchors=(),
             proposal_fn=propose, min_correlation=.55, min_peak_margin=.03, padding=.12):
    value = pixel_box(region['bbox'],reference.size)
    if region.get('context'):
        context = pixel_box(region['context'],reference.size)
        if not (context[0]<=value[0] and context[1]<=value[1] and context[2]>=value[2] and context[3]>=value[3]):
            raise ValueError('Context must contain value')
    else:
        # Automatic expansion includes nearby printed labels; no manual context required.
        px = max((value[2]-value[0])*2,reference.width*.08)
        py = max((value[3]-value[1])*2,reference.height*.025)
        context = [max(0,value[0]-px),max(0,value[1]-py),min(reference.width,value[2]+px),min(reference.height,value[3]+py)]
        vx,vy = center(value)
        nearby = [word for word in ref_words if word.get('score',1)>=.5
                  and any(c.isalpha() for c in token(word['text'])) and not within(word,value)
                  and abs(center(word['bbox'])[1]-vy)<=max(value[3]-value[1],reference.height*.02)
                  and abs(center(word['bbox'])[0]-vx)<=reference.width*.4]
        if nearby:
            nearest = min(nearby,key=lambda w:math.dist(center(w['bbox']),(vx,vy)))['bbox']
            context = [max(0,min(context[0],nearest[0])-3),max(0,min(context[1],nearest[1])-3),
                       min(reference.width,max(context[2],nearest[2])+3),min(reference.height,max(context[3],nearest[3])+3)]
    for anchor in anchors:
        ab = pixel_box(anchor['bbox'],reference.size)
        context = [min(context[0],ab[0]),min(context[1],ab[1]),max(context[2],ab[2]),max(context[3],ab[3])]
    proposal, info = proposal_fn(reference,query,context)
    trace = dict(info, reference_bbox=value, reference_context=context, proposal=proposal)
    if proposal is None or info['correlation']<min_correlation or info.get('peak_margin',0)<min_peak_margin:
        return None, dict(trace,accepted=False,reason=info.get('reason') or 'weak_or_ambiguous_proposal')
    preferred = []
    for anchor in anchors:
        ab = pixel_box(anchor['bbox'],reference.size)
        expected = {token(part) for part in anchor.get('text','').split()}
        preferred.extend(word for word in ref_words if within(word,ab)
                         and (not expected or token(word['text']) in expected))
    common = select_common(preferred,query_words,value,context,proposal) if preferred else None
    common = common or select_common(ref_words,query_words,value,context,proposal)
    sx,sy = query.width/reference.width,query.height/reference.height
    vx,vy = center(value)
    if common:
        key,rword,qword = common
        rx,ry = center(rword['bbox']); qx,qy = center(qword['bbox'])
        cx,cy = qx+(vx-rx)*sx,qy+(vy-ry)*sy
        trace.update(common_word=key,reference_word=rword,query_word=qword,method='common_word_displacement')
    else:
        # Preserve the value's offset within the context proposal, not the context center.
        cx,cy = proposal[0]+(vx-context[0])*sx,proposal[1]+(vy-context[1])*sy
        trace.update(common_word=None,method='correlation_offset')
        if info['correlation']<.8 or info.get('peak_margin',0)<.05:
            return None, dict(trace,accepted=False,reason='no_common_word_and_weak_proposal')
    w,h = (value[2]-value[0])*sx,(value[3]-value[1])*sy
    raw = [cx-w/2,cy-h/2,cx+w/2,cy+h/2]
    trace['value_bbox'] = raw
    # A correction outside its proposed context is evidence of a bad word match.
    if not (0<=raw[0]<raw[2]<=query.width and 0<=raw[1]<raw[3]<=query.height and
            proposal[0]<=cx<=proposal[2] and proposal[1]<=cy<=proposal[3]):
        return None, dict(trace,accepted=False,reason='implausible_final_area')
    px,py = max(3,w*padding),max(3,h*padding)
    final = [max(0,math.floor(raw[0]-px)),max(0,math.floor(raw[1]-py)),
             min(query.width,math.ceil(raw[2]+px)),min(query.height,math.ceil(raw[3]+py))]
    trace.update(accepted=True,reason=None,final_bbox=final)
    return query.crop(final), trace


def draw_localization(image, entries, path):
    with image.copy() as display:
        draw = ImageDraw.Draw(display)
        for entry in entries:
            for key,color in [('proposal','orange'),('final_bbox','green')]:
                box = entry.get(key)
                if box:
                    draw.rectangle(box,outline=color,width=3)
                    draw.text((box[0],max(0,box[1]-12)),entry['field']+' '+key,fill=color)
            if entry.get('query_word'):
                draw.rectangle(entry['query_word']['bbox'],outline='blue',width=3)
        display.save(path)


def collect_crops(pages, references, output, trace, ocr, *, locate=localize, on_step=None):
    """Choose a reference by page role and measured localization, never by query ID."""
    from .registry import page_role
    from invoice_ocr.storage.files import write_json
    crops, labels, failed_fields = {}, {}, set()
    trace['localization'] = []
    for number,query in enumerate(pages,1):
        role = page_role(number,len(pages))
        candidates = [(c,p) for c,p in references if c['reference']['reference_page_role']==role]
        exact = [(c,p) for c,p in candidates if c['reference'].get('page_count')==len(pages)]
        candidates = exact or candidates
        if not candidates:
            trace['localization'].append({'page':number,'role':role,'reason':'role_not_registered'})
            continue
        print(f'Localization: page {number}/{len(pages)} ({role}), {len(candidates)} references',flush=True)
        try:
            query_words = ocr.read(query)
            write_json(output/f'ocr_page_{number:03}.json',{'page':number,'size':list(query.size),'words':query_words})
            with query.copy() as preview:
                drawing=ImageDraw.Draw(preview)
                for word in query_words:
                    drawing.rectangle(word['bbox'],outline='blue',width=2)
                preview.save(output/f'ocr_page_{number:03}.jpg')
            if on_step: on_step('ocr')
        except Exception as error:
            print(f'Localization page {number}: OCR failed, fallback: {error}',flush=True)
            trace['localization'].append({'page':number,'role':role,'reason':'ocr_failed',
                                         'error':f'{type(error).__name__}: {error}'})
            trace['review_required'] = True
            continue
        attempts = []
        for config,path in candidates:
            entries, temporary = [], []
            try:
                with Image.open(path) as opened:
                    reference = opened.convert('RGB')
                try:
                    words = ocr.read(reference)
                    ocr_name=f'reference_ocr_{number:03}_{len(attempts)+1:03}.json'
                    write_json(output/ocr_name,{'reference_id':config['reference_id'],
                        'size':list(reference.size),'words':words})
                    for field,regions in config['fields'].items():
                        for region in regions:
                            anchors = [a for a in config.get('anchors',{}).get(field,[])
                                       if a.get('value_region_id')==region.get('region_id')]
                            crop,info = locate(reference,query,region,words,query_words,anchors=anchors)
                            entry = dict(info,field=field,region_id=region.get('region_id'),
                                         reference_id=config['reference_id'],page=number,role=role)
                            entries.append(entry)
                            if crop is not None: temporary.append((field,crop,entry))
                finally:
                    reference.close()
            except Exception as error:
                print(f'Localization reference {config["reference_id"]}: {error}',flush=True)
                for _,crop,_ in temporary: crop.close()
                temporary = []
                entries.append({'page':number,'reference_id':config['reference_id'],'accepted':False,
                                'reason':'localization_failed','error':f'{type(error).__name__}: {error}'})
            score = sum(e.get('correlation',0) for e in entries if e.get('accepted'))/max(1,len(entries))
            attempts.append((score,config['reference_id'],entries,temporary))
        # Deterministic best reference for this page; don't pool boxes from different layouts.
        best = max(attempts,key=lambda a:(a[0],a[1]))
        print(f'Localization page {number}: selected {best[1]}, {len(best[3])} usable regions, score={best[0]:.3f}',flush=True)
        for attempt in attempts:
            selected = attempt is best
            trace['localization'].extend(dict(e,selected=selected) for e in attempt[2])
            if selected:
                failed_fields.update(e['field'] for e in attempt[2] if e.get('field') and not e.get('accepted'))
            for field,crop,entry in attempt[3]:
                if selected:
                    crops.setdefault(field,[]).append(crop)
                    labels.setdefault(field,[]).append(entry)
                else:
                    crop.close()
        draw_localization(query,best[2],output/f'localization_page_{number:03}.jpg')
    # A failed observation must not be hidden by another successful box of the
    # same field. Let full-page VLM resolve the entire field instead.
    for field in failed_fields:
        for crop in crops.pop(field,[]): crop.close()
        labels.pop(field,None)
    write_json(output/'localization.json',trace['localization'])
    trace['ocr'] = getattr(ocr,'provenance',{'engine':'injected'})
    if on_step: on_step('localization')
    return crops, labels
