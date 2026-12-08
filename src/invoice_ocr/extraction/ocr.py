"""Lazy cloud-only PaddleOCR word boxes, cached by pixels and engine identity."""
import hashlib
import json
import math
from importlib.metadata import version
from pathlib import Path

from invoice_ocr.storage.files import write_json


def parse_words(result, size, *, diagnostics=None):
    """Keep valid word geometry; discard individual unusable detections with evidence."""
    if isinstance(result, dict) and 'res' in result:
        result = result['res']
    texts, boxes = result.get('text_word'), result.get('text_word_boxes')
    if texts is None or boxes is None:
        raise ValueError('OCR did not return word boxes; require return_word_box=True')
    if len(texts) != len(boxes):
        raise ValueError('OCR word/box line count mismatch')
    scores = result.get('rec_scores', [1.] * len(texts))
    if len(scores) != len(texts):raise ValueError('OCR score/line count mismatch')
    report={'total':0,'kept':0,'clipped':0,'discarded':0,'reasons':{},'examples':[]}
    words=[]
    def discard(reason,line,box):
        report['discarded']+=1
        report['reasons'][reason]=report['reasons'].get(reason,0)+1
        if len(report['examples'])<20:
            report['examples'].append({'reason':reason,'line':line,'box':str(box),'image':list(size)})
    for line, (tokens, regions) in enumerate(zip(texts, boxes)):
        if len(tokens) != len(regions):
            raise ValueError('OCR word/box count mismatch')
        for text, box in zip(tokens, regions):
            report['total']+=1
            try:
                x1,y1,x2,y2=map(float,box);score=float(scores[line])
            except (TypeError,ValueError,OverflowError):
                discard('malformed_box_or_score',line,box);continue
            if not all(math.isfinite(v) for v in (x1,y1,x2,y2,score)):
                discard('non_finite',line,box);continue
            if not 0<=score<=1:
                discard('invalid_score',line,box);continue
            if x1>=x2 or y1>=y2:
                discard('degenerate_box',line,box);continue
            # Only clip small edge rounding. Never invent width, reorder corners,
            # rescale mismatched coordinates or turn invalid detections into anchors.
            if not (-2<=x1<size[0] and -2<=y1<size[1]
                    and 0<x2<=size[0]+2 and 0<y2<=size[1]+2):
                discard('outside_image',line,box);continue
            clipped=[max(0.,x1),max(0.,y1),min(float(size[0]),x2),min(float(size[1]),y2)]
            if clipped != [x1,y1,x2,y2]:report['clipped']+=1
            if str(text).strip():
                words.append({'text':str(text),'bbox':clipped,'score':score})
            else:discard('empty_text',line,box)
    report['kept']=len(words)
    if diagnostics is not None:diagnostics.update(report)
    if report['discarded'] or report['clipped']:
        print(f'OCR boxes: kept={len(words)}, discarded={report["discarded"]}, clipped={report["clipped"]}; reasons={report["reasons"]}',flush=True)
    return words


class PaddleWords:
    def __init__(self, cache, *, recognizer='en_PP-OCRv5_mobile_rec', factory=None):
        if recognizer not in ('en_PP-OCRv5_mobile_rec', 'latin_PP-OCRv5_mobile_rec'):
            raise ValueError('Unsupported OCR recognizer')
        self.cache = Path(cache)
        self.recognizer = recognizer
        self.factory = factory
        self.engine = None
        self.provenance = {'detector':'PP-OCRv5_mobile_det', 'recognizer':recognizer,
                           'device':'cpu', 'word_boxes':True, 'coordinate_space':'original_pixels',
                           'box_parser_version':3}

    def read(self, image):
        import numpy as np
        if self.factory is None:
            self.provenance.update({name:version(name) for name in ('paddleocr','paddlex','paddlepaddle')})
        identity = json.dumps(self.provenance,sort_keys=True) + str(image.size)
        digest = hashlib.sha256(identity.encode() + image.convert('RGB').tobytes()).hexdigest()
        path = self.cache/(digest+'.json')
        if path.is_file():
            print(f'OCR: cache hit ({image.width}x{image.height})',flush=True)
            cached=json.loads(path.read_text(encoding='utf-8'))
            self.last_diagnostics=cached.get('diagnostics',{})
            return cached['words']
        if self.engine is None:
            if self.factory is None:
                from paddleocr import PaddleOCR
                factory = PaddleOCR
            else:
                factory = self.factory
            print('OCR: loading PP-OCRv5 mobile on cloud CPU',flush=True)
            self.engine = factory(text_detection_model_name=self.provenance['detector'],
                text_recognition_model_name=self.recognizer, device='cpu',
                use_doc_orientation_classify=False, use_doc_unwarping=False,
                use_textline_orientation=False, return_word_box=True)
        print(f'OCR: reading words ({image.width}x{image.height})',flush=True)
        results = list(self.engine.predict(np.asarray(image.convert('RGB'))[:,:,::-1].copy(),
            return_word_box=True, use_doc_orientation_classify=False,
            use_doc_unwarping=False, use_textline_orientation=False))
        if len(results) != 1:
            raise ValueError('Expected one OCR result per page')
        self.last_diagnostics={}
        words = parse_words(results[0], image.size, diagnostics=self.last_diagnostics)
        print(f'OCR: {len(words)} word boxes',flush=True)
        self.cache.mkdir(parents=True,exist_ok=True)
        write_json(path, {'engine':self.provenance, 'size':list(image.size), 'words':words, 'diagnostics':self.last_diagnostics})
        return words
