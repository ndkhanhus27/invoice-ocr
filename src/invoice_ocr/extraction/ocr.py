"""Lazy cloud-only PaddleOCR word boxes, cached by pixels and engine identity."""
import hashlib
import json
import math
from importlib.metadata import version
from pathlib import Path

from invoice_ocr.storage.files import write_json


def parse_words(result, size):
    """PaddleX word output is nested by line. Never approximate words from line boxes."""
    if isinstance(result, dict) and 'res' in result:
        result = result['res']
    texts, boxes = result.get('text_word'), result.get('text_word_boxes')
    if texts is None or boxes is None:
        raise ValueError('OCR did not return word boxes; require return_word_box=True')
    if len(texts) != len(boxes):
        raise ValueError('OCR word/box line count mismatch')
    scores = result.get('rec_scores', [1.] * len(texts))
    words = []
    for line, (tokens, regions) in enumerate(zip(texts, boxes)):
        if len(tokens) != len(regions):
            raise ValueError('OCR word/box count mismatch')
        for text, box in zip(tokens, regions):
            x1, y1, x2, y2 = map(float, box)
            score = float(scores[line])
            if not all(math.isfinite(v) for v in (x1,y1,x2,y2,score)):
                raise ValueError('Non-finite OCR box/score')
            # Detector/word projection can overshoot a page edge by rounding.
            # Only tolerate two pixels, never rescale a different coordinate space.
            if (x1 < x2 and y1 < y2 and -2 <= x1 < size[0] and -2 <= y1 < size[1]
                    and 0 < x2 <= size[0]+2 and 0 < y2 <= size[1]+2):
                x1,y1,x2,y2=max(0.,x1),max(0.,y1),min(float(size[0]),x2),min(float(size[1]),y2)
            if not (0 <= x1 < x2 <= size[0] and 0 <= y1 < y2 <= size[1]):
                raise ValueError(f'OCR word outside image coordinates: box={[x1,y1,x2,y2]}, image={size}, line={line}')
            if str(text).strip():
                words.append({'text':str(text), 'bbox':[x1,y1,x2,y2], 'score':score})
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
                           'box_parser_version':2}

    def read(self, image):
        import numpy as np
        if self.factory is None:
            self.provenance.update({name:version(name) for name in ('paddleocr','paddlex','paddlepaddle')})
        identity = json.dumps(self.provenance,sort_keys=True) + str(image.size)
        digest = hashlib.sha256(identity.encode() + image.convert('RGB').tobytes()).hexdigest()
        path = self.cache/(digest+'.json')
        if path.is_file():
            print(f'OCR: cache hit ({image.width}x{image.height})',flush=True)
            return json.loads(path.read_text(encoding='utf-8'))['words']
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
        words = parse_words(results[0], image.size)
        print(f'OCR: {len(words)} word boxes',flush=True)
        self.cache.mkdir(parents=True,exist_ok=True)
        write_json(path, {'engine':self.provenance, 'size':list(image.size), 'words':words})
        return words
