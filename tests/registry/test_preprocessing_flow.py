"""Cloud orchestration passes the same corrected pixels to retrieval and extraction."""
import json
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from PIL import Image

from invoice_ocr.cloud.demo import main
from tests.fixtures import typed_invoice


class PreprocessingFlowTests(unittest.TestCase):
    def test_corrected_query_shared_by_models_and_uncertainty_bypasses_registry(self):
        for uncertain in (False,True):
            with self.subTest(uncertain=uncertain), tempfile.TemporaryDirectory() as td:
                root=Path(td)/'run'; doc='a'*20
                def prepare(dataset,*args,**kwargs):
                    source=dataset/f'data/documents/{doc}/page_001.jpg'
                    source.parent.mkdir(parents=True)
                    with Image.new('RGB',(100,200),'red') as image: image.save(source)
                    query={'page_count':1,'overlaps_train':False,'evaluation_type':'independent_test',
                           'template_id':'sample_v1','first_page':f'data/documents/{doc}/page_001.jpg'}
                    return [],query,dataset/'registry','dataset-sha'
                warnings=['orientation_ambiguous'] if uncertain else []
                geometry={'operations':[],'warnings':warnings,'review_required':uncertain}
                def normalize(image,**kwargs):
                    return Image.new('RGB',(200,100),'blue'),geometry.copy()
                def retrieve(dataset,gallery,query,**kwargs):
                    self.assertEqual(query,root/'results/input/page_001.png')
                    with Image.open(query) as image:
                        self.assertEqual(image.size,(200,100))
                        self.assertEqual(image.getpixel((0,0)),(0,0,255))
                    return {'accepted':True,'ranking':[]}
                def process(pages,ranking,*args,**kwargs):
                    self.assertEqual(pages[0].size,(200,100))
                    self.assertEqual(pages[0].getpixel((0,0)),(0,0,255))
                    self.assertEqual(ranking['accepted'],not uncertain)
                    return typed_invoice(),{'review_required':False,'unresolved_fields':[]}
                torch=SimpleNamespace(cuda=SimpleNamespace(is_available=lambda:True,
                    mem_get_info=lambda _: (20*2**30,24*2**30),get_device_name=lambda _: 'fake GPU'))
                hub=SimpleNamespace(HfApi=lambda **kw:SimpleNamespace(
                    model_info=lambda *a,**kw:SimpleNamespace(sha='model-sha')))
                with patch.dict('sys.modules',{'torch':torch,'huggingface_hub':hub}), \
                     patch('invoice_ocr.cloud.demo.prepare_cloud',side_effect=prepare), \
                     patch('invoice_ocr.cloud.demo.normalize_page',side_effect=normalize), \
                     patch('invoice_ocr.cloud.demo.retrieve',side_effect=retrieve), \
                     patch('invoice_ocr.cloud.demo.process',side_effect=process), \
                     patch('invoice_ocr.cloud.demo.TransformersBackend'), \
                     patch('invoice_ocr.cloud.demo.PaddleWords',return_value=SimpleNamespace(read=lambda im:[],provenance={})):
                    main(['--document',doc,'--output',str(root)])
                trace=json.loads((root/'results/trace.json').read_text())
                self.assertEqual(trace['review_required'],uncertain)
                self.assertTrue((root/'results/original/page_001.png').is_file())
                self.assertTrue((root/'results.zip').is_file())
