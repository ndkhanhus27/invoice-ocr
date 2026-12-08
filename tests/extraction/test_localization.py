"""Geometry, OCR output, fallback and multi-page routing without model execution."""
import hashlib
import importlib.util
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import Mock

from PIL import Image, ImageDraw

from invoice_ocr.extraction.localization import localize, select_common, propose
from invoice_ocr.extraction.ocr import PaddleWords, parse_words
from invoice_ocr.extraction.pipeline import process, FIELDS, get_field
from invoice_ocr.registry.store import load_references
from invoice_ocr.registry.build import parse_regions
from tests.fixtures import typed_invoice


class LocalizationTests(unittest.TestCase):
    def test_ocr_border_rounding_clips_but_wrong_coordinate_space_rejected(self):
        result={'text_word':[['TOTAL']],'text_word_boxes':[[[-.5,2,101,20]]],'rec_scores':[.98]}
        self.assertEqual(parse_words(result,(100,100))[0]['bbox'],[0.,2.,100.,20.])
        result['text_word_boxes']=[[[1,2,130,20]]]
        diagnostics={}
        self.assertEqual(parse_words(result,(100,100),diagnostics=diagnostics),[])
        self.assertEqual(diagnostics['reasons'],{'outside_image':1})

    def test_invalid_individual_words_do_not_destroy_valid_ocr(self):
        boxes=[[10,10,30,20],[1105,1658,1105,1896],[4,3,9,3],
               [20,10,5,30],[float('nan'),0,1,1],[1,2,9999,20],[1,2,3]]
        result={'text_word':[['TOTAL','zero width','zero height','reversed','nan','outside','bad shape']],
                'text_word_boxes':[boxes],'rec_scores':[.98]}
        diagnostics={}
        words=parse_words(result,(1700,2200),diagnostics=diagnostics)
        self.assertEqual([w['text'] for w in words],['TOTAL'])
        self.assertEqual(diagnostics['discarded'],6)
        self.assertEqual(diagnostics['reasons']['degenerate_box'],3)
        self.assertEqual(diagnostics['examples'][0]['line'],0)
        self.assertIn('1105',diagnostics['examples'][0]['box'])

    def test_empty_ocr_is_valid_but_broken_result_structure_is_not(self):
        self.assertEqual(parse_words({'text_word':[],'text_word_boxes':[]},(100,100)),[])
        with self.assertRaisesRegex(ValueError,'count mismatch'):
            parse_words({'text_word':[['A','B']],'text_word_boxes':[[[1,2,3,4]]]},(100,100))
        with self.assertRaisesRegex(ValueError,'score/line'):
            parse_words({'text_word':[['A']],'text_word_boxes':[[[1,2,3,4]]],'rec_scores':[]},(100,100))

    def test_real_read_path_filters_degenerate_box_and_caches_diagnostics(self):
        engine=Mock();engine.predict.return_value=[{'text_word':[['TOTAL','bad']],
            'text_word_boxes':[[[10,10,30,20],[1105,1658,1105,1896]]],'rec_scores':[.99]}]
        with tempfile.TemporaryDirectory() as td, Image.new('RGB',(1700,2200)) as image:
            ocr=PaddleWords(td,factory=Mock(return_value=engine))
            words=ocr.read(image)
            self.assertEqual([w['text'] for w in words],['TOTAL'])
            self.assertEqual(ocr.last_diagnostics['reasons'],{'degenerate_box':1})
            cached=json.loads(next(Path(td).glob('*.json')).read_text())
            self.assertEqual(cached['diagnostics']['discarded'],1)
            self.assertEqual(ocr.read(image),words)
            self.assertEqual(ocr.last_diagnostics,cached['diagnostics'])
            self.assertEqual(engine.predict.call_count,1)

    def test_resize_and_translation_common_word_crop_original(self):
        with Image.new('RGB',(100,100)) as ref, Image.new('RGB',(200,200),'white') as query:
            ref_words=[{'text':'TOTAL','bbox':[20,40,35,50]}]
            query_words=[{'text':'TOTAL','bbox':[50,85,80,105]}]
            # Field center (55,45), word center (27.5,45): displacement scales by two.
            proposal=lambda *args: ([10,50,180,140],{'correlation':.92,'peak_margin':.2})
            crop,trace=localize(ref,query,{'bbox':[.5,.4,.1,.1],'context':[.15,.2,.7,.5]},ref_words,query_words,proposal_fn=proposal)
            self.assertEqual(trace['value_bbox'],[110,85,130,105])
            self.assertEqual(trace['final_bbox'],[107,82,133,108])
            self.assertEqual(crop.size,(26,26));crop.close()

    def test_weak_or_repeated_common_words_do_not_move_field_arbitrarily(self):
        words=[{'text':'TOTAL','bbox':[0,0,10,10]},{'text':'TOTAL','bbox':[20,0,30,10]}]
        self.assertIsNone(select_common(words,words,[40,40,50,50],[0,0,100,100],[0,0,100,100]))
        with Image.new('RGB',(100,100)) as image:
            for score,margin in [(.4,.2),(.95,.001),(.7,.2)]:
                crop,trace=localize(image,image,{'bbox':[.5,.4,.1,.1]},[],[],
                    proposal_fn=lambda *a:([0,0,100,100],{'correlation':score,'peak_margin':margin}))
                self.assertIsNone(crop);self.assertFalse(trace['accepted'])

    def test_no_common_word_keeps_value_offset_inside_strong_proposal(self):
        with Image.new('RGB',(100,100)) as image:
            region={'bbox':[.5,.4,.1,.1],'context':[.2,.2,.6,.5]}
            crop,trace=localize(image,image,region,[],[],
                proposal_fn=lambda *a:([25,23,85,73],{'correlation':.95,'peak_margin':.1}))
            self.assertAlmostEqual(trace['value_bbox'][0],55)
            self.assertAlmostEqual(trace['value_bbox'][1],43)
            self.assertEqual(trace['method'],'correlation_offset');crop.close()

    def test_word_boxes_are_real_nested_words_not_line_approximations(self):
        result={'text_word':[['INVOICE','NUMBER']], 'text_word_boxes':[[[1,2,20,10],[22,2,45,10]]], 'rec_scores':[.98]}
        self.assertEqual([w['text'] for w in parse_words(result,(100,100))],['INVOICE','NUMBER'])
        with self.assertRaisesRegex(ValueError,'word boxes'):
            parse_words({'rec_texts':['INVOICE NUMBER'],'rec_boxes':[[1,2,45,10]]},(100,100))
        result['text_word_boxes'][0][0]=[float('nan'),2,20,10]
        self.assertEqual([w['text'] for w in parse_words(result,(100,100))],['NUMBER'])

    def test_cache_is_bound_to_pixels_and_engine(self):
        engine=Mock();engine.predict.return_value=iter([{'text_word':[['TOTAL']],
            'text_word_boxes':[[[1,2,20,10]]],'rec_scores':[.99]}])
        factory=Mock(return_value=engine)
        with tempfile.TemporaryDirectory() as td, Image.new('RGB',(100,100)) as image:
            ocr=PaddleWords(td,factory=factory)
            words=ocr.read(image)
            self.assertEqual(ocr.read(image),words)
            engine.predict.assert_called_once()
            kwargs=factory.call_args.kwargs
            self.assertEqual(kwargs['device'],'cpu');self.assertTrue(kwargs['return_word_box'])
            self.assertFalse(kwargs['use_doc_unwarping'])
            # A fresh instance also reads the cache without loading any engine.
            other=Mock(side_effect=AssertionError('Must not load'))
            self.assertEqual(PaddleWords(td,factory=other).read(image),words)
            other.assert_not_called()

    def test_context_and_orphan_default_choice(self):
        def rect(rid,x,y,w,h):
            return dict(id=rid,type='rectanglelabels',from_name='field',original_width=100,
                original_height=100,value=dict(x=x,y=y,width=w,height=h,rectanglelabels=['date']))
        results=[rect('v',50,40,10,10),rect('c',20,20,60,50),
            {'id':'c','from_name':'region_kind','value':{'choices':['context']}},
            {'id':'stray','from_name':'region_kind','value':{'choices':['value']}}]
        fields,anchors,_=parse_regions(results,(100,100))
        self.assertEqual(fields['date'][0]['context'],[.2,.2,.6,.5]);self.assertEqual(anchors,{})
        results[1]['value']['width']=10
        with self.assertRaisesRegex(ValueError,'contain'): parse_regions(results,(100,100))

    def test_three_page_pipeline_routes_roles_and_keeps_items_on_all_pages(self):
        with tempfile.TemporaryDirectory() as td:
            root=Path(td);folder=root/'registry/sample_v1';folder.mkdir(parents=True)
            entries=[];pages=[]
            for number,role,field in [(1,'first','invoice_id'),(2,'middle','purchase_order'),(3,'last','totals.total_payment')]:
                image=Image.new('RGB',(100,100),'white');pages.append(image)
                path=folder/f'{number}.png';image.save(path)
                entries.append(dict(reference_id=f'ref{number}',image=path.name,
                    stored_image_sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
                    reference=dict(reference_page_role=role,page_number=number,page_count=3,split='train'),
                    fields={field:[{'region_id':f'v{number}','bbox':[.5,.4,.1,.1]}]}))
            (folder/'config.json').write_text(json.dumps(dict(schema_version=2,method='correlation_word_localization',
                bbox_format='xywh_normalized',template_id='sample_v1',references=entries)))
            ocr=Mock();ocr.read.return_value=[];ocr.provenance={'engine':'mock'}
            locate=Mock(side_effect=lambda ref,query,*a,**k:(query.crop((50,40,60,50)),
                dict(accepted=True,correlation=.95,final_bbox=[50,40,60,50],proposal=[20,20,80,70])))
            def reply(obj): return {'done':True,'message':{'content':json.dumps(obj)}}
            flat={field:get_field(typed_invoice(),field) for field in FIELDS}
            backend=Mock();backend.generate.side_effect=[reply({'invoice_id':['I-1'],'purchase_order':['PO-1'],
                'totals.total_payment':[100]}),reply(flat)]
            events=[]
            def on_step(step):
                events.append(step)
                expected={'registry':'registry_manifest.json','ocr':'ocr_page_001.json',
                    'localization':'localization.json','crops':'crop_manifest.json',
                    'registry_values':'registry_raw.txt','supplement':'field_sources.json'}
                self.assertTrue((root/'out'/expected[step]).is_file())
            try:
                invoice,trace=process(pages,{'accepted':True,'ranking':[{'template_id':'sample_v1'}]},
                    root/'registry',backend,'prompt',root/'out',ocr=ocr,localizer=locate,on_step=on_step)
                self.assertEqual(invoice['invoice_id'],'I-1')
                self.assertEqual(invoice['totals']['total_payment'],100)
                self.assertEqual(backend.generate.call_count,2)
                self.assertEqual(events,['registry','ocr','ocr','ocr','localization','crops','registry_values','supplement'])
                sources=json.loads((root/'out/field_sources.json').read_text())
                self.assertEqual(next(r for r in sources if r['field']=='invoice_id'),
                    {'field':'invoice_id','value':'I-1','source':'roi'})
                self.assertEqual(len(backend.generate.call_args_list[1].args[0]),3)
                self.assertEqual([r['role'] for r in trace['localization']],['first','middle','last'])
                self.assertEqual(len(list((root/'out').glob('localization_page_*.jpg'))),3)
                self.assertEqual([r['page'] for r in json.loads((root/'out/crop_manifest.json').read_text())],[1,2,3])
                # Corruption must be caught before localization.
                (folder/'1.png').write_bytes(b'changed')
                with self.assertRaisesRegex(ValueError,'hash'): load_references(root/'registry','sample_v1')
            finally:
                for page in pages: page.close()

    @unittest.skipUnless(importlib.util.find_spec('cv2'),'OpenCV only installed in cloud requirements')
    def test_real_correlation_finds_translated_context(self):
        import numpy as np
        rng=np.random.default_rng(42)
        pixels=rng.integers(0,256,(150,120,3),dtype=np.uint8)
        with Image.fromarray(pixels) as ref, Image.new('RGB',(120,150),'white') as query:
            query.paste(ref,(7,9))
            box,trace=propose(ref,query,[20,30,80,60])
            self.assertGreater(trace['correlation'],.99)
            self.assertEqual(box,[27,39,87,69])
