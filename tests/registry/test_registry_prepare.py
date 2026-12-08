"""Automatic page metadata: no Label Studio server or network required."""
import csv
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from invoice_ocr.registry import annotation as prep
from invoice_ocr.registry.build import parse_regions


class AutoMetadataTests(unittest.TestCase):
    def test_merge_retains_other_pages_and_updates_only_matching_support(self):
        from invoice_ocr.registry.build import merge_tasks
        def task(doc,page,value):
            return {'data':{'template_id':'x','document_id':doc,'page_number':page},'annotations':[value]}
        original=[task('a',1,'old'),task('a',2,'keep'),task('b',1,'other')]
        result=merge_tasks(original,[task('a',1,'new'),task('a',3,'added')])
        self.assertEqual([t['annotations'][0] for t in result],['new','keep','added','other'])
        self.assertEqual(original[0]['annotations'],['old'])

    def test_failed_rebuild_keeps_existing_registry_and_export(self):
        from invoice_ocr.registry import build as builder
        with tempfile.TemporaryDirectory() as td:
            root=Path(td);output=root/'registry';output.mkdir()
            (output/'keep.txt').write_text('previous')
            previous=root/'previous.json';previous.write_text('[]')
            incoming=root/'incoming.json';incoming.write_text('[]')
            with patch.object(builder,'build',side_effect=ValueError('invalid labels')):
                with self.assertRaisesRegex(ValueError,'invalid labels'):
                    builder.rebuild(incoming,output,merge=previous,replace=True)
            self.assertEqual((output/'keep.txt').read_text(),'previous')
            self.assertEqual(previous.read_text(),'[]')

    def test_full_selection_has_each_page_count_never_valid_test(self):
        rows=[{'template_id':t,'document_id':doc,'split':split,'page_count':str(count)}
              for t,doc,split,count in [('x','a','train',1),('x','b','train',1),
                  ('x','c','train',3),('x','d','test',4),('x','e','test',5),
                  ('y','f','train',2)]]
        self.assertEqual(prep.select_full(rows),['c','a','f'])
        self.assertEqual(prep.select_full(rows),['c','a','f'])
        self.assertEqual(prep.select_full(rows[::-1]),['c','a','f'])

    def test_full_bundle_reuses_existing_annotations(self):
        import hashlib
        with tempfile.TemporaryDirectory() as td:
            root=Path(td); gt=root/'data'; (gt/'reviewed').mkdir(parents=True)
            (gt/'reviewed/test.jsonl').write_text('')
            rows=[{'template_id':'x_v1','document_id':'a','split':'train','page_count':'1'},
                  {'template_id':'x_v1','document_id':'b','split':'train','page_count':'3'},
                  {'template_id':'y_v1','document_id':'c','split':'train','page_count':'1'},
                  {'template_id':'z_v1','document_id':'d','split':'test','page_count':'1'}]
            with (gt/'manifest.csv').open('w',newline='') as stream:
                writer=csv.DictWriter(stream,fieldnames=list(rows[0]));writer.writeheader();writer.writerows(rows)
            for row in rows:
                for n in range(1,int(row['page_count'])+1):
                    path=root/f'data/documents/{row["document_id"]}/page_{n:03}.jpg'
                    path.parent.mkdir(parents=True,exist_ok=True);path.write_bytes(f'{row["document_id"]}-{n}'.encode())
            old=gt/'registry/exports/annotations.json';old.parent.mkdir(parents=True)
            old.write_text(json.dumps([{'id':1,'data':{'source_image':'data/documents/a/page_001.jpg',
                'image_sha256':hashlib.sha256(b'a-1').hexdigest()},
                'annotations':[{'result':[{'type':'rectanglelabels'}]}]}]))
            with patch.object(prep,'ROOT',root):
                prep.prepare_full(root/'full')
            summary=json.loads((root/'full/summary.json').read_text())
            self.assertEqual((summary['templates'],summary['documents'],summary['pages']),(2,3,5))
            self.assertEqual(summary['already_annotated_pages'],1)
            self.assertEqual(len(list((root/'full/images').glob('*.jpg'))),4)
            self.assertFalse((root/'full/completed_images').exists())
            mapping=json.loads((root/'full/mapping.json').read_text())
            self.assertNotIn('test',{r['split'] for r in mapping})
            self.assertFalse((root/'full/completed_annotations.json').exists())
            self.assertTrue((root/'viewers/annotation.html').is_file())
            with patch.object(prep,'ROOT',root):
                prep.prepare_full(root/'full',fresh=True)
            fresh=json.loads((root/'full/summary.json').read_text())
            self.assertEqual(fresh['already_annotated_pages'],0)
            self.assertEqual(len(list((root/'full/images').glob('*.jpg'))),5)
            self.assertFalse((root/'full/completed_images').exists())

    def test_page_roles(self):
        self.assertEqual(prep.page_role(1,1),'single')
        self.assertEqual([prep.page_role(i,4) for i in range(1,5)],['first','middle','middle','last'])
        self.assertEqual([prep.page_role(i,2) for i in (1,2)],['first','last'])
        with self.assertRaises(ValueError): prep.page_role(0,3)

    def test_prepare_and_attach_three_pages_without_manual_choices(self):
        with tempfile.TemporaryDirectory() as td:
            root=Path(td); gt=root/'data'; gt.mkdir()
            (gt/'reviewed').mkdir(); (gt/'reviewed/test.jsonl').write_text('')
            with (gt/'manifest.csv').open('w',newline='') as stream:
                writer=csv.DictWriter(stream,fieldnames=['document_id','template_id','split','page_count','first_page'])
                writer.writeheader(); writer.writerow({'document_id':'abc','template_id':'sample_v1',
                    'split':'train','page_count':'3','first_page':'data/documents/abc/page_001.jpg'})
            for number in range(1,4):
                path=root/f'data/documents/abc/page_{number:03}.jpg'; path.parent.mkdir(parents=True,exist_ok=True)
                path.write_bytes(f'image-{number}'.encode())
            output=root/'bundle'
            with patch.object(prep,'ROOT',root): prep.prepare(output,['abc'])
            mapping=json.loads((output/'mapping.json').read_text())
            self.assertEqual([r['reference_page_role'] for r in mapping],['first','middle','last'])
            self.assertNotIn('name="page_role"',prep.LABELING_CONFIG.read_text())
            self.assertIn('name="region_kind"',prep.LABELING_CONFIG.read_text())
            tasks=[{'id':i,'data':{'image':'/data/upload/1/prefix-'+r['upload_filename']},
                    'annotations':[{'result':[]}]} for i,r in enumerate(mapping,1)]
            source=root/'export.json'; source.write_text(json.dumps(tasks))
            result=root/'mapped.json'; prep.attach(source,result,output/'mapping.json',[])
            mapped=json.loads(result.read_text())
            self.assertEqual([t['data']['page_number'] for t in mapped],[1,2,3])
            self.assertEqual(len({t['data']['document_id'] for t in mapped}),1)
            self.assertEqual([t['annotations'] for t in mapped],[t['annotations'] for t in tasks])
            with patch.object(prep,'ROOT',root): prep.prepare(output,['abc'])
            tasks[0]['annotations'][0]['result']=[{'from_name':'page_role','value':{'choices':['last']}}]
            source.write_text(json.dumps(tasks))
            with self.assertRaisesRegex(ValueError,'conflicts'):
                prep.attach(source,result,output/'mapping.json',[])


class AnchorAnnotationTests(unittest.TestCase):
    def rectangle(self,rid,field='invoice_id'):
        return {'id':rid,'type':'rectanglelabels','from_name':'field','to_name':'image',
                'original_width':100,'original_height':200,
                'value':{'x':10,'y':20,'width':30,'height':5,'rectanglelabels':[field]}}

    def anchor(self,rid):
        return [self.rectangle(rid),
                {'id':rid,'from_name':'region_kind','type':'choices','value':{'choices':['anchor']}},
                {'id':rid,'from_name':'anchor_text','type':'textarea','value':{'text':['INVOICE NUMBER']}}]

    def test_legacy_value_boxes_preserved(self):
        fields,anchors,roles=parse_regions([self.rectangle('old')],(100,200))
        self.assertEqual(fields['invoice_id'][0],{'region_id':'old','bbox':[.1,.2,.3,.05]})
        self.assertEqual(anchors,{})

    def test_raw_import_builds_canonical_export_without_persistent_intermediate(self):
        import hashlib
        from PIL import Image
        from invoice_ocr.registry import build as builder
        with tempfile.TemporaryDirectory() as td:
            root=Path(td);source=root/'data/documents/doc/page_001.jpg';source.parent.mkdir(parents=True)
            with Image.new('RGB',(100,200),'white') as image:image.save(source)
            record={'upload_filename':'sample__doc__single.jpg','template_id':'sample_v1',
                    'document_id':'doc','source_image':'data/documents/doc/page_001.jpg',
                    'reference_page_role':'single','page_number':1,'page_count':1,'split':'train',
                    'image_sha256':hashlib.sha256(source.read_bytes()).hexdigest()}
            mapping=root/'mapping.json';mapping.write_text(json.dumps([record]))
            task={'id':1,'data':{'image':'/uploads/sample__doc__single.jpg'},
                  'annotations':[{'result':[self.rectangle('value')]}]}
            raw=root/'raw.json';raw.write_text(json.dumps([task]));before=raw.read_bytes()
            canonical=root/'canonical.json'
            with patch.object(builder,'ROOT',root):
                builder.main([str(raw),'--label-studio','--mapping',str(mapping),
                              '--output',str(root/'registry'),'--merge',str(canonical),'--replace'])
            self.assertEqual(raw.read_bytes(),before)
            self.assertEqual(json.loads(canonical.read_text())[0]['data']['document_id'],'doc')
            self.assertTrue((root/'viewers/registry.html').is_file())
            self.assertFalse((root/'registry/review.html').exists())
            self.assertFalse(list(root.glob('.registry-import-*')))

    def test_context_shared_edges_allow_float_roundoff_but_not_real_overflow(self):
        value=self.rectangle('value')
        context=self.rectangle('context')
        context['value']['y']+=1e-12
        kind={'id':'context','from_name':'region_kind','type':'choices','value':{'choices':['context']}}
        fields,_,_=parse_regions([value,context,kind],(100,200))
        self.assertIn('context',fields['invoice_id'][0])
        context['value']['y']+=.1
        with self.assertRaisesRegex(ValueError,'Context must contain'):
            parse_regions([value,context,kind],(100,200))

    def test_anchor_separated_from_crop_values_and_linked(self):
        results=[self.rectangle('value')]+self.anchor('anchor')
        fields,anchors,_=parse_regions(results[::-1],(100,200))
        self.assertEqual(len(fields['invoice_id']),1)
        self.assertEqual(anchors['invoice_id'][0]['text'],'INVOICE NUMBER')
        self.assertEqual(anchors['invoice_id'][0]['value_region_id'],'value')

    def test_multiple_values_require_explicit_anchor_relation(self):
        results=[self.rectangle('v1'),self.rectangle('v2')]+self.anchor('a')
        with self.assertRaisesRegex(ValueError,'anchor_for'):
            parse_regions(results,(100,200))
        results.append({'type':'relation','from_id':'a','to_id':'v2','labels':['anchor_for']})
        _,anchors,_=parse_regions(results,(100,200))
        self.assertEqual(anchors['invoice_id'][0]['value_region_id'],'v2')

    def test_anchor_text_optional_and_wrong_field_relation_rejected(self):
        results=[self.rectangle('v')]+self.anchor('a')[:-1]
        _,anchors,_=parse_regions(results,(100,200))
        self.assertEqual(anchors['invoice_id'][0]['text'],'')
        results=[self.rectangle('v','date')]+self.anchor('a')+[
            {'type':'relation','from_id':'a','to_id':'v','labels':['anchor_for']}]
        with self.assertRaisesRegex(ValueError,'same field'):
            parse_regions(results,(100,200))

    def test_converter_stores_anchors_outside_vlm_value_fields(self):
        import hashlib
        from PIL import Image
        from invoice_ocr.registry import build as builder
        with tempfile.TemporaryDirectory() as td:
            root=Path(td); source=root/'data/documents/doc/page_001.jpg'; source.parent.mkdir(parents=True)
            with Image.new('RGB',(100,200),'white') as image: image.save(source)
            task={'data':{'template_id':'sample_v1','document_id':'doc','split':'train',
                         'reference_page_role':'single','source_image':'data/documents/doc/page_001.jpg',
                         'image_sha256':hashlib.sha256(source.read_bytes()).hexdigest()},
                  'annotations':[{'result':[self.rectangle('v')]+self.anchor('a')}]}
            export=root/'export.json';export.write_text(json.dumps([task]))
            with patch.object(builder,'ROOT',root): builder.build(export,root/'registry')
            config=json.loads((root/'registry/sample_v1/config.json').read_text())
            self.assertEqual(config['schema_version'],2)
            config=config['references'][0]
            self.assertEqual([r['region_id'] for r in config['fields']['invoice_id']],['v'])
            self.assertEqual(config['anchors']['invoice_id'][0]['value_region_id'],'v')
            self.assertIn('data:image/png;base64,',(root/'viewers/registry.html').read_text())
            self.assertFalse((root/'registry/sample_v1/doc__page_001/anchor__invoice_id__1.png').exists())

    def test_xml_retains_field_names_and_uses_per_region_controls(self):
        import xml.etree.ElementTree as ET
        xml=ET.parse(prep.LABELING_CONFIG).getroot()
        self.assertEqual([e.attrib['value'] for e in xml.findall('./RectangleLabels/Label')],list(prep.FIELDS))
        choice=xml.find("Choices[@name='region_kind']")
        self.assertEqual(choice.attrib['perRegion'],'true')
        self.assertEqual(xml.find("TextArea[@name='anchor_text']").attrib['perRegion'],'true')
