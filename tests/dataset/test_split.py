import copy
from pathlib import Path
import shutil
import tempfile
import unittest
from unittest.mock import patch

from invoice_ocr.dataset import SPLITS
from invoice_ocr.storage.files import (
    file_sha256, loads_exact, read_jsonl, write_json, write_jsonl,
)
from invoice_ocr.dataset import split as splitter
from invoice_ocr.dataset.prepare import COLUMNS, prepare, read_existing
from tests.contracts.test_invoice import invoice


class SplitTests(unittest.TestCase):
    def setUp(self):
        self.temporary=tempfile.TemporaryDirectory()
        self.addCleanup(self.temporary.cleanup)
        self.root=Path(self.temporary.name)
        self.records=[]
        self.templates={}
        for template,count in (('large_v1',8),('small_v1',3)):
            for index in range(count):
                key=f'{template}_{index}'
                source=self.root/f'data/raw/train/{template}/{key}.pdf'
                source.parent.mkdir(parents=True,exist_ok=True)
                source.write_bytes(key.encode())
                image=self.root/f'data/documents/{key}/page_001.jpg'
                image.parent.mkdir(parents=True,exist_ok=True)
                image.write_bytes((key+'image').encode())
                self.records.append({'document_id':key,'split':'train','label_format':'invoice-v4',
                    'vendor_folder':template, 'source':source.relative_to(self.root).as_posix(),
                    'source_sha256':file_sha256(source),'images':[{'file':image.relative_to(self.root).as_posix(),'sha256':file_sha256(image)}],
                    'annotation':invoice(),'review_status':'reviewed','review':{'action':'user_update_invoice','reviewed_at':'unchanged'}})
                self.templates[key]=template
        self.flush()
        rows=prepare(root=self.root)
        for row in rows:
            row['template_id']=self.templates[row['document_id']]
        (self.root/'data/manifest.csv').write_text(splitter.csv_text(rows,COLUMNS),encoding='utf-8')

    def flush(self):
        for role in SPLITS:
            write_jsonl(self.root/f'data/annotations/{role}.jsonl',
                        [r for r in self.records if r['split']==role])

    def plan(self, seed=42):
        return splitter.build_plan(self.root,seed)

    def test_deterministic_independent_of_csv_and_annotation_order(self):
        plan=self.plan()
        self.records.reverse();self.flush()
        path=self.root/'data/manifest.csv'
        rows=list(read_existing(path).values())[::-1]
        path.write_text(splitter.csv_text(rows,COLUMNS),encoding='utf-8')
        self.assertEqual(plan['summary'],self.plan()['summary'])
        self.assertEqual(plan['files'],self.plan()['files'])
        self.assertEqual(set(plan['summary']['splits']),{'train','test'})
        self.assertEqual(plan['summary']['strata']['small_v1/1_pages']['independent_invoices'],3)
        self.assertGreaterEqual(plan['summary']['independent_test_cases'],2)

    def test_duplicate_source_and_duplicate_page_content_share_roles(self):
        original=self.records[0]
        source_duplicate=self.records[1]
        (self.root/source_duplicate['source']).write_bytes((self.root/original['source']).read_bytes())
        source_duplicate['source_sha256']=original['source_sha256']
        image_duplicate=self.records[2]
        (self.root/image_duplicate['images'][0]['file']).write_bytes((self.root/original['images'][0]['file']).read_bytes())
        image_duplicate['images'][0]['sha256']=original['images'][0]['sha256']
        templates={key:{'template_id':value} for key,value in self.templates.items()}
        assignment,groups=splitter.assign({r['document_id']:r for r in self.records},templates,42)
        self.assertEqual(len({assignment[r['document_id']] for r in self.records[:3]}),1)
        self.assertEqual(groups['large_v1/1_pages']['independent_invoices'],6)

    def test_four_files_but_three_independent_invoices_are_reference(self):
        records=copy.deepcopy(self.records[:4])
        records[1]['source_sha256']=records[0]['source_sha256']
        templates={r['document_id']:{'template_id':'one'} for r in records}
        assignments,_=splitter.assign({r['document_id']:r for r in records},templates,42)
        self.assertEqual(set(assignments.values()),{'train','test'})
        self.assertEqual(assignments[records[0]['document_id']],assignments[records[1]['document_id']])

    def test_cross_template_duplicates_are_rejected(self):
        self.records[-1]['source_sha256']=self.records[0]['source_sha256']
        templates={key:{'template_id':value} for key,value in self.templates.items()}
        with self.assertRaisesRegex(ValueError,'conflicting'):
            splitter.assign({r['document_id']:r for r in self.records},templates,42)

    def test_rare_two_and_three_page_cases_are_in_train_with_explicit_smoke_cases(self):
        records={r['document_id']:copy.deepcopy(r) for r in self.records}
        records['large_v1_0']['images'].append({'file':'page_002.jpg','sha256':'two'})
        records['large_v1_1']['images'] += [{'file':'page_002.jpg','sha256':'x'},{'file':'page_003.jpg','sha256':'y'}]
        templates={key:{'template_id':value} for key,value in self.templates.items()}
        assignment,groups=splitter.assign(records,templates,42)
        self.assertEqual(assignment['large_v1_0'],'train')
        self.assertEqual(assignment['large_v1_1'],'train')
        rows=[dict(document_id=key,split=assignment[key],template_id=templates[key]['template_id'],page_count=str(len(record['images'])))
              for key,record in records.items()]
        cases=splitter.memberships(rows)['test']
        smoke=[r for r in cases if r['overlaps_train']]
        self.assertEqual({r['document_id'] for r in smoke},{'large_v1_0','large_v1_1'})
        self.assertTrue(all(r['evaluation_type']=='leaked_smoke_test' for r in smoke))

    def test_protected_registry_references_remain_train(self):
        templates={key:{'template_id':value} for key,value in self.templates.items()}
        protected={'large_v1_6','large_v1_7'}
        assignment,_=splitter.assign({r['document_id']:r for r in self.records},templates,42,protected)
        self.assertTrue(all(assignment[key]=='train' for key in protected))

    def test_apply_preserves_labels_review_and_is_reproducible(self):
        before={r['document_id']:copy.deepcopy(r) for r in self.records}
        plan=self.plan()
        splitter.apply_plan(self.root,plan)
        after=splitter.load_records(self.root)
        self.assertEqual(set(after),set(before))
        for key,record in after.items():
            self.assertEqual(record['annotation'],before[key]['annotation'])
            self.assertEqual(record['review'],before[key]['review'])
            self.assertEqual(record['review_status'],before[key]['review_status'])
            self.assertEqual(file_sha256(self.root/record['source']),record['source_sha256'])
        rows=prepare(root=self.root)
        self.assertEqual({r['template_id'] for r in rows},{'large_v1','small_v1'})
        self.assertEqual(self.plan()['summary'],plan['summary'])
        self.assertTrue(all(f['source']==f['destination'] for f in self.plan()['files']))
        self.assertTrue((self.root/'data/splits/test.jsonl').is_file())
        self.assertFalse((self.root/splitter.PENDING).exists())

    def test_split_changes_only_metadata_and_keeps_images_stable(self):
        before={p.relative_to(self.root).as_posix():file_sha256(p)
                for p in (self.root/'data/documents').rglob('*.jpg')}
        splitter.apply_plan(self.root,self.plan())
        after={p.relative_to(self.root).as_posix():file_sha256(p)
               for p in (self.root/'data/documents').rglob('*.jpg')}
        self.assertEqual(before,after)
        self.assertFalse((self.root/'tmp').exists())

    def test_changed_label_since_plan_stops_before_moves(self):
        plan=self.plan()
        path=self.root/'data/annotations/train.jsonl'
        path.write_text(path.read_text(encoding='utf-8')+'\n',encoding='utf-8')
        with self.assertRaisesRegex(ValueError,'Input changed'):
            splitter.apply_plan(self.root,plan)
        self.assertTrue(all((self.root/r['source']).exists() for r in self.records))
        self.assertFalse((self.root/splitter.PENDING).exists())

    def test_pending_transaction_resumes_after_partial_metadata_write(self):
        plan=self.plan()
        real_write=splitter._write_atomic
        calls=[]
        def interrupted(path,text):
            calls.append(path)
            if len(calls)==2:
                raise OSError('simulated interruption')
            real_write(path,text)
        with patch.object(splitter,'_write_atomic',side_effect=interrupted):
            with self.assertRaisesRegex(OSError,'simulated'):
                splitter.apply_plan(self.root,plan)
        pending=self.root/splitter.PENDING
        self.assertTrue(pending.exists())
        saved=loads_exact(pending.read_text(encoding='utf-8'))
        splitter.apply_plan(self.root,saved,resume=True)
        self.assertEqual(len(splitter.load_records(self.root)),11)
        self.assertFalse(pending.exists())

    def test_unsafe_paths_are_rejected(self):
        with self.assertRaises(ValueError):
            splitter.safe_path(self.root,'../outside')
