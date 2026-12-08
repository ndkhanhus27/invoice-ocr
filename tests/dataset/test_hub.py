"""Dataset migration and upload boundaries: no network or inference."""
import copy
import csv
import json
from pathlib import Path
import tempfile
import unittest

from invoice_ocr.dataset.rebuild import build, rewrite_paths
from invoice_ocr.dataset import GROUPS
from invoice_ocr.dataset.hub import plan_sync
from invoice_ocr.dataset.prepare import COLUMNS
from invoice_ocr.storage.files import file_sha256, images_digest, read_jsonl, write_jsonl
from invoice_ocr.dataset import SPLITS
from tests.contracts.test_invoice import invoice


class DatasetMigrationTests(unittest.TestCase):
    def test_rewrite_changes_only_exact_paths_and_preserves_review_content(self):
        original={'annotation':{'invoice_id':'data/train/old'},
                  'images':[{'file':'data/train/old/page_001.jpg'}],
                  'review':{'action':'human','text':'keep data/train/old/page_001.jpg as text'}}
        before=copy.deepcopy(original)
        result=rewrite_paths(original,{'data/train/old/page_001.jpg':'data/documents/old/page_001.jpg'})
        self.assertEqual(original,before)
        self.assertEqual(result['annotation'],before['annotation'])
        self.assertEqual(result['review'],before['review'])
        self.assertEqual(result['images'][0]['file'],'data/documents/old/page_001.jpg')

    def test_rebuild_filters_groups_preserves_labels_and_refuses_overwrite(self):
        with tempfile.TemporaryDirectory() as td:
            root=Path(td);source=root/'original';target=root/'rebuilt'
            rows=[];records=[];tasks=[]
            for i,group in enumerate((*GROUPS,'unrelated_v1'),1):
                key=f'{i:020x}'
                pdf=source/f'data_split/train/{key}.pdf';pdf.parent.mkdir(parents=True,exist_ok=True);pdf.write_bytes(f'pdf-{i}'.encode())
                image=source/f'data/train/{key}/page_001.jpg';image.parent.mkdir(parents=True);image.write_bytes(f'image-{i}'.encode())
                images=[{'file':image.relative_to(source).as_posix(),'sha256':file_sha256(image)}]
                record={'document_id':key,'split':'train','source':pdf.relative_to(source).as_posix(),
                        'source_sha256':file_sha256(pdf),'images':images,'annotation':invoice(),
                        'review_status':'reviewed','review':{'action':'human','reviewed_at':'preserved'}}
                records.append(record)
                rows.append(dict(zip(COLUMNS,(key,'train',images[0]['file'],'1',group,group,images_digest(images)))))
                tasks.append({'data':{'template_id':group,'document_id':key,'source_image':images[0]['file']}})
            for split in SPLITS:
                write_jsonl(source/f'groundtruth/annotations/{split}.jsonl',records if split=='train' else [])
            with (source/'groundtruth/templates.csv').open('w',newline='') as stream:
                writer=csv.DictWriter(stream,fieldnames=COLUMNS);writer.writeheader();writer.writerows(rows)
            for name,selected in [('registry_pilot/exports/annotations_with_metadata_v2.json',tasks[1:]),
                                  ('registry_full/single_demo/annotations_with_metadata.json',tasks[:1])]:
                p=source/'groundtruth'/name;p.parent.mkdir(parents=True);p.write_text(json.dumps(selected))
            summary=build(source,target)
            self.assertEqual(summary['documents'],5)
            result=read_jsonl(target/'data/annotations/train.jsonl')
            self.assertEqual(len(result),5)
            for actual,original in zip(result,records):
                self.assertEqual(actual['annotation'],original['annotation'])
                self.assertEqual(actual['review'],original['review'])
                self.assertTrue(actual['images'][0]['file'].startswith('data/documents/'))
                self.assertEqual(file_sha256(target/actual['images'][0]['file']),original['images'][0]['sha256'])
            with self.assertRaisesRegex(ValueError,'fresh'):
                build(source,target)

    def test_sync_plan_prunes_legacy_data_and_preserves_repo_metadata(self):
        local=['data/manifest.csv','data/documents/a/page_001.jpg','registry/x/config.json']
        remote=['README.md','.gitattributes','data/train/old.jpg','groundtruth/old.jsonl',
                'data_split/old.pdf','registry/obsolete/config.json',*local]
        plan=plan_sync(local,remote)
        self.assertEqual(plan['upload'],sorted(local))
        self.assertEqual(len(plan['delete']),4)
        self.assertNotIn('README.md',plan['delete'])
        self.assertNotIn('.gitattributes',plan['delete'])


if __name__=='__main__': unittest.main()
