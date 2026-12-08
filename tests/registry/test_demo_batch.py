"""Batch workers preserve page order and continue after a failed invoice."""
import io
import json
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import Mock,patch
from zipfile import ZipFile

from invoice_ocr.cloud.notebook import run_cases,compare_pairs


class DemoBatchTests(unittest.TestCase):
    def test_pairs_compare_actual_fields_and_missing_outputs(self):
        with tempfile.TemporaryDirectory() as td:
            root=Path(td);rows=[]
            for name,invoice in [('01_x',{'date':'2026-01-01','totals':{'total_payment':42}}),
                                 ('01_x_phone',{'date':'2026-01-02','totals':{'total_payment':42}})]:
                output=root/name;(output/'results').mkdir(parents=True)
                (output/'results/result.json').write_text(json.dumps(invoice))
                rows.append({'case_id':name,'output':str(output),'exit_code':0})
            rows[1]['paired_with']='01_x'
            values={r['field']:r['comparison'] for r in compare_pairs(rows)}
            self.assertEqual(values,{'date':'different','totals.total_payment':'same'})
            rows[1]['exit_code']=1
            self.assertTrue(all(r['comparison']=='unavailable' for r in compare_pairs(rows)))

    def test_failed_case_does_not_hide_next_result_and_zip_contains_only_artifacts(self):
        with tempfile.TemporaryDirectory() as td:
            root=Path(td);commands=[]
            class Worker:
                def __init__(self,command,**kwargs):
                    commands.append(command)
                    output=Path(command[command.index('--output')+1]);results=output/'results';results.mkdir(parents=True)
                    self.code=1 if len(commands)==1 else 0
                    if self.code:(results/'error.json').write_text('{"error":"test failure"}')
                    else:
                        (results/'result.json').write_text('{"invoice_id":"REAL-MOCK-2","totals":{"total_payment":42}}')
                        (results/'trace.json').write_text('{"status":"needs_review"}')
                    self.stdout=io.StringIO('worker output\n')
                def __enter__(self):return self
                def __exit__(self,*args):return False
                def wait(self,**kwargs):return self.code
            cases=[{'case_id':'01_first','images':[root/'one.jpg']},
                   {'case_id':'02_second','images':[root/'page_1.jpg',root/'page_2.jpg']}]
            fake=SimpleNamespace(HTML=lambda v:v,display=Mock(),FileLink=lambda v:v)
            with patch.dict('sys.modules',{'IPython.display':fake}),patch('subprocess.Popen',side_effect=Worker):
                rows=run_cases(root,cases,[],{})
            self.assertEqual([r['status'] for r in rows],['failed','needs_review'])
            self.assertEqual(rows[1]['invoice_id'],'REAL-MOCK-2')
            self.assertEqual(commands[1][-3:],['--images',str(root/'page_1.jpg'),str(root/'page_2.jpg')])
            with ZipFile(root/'demo-results.zip') as archive:
                self.assertIn('demo_summary.json',archive.namelist())
                self.assertEqual(len([n for n in archive.namelist() if n.endswith('result.json')]),1)
            self.assertEqual(len(json.loads((root/'demo_summary.json').read_text())),2)
