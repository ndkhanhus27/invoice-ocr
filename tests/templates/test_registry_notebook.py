"""Notebook rendering uses actual artifacts and treats model text as inert data."""
import json
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

from scripts.registry_notebook import table, show_step


class NotebookRenderingTests(unittest.TestCase):
    def test_table_escapes_model_text(self):
        rendered=table([{'field':'<script>alert(1)</script>','value':{'x':'<b>'}}],['field','value'])
        self.assertNotIn('<script>',rendered)
        self.assertIn('&lt;script&gt;',rendered)
        self.assertIn('&lt;b&gt;',rendered)

    def test_real_artifact_raw_reply_and_field_sources_shown(self):
        display=Mock();fake=SimpleNamespace(HTML=lambda v:v,Image=Mock(),display=display,FileLink=lambda v:v)
        with tempfile.TemporaryDirectory() as td:
            root=Path(td)
            raw='{"invoice_id":["MODEL-RESULT"]}'
            (root/'registry_raw.txt').write_text(raw)
            (root/'registry_prompt.txt').write_text('ACTUAL PROMPT')
            (root/'registry_values.json').write_text(json.dumps({'fields':{'invoice_id':{
                'source':'roi','regions':[{'value':'MODEL-RESULT'}],'conflict':False}},'locked_fields':['invoice_id']}))
            with patch.dict('sys.modules',{'IPython.display':fake}): show_step(root,'registry_values')
            rendered=''.join(str(c.args[0]) for c in display.call_args_list)
            self.assertIn('MODEL-RESULT',rendered)
            self.assertIn('ACTUAL PROMPT',rendered)
            self.assertIn('registry raw',rendered)

    def test_notebook_has_live_progress_and_review_cells_no_saved_model_values(self):
        notebook=Path(__file__).resolve().parents[2]/'notebooks/registry_demo.ipynb'
        cells=json.loads(notebook.read_text(encoding='utf-8'))['cells']
        source=''.join(''.join(c['source']) for c in cells if c['cell_type']=='code')
        self.assertIn('INVOICE_STEP::',source)
        self.assertIn('scripts.registry_notebook import show_step',source)
        self.assertIn('subprocess.Popen',source)
        self.assertNotIn('511.78',source)
        for step in ['input','retrieval','registry','ocr','localization','crops','registry_values','final']:
            self.assertIn(repr(step),source)
