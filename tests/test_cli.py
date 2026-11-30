"""CLI routing and the retained labeling/evaluation commands."""
from types import SimpleNamespace
from pathlib import Path
import tempfile
import unittest
from unittest.mock import Mock, patch

from invoice_ocr.cli import main
from invoice_ocr.config import parse_args
from invoice_ocr.storage.files import write_json, write_jsonl, images_digest
from tests.contracts.test_invoice import invoice


class CLITests(unittest.TestCase):
    def test_template_prepare_routes_to_its_module(self):
        runner = Mock(return_value=None)
        with patch('invoice_ocr.cli.importlib.import_module', return_value=SimpleNamespace(main=runner)) as load:
            self.assertEqual(main(['template', 'prepare', '--output', 'templates.csv']), 0)
        load.assert_called_once_with('invoice_ocr.templates.prepare')
        runner.assert_called_once_with(['--output', 'templates.csv'])

    def test_template_split_and_review_routes(self):
        for action in ('split', 'review', 'embed', 'evaluate'):
            runner = Mock(return_value=0)
            with patch('invoice_ocr.cli.importlib.import_module', return_value=SimpleNamespace(main=runner)) as load:
                self.assertEqual(main(['template',action,'--help']),0)
            load.assert_called_once_with('invoice_ocr.templates.'+action)
            runner.assert_called_once_with(['--help'])

    def test_review_keeps_its_labeling_interface(self):
        runner = Mock(return_value=None)
        with patch('invoice_ocr.cli.importlib.import_module', return_value=SimpleNamespace(main=runner)):
            self.assertEqual(main(['label', 'review', '--port', '8765']), 0)
        runner.assert_called_once_with(['--port', '8765'])

    def test_label_generate_and_verify_receive_shared_config(self):
        for action in ('generate', 'verify'):
            runner = Mock(return_value=0)
            with patch('invoice_ocr.cli.importlib.import_module', return_value=SimpleNamespace(main=runner)):
                self.assertEqual(main(['label', action, '--split', 'valid', '--env-file', 'labels.env']), 0)
            runner.assert_called_once_with(['--split', 'valid', '--env-file', 'labels.env'])

    def test_gpu_keeps_explicit_actions(self):
        self.assertEqual(parse_args(['gpu', 'doctor']).gpu_action, 'doctor')

    def test_removed_app_and_database_commands_are_rejected(self):
        for arguments in (['ui'], ['db', 'init'], ['db', 'load', '--input', 'outputs']):
            with self.subTest(arguments=arguments), patch('sys.stderr'), self.assertRaises(SystemExit) as error:
                parse_args(arguments)
            self.assertEqual(error.exception.code, 2)

    def test_removed_normalize_command_is_rejected(self):
        with patch('sys.stderr'), self.assertRaises(SystemExit) as error:
            parse_args(['normalize'])
        self.assertEqual(error.exception.code, 2)

    def test_evaluate_runs_through_cli_and_writes_reports(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            images = [{'file': 'page_001.jpg', 'sha256': 'a'*64}]
            write_jsonl(root/'labels.jsonl', [{'document_id': 'doc', 'images': images, 'annotation': invoice()}])
            write_json(root/'raw/doc.json', {'label_format': 'invoice-v4', 'document_id': 'doc',
                'status': 'ok', 'images': images, 'images_sha256': images_digest(images), 'extraction': invoice()})
            self.assertEqual(main(['evaluate', '--groundtruth', str(root/'labels.jsonl'),
                                   '--predictions', str(root/'raw'), '--output', str(root/'report')]), 0)
            self.assertTrue((root/'report/metrics.csv').is_file())
            self.assertTrue((root/'report/errors.csv').is_file())
