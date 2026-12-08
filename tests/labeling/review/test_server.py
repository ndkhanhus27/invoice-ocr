import tempfile
import threading
import unittest
from pathlib import Path
from http.server import ThreadingHTTPServer
from urllib.request import urlopen
from urllib.error import HTTPError
from invoice_ocr.labeling.review.server import handler
from invoice_ocr.labeling.store import Store


class ReviewServerTests(unittest.TestCase):
    def test_packaged_assets_are_served_instead_of_stale_generated_html(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            (root/'review.html').write_text('stale vehicle form', encoding='utf-8')
            server = ThreadingHTTPServer(('127.0.0.1', 0), handler(Store(root)))
            worker = threading.Thread(target=server.serve_forever, daemon=True)
            worker.start()
            try:
                base = f'http://127.0.0.1:{server.server_port}'
                with urlopen(base+'/') as response:
                    html = response.read().decode()
                self.assertIn('/static/review.css', html)
                self.assertNotIn('vehicle', html)
                with urlopen(base+'/static/review.js') as response:
                    self.assertIn('invoice-v4', response.read().decode())
                with urlopen(base+'/static/review.css') as response:
                    self.assertIn('text/css', response.headers['Content-Type'])
                with self.assertRaises(HTTPError) as error:
                    urlopen(base+'/static/../server.py')
                self.assertEqual(error.exception.code, 404)
            finally:
                server.shutdown()
                worker.join(timeout=2)
                server.server_close()
