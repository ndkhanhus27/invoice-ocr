"""Local HTTP server for manual invoice label review."""
import argparse
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import mimetypes
from pathlib import Path
from urllib.parse import unquote, urlsplit
from invoice_ocr.config import ROOT
from invoice_ocr.storage.files import loads_exact as loads, dumps_exact as dumps
from invoice_ocr.labeling.store import Store

STATIC = Path(__file__).with_name('static')

def handler(store):
    class Handler(BaseHTTPRequestHandler):
        def reply(self, status, body, content_type='application/json; charset=utf-8'):
            if not isinstance(body, bytes):
                body = dumps(body).encode('utf-8')
            self.send_response(status)
            self.send_header('Content-Type', content_type)
            self.send_header('Content-Length', str(len(body)))
            self.send_header('Cache-Control', 'no-store')
            self.send_header('X-Content-Type-Options', 'nosniff')
            self.end_headers()
            self.wfile.write(body)

        def do_GET(self):
            path = unquote(urlsplit(self.path).path)
            if path in ('/','/groundtruth/review.html'):
                return self.reply(200, (STATIC/'index.html').read_bytes(), 'text/html; charset=utf-8')
            if path in ('/static/review.css', '/static/review.js'):
                asset = STATIC/path.rsplit('/', 1)[1]
                mime = 'text/css' if asset.suffix == '.css' else 'text/javascript'
                return self.reply(200, asset.read_bytes(), mime+'; charset=utf-8')
            if path == '/api/records':
                return self.reply(200, store.dataset())
            target = (ROOT/path.lstrip('/')).resolve()
            if target.is_relative_to((ROOT/'data').resolve()) and target.is_file() and target.suffix.lower() in ('.jpg','.jpeg','.png','.webp','.tif','.tiff'):
                return self.reply(200, target.read_bytes(), mimetypes.guess_type(target.name)[0] or 'application/octet-stream')
            self.reply(404, {'error':'Not found'})

        def do_POST(self):
            if self.path != '/api/review':
                return self.reply(404, {'error':'Not found'})
            if self.headers.get('X-Review-Token') != store.token:
                return self.reply(403, {'error':'Invalid review session'})
            try:
                length = int(self.headers.get('Content-Length','0'))
                if not 0 < length <= 10_000_000:
                    raise ValueError('Invalid request size')
                self.reply(200, store.update(loads(self.rfile.read(length))))
            except (ValueError,KeyError,TypeError) as error:
                self.reply(400, {'error':str(error)})
            except OSError as error:
                self.reply(500, {'error':'Không ghi được JSONL: '+str(error)})
    return Handler


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--groundtruth', type=Path, default=ROOT/'groundtruth')
    parser.add_argument('--port', type=int, default=8765)
    args = parser.parse_args(argv)
    server = ThreadingHTTPServer(('127.0.0.1',args.port), handler(Store(args.groundtruth)))
    print(f'Mở http://127.0.0.1:{args.port}/groundtruth/review.html', flush=True)
    print('Một hóa đơn = một nhãn. Cập nhật ghi trực tiếp annotations/<split>.jsonl.', flush=True)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()

if __name__ == '__main__':
    main()
