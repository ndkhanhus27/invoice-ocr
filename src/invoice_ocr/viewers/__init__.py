"""One place for viewer assets; generated pages live under <project-or-run>/viewers/."""
import html
from pathlib import Path

from invoice_ocr.storage.files import _write_atomic

ASSETS = Path(__file__).with_name('assets')
TITLES = {'dataset':'Dữ liệu demo', 'demo_inputs':'Ảnh chạy demo theo thứ tự', 'annotation':'Ảnh gán nhãn registry',
          'registry':'Registry — các vùng trích xuất', 'demo':'Kết quả trích xuất',
          'retrieval':'Kết quả nhận diện nhóm'}


def index_text(names):
    links=''.join('<li><a href="'+html.escape(name,quote=True)+'">'+
                  html.escape(TITLES.get(Path(name).stem,Path(name).stem))+'</a></li>' for name in sorted(names))
    return ('<!doctype html><html lang="vi"><meta charset="utf-8"><title>Invoice viewers</title>'
            '<style>body{font:17px system-ui;max-width:850px;margin:60px auto;padding:20px;line-height:1.8}'
            'a{color:#175b71}li{padding:8px 0}p{color:#555}</style><h1>Invoice viewers</h1>'
            '<p>Các trang được tạo từ dữ liệu hiện tại. Tạo lại viewer sau khi sửa dữ liệu.</p><ul>'+links+
            '</ul><p>Review và sửa ground truth: chạy <code>python -m invoice_ocr label review</code>, '
            'rồi mở <a href="http://127.0.0.1:8765/">trang review nhãn</a>.</p></html>')


def refresh_index(root):
    directory=Path(root)/'viewers'
    directory.mkdir(parents=True,exist_ok=True)
    _write_atomic(directory/'index.html',index_text([p.name for p in directory.glob('*.html') if p.name!='index.html']))
    return directory/'index.html'


def write_page(root, name, body):
    if not name or any(c not in 'abcdefghijklmnopqrstuvwxyz0123456789_-' for c in name):
        raise ValueError('Invalid viewer name')
    output=Path(root)/'viewers'/(name+'.html')
    _write_atomic(output,body)
    refresh_index(root)
    return output
