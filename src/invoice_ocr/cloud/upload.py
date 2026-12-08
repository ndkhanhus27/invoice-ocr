"""Notebook image picker with explicit page ordering; no model or remote uploads."""
import io
from pathlib import Path
import re
import uuid

from PIL import Image

from invoice_ocr.storage.files import write_json

MAX_PAGES = 20
MAX_FILE_BYTES = 30 * 1024**2
MAX_TOTAL_BYTES = 200 * 1024**2
FORMATS = {'JPEG':'.jpg', 'PNG':'.png', 'WEBP':'.webp', 'BMP':'.bmp'}


def inspect_image(source):
    with Image.open(source) as image:
        if image.format not in FORMATS or getattr(image,'n_frames',1) != 1:
            raise ValueError('Upload single-frame JPEG, PNG, WebP or BMP images; PDF is not supported.')
        if image.width * image.height > 40_000_000:
            raise ValueError('Image exceeds 40 megapixels; resize it before upload.')
        suffix=FORMATS[image.format]
        image.verify()
    return suffix


def validate_images(paths):
    """Preserve caller order; fail before allocating GPU or downloading models."""
    if not paths or len(paths)>MAX_PAGES:
        raise ValueError(f'Choose 1–{MAX_PAGES} pages belonging to one invoice.')
    resolved=[Path(p).resolve(strict=True) for p in paths]
    if len(set(resolved))!=len(resolved):
        raise ValueError('A page path was selected more than once.')
    total=0
    for path in resolved:
        size=path.stat().st_size;total+=size
        if size>MAX_FILE_BYTES or total>MAX_TOTAL_BYTES:
            raise ValueError('Upload limit: 30 MiB per image, 200 MiB per invoice.')
        inspect_image(path)
    return resolved


def entries(value):
    # ipywidgets 7 returns a dict; ipywidgets 8 returns a tuple of records.
    return [dict(record,name=name) for name,record in value.items()] if isinstance(value,dict) else list(value)


def save_uploads(value, order, folder):
    """Only write generated page filenames after validating the whole upload."""
    records=entries(value)
    names=[record['name'] for record in records]
    if len(names)!=len(set(names)):
        raise ValueError('Duplicate filenames: rename pages before uploading.')
    if not order or len(order)>MAX_PAGES or len(order)!=len(names) or set(order)!=set(names):
        raise ValueError('Page order must list every uploaded filename exactly once.')
    by_name={r['name']:r for r in records};prepared=[];total=0
    for name in order:
        content=bytes(by_name[name]['content']);total+=len(content)
        if len(content)>MAX_FILE_BYTES or total>MAX_TOTAL_BYTES:
            raise ValueError('Upload limit: 30 MiB per image, 200 MiB per invoice.')
        suffix=inspect_image(io.BytesIO(content))
        prepared.append((name,content,suffix))
    folder=Path(folder)
    folder.mkdir(parents=True,exist_ok=False)
    paths=[];manifest=[]
    for i,(name,content,suffix) in enumerate(prepared,1):
        path=folder/f'page_{i:03}{suffix}'
        path.write_bytes(content);paths.append(path.resolve())
        manifest.append({'page':i,'original_name':name,'saved_name':path.name})
    write_json(folder/'upload_manifest.json',manifest)
    return paths


def create_upload_ui(folder):
    import ipywidgets as widgets
    from IPython.display import display, clear_output, Image as DisplayImage
    picker=widgets.FileUpload(accept='.jpg,.jpeg,.png,.webp,.bmp',multiple=True,description='Choose pages')
    order=widgets.Textarea(description='Page order:',layout=widgets.Layout(width='95%',height='150px'))
    confirm=widgets.Button(description='Confirm page order',button_style='success')
    output=widgets.Output()
    state={'paths':None,'widget':picker}
    def invalidate(change):
        state['paths']=None
        with output:
            clear_output(wait=True)
            print('Confirm page order again before running extraction.')
    def selected(change):
        state['paths']=None
        names=[r['name'] for r in entries(picker.value)]
        def key(name):return tuple((1,int(s)) if s.isdigit() else (0,s.lower()) for s in re.split(r'(\d+)',name))
        order.value='\n'.join(sorted(names,key=key))
        invalidate(change)
    def confirmed(button):
        state['paths']=None
        with output:
            clear_output(wait=True)
            try:
                names=order.value.splitlines()
                paths=save_uploads(picker.value,names,Path(folder)/uuid.uuid4().hex[:12])
                for i,(name,path) in enumerate(zip(names,paths),1):
                    role='single' if len(paths)==1 else 'first' if i==1 else 'last' if i==len(paths) else 'middle'
                    print(f'Page {i} ({role}): {name}')
                    with Image.open(path) as image:
                        image.thumbnail((400,400))
                        buf=io.BytesIO();image.convert('RGB').save(buf,format='PNG')
                    display(DisplayImage(data=buf.getvalue()))
                state['paths']=paths
                print('Ready. Run the extraction cell below. These pages form ONE invoice.')
            except Exception as error:
                print(type(error).__name__+': '+str(error))
    picker.observe(selected,names='value')
    order.observe(invalidate,names='value')
    confirm.on_click(confirmed)
    display(widgets.VBox([widgets.Label('Choose all pages of ONE invoice. Reorder filenames, one per line, then confirm.'),
                          picker,order,confirm,output]))
    return state
