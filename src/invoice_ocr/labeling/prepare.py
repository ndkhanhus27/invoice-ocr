"""Prepare demo image invoices and preserve existing invoice labels. Never used by inference."""
from __future__ import annotations
import argparse
from pathlib import Path
from invoice_ocr.config import ROOT
from invoice_ocr.dataset import SPLITS
from invoice_ocr.storage.files import file_sha256, read_jsonl, write_jsonl


def render(source, destination):
    """200 DPI RGB JPEG, quality=95. Never crop or OCR the source."""
    from PIL import Image, ImageOps
    destination.mkdir(parents=True, exist_ok=True)
    paths = []
    if source.suffix.lower() == '.pdf':
        import pymupdf
        with pymupdf.open(source) as pdf:
            if pdf.needs_pass:
                raise ValueError('Encrypted PDF: ' + str(source))
            for index, page in enumerate(pdf, 1):
                target = destination / f'page_{index:03}.jpg'
                if not target.exists():
                    pix = page.get_pixmap(dpi=200, colorspace=pymupdf.csRGB, alpha=False, annots=True)
                    image = Image.frombytes('RGB', (pix.width, pix.height), pix.samples)
                    image.save(target, quality=95, subsampling=0, dpi=(200,200))
                    image.close()
                paths.append(target)
    else:
        with Image.open(source) as original:
            for index in range(getattr(original, 'n_frames', 1)):
                original.seek(index)
                target = destination / f'page_{index+1:03}.jpg'
                if not target.exists():
                    image = ImageOps.exif_transpose(original).convert('RGB')
                    image.save(target, quality=95, subsampling=0, dpi=(200,200))
                    image.close()
                paths.append(target)
    if not paths:
        raise ValueError('Empty document: ' + str(source))
    return paths


def build(output):
    output = output.resolve()
    annotations = output / 'annotations'
    annotations.mkdir(parents=True, exist_ok=True)
    existing = {}
    for split in SPLITS:
        path = annotations/(split+'.jsonl')
        if path.exists():
            for record in read_jsonl(path):
                if record.get('label_format') != 'invoice-v4':
                    raise ValueError('Expected current invoice-v4 labels; refusing to overwrite: '+str(path))
                existing[record['source']] = record
    from invoice_ocr.dataset.prepare import read_existing
    rows=read_existing(ROOT/'data/manifest.csv')
    if not rows:
        raise ValueError('Create the demo manifest before preparing labels')
    by_id={r['document_id']:r for r in existing.values()}
    if set(rows)!=set(by_id):
        raise ValueError('Manifest/labels disagree; refusing to drop or invent invoice labels')
    for key,row in rows.items():
        record=by_id[key]
        source=(ROOT/record['source']).resolve()
        if not source.is_relative_to((ROOT/'data/raw').resolve()) or file_sha256(source)!=record['source_sha256']:
            raise ValueError('Original source changed: '+key)
        paths=render(source,ROOT/'data/documents'/key)
        images=[{'file':p.relative_to(ROOT).as_posix(),'sha256':file_sha256(p)} for p in paths]
        if images!=record['images'] or record['split']!=row['split']:
            raise ValueError('Image identity/split changed: '+key)
    print(f'Validated {len(by_id)} existing labels; annotations were preserved.',flush=True)
    print('Original PDFs preserved. Start: invoice-ocr label review', flush=True)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, default=ROOT/'data')
    args = parser.parse_args(argv)
    build(args.output)

if __name__ == '__main__':
    main()
