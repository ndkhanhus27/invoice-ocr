"""Render a local HTML snapshot of the current template manifest."""
import argparse
import csv
import json
from pathlib import Path
from invoice_ocr.config import ROOT
from invoice_ocr.viewers import ASSETS, write_page


def render_text(rows):
    source = (ASSETS/'dataset.html').read_text(encoding='utf-8')
    payload = json.dumps(list(rows), ensure_ascii=True).replace('<', '\\u003c')
    return source.replace('__TEMPLATE_MANIFEST__', payload)


def render(groundtruth=None):
    directory = Path(groundtruth or ROOT/'data')
    with (directory/'manifest.csv').open(encoding='utf-8-sig', newline='') as stream:
        rows = list(csv.DictReader(stream))
    return write_page(directory.parent, 'dataset', render_text(rows))


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--groundtruth', type=Path, default=ROOT/'data')
    print(render(parser.parse_args(argv).groundtruth).resolve(), flush=True)
