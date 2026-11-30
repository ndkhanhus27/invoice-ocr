"""Render a local HTML snapshot of the current template manifest."""
import argparse
import csv
import json
from pathlib import Path
from invoice_ocr.config import ROOT
from invoice_ocr.storage.files import _write_atomic


def render_text(rows):
    source = Path(__file__).with_name('review.html').read_text(encoding='utf-8')
    payload = json.dumps(list(rows), ensure_ascii=True).replace('<', '\\u003c')
    return source.replace('__TEMPLATE_MANIFEST__', payload)


def render(groundtruth=None):
    directory = Path(groundtruth or ROOT/'groundtruth')
    with (directory/'templates.csv').open(encoding='utf-8-sig', newline='') as stream:
        rows = list(csv.DictReader(stream))
    output = directory/'templates.html'
    _write_atomic(output, render_text(rows))
    return output


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--groundtruth', type=Path, default=ROOT/'groundtruth')
    print(render(parser.parse_args(argv).groundtruth).resolve(), flush=True)
