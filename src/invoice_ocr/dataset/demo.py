"""Reproduce a numbered, small demo folder from the existing five-group dataset."""
import argparse
import html
import json
from pathlib import Path
import shutil

from invoice_ocr.config import ROOT
from invoice_ocr.storage.files import read_jsonl, write_json, file_sha256
from invoice_ocr.viewers import write_page
from .prepare import read_existing

SELECTION = (
    ('01_als','393a848aae1172870702'),
    ('02_altruck','1b6380de21de8040b24c'),
    ('03_always_on_call','8cada3fd696ea6d469dd'),
    ('04_anderson','a3d660dfde7dac34d532'),
    ('05_expressway','bc6042f20efc34f1d1aa'),
    ('06_expressway_multi','b2ab1e1c6b97f332b82d'),
)


def validate(root):
    root=Path(root).resolve();folder=root/'demo'
    manifest=json.loads((folder/'manifest.json').read_text(encoding='utf-8'))
    rows=read_existing(root/'data/manifest.csv')
    membership={r['document_id']:r for r in read_jsonl(root/'data/splits/test.jsonl')}
    if manifest.get('format')!='invoice-demo-v1' or not manifest.get('cases'):
        raise ValueError('Invalid demo manifest')
    names={'demo/manifest.json'};identities=set()
    originals={c['case_id']:c for c in manifest['cases'] if c.get('variant','original')=='original'}
    for case in manifest['cases']:
        case_id=case['case_id'];doc=case['document_id']
        import re
        if not re.fullmatch(r'\d{2}_[a-z0-9_]+',case_id) or case_id in identities:
            raise ValueError('Invalid or duplicate demo case ID')
        identities.add(case_id)
        row=rows[doc];flags=membership[doc]
        variant=case.get('variant','original')
        expected_type='paired_phone_test' if variant=='phone' and not flags['overlaps_train'] else flags['evaluation_type']
        if (variant not in ('original','phone') or case['template_id']!=row['template_id']
                or len(case['pages'])!=int(row['page_count']) or case['overlaps_train']!=flags['overlaps_train']
                or case['evaluation_type']!=expected_type):
            raise ValueError('Demo source or leakage metadata disagrees with dataset')
        if variant=='phone':
            original=originals.get(case.get('paired_with'))
            if not original or original['document_id']!=doc:raise ValueError('Phone case must match an original invoice')
        for number,page in enumerate(case['pages'],1):
            expected=f'{case_id}_{number}.jpg'
            source=f'data/documents/{doc}/page_{number:03}.jpg'
            if page['file']!=expected or page['source_image']!=source:
                raise ValueError('Invalid demo page path/order')
            if file_sha256(folder/expected)!=page['sha256']:
                raise ValueError('Demo pixels changed')
            expected_original=page.get('original_sha256') if variant=='phone' else page['sha256']
            if file_sha256(root/source)!=expected_original:raise ValueError('Demo original source digest mismatch')
            names.add('demo/'+expected)
    actual={'demo/'+p.name for p in folder.iterdir() if p.is_file()}
    if not names.issubset(actual):
        raise ValueError('Demo folder contains missing listed files')
    # Other local pictures are user files: preserve them and exclude them from
    # the HF whitelist rather than uploading unreviewed extras implicitly.
    return sorted(names),manifest


def prepare(root):
    root=Path(root).resolve();folder=root/'demo'
    retained=[]
    if (folder/'manifest.json').is_file():
        _,old=validate(root)
        retained=[c for c in old['cases'] if c.get('variant')=='phone']
    rows=read_existing(root/'data/manifest.csv')
    membership={r['document_id']:r for r in read_jsonl(root/'data/splits/test.jsonl')}
    cases=[];copies=[]
    for case_id,doc in SELECTION:
        row=rows[doc];flags=membership[doc];pages=[]
        for number in range(1,int(row['page_count'])+1):
            source=f'data/documents/{doc}/page_{number:03}.jpg';name=f'{case_id}_{number}.jpg'
            sha=file_sha256(root/source)
            if (folder/name).exists() and file_sha256(folder/name)!=sha:
                raise ValueError('Existing demo image changed; refusing to overwrite '+name)
            pages.append({'file':name,'source_image':source,'sha256':sha})
            copies.append((root/source,folder/name))
        cases.append({'case_id':case_id,'document_id':doc,'template_id':row['template_id'],'variant':'original',
                      'evaluation_type':flags['evaluation_type'],'overlaps_train':flags['overlaps_train'],
                      'pages':pages})
    folder.mkdir(exist_ok=True)
    for source,target in copies:shutil.copyfile(source,target)
    cases=sorted(cases+retained,key=lambda c:c['case_id'])
    write_json(folder/'manifest.json',{'format':'invoice-demo-v1','cases':cases})
    validate(root)
    body=['<!doctype html><meta charset="utf-8"><title>Demo inputs</title>',
          '<style>body{font:16px system-ui;margin:24px}.pages{display:flex;gap:20px;flex-wrap:wrap}img{width:260px}figure{margin:0}section{margin-bottom:35px}</style>',
          '<h1>Demo inputs — original / phone pairs</h1><p>Same prefix = one invoice. Suffix _1/_2/_3 = page order. Phone pictures are paired variants, not additional independent test invoices. Case 06 and its phone copy overlap train.</p>']
    for case in cases:
        body.append('<section><h2>'+html.escape(case['case_id'])+'</h2><p>'+html.escape(case['evaluation_type'])+'</p><div class="pages">')
        for page in case['pages']:
            url='../demo/'+page['file']
            body.append('<figure><a href="'+url+'"><img src="'+url+'"></a><figcaption>'+html.escape(page['file'])+'</figcaption></figure>')
        body.append('</div></section>')
    write_page(root,'demo_inputs',''.join(body))
    print(f'Demo ready: {len(cases)} runs / {sum(len(c["pages"]) for c in cases)} pages: {folder}',flush=True)


def main(argv=None):
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root',type=Path,default=ROOT)
    prepare(parser.parse_args(argv).root)
