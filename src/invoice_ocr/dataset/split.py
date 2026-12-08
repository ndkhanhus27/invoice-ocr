"""Reproducible train/test split with explicit leaked smoke cases; images never move."""
import argparse
from collections import Counter, defaultdict
import copy
import csv
import hashlib
import io
import json
import os
from pathlib import Path, PurePosixPath

from invoice_ocr.config import ROOT
from invoice_ocr.dataset import SPLITS
from invoice_ocr.labeling.export import reviewed_records
from invoice_ocr.labeling.store import Store
from invoice_ocr.storage.files import _write_atomic, dumps_exact, file_sha256, images_digest, read_jsonl, write_json
from .prepare import COLUMNS, document_row, read_existing
from .review import render_text

PENDING='data/.split.pending.json'
LEGACY_SPLITS=('train','valid','test','reference')


def text_hash(text):
    return hashlib.sha256(text.replace('\n',os.linesep).encode('utf-8')).hexdigest()


def safe_path(root,relative):
    root=Path(root).resolve();relative=str(relative)
    part=PurePosixPath(relative)
    path=(root/relative).resolve()
    if part.is_absolute() or '..' in part.parts or '\\' in relative or not part.parts or not path.is_relative_to(root):
        raise ValueError('Unsafe dataset path: '+relative)
    return path


def csv_text(rows,columns):
    stream=io.StringIO(newline='')
    writer=csv.DictWriter(stream,fieldnames=columns,lineterminator='\n')
    writer.writeheader();writer.writerows(rows)
    return '\ufeff'+stream.getvalue()


def load_records(root):
    records={}
    for split in LEGACY_SPLITS:
        path=root/f'data/annotations/{split}.jsonl'
        if not path.is_file(): continue
        for record in read_jsonl(path):
            key=record['document_id']
            if key in records: raise ValueError('Duplicate document_id: '+key)
            document_row(record,split,root)
            records[key]=record
    return records


def components(records):
    parent={key:key for key in records}
    def find(key):
        while parent[key]!=key:
            parent[key]=parent[parent[key]];key=parent[key]
        return key
    seen={}
    for key,record in sorted(records.items()):
        for identity in ('source:'+record['source_sha256'].lower(),'pages:'+images_digest(record['images'])):
            if identity in seen: parent[find(key)]=find(seen[identity])
            seen[identity]=key
    groups=defaultdict(list)
    for key in sorted(records): groups[find(key)].append(key)
    return list(groups.values())


def assign(records,templates,seed=42,protected=()):
    """Keep duplicate invoices together; cover every observed group/page-count in train."""
    strata=defaultdict(list);protected=set(protected)
    for unit in components(records):
        labels={templates[key]['template_id'] for key in unit}
        counts={len(records[key]['images']) for key in unit}
        if len(labels)!=1 or not next(iter(labels)) or len(counts)!=1:
            raise ValueError('Duplicate content has conflicting template IDs or page counts')
        strata[(next(iter(labels)),next(iter(counts)))].append(unit)
    assignment={};summary={}
    for (template,count),units in sorted(strata.items()):
        def priority(unit):
            digest=hashlib.sha256(f'{seed}:{template}:{count}:{",".join(unit)}'.encode()).hexdigest()
            return (not bool(set(unit)&protected),not any(records[k]['split']=='train' for k in unit),digest)
        units=sorted(units,key=priority)
        desired=1 if len(units)==1 else len(units)-max(1,round(len(units)*.3))
        train_count=max(desired,sum(bool(set(unit)&protected) for unit in units))
        for index,unit in enumerate(units):
            assignment.update(dict.fromkeys(unit,'train' if index<train_count else 'test'))
        summary[f'{template}/{count}_pages']={'template_id':template,'page_count':count,
            'independent_invoices':len(units),'train_documents':sum(len(u) for u in units[:train_count]),
            'independent_test_documents':sum(len(u) for u in units[train_count:]),
            'needs_leaked_smoke_test':train_count==len(units)}
    return assignment,summary


def memberships(rows):
    """Canonical labels have one split; test membership may reuse a train invoice explicitly."""
    rows=list(rows);train=[r for r in rows if r['split']=='train']
    tests=[dict(r,overlaps_train=False,evaluation_type='independent_test',reason=None)
           for r in rows if r['split']=='test']
    strata=defaultdict(list)
    for row in rows: strata[(row['template_id'],int(row['page_count']))].append(row)
    for _,group in sorted(strata.items()):
        if not any(row['split']=='test' for row in group):
            chosen=min(group,key=lambda row:row['document_id'])
            tests.append(dict(chosen,overlaps_train=True,evaluation_type='leaked_smoke_test',
                              reason='No independent test invoice for this group/page count'))
    return {'train':[dict(row,overlaps_train=True,evaluation_type='support',reason=None) for row in train],
            'test':sorted(tests,key=lambda row:(row['overlaps_train'],row['template_id'],row['document_id']))}


def build_plan(root,seed=42):
    root=Path(root).resolve();records=load_records(root)
    templates=read_existing(root/'data/manifest.csv')
    if not records or set(records)!=set(templates): raise ValueError('Manifest must match annotations')
    for key,record in records.items():
        actual=document_row(record,record['split'],root)
        if any(actual[k]!=templates[key][k] for k in ('split','first_page','page_count','images_sha256')):
            raise ValueError('Manifest is stale: '+key)
    protected=set();mapping=root/'data/registry/mapping.json'
    if mapping.is_file():
        protected.update(row['document_id'] for row in json.loads(mapping.read_text(encoding='utf-8-sig')))
    for path in (root/'registry').glob('*/config.json'):
        protected.update(entry['reference']['document_id'] for entry in json.loads(path.read_text(encoding='utf-8'))['references'])
    # A deterministic support for rare strata newly migrated out of reference.
    strata=defaultdict(list)
    for key,record in records.items(): strata[(templates[key]['template_id'],len(record['images']))].append(key)
    for keys in strata.values():
        if not any(records[k]['split']=='train' or k in protected for k in keys): protected.add(min(keys))
    assignment,strata=assign(records,templates,seed,protected)
    updated={key:dict(copy.deepcopy(record),split=assignment[key]) for key,record in records.items()}
    rows=[dict(templates[key],split=assignment[key]) for key in sorted(records)]
    selected=memberships(rows)
    summary={'strategy':'train/test by template and page count; whole duplicate-content units',
             'seed':seed,'total_files':len(rows),'splits':dict(Counter(assignment.values())),
             'test_cases':len(selected['test']),
             'independent_test_cases':sum(not r['overlaps_train'] for r in selected['test']),
             'leaked_smoke_cases':sum(r['overlaps_train'] for r in selected['test']),'strata':strata}
    texts={}
    for split in SPLITS:
        labels=[updated[key] for key in sorted(updated) if assignment[key]==split]
        texts[f'data/annotations/{split}.jsonl']=''.join(dumps_exact(r)+'\n' for r in labels)
        texts[f'data/reviewed/{split}.jsonl']=''.join(dumps_exact(r)+'\n' for r in reviewed_records(labels))
        texts[f'data/splits/{split}.jsonl']=''.join(dumps_exact(r)+'\n' for r in selected[split])
    texts['data/manifest.csv']=csv_text(rows,COLUMNS)
    texts['viewers/dataset.html']=render_text(rows)
    texts['data/split_summary.json']=json.dumps(summary,indent=2)+'\n'
    def revise(ref):
        key=ref['document_id']
        if key not in assignment or assignment[key]!='train': raise ValueError('Registry reference must belong to train')
        return dict(ref,split='train')
    for relative in ('data/registry/mapping.json','data/registry/exports/annotations.json'):
        path=root/relative
        if path.is_file():
            values=json.loads(path.read_text(encoding='utf-8-sig'))
            values=[dict(v,data=revise(v['data'])) if 'data' in v else revise(v) for v in values]
            texts[relative]=json.dumps(values,ensure_ascii=False,indent=2)+'\n'
    for path in (root/'registry').glob('*/config.json'):
        value=json.loads(path.read_text(encoding='utf-8'))
        for entry in value['references']: entry['reference']=revise(entry['reference'])
        texts[path.relative_to(root).as_posix()]=json.dumps(value,ensure_ascii=False,indent=2)+'\n'
    inputs=[root/'data/manifest.csv',*sorted((root/'data/annotations').glob('*.jsonl'))]
    deletions={p.relative_to(root).as_posix():file_sha256(p) for name in ('valid','reference')
               for folder in ('annotations','reviewed') if (p:=root/f'data/{folder}/{name}.jsonl').is_file()}
    return {'seed':seed,'summary':summary,'files':[],
            'inputs':{p.relative_to(root).as_posix():file_sha256(p) for p in inputs},'delete_after':deletions,
            'metadata':{name:{'before':file_sha256(root/name) if (root/name).is_file() else None,'text':text}
                        for name,text in texts.items()}}


def apply_plan(root,plan,*,resume=False):
    root=Path(root).resolve();pending=safe_path(root,PENDING)
    if not resume:
        for relative,sha in plan['inputs'].items():
            path=safe_path(root,relative)
            if not path.is_file() or file_sha256(path)!=sha: raise ValueError('Input changed since planning: '+relative)
    elif not pending.is_file(): raise ValueError('No pending transaction')
    for relative,item in plan['metadata'].items():
        if not (relative.startswith('data/') or relative.startswith('registry/') and relative.endswith('/config.json')
                or relative=='viewers/dataset.html'):
            raise ValueError('Unexpected metadata target')
        path=safe_path(root,relative);actual=file_sha256(path) if path.is_file() else None
        allowed={item['before']}
        if resume: allowed.add(text_hash(item['text']))
        if actual not in allowed: raise ValueError('Metadata changed before applying: '+relative)
    for relative,sha in plan.get('delete_after',{}).items():
        path=safe_path(root,relative)
        if path.exists() and file_sha256(path)!=sha: raise ValueError('Old label file changed: '+relative)
    if not resume: write_json(pending,plan)
    for relative,item in plan['metadata'].items(): _write_atomic(safe_path(root,relative),item['text'])
    for relative in plan.get('delete_after',{}): safe_path(root,relative).unlink(missing_ok=True)
    pending.unlink()
    from invoice_ocr.viewers import refresh_index
    refresh_index(root)


def main(argv=None):
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root',type=Path,default=ROOT)
    parser.add_argument('--seed',type=int,default=42)
    parser.add_argument('--apply',action='store_true')
    args=parser.parse_args(argv);root=args.root.resolve()
    with Store(root/'data').disk_lock():
        pending=safe_path(root,PENDING);resume=pending.exists()
        if resume:
            if not args.apply: raise ValueError('Interrupted split exists; use --apply to resume')
            from invoice_ocr.storage.files import loads_exact
            plan=loads_exact(pending.read_text(encoding='utf-8'))
        else: plan=build_plan(root,args.seed)
        print(json.dumps(plan['summary'],indent=2),flush=True)
        if args.apply: apply_plan(root,plan,resume=resume)
        else: print('Plan only; add --apply. No images will move.')


if __name__=='__main__': main()
