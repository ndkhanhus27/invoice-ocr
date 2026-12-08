"""Validate and synchronize only the five-group dataset. Default: local check, no network."""
import argparse
from collections import Counter
import json
from pathlib import Path

from invoice_ocr.config import ROOT
from invoice_ocr.dataset import SPLITS
from invoice_ocr.registry.store import load_references
from invoice_ocr.storage.files import file_sha256, read_jsonl, write_json
from invoice_ocr.labeling.export import reviewed_records
from . import GROUPS
from .prepare import read_existing, document_row


def inventory(root):
    root=Path(root).resolve()
    rows=read_existing(root/'data/manifest.csv')
    if {r['template_id'] for r in rows.values()}!=set(GROUPS):
        raise ValueError('Active manifest must contain exactly the five demo groups')
    files={'data/manifest.csv'}
    records={}
    for split in SPLITS:
        relative=f'data/annotations/{split}.jsonl'
        labels=read_jsonl(root/relative)
        files.add(relative)
        reviewed=f'data/reviewed/{split}.jsonl'
        if read_jsonl(root/reviewed)!=reviewed_records(labels):
            raise ValueError('Reviewed export is stale: '+reviewed)
        files.add(reviewed)
        for record in labels:
            key=record['document_id']
            if key in records or key not in rows:
                raise ValueError('Duplicate or unlisted annotation: '+key)
            actual=document_row(record,split,root)
            if any(actual[k]!=rows[key][k] for k in ('split','first_page','page_count','images_sha256')):
                raise ValueError('Manifest disagrees with annotation: '+key)
            if record.get('images_sha256') not in (None,actual['images_sha256']):
                raise ValueError('Stale annotation image digest: '+key)
            source=record['source']
            expected=f'data/raw/{key}'+Path(source).suffix.lower()
            if source!=expected or file_sha256(root/source)!=record['source_sha256']:
                raise ValueError('Original source identity changed: '+key)
            files.add(source)
            files.update(image['file'] for image in record['images'])
            records[key]=record
    if set(records)!=set(rows):
        raise ValueError('Manifest contains documents missing from annotations')
    from .split import memberships,components
    expected_memberships=memberships(rows.values())
    for split in SPLITS:
        relative=f'data/splits/{split}.jsonl'
        if read_jsonl(root/relative)!=expected_memberships[split]:
            raise ValueError('Split membership/leakage flags are stale: '+relative)
        files.add(relative)
    for unit in components(records):
        if len({rows[key]['split'] for key in unit})!=1:
            raise ValueError('Duplicate content crosses canonical train/test')
    files.add('data/split_summary.json')
    expected_images={name for name in files if name.startswith('data/documents/')}
    actual_images={p.relative_to(root).as_posix() for p in (root/'data/documents').rglob('*') if p.is_file()}
    if expected_images!=actual_images:
        raise ValueError('Image folder contains missing or unlisted files')
    registered=[]
    for path in sorted((root/'registry').glob('*/config.json')):
        template=path.parent.name
        if template not in GROUPS: raise ValueError('Unexpected registry group: '+template)
        files.add(path.relative_to(root).as_posix())
        for entry,image in load_references(root/'registry',template):
            ref=entry['reference']; key=ref['document_id']
            if key not in rows or rows[key]['template_id']!=template or rows[key]['split'] != 'train':
                raise ValueError('Registry must use matching train support')
            number=int(ref['page_number'])
            expected=f'data/documents/{key}/page_{number:03}.jpg'
            if (ref['split']!=rows[key]['split'] or ref['source_image']!=expected
                    or int(ref['page_count'])!=len(records[key]['images'])
                    or not 1<=number<=len(records[key]['images'])
                    or file_sha256(root/expected)!=ref['image_sha256']):
                raise ValueError('Stale registry source: '+key)
            files.add(image.relative_to(root).as_posix())
            registered.append((template,ref['reference_page_role']))
    # Upload only normalized annotations and mapping, never old raw exports,
    # LS upload copies, embedded HTML, caches, temporary plans or model outputs.
    for name in ('mapping.json','exports/annotations.json'):
        path=root/'data/registry'/name
        if path.is_file():
            if path.suffix=='.json':
                entries=json.loads(path.read_text(encoding='utf-8-sig'))
                for item in entries:
                    ref=item.get('data',item)
                    key=ref['document_id']
                    if key not in rows or ref['template_id']!=rows[key]['template_id'] or rows[key]['split'] != 'train':
                        raise ValueError('Annotation export/mapping outside demo support set')
                    number=int(ref.get('page_number',1))
                    expected=f'data/documents/{key}/page_{number:03}.jpg'
                    if ref['source_image']!=expected or file_sha256(root/expected)!=ref['image_sha256']:
                        raise ValueError('Stale annotation export/mapping source')
            files.add(path.relative_to(root).as_posix())
    demo_cases=0
    if (root/'demo').exists():
        from .demo import validate
        demo_files,demo_manifest=validate(root)
        files.update(demo_files);demo_cases=len(demo_manifest['cases'])
    summary={'groups':list(GROUPS),'documents':len(rows),'demo_cases':demo_cases,
             'pages':len(expected_images),'splits':dict(Counter(r['split'] for r in rows.values())),
             'registry_reference_pages':len(registered),'upload_files':len(files),
             'test_cases':len(expected_memberships['test']),
             'independent_test_cases':sum(not r['overlaps_train'] for r in expected_memberships['test']),
             'leaked_smoke_cases':sum(r['overlaps_train'] for r in expected_memberships['test'])}
    return sorted(files),summary


def plan_sync(local, remote):
    """Only these namespaces are owned by this dataset; preserve repo metadata."""
    managed=('data/','registry/','groundtruth/','data_split/','demo/')
    return {'upload':sorted(local),
            'delete':sorted(name for name in remote if name.startswith(managed) and name not in local)}


def main(argv=None):
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root',type=Path,default=ROOT)
    parser.add_argument('--repo',help='Resolve remote state and preview the upload/deletion plan')
    parser.add_argument('--revision',default='main')
    parser.add_argument('--apply',action='store_true',help='Commit the reviewed plan to HF; removes obsolete managed data')
    parser.add_argument('--plan-output',type=Path,default=ROOT/'outputs/hf-sync-plan.json')
    args=parser.parse_args(argv)
    if args.apply and not args.repo: parser.error('--apply requires --repo')
    files,summary=inventory(args.root)
    print(json.dumps(summary,indent=2),flush=True)
    if not args.repo:
        print('Local validation OK. No network access or upload.')
        return
    from huggingface_hub import HfApi, CommitOperationAdd, CommitOperationDelete
    api=HfApi()  # HF_TOKEN or the local hf auth login; never print credentials.
    sha=api.repo_info(args.repo,repo_type='dataset',revision=args.revision).sha
    remote=api.list_repo_files(args.repo,repo_type='dataset',revision=sha)
    plan={'repo':args.repo,'parent_commit':sha,**plan_sync(files,remote),'summary':summary}
    write_json(args.plan_output,plan)
    print(f"Upload: {len(plan['upload'])}; delete obsolete: {len(plan['delete'])}; plan: {args.plan_output}",flush=True)
    if not args.apply:
        print('Preview only. Inspect the plan, then add --apply to synchronize.')
        return
    operations=[CommitOperationAdd(path_in_repo=name,path_or_fileobj=str(args.root/name)) for name in files]
    operations += [CommitOperationDelete(path_in_repo=name) for name in plan['delete']]
    result=api.create_commit(args.repo,repo_type='dataset',revision=args.revision,parent_commit=sha,
        operations=operations,commit_message='Normalize five-group invoice demo dataset')
    print('Dataset commit: '+result.oid,flush=True)


if __name__=='__main__': main()
