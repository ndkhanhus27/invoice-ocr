"""Read numbered invoice pages from a local or HF demo folder."""
import json
from pathlib import Path
import re

from .upload import validate_images


def read_folder(folder):
    folder=Path(folder).resolve(strict=True)
    metadata={}
    manifest=folder/'manifest.json'
    if manifest.is_file():
        metadata={c['case_id']:c for c in json.loads(manifest.read_text(encoding='utf-8'))['cases']}
    listed={page['file'] for c in metadata.values() for page in c['pages']}
    groups={}
    for path in sorted(folder.iterdir()):
        if path.suffix.lower() not in ('.jpg','.jpeg','.png','.webp','.bmp'):continue
        if listed and path.name not in listed:continue
        match=re.fullmatch(r'(\d{2}_[a-z0-9_]+)_([1-9]\d*)',path.stem)
        if not match:raise ValueError('Use a numbered filename such as 01_als_1.jpg: '+path.name)
        case_id,number=match.group(1),int(match.group(2))
        if number in groups.setdefault(case_id,{}):raise ValueError('Duplicate page number: '+case_id)
        groups[case_id][number]=path
    if not groups:raise ValueError('No demo images found in '+str(folder))
    if metadata:
        if set(metadata)!=set(groups):raise ValueError('Demo manifest/image groups differ')
    cases=[]
    for case_id,pages in sorted(groups.items()):
        if sorted(pages)!=list(range(1,len(pages)+1)):raise ValueError('Missing page number: '+case_id)
        # HF snapshot files may be symlinks to hash-named blobs. Validate the
        # targets, but retain snapshot filenames for manifest/page identity.
        ordered=[pages[i] for i in sorted(pages)]
        validate_images(ordered)
        info=metadata.get(case_id,{})
        if info:
            import hashlib
            if [p.name for p in ordered]!=[p['file'] for p in info['pages']]:
                raise ValueError(f'Manifest page order differs for {case_id}: files={[p.name for p in ordered]}, manifest={[p["file"] for p in info["pages"]]}')
            if any(hashlib.sha256(p.read_bytes()).hexdigest()!=m['sha256'] for p,m in zip(ordered,info['pages'])):
                raise ValueError('Demo image digest mismatch')
        cases.append({'case_id':case_id,'images':ordered,'evaluation_type':info.get('evaluation_type','external_upload_unscored'),
                      'overlaps_train':info.get('overlaps_train'),'variant':info.get('variant','external'),
                      'paired_with':info.get('paired_with')})
    return cases


def download_folder(dataset,revision,token):
    from huggingface_hub import HfApi,snapshot_download
    sha=HfApi(token=token).repo_info(dataset,repo_type='dataset',revision=revision).sha
    root=Path(snapshot_download(dataset,repo_type='dataset',revision=sha,token=token,allow_patterns=['demo/**']))
    folder=root/'demo'
    if not folder.is_dir():raise ValueError('HF demo/ missing. Run dataset demo locally, then dataset hub --apply.')
    return folder,sha
