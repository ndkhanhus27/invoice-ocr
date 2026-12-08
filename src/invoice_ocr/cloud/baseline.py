"""Cloud baseline orchestration: download first pages, stream retrieval and package reports."""
import subprocess


def stream_command(command, log, emit=print, *, cwd=None, env=None, emit_interval=0):
    log.parent.mkdir(parents=True,exist_ok=True)
    with log.open('w',encoding='utf-8') as output:
        process=subprocess.Popen(command,cwd=cwd,env=env,stdout=subprocess.PIPE,
                                 stderr=subprocess.STDOUT,text=True,encoding='utf-8',errors='replace')
        try:
            for line in process.stdout:
                output.write(line);output.flush()
                emit(line.rstrip())
            return process.wait()
        finally:
            process.stdout.close()
            if process.poll() is None:
                process.terminate();process.wait()


import os
from pathlib import Path
from invoice_ocr.dataset.prepare import read_existing

def run_notebook(root, output, *, dataset, dataset_ref='main', hf_token,
                 code_commit, device='auto', image_size=224, batch_size=8, threshold=None, margin=None):
    """Notebook orchestration: only train/test first pages; workers never receive tokens."""
    import shutil
    import sys
    from huggingface_hub import HfApi, hf_hub_download, snapshot_download
    root, output = Path(root).resolve(),Path(output).resolve()
    if (root/'data').exists() or output.exists():
        raise ValueError('Use a fresh notebook run directory to avoid mixing runs')
    print('Resolving private HF dataset commit...',flush=True)
    sha=HfApi(token=hf_token).repo_info(dataset,repo_type='dataset',revision=dataset_ref).sha
    manifest=Path(hf_hub_download(dataset,'data/manifest.csv',repo_type='dataset',revision=sha,token=hf_token))
    selected=[r for r in read_existing(manifest).values() if r['split'] in ('train','test')]
    if not selected:
        raise ValueError('HF manifest has no train/test invoices; upload the new dataset split first')
    patterns=['data/manifest.csv','data/annotations/train.jsonl','data/annotations/test.jsonl']
    patterns += [r['first_page'] for r in selected]
    print(f'HF commit: {sha}; downloading {len(selected)} first pages, train/test only',flush=True)
    snapshot=Path(snapshot_download(dataset,repo_type='dataset',revision=sha,token=hf_token,allow_patterns=patterns))
    # A cached snapshot may already contain test pages from a previous full download.
    # Materialize only the selected first pages, not the complete cache tree.
    for row in selected:
        relative=row['first_page']
        expected=f'data/documents/{row["document_id"]}/page_001.jpg'
        target=(root/relative).resolve()
        if relative != expected or not target.is_relative_to(root/'data'):
            raise ValueError('Invalid first-page path in HF manifest')
        target.parent.mkdir(parents=True,exist_ok=True)
        source=(snapshot/relative).resolve(strict=True)
        try:
            os.link(source,target)
        except OSError:
            shutil.copyfile(source,target)
    for relative in patterns[:3]:
        target=root/relative
        target.parent.mkdir(parents=True,exist_ok=True)
        shutil.copyfile(snapshot/relative,target)
    output.mkdir(parents=True)
    child_env={k:v for k,v in os.environ.items() if k not in
        ('GITHUB_TOKEN','GH_TOKEN','HF_TOKEN','HUGGING_FACE_HUB_TOKEN') and not k.startswith('INVOICE_')}
    child_env.update(PYTHONPATH=str(root/'src'),PYTHONUNBUFFERED='1')
    base=[sys.executable,'-m','invoice_ocr','retrieval']
    try:
        args=base+['embed','--root',str(root),'--output',str(output/'embeddings.npz'),
            '--device',device,'--image-size',str(image_size),'--batch-size',str(batch_size),
            '--code-commit',code_commit,'--dataset-commit',sha]
        if stream_command(args,output/'embed.log',print,cwd=root,env=child_env,emit_interval=0):
            raise RuntimeError('Embedding failed; see embed.log above')
        args=base+['evaluate','--root',str(root),'--manifest',str(root/'data/manifest.csv'),
            '--embeddings',str(output/'embeddings.npz'),'--output',str(output/'test')]
        if threshold is not None: args += ['--threshold',str(threshold)]
        if margin is not None: args += ['--margin',str(margin)]
        if stream_command(args,output/'evaluate.log',print,cwd=root,env=child_env,emit_interval=0):
            raise RuntimeError('Evaluation failed; see evaluate.log above')
    finally:
        archive=Path(shutil.make_archive(str(output), 'zip',root_dir=output))
        print('Result ZIP:',archive,flush=True)
    return archive
