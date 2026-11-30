"""Frozen ViT CLS embeddings for first-page template retrieval."""
import argparse
import json
import os
from pathlib import Path, PurePosixPath
import tempfile
import time

from invoice_ocr.config import ROOT
from invoice_ocr.dataset import SPLITS
from invoice_ocr.storage.files import file_sha256, images_digest, read_jsonl
from .prepare import read_existing

MODEL = 'google/vit-base-patch16-224-in21k'


def read_inputs(root, manifest, splits):
    """Verify selected page identities before loading model weights; do not read test by default."""
    root, manifest = Path(root).resolve(), Path(manifest).resolve()
    if not splits or len(set(splits)) != len(splits) or any(s not in SPLITS for s in splits):
        raise ValueError('Select unique dataset splits')
    all_rows = read_existing(manifest)
    rows = []
    for split in splits:
        labels = read_jsonl(manifest.parent/'annotations'/(split+'.jsonl'))
        records = {r['document_id']:r for r in labels}
        if len(records) != len(labels):
            raise ValueError('Duplicate document IDs in annotations')
        selected = [dict(r) for r in all_rows.values() if r['split'] == split]
        if not selected:
            raise ValueError('No invoices in selected split: '+split)
        if set(records) != {r['document_id'] for r in selected}:
            raise ValueError('Manifest and annotations have different document IDs: '+split)
        for row in sorted(selected,key=lambda r:r['document_id']):
            key = row['document_id']
            record = records[key]
            expected = f'data/{split}/{key}/page_001.jpg'
            relative = PurePosixPath(row['first_page'])
            if row['first_page'] != expected or '..' in relative.parts or '\\' in row['first_page']:
                raise ValueError('Invalid first page: '+key)
            path = (root/row['first_page']).resolve()
            if not path.is_relative_to((root/'data').resolve()) or not path.is_file():
                raise ValueError('First page missing or outside data/: '+key)
            images = record.get('images') or []
            if (record.get('split') != split or not images or images[0]['file'] != expected
                    or str(len(images)) != row['page_count']
                    or images_digest(images) != row['images_sha256']):
                raise ValueError('Stale image manifest: '+key)
            sha = file_sha256(path)
            if sha != images[0]['sha256']:
                raise ValueError('First-page content changed: '+key)
            if not row['template_id'].strip():
                raise ValueError('Missing template_id: '+key)
            row.update(first_page_sha256=sha, source_sha256=record['source_sha256'].lower())
            rows.append(row)
    return rows


def normalized(vectors):
    import numpy as np
    vectors = np.asarray(vectors,dtype=np.float32)
    if vectors.ndim != 2 or not vectors.shape[0] or not vectors.shape[1] or not np.isfinite(vectors).all():
        raise ValueError('Embeddings must be a nonempty finite matrix')
    norms = np.linalg.norm(vectors,axis=1,keepdims=True)
    if not np.isfinite(norms).all() or (norms <= 0).any():
        raise ValueError('Zero-length embedding')
    return vectors/norms


def save_embeddings(path, rows, vectors, metadata):
    """One atomic artifact contains vectors, ordered rows and their provenance."""
    import numpy as np
    vectors = normalized(vectors)
    if len(rows) != len(vectors) or len({r['document_id'] for r in rows}) != len(rows):
        raise ValueError('Embedding rows must have unique document IDs and matching vector count')
    path = Path(path)
    path.parent.mkdir(parents=True,exist_ok=True)
    temporary = None
    try:
        with tempfile.NamedTemporaryFile(dir=path.parent,suffix='.npz.tmp',delete=False) as stream:
            temporary = Path(stream.name)
            np.savez_compressed(stream, embeddings=vectors,
                rows=np.array(json.dumps(rows,ensure_ascii=False)),
                metadata=np.array(json.dumps(metadata,ensure_ascii=False)))
        temporary.replace(path)
    finally:
        if temporary is not None:
            temporary.unlink(missing_ok=True)


def load_embeddings(path):
    import numpy as np
    with np.load(path,allow_pickle=False) as bundle:
        vectors = normalized(bundle['embeddings'])
        rows = json.loads(str(bundle['rows'].item()))
        metadata = json.loads(str(bundle['metadata'].item()))
    if len(rows) != len(vectors) or len({r['document_id'] for r in rows}) != len(rows):
        raise ValueError('Invalid embedding row identities')
    if metadata.get('format') != 'vit-baseline-v1' or metadata.get('status') != 'complete':
        raise ValueError('Expected a complete ViT baseline artifact')
    return rows, vectors, metadata


def create_encoder(model_id, revision, device, size, offline=False):
    """Load a frozen encoder; no classifier, optimizer or training step."""
    import torch
    import transformers
    from transformers import ViTImageProcessor, ViTModel
    if device == 'auto':
        device = 'cuda:0' if torch.cuda.is_available() else 'cpu'
    if device.startswith('cuda') and not torch.cuda.is_available():
        raise ValueError('CUDA is unavailable; select --device cpu')
    torch.manual_seed(0)
    print(f'Loading frozen ViT: {model_id}, device={device}, size={size}',flush=True)
    model = ViTModel.from_pretrained(model_id,revision=revision,local_files_only=offline,
                                     add_pooling_layer=False,use_safetensors=True)
    model.to(device=device,dtype=torch.float32).eval().requires_grad_(False)
    commit = getattr(model.config,'_commit_hash',None)
    processor = ViTImageProcessor.from_pretrained(model_id,revision=commit or revision,
                                                  local_files_only=offline)
    def encode(images):
        inputs = processor(images=images,do_resize=False,return_tensors='pt')
        inputs = {key:value.to(device) for key,value in inputs.items()}
        with torch.inference_mode():
            output = model(**inputs,interpolate_pos_encoding=size != model.config.image_size)
        return output.last_hidden_state[:,0,:].float().cpu().numpy()
    provenance = {'model':model_id,'requested_revision':revision,'model_commit':commit,
        'device':device,'dtype':'float32','image_size':size,'representation':'last_hidden_state[:,0,:]',
        'preprocessing':'EXIF transpose, RGB, white letterbox with bicubic resize; processor normalization',
        'processor':processor.to_dict(),'torch':torch.__version__,'transformers':transformers.__version__,
        'frozen':True,'seed':0}
    return encode, provenance


def letterbox(path, size):
    from PIL import Image, ImageOps
    with Image.open(path) as source:
        if getattr(source,'n_frames',1) != 1:
            raise ValueError('Expected one image per page: '+str(path))
        oriented = ImageOps.exif_transpose(source)
        rgb = oriented.convert('RGB')
        try:
            return ImageOps.pad(rgb,(size,size),method=Image.Resampling.BICUBIC,color='white')
        finally:
            rgb.close()
            if oriented is not source:
                oriented.close()


def embed(root, manifest, output, *, splits=('train','valid'), model=MODEL, revision='main',
          device='auto', image_size=224, batch_size=8, offline=False,
          code_commit=None, dataset_commit=None, encoder_factory=None):
    if batch_size < 1 or image_size not in (224,384):
        raise ValueError('batch_size must be positive; image_size must be 224 or 384')
    root, manifest, output = Path(root).resolve(),Path(manifest).resolve(),Path(output).resolve()
    if output.exists():
        raise ValueError('Output already exists; choose a new --output: '+str(output))
    manifest_hash = file_sha256(manifest)
    rows = read_inputs(root,manifest,splits)
    print(f'Validated {len(rows)} first pages; splits={list(splits)}',flush=True)
    encode, model_info = (encoder_factory or create_encoder)(model,revision,device,image_size,offline)
    import numpy as np
    chunks=[]
    started=time.perf_counter()
    for start in range(0,len(rows),batch_size):
        selected=rows[start:start+batch_size]
        images=[]
        try:
            for row in selected:
                path=root/row['first_page']
                if file_sha256(path) != row['first_page_sha256']:
                    raise ValueError('Image changed while embedding: '+row['document_id'])
                images.append(letterbox(path,image_size))
            values=normalized(encode(images))
            if len(values) != len(selected):
                raise ValueError('Encoder returned an incorrect batch size')
            chunks.append(values)
        finally:
            for image in images:
                image.close()
        print(f'Embedded {min(start+batch_size,len(rows))}/{len(rows)} pages; '
              f'{time.perf_counter()-started:.1f}s',flush=True)
    if file_sha256(manifest) != manifest_hash:
        raise ValueError('Template manifest changed during embedding; output not written')
    vectors=np.concatenate(chunks)
    metadata={'format':'vit-baseline-v1','status':'complete','manifest_sha256':manifest_hash,
        'splits':list(splits),'documents':len(rows),'dimension':int(vectors.shape[1]),
        'code_commit':code_commit,'dataset_commit':dataset_commit,
        'embedding_seconds':time.perf_counter()-started,**model_info}
    save_embeddings(output,rows,vectors,metadata)
    print('Embeddings:',output,flush=True)
    return metadata


def run_notebook(root, output, *, dataset, dataset_ref='main', hf_token,
                 code_commit, device='auto', image_size=224, batch_size=8):
    """Notebook orchestration: only train/valid first pages; workers never receive tokens."""
    import shutil
    import sys
    from huggingface_hub import HfApi, hf_hub_download, snapshot_download
    from invoice_ocr.benchmark.runtime import stream_command
    root, output = Path(root).resolve(),Path(output).resolve()
    if (root/'data').exists() or (root/'groundtruth').exists() or output.exists():
        raise ValueError('Use a fresh notebook run directory to avoid mixing runs')
    print('Resolving private HF dataset commit...',flush=True)
    sha=HfApi(token=hf_token).repo_info(dataset,repo_type='dataset',revision=dataset_ref).sha
    manifest=Path(hf_hub_download(dataset,'groundtruth/templates.csv',repo_type='dataset',revision=sha,token=hf_token))
    selected=[r for r in read_existing(manifest).values() if r['split'] in ('train','valid')]
    if not selected:
        raise ValueError('HF manifest has no train/valid invoices; upload the new dataset split first')
    patterns=['groundtruth/templates.csv','groundtruth/annotations/train.jsonl','groundtruth/annotations/valid.jsonl']
    patterns += [r['first_page'] for r in selected]
    print(f'HF commit: {sha}; downloading {len(selected)} first pages, train/valid only',flush=True)
    snapshot=Path(snapshot_download(dataset,repo_type='dataset',revision=sha,token=hf_token,allow_patterns=patterns))
    # A cached snapshot may already contain test pages from a previous full download.
    # Materialize only the selected first pages, not the complete cache tree.
    for row in selected:
        relative=row['first_page']
        expected=f'data/{row["split"]}/{row["document_id"]}/page_001.jpg'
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
    base=[sys.executable,'-m','invoice_ocr','template']
    try:
        args=base+['embed','--root',str(root),'--output',str(output/'embeddings.npz'),
            '--device',device,'--image-size',str(image_size),'--batch-size',str(batch_size),
            '--code-commit',code_commit,'--dataset-commit',sha]
        if stream_command(args,output/'embed.log',print,cwd=root,env=child_env,emit_interval=0):
            raise RuntimeError('Embedding failed; see embed.log above')
        args=base+['evaluate','--root',str(root),'--manifest',str(root/'groundtruth/templates.csv'),
            '--embeddings',str(output/'embeddings.npz'),'--output',str(output/'valid')]
        if stream_command(args,output/'evaluate.log',print,cwd=root,env=child_env,emit_interval=0):
            raise RuntimeError('Evaluation failed; see evaluate.log above')
    finally:
        archive=Path(shutil.make_archive(str(output), 'zip',root_dir=output))
        print('Result ZIP:',archive,flush=True)
    return archive


def main(argv=None):
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root',type=Path,default=ROOT)
    parser.add_argument('--manifest',type=Path)
    parser.add_argument('--output',type=Path,default=ROOT/'outputs/vit-baseline/embeddings.npz')
    parser.add_argument('--splits',nargs='+',choices=SPLITS,default=['train','valid'])
    parser.add_argument('--model',default=MODEL)
    parser.add_argument('--revision',default='main')
    parser.add_argument('--device',default='auto')
    parser.add_argument('--image-size',type=int,choices=(224,384),default=224)
    parser.add_argument('--batch-size',type=int,default=8)
    parser.add_argument('--offline',action='store_true')
    parser.add_argument('--code-commit')
    parser.add_argument('--dataset-commit')
    args=parser.parse_args(argv)
    embed(args.root,args.manifest or args.root/'groundtruth/templates.csv',args.output,
          splits=args.splits,model=args.model,revision=args.revision,device=args.device,
          image_size=args.image_size,batch_size=args.batch_size,offline=args.offline,
          code_commit=args.code_commit,dataset_commit=args.dataset_commit)


if __name__=='__main__':
    main()
