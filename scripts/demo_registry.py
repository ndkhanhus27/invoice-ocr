"""GPU-cloud demo: train gallery -> registry -> aligned crops -> VLM -> artifacts."""
import argparse
import csv
from datetime import datetime, timezone
import hashlib
import html
import json
from pathlib import Path
import shutil
import sys
from types import SimpleNamespace

from PIL import Image, ImageOps
from invoice_ocr.extraction.backends.transformers import TransformersBackend
from invoice_ocr.storage.files import write_json
from invoice_ocr.templates.embed import MODEL
from invoice_ocr.templates.pipeline import process
from invoice_ocr.templates.retrieval import retrieve


def prepare_cloud(root, dataset, revision, token, document, registry_path):
    from huggingface_hub import HfApi, hf_hub_download, snapshot_download
    sha=HfApi(token=token).repo_info(dataset,repo_type='dataset',revision=revision).sha
    manifest=Path(hf_hub_download(dataset,'groundtruth/templates.csv',repo_type='dataset',revision=sha,token=token))
    rows=list(csv.DictReader(manifest.open(encoding='utf-8-sig')))
    selected=[r for r in rows if r['document_id']==document and r['split']=='valid']
    if len(selected)!=1:
        raise ValueError('Choose exactly one valid document ID from templates.csv')
    query=selected[0]
    gallery=[r for r in rows if r['split']=='train']
    for row in gallery + selected:
        doc=row['document_id']
        if not doc or any(c not in '0123456789abcdef' for c in doc):
            raise ValueError('Invalid document ID')
        if row['first_page'] != f'data/{row["split"]}/{doc}/page_001.jpg':
            raise ValueError('Invalid first-page path')
    if not gallery or len({r['document_id'] for r in gallery}) != len(gallery):
        raise ValueError('Empty or duplicate gallery')
    if not registry_path.startswith('groundtruth/') or any(p in ('..','') for p in registry_path.split('/')) or '\\' in registry_path:
        raise ValueError('Invalid registry path')
    allowed=['groundtruth/templates.csv']+[r['first_page'] for r in gallery]
    allowed += [f'data/valid/{document}/page_{i:03}.jpg' for i in range(1,int(query['page_count'])+1)]
    allowed += [registry_path+'/**']
    print(f'HF dataset commit: {sha}; downloading train first pages + selected valid + registry',flush=True)
    snapshot_download(dataset,repo_type='dataset',revision=sha,token=token,
                      allow_patterns=allowed,local_dir=str(root))
    registry=root/registry_path
    configs=list(registry.glob('*/config.json'))
    if not configs:
        raise ValueError('Registry missing on HF. Upload groundtruth/registry_pilot/registry_v2 first.')
    for path in configs:
        config=json.loads(path.read_text())
        ref=config['reference']
        source=(root/ref['source_image']).resolve()
        if not source.is_relative_to((root/'data/train').resolve()):
            raise ValueError('Registry reference outside train')
        if hashlib.sha256(source.read_bytes()).hexdigest()!=ref['image_sha256']:
            raise ValueError('Registry reference hash mismatch')
    return gallery,query,registry,sha


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--dataset',default='ndkhanhus27/invoice-ocr-data')
    parser.add_argument('--dataset-ref',default='main')
    parser.add_argument('--registry-path',default='groundtruth/registry_pilot/registry_v2')
    parser.add_argument('--document',default='1b6380de21de8040b24c')
    parser.add_argument('--model',default='Qwen/Qwen2.5-VL-3B-Instruct')
    parser.add_argument('--model-revision',default='main')
    parser.add_argument('--vit-revision',default='main')
    parser.add_argument('--threshold',type=float)
    parser.add_argument('--margin',type=float)
    parser.add_argument('--max-new-tokens',type=int,default=4096)
    parser.add_argument('--code-commit',default='unknown')
    parser.add_argument('--output',type=Path,required=True)
    args=parser.parse_args()
    import os
    import torch
    if not torch.cuda.is_available():
        raise RuntimeError('Enable a Kaggle/Colab CUDA GPU; CPU inference is disabled')
    free,total=torch.cuda.mem_get_info(0)
    print(f'GPU: {torch.cuda.get_device_name(0)}, free {free/2**30:.1f}/{total/2**30:.1f} GiB',flush=True)
    if free < 10*2**30:
        raise RuntimeError('Need at least 10 GiB free for default 3B FP16 demo; close other GPU workloads')
    output=args.output.resolve()
    if output.exists():
        raise ValueError('Use a new output directory')
    output.mkdir(parents=True)
    result_folder=output/'results'; result_folder.mkdir()
    pages=[]
    try:
        from huggingface_hub import HfApi
        token=os.environ.get('HF_TOKEN')
        api=HfApi(token=token)
        model_sha=api.model_info(args.model,revision=args.model_revision).sha
        vit_sha=api.model_info(MODEL,revision=args.vit_revision).sha
        gallery,query,registry,data_sha=prepare_cloud(output/'dataset',args.dataset,args.dataset_ref,token,args.document,args.registry_path)
        print('ViT: building gallery and retrieving first page',flush=True)
        ranking=retrieve(output/'dataset',gallery,output/'dataset'/query['first_page'],
                         revision=vit_sha,threshold=args.threshold,margin=args.margin)
        print('Top templates: '+json.dumps(ranking['ranking']),flush=True)
        write_json(result_folder/'retrieval.json',ranking)
        for i in range(1,int(query['page_count'])+1):
            path=output/'dataset'/f'data/valid/{args.document}/page_{i:03}.jpg'
            with Image.open(path) as image:
                frame=ImageOps.exif_transpose(image).convert('RGB')
            pages.append(frame)
        backend=TransformersBackend(SimpleNamespace(model=args.model,revision=model_sha,offline=False,
            device='cuda:0',weights_format='fp16',max_input_tokens=14000,
            max_new_tokens=args.max_new_tokens,max_pixels=1024*28*28))
        backend.check_model()
        prompt=(Path(__file__).resolve().parents[1]/'prompts/invoice.txt').read_text(encoding='utf-8')
        invoice,trace=process(pages,ranking,registry,backend,prompt,result_folder)
        trace.update(code_commit=args.code_commit,dataset_commit=data_sha,model=args.model,model_commit=model_sha,
                     document_id=args.document,ground_truth_template=query['template_id'],
                     timestamp=datetime.now(timezone.utc).isoformat())
        write_json(result_folder/'result.json',invoice); write_json(result_folder/'trace.json',trace)
        body=['<!doctype html><meta charset="utf-8"><title>Registry demo</title><h1>Registry + VLM demo</h1>',
              '<h2>Result</h2><pre>'+html.escape((result_folder/'result.json').read_text(encoding='utf-8'))+'</pre>',
              '<h2>Trace</h2><pre>'+html.escape((result_folder/'trace.json').read_text(encoding='utf-8'))+'</pre>']
        import base64
        for crop in sorted((result_folder/'crops').glob('*.png')):
            body.append('<h3>'+html.escape(crop.stem)+'</h3><img style="max-width:95%" src="data:image/png;base64,'+base64.b64encode(crop.read_bytes()).decode()+'">')
        (result_folder/'review.html').write_text('\n'.join(body),encoding='utf-8')
        print('Completed: '+str(result_folder/'review.html'),flush=True)
    except Exception as error:
        write_json(result_folder/'error.json',{'error':f'{type(error).__name__}: {error}'})
        raise
    finally:
        for page in pages: page.close()
        archive=shutil.make_archive(str(output/'results'),'zip',result_folder)
        print('Results ZIP: '+archive,flush=True)


if __name__=='__main__':
    main()
