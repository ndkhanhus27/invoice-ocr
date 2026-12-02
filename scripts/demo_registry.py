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
from invoice_ocr.templates.registry import load_references
from invoice_ocr.templates.ocr import PaddleWords


def prepare_cloud(root, dataset, revision, token, document, registry_path, *, reference_smoke=False):
    from huggingface_hub import HfApi, hf_hub_download, snapshot_download
    sha=HfApi(token=token).repo_info(dataset,repo_type='dataset',revision=revision).sha
    manifest=Path(hf_hub_download(dataset,'groundtruth/templates.csv',repo_type='dataset',revision=sha,token=token))
    with manifest.open(encoding='utf-8-sig',newline='') as stream:
        rows=list(csv.DictReader(stream))
    query_split='reference' if reference_smoke else 'valid'
    selected=[r for r in rows if r['document_id']==document and r['split']==query_split]
    if len(selected)!=1:
        raise ValueError('Choose exactly one '+query_split+' document ID from templates.csv')
    query=selected[0]
    if reference_smoke and int(query['page_count'])!=1:
        raise ValueError('Reference smoke test currently requires a single-page invoice')
    gallery=[r for r in rows if r['split']=='train']
    if reference_smoke:
        gallery += selected
        print('SMOKE TEST: query is also a support reference. No independent accuracy measurement.',flush=True)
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
    allowed += [f'data/{query_split}/{document}/page_{i:03}.jpg' for i in range(1,int(query['page_count'])+1)]
    allowed += [registry_path+'/**']
    print(f'HF dataset commit: {sha}; downloading train first pages + selected valid + registry',flush=True)
    snapshot_download(dataset,repo_type='dataset',revision=sha,token=token,
                      allow_patterns=allowed,local_dir=str(root))
    registry=root/registry_path
    configs=list(registry.glob('*/config.json'))
    if not configs:
        raise ValueError('Registry missing on HF. Upload the folder configured by REGISTRY_PATH first.')
    sources = []
    for path in configs:
        for entry,_ in load_references(registry,path.parent.name):
            ref=entry['reference']
            source=(root/ref['source_image']).resolve()
            matches=[r for r in rows if r['document_id']==ref['document_id']]
            if len(matches)!=1 or matches[0]['split'] not in ('train','reference') or matches[0]['template_id']!=path.parent.name:
                raise ValueError('Registry support identity must match train/reference manifest')
            row=matches[0]
            number=int(ref.get('page_number',1))
            expected=f'data/{row["split"]}/{row["document_id"]}/page_{number:03}.jpg'
            if ref['source_image']!=expected or not 1<=number<=int(row['page_count']):
                raise ValueError('Registry reference path/page mismatch')
            if not source.is_relative_to((root/'data'/row['split']).resolve()):
                raise ValueError('Registry reference outside support split')
            sources.append((ref,source))
    # Multi-page support references include pages other than gallery page_001.
    snapshot_download(dataset,repo_type='dataset',revision=sha,token=token,
                      allow_patterns=sorted({ref['source_image'] for ref,_ in sources}),local_dir=str(root))
    for ref,source in sources:
        if hashlib.sha256(source.read_bytes()).hexdigest()!=ref['image_sha256']:
            raise ValueError('Registry reference hash mismatch')
    if reference_smoke and not any(ref['document_id']==document for ref,_ in sources):
        raise ValueError('Smoke query must be present in the selected registry')
    return gallery,query,registry,sha


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--dataset',default='ndkhanhus27/invoice-ocr-data')
    parser.add_argument('--dataset-ref',default='main')
    parser.add_argument('--registry-path',default='groundtruth/registry_full/registry')
    parser.add_argument('--ocr-recognizer',choices=['en_PP-OCRv5_mobile_rec','latin_PP-OCRv5_mobile_rec'],default='en_PP-OCRv5_mobile_rec')
    parser.add_argument('--ocr-cache',type=Path)
    parser.add_argument('--compare-full-page',action='store_true',help='Extra VLM call for an independent full-page baseline')
    parser.add_argument('--max-roi-images',type=int,choices=range(1,11),default=10)
    parser.add_argument('--document',default='1b6380de21de8040b24c')
    parser.add_argument('--reference-smoke-test',action='store_true',help='Explicit self-reference single-page smoke test; never report as benchmark')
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
    def report_step(step):
        print('INVOICE_STEP::'+json.dumps({'step':step}),flush=True)
    try:
        from huggingface_hub import HfApi
        token=os.environ.get('HF_TOKEN')
        api=HfApi(token=token)
        model_sha=api.model_info(args.model,revision=args.model_revision).sha
        vit_sha=api.model_info(MODEL,revision=args.vit_revision).sha
        gallery,query,registry,data_sha=prepare_cloud(output/'dataset',args.dataset,args.dataset_ref,token,args.document,args.registry_path,reference_smoke=args.reference_smoke_test)
        inputs=result_folder/'input';inputs.mkdir()
        input_manifest=[]
        for i in range(1,int(query['page_count'])+1):
            path=output/'dataset'/f'data/{query["split"]}/{args.document}/page_{i:03}.jpg'
            with Image.open(path) as image:
                frame=ImageOps.exif_transpose(image).convert('RGB')
            pages.append(frame)
            frame.save(inputs/f'page_{i:03}.png')
            input_manifest.append({'page':i,'image':f'input/page_{i:03}.png','size':list(frame.size)})
        write_json(result_folder/'input_manifest.json',{'document_id':args.document,
            'self_reference_smoke_test':args.reference_smoke_test,'pages':input_manifest})
        report_step('input')
        # Import/engine failures must not silently turn a registry demo into a
        # full-page-only run. Read one actual page before spending time on ViT/VLM.
        ocr=PaddleWords(args.ocr_cache or output.parent/'ocr-cache',recognizer=args.ocr_recognizer)
        print('OCR preflight: initializing and reading the real first page',flush=True)
        try:
            words=ocr.read(pages[0])
        except Exception as error:
            raise RuntimeError('OCR preflight failed; registry extraction was NOT run. '
                'Restart cloud session and rerun dependency installation. '+repr(error)) from error
        write_json(result_folder/'ocr_preflight.json',{'words':len(words),'engine':ocr.provenance})
        print('ViT: building gallery and retrieving first page',flush=True)
        ranking=retrieve(output/'dataset',gallery,output/'dataset'/query['first_page'],
                         revision=vit_sha,threshold=args.threshold,margin=args.margin,allow_reference=args.reference_smoke_test)
        print('Top templates: '+json.dumps(ranking['ranking']),flush=True)
        write_json(result_folder/'retrieval.json',ranking)
        report_step('retrieval')
        backend=TransformersBackend(SimpleNamespace(model=args.model,revision=model_sha,offline=False,
            device='cuda:0',weights_format='fp16',max_input_tokens=14000,
            max_new_tokens=args.max_new_tokens,max_pixels=1024*28*28,structured_output=True))
        backend.check_model()
        prompt=(Path(__file__).resolve().parents[1]/'prompts/invoice.txt').read_text(encoding='utf-8')
        invoice,trace=process(pages,ranking,registry,backend,prompt,result_folder,ocr=ocr,max_roi_images=args.max_roi_images,on_step=report_step)
        if args.compare_full_page:
            print('Comparison: independent full-page VLM (no registry values in prompt)',flush=True)
            baseline_folder=result_folder/'full_page_baseline'
            baseline,baseline_trace=process(pages,{'accepted':False,'ranking':[]},registry,backend,prompt,baseline_folder)
            write_json(baseline_folder/'result.json',baseline)
            write_json(baseline_folder/'trace.json',baseline_trace)
        trace.update(code_commit=args.code_commit,dataset_commit=data_sha,model=args.model,model_commit=model_sha,
                     document_id=args.document,ground_truth_template=query['template_id'],
                     timestamp=datetime.now(timezone.utc).isoformat())
        trace['evaluation_mode']='self_reference_smoke_test' if args.reference_smoke_test else 'independent_valid_demo'
        trace['status']='needs_review' if trace['review_required'] else 'ok'
        write_json(result_folder/'result.json',invoice); write_json(result_folder/'trace.json',trace)
        report_step('final')
        body=['<!doctype html><meta charset="utf-8"><title>Registry demo</title><h1>Registry + VLM demo</h1>',
              '<p>Status: <b>'+html.escape(trace['status'])+'</b>. Model output must be reviewed for content accuracy.</p>',
              '<h2>Result</h2><pre>'+html.escape((result_folder/'result.json').read_text(encoding='utf-8'))+'</pre>',
              '<h2>Trace</h2><pre>'+html.escape((result_folder/'trace.json').read_text(encoding='utf-8'))+'</pre>']
        import base64
        for crop in sorted((result_folder/'crops').glob('*.png')):
            body.append('<h3>'+html.escape(crop.stem)+'</h3><img style="max-width:95%" src="data:image/png;base64,'+base64.b64encode(crop.read_bytes()).decode()+'">')
        for image in sorted(result_folder.glob('localization_page_*.jpg')):
            body.append('<h3>'+html.escape(image.stem)+'</h3><p>Orange: proposal; blue: common OCR word; green: final crop.</p><img style="max-width:95%" src="data:image/jpeg;base64,'+base64.b64encode(image.read_bytes()).decode()+'">')
        (result_folder/'review.html').write_text('\n'.join(body),encoding='utf-8')
        print('Status: '+trace['status']+'; unresolved fields: '+', '.join(trace['unresolved_fields']),flush=True)
        print('Completed: '+str(result_folder/'review.html'),flush=True)
    except Exception as error:
        write_json(result_folder/'error.json',{'error':f'{type(error).__name__}: {error}'})
        raise
    finally:
        for page in pages: page.close()
        archive=shutil.make_archive(str(output/'results'),'zip',result_folder)
        print('Results ZIP: '+archive,flush=True)
        report_step('archive')


if __name__=='__main__':
    main()
