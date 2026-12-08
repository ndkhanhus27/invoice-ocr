"""GPU-cloud demo: first-page retrieval -> registry -> OCR-localized crops -> VLM."""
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

from PIL import Image
from invoice_ocr.config import ROOT
from invoice_ocr.extraction.vlm import TransformersBackend
from invoice_ocr.storage.files import write_json
from invoice_ocr.retrieval.embed import MODEL
from invoice_ocr.extraction.pipeline import process
from invoice_ocr.retrieval.search import retrieve
from invoice_ocr.registry.store import load_references
from invoice_ocr.extraction.ocr import PaddleWords
from invoice_ocr.extraction.preprocessing import normalize_page
from invoice_ocr.viewers import write_page


def prepare_cloud(root, dataset, revision, token, document, registry_path, *, allow_leakage=False):
    from huggingface_hub import HfApi, hf_hub_download, snapshot_download
    sha=HfApi(token=token).repo_info(dataset,repo_type='dataset',revision=revision).sha
    manifest=Path(hf_hub_download(dataset,'data/manifest.csv',repo_type='dataset',revision=sha,token=token))
    with manifest.open(encoding='utf-8-sig',newline='') as stream:
        rows=list(csv.DictReader(stream))
    selected=[]
    gallery=[r for r in rows if r['split']=='train']
    if document is None:
        query={'document_id':None,'page_count':0,'template_id':None,
               'evaluation_type':'external_upload_unscored','overlaps_train':None}
    else:
        cases_path=Path(hf_hub_download(dataset,'data/splits/test.jsonl',repo_type='dataset',revision=sha,token=token))
        from invoice_ocr.storage.files import read_jsonl
        cases=read_jsonl(cases_path)
        selected=[r for r in rows if r['document_id']==document]
        membership=[r for r in cases if r['document_id']==document]
        if len(selected)!=1 or len(membership)!=1:
            raise ValueError('Choose one document listed in data/splits/test.jsonl')
        query=dict(selected[0],evaluation_type=membership[0]['evaluation_type'],overlaps_train=membership[0]['overlaps_train'])
        overlaps=document in {r['document_id'] for r in gallery}
        if overlaps!=query['overlaps_train'] or overlaps!=(query['evaluation_type']=='leaked_smoke_test'):
            raise ValueError('Incorrect leakage metadata; rebuild dataset split')
        if overlaps and not allow_leakage:
            raise ValueError('This query overlaps train. Set ALLOW_LEAKAGE=True / --allow-leakage explicitly.')
        if overlaps:
            print('LEAKED SMOKE TEST: query already belongs to train; not independent accuracy.',flush=True)
    for row in gallery + selected:
        doc=row['document_id']
        if not doc or any(c not in '0123456789abcdef' for c in doc):
            raise ValueError('Invalid document ID')
        if row['first_page'] != f'data/documents/{doc}/page_001.jpg':
            raise ValueError('Invalid first-page path')
    if not gallery or len({r['document_id'] for r in gallery}) != len(gallery):
        raise ValueError('Empty or duplicate gallery')
    if registry_path != 'registry' or any(p in ('..','') for p in registry_path.split('/')) or '\\' in registry_path:
        raise ValueError('Invalid registry path')
    allowed=['data/manifest.csv']+[r['first_page'] for r in gallery]
    if document is not None:
        allowed += ['data/splits/test.jsonl']
        allowed += [f'data/documents/{document}/page_{i:03}.jpg' for i in range(1,int(query['page_count'])+1)]
    allowed += [registry_path+'/**']
    print(f'HF dataset commit: {sha}; downloading train first pages + selected test case + registry',flush=True)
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
            if len(matches)!=1 or matches[0]['split'] != 'train' or matches[0]['template_id']!=path.parent.name:
                raise ValueError('Registry support identity must match train manifest')
            row=matches[0]
            number=int(ref.get('page_number',1))
            expected=f'data/documents/{row["document_id"]}/page_{number:03}.jpg'
            if ref['source_image']!=expected or not 1<=number<=int(row['page_count']):
                raise ValueError('Registry reference path/page mismatch')
            if not source.is_relative_to((root/'data/documents').resolve()):
                raise ValueError('Registry reference outside support split')
            sources.append((ref,source))
    # Multi-page support references include pages other than gallery page_001.
    snapshot_download(dataset,repo_type='dataset',revision=sha,token=token,
                      allow_patterns=sorted({ref['source_image'] for ref,_ in sources}),local_dir=str(root))
    for ref,source in sources:
        if hashlib.sha256(source.read_bytes()).hexdigest()!=ref['image_sha256']:
            raise ValueError('Registry reference hash mismatch')
    return gallery,query,registry,sha


def main(argv=None):
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--dataset',default='ndkhanhus27/invoice-ocr-data')
    parser.add_argument('--dataset-ref',default='main')
    parser.add_argument('--registry-path',default='registry')
    parser.add_argument('--ocr-recognizer',choices=['en_PP-OCRv5_mobile_rec','latin_PP-OCRv5_mobile_rec'],default='en_PP-OCRv5_mobile_rec')
    parser.add_argument('--ocr-cache',type=Path)
    parser.add_argument('--compare-full-page',action='store_true',help='Extra VLM call for an independent full-page baseline')
    parser.add_argument('--no-preprocess',action='store_true',help='Disable geometry and orientation correction for comparison')
    parser.add_argument('--max-roi-images',type=int,choices=range(1,11),default=10)
    source=parser.add_mutually_exclusive_group()
    source.add_argument('--document',help='Dataset test invoice ID')
    source.add_argument('--images',type=Path,nargs='+',help='Ordered pages of ONE uploaded invoice')
    parser.add_argument('--allow-leakage',action='store_true',help='Allow explicitly flagged train-overlapping smoke cases')
    parser.add_argument('--model',default='Qwen/Qwen2.5-VL-3B-Instruct')
    parser.add_argument('--model-revision',default='main')
    parser.add_argument('--vit-revision',default='main')
    parser.add_argument('--threshold',type=float)
    parser.add_argument('--margin',type=float)
    parser.add_argument('--max-new-tokens',type=int,default=4096)
    parser.add_argument('--code-commit',default='unknown')
    parser.add_argument('--output',type=Path,required=True)
    args=parser.parse_args(argv)
    from .upload import validate_images
    uploaded=validate_images(args.images) if args.images else None
    document=None if uploaded else args.document or '393a848aae1172870702'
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
        gallery,query,registry,data_sha=prepare_cloud(output/'dataset',args.dataset,args.dataset_ref,token,document,args.registry_path,allow_leakage=args.allow_leakage)
        if uploaded:
            query['page_count']=len(uploaded)
            query['document_id']='upload-'+output.name
        sources=uploaded or [output/'dataset'/f'data/documents/{document}/page_{i:03}.jpg'
                             for i in range(1,int(query['page_count'])+1)]
        inputs=result_folder/'input';inputs.mkdir()
        original_folder=result_folder/'original';original_folder.mkdir()
        ocr=PaddleWords(args.ocr_cache or output.parent/'ocr-cache',recognizer=args.ocr_recognizer)
        input_manifest=[]
        preprocessing=[]
        for i,path in enumerate(sources,1):
            with Image.open(path) as image:
                image.save(original_folder/f'page_{i:03}.png')
                print(f'Preprocessing page {i}: boundary, perspective, skew, orientation',flush=True)
                frame,geometry=normalize_page(image,enabled=not args.no_preprocess,ocr=ocr)
            pages.append(frame)
            frame.save(inputs/f'page_{i:03}.png')
            input_manifest.append({'page':i,'source_name':path.name,'source_sha256':hashlib.sha256(path.read_bytes()).hexdigest(),
                                   'image':f'input/page_{i:03}.png','size':list(frame.size)})
            preprocessing.append({'page':i,'original':f'original/page_{i:03}.png',
                                  'processed':f'input/page_{i:03}.png',**geometry})
            write_json(result_folder/'preprocessing.json',preprocessing)
        write_json(result_folder/'input_manifest.json',{'document_id':query.get('document_id',document),
            'input_mode':'upload' if uploaded else 'dataset',
            'self_reference_smoke_test':query['overlaps_train'],
            'evaluation_type':query['evaluation_type'],'overlaps_train':query['overlaps_train'],'pages':input_manifest})
        report_step('input')
        report_step('preprocessing')
        # Import/engine failures must not silently turn a registry demo into a
        # full-page-only run. Read one actual page before spending time on ViT/VLM.
        print('OCR preflight: initializing and reading the real first page',flush=True)
        try:
            words=ocr.read(pages[0])
        except Exception as error:
            raise RuntimeError('OCR preflight failed; registry extraction was NOT run. '
                'Restart cloud session and rerun dependency installation. '+repr(error)) from error
        write_json(result_folder/'ocr_preflight.json',{'words':len(words),'engine':ocr.provenance})
        print('ViT: building gallery and retrieving first page',flush=True)
        ranking=retrieve(output/'dataset',gallery,inputs/'page_001.png',
                         revision=vit_sha,threshold=args.threshold,margin=args.margin)
        image_warnings=sorted({warning for page in preprocessing for warning in page['warnings']})
        if image_warnings:
            ranking['accepted_before_image_check']=ranking['accepted']
            ranking['accepted']=False
            ranking['image_quality_gate']=image_warnings
            print('Image quality/orientation uncertain: bypass registry; full-page VLM needs review.',flush=True)
        print('Top templates: '+json.dumps(ranking['ranking']),flush=True)
        write_json(result_folder/'retrieval.json',ranking)
        report_step('retrieval')
        backend=TransformersBackend(SimpleNamespace(model=args.model,revision=model_sha,offline=False,
            device='cuda:0',weights_format='fp16',max_input_tokens=14000,
            max_new_tokens=args.max_new_tokens,max_pixels=1024*28*28,structured_output=True))
        backend.check_model()
        prompt=(ROOT/'prompts/invoice.txt').read_text(encoding='utf-8')
        invoice,trace=process(pages,ranking,registry,backend,prompt,result_folder,ocr=ocr,max_roi_images=args.max_roi_images,on_step=report_step)
        if args.compare_full_page:
            print('Comparison: independent full-page VLM (no registry values in prompt)',flush=True)
            baseline_folder=result_folder/'full_page_baseline'
            baseline,baseline_trace=process(pages,{'accepted':False,'ranking':[]},registry,backend,prompt,baseline_folder)
            write_json(baseline_folder/'result.json',baseline)
            write_json(baseline_folder/'trace.json',baseline_trace)
        trace.update(code_commit=args.code_commit,dataset_commit=data_sha,model=args.model,model_commit=model_sha,
                     document_id=query.get('document_id',document),ground_truth_template=query['template_id'],
                     timestamp=datetime.now(timezone.utc).isoformat())
        trace['evaluation_mode']=query['evaluation_type']
        trace['overlaps_train']=query['overlaps_train']
        trace['preprocessing']=preprocessing
        if any(page['review_required'] for page in preprocessing):
            trace['review_required']=True
        trace['status']='needs_review' if trace['review_required'] else 'ok'
        write_json(result_folder/'result.json',invoice); write_json(result_folder/'trace.json',trace)
        report_step('final')
        body=['<!doctype html><meta charset="utf-8"><title>Registry demo</title><h1>Registry + VLM demo</h1>',
              '<p>Status: <b>'+html.escape(trace['status'])+'</b>. Model output must be reviewed for content accuracy.</p>',
              '<h2>Result</h2><pre>'+html.escape((result_folder/'result.json').read_text(encoding='utf-8'))+'</pre>',
              '<h2>Trace</h2><pre>'+html.escape((result_folder/'trace.json').read_text(encoding='utf-8'))+'</pre>']
        import base64
        for page in preprocessing:
            body.append('<h2>Page '+str(page['page'])+' preprocessing</h2><pre>'+
                        html.escape(json.dumps(page,ensure_ascii=False,indent=2))+'</pre>')
            for key in ('original','processed'):
                body.append('<h3>'+key+'</h3><img style="max-width:45%" src="data:image/png;base64,'+
                            base64.b64encode((result_folder/page[key]).read_bytes()).decode()+'">')
        for crop in sorted((result_folder/'crops').glob('*.png')):
            body.append('<h3>'+html.escape(crop.stem)+'</h3><img style="max-width:95%" src="data:image/png;base64,'+base64.b64encode(crop.read_bytes()).decode()+'">')
        for image in sorted(result_folder.glob('localization_page_*.jpg')):
            body.append('<h3>'+html.escape(image.stem)+'</h3><p>Orange: proposal; blue: common OCR word; green: final crop.</p><img style="max-width:95%" src="data:image/jpeg;base64,'+base64.b64encode(image.read_bytes()).decode()+'">')
        preview=write_page(result_folder,'demo','\n'.join(body))
        print('Status: '+trace['status']+'; unresolved fields: '+', '.join(trace['unresolved_fields']),flush=True)
        print('Completed: '+str(preview),flush=True)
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
