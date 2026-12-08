"""Closed-set template retrieval: train gallery, independent test queries."""
import argparse
from collections import Counter
import csv
import html
import io
import json
from pathlib import Path

from invoice_ocr.config import ROOT
from invoice_ocr.storage.files import _write_atomic, file_sha256, write_json
from .embed import load_embeddings, normalized


def retrieve(rows, vectors, split='test', threshold=None, margin=None):
    """Rank unique templates by the mean cosine score of their train references."""
    import numpy as np
    if split != 'test':
        raise ValueError('Query split must be test; leaked smoke cases are evaluated separately')
    if threshold is not None and not -1 <= threshold <= 1:
        raise ValueError('Cosine threshold must be between -1 and 1')
    vectors=normalized(vectors)
    if len(rows) != len(vectors) or len({r['document_id'] for r in rows}) != len(rows):
        raise ValueError('Embedding IDs must be unique and match vector count')
    gallery=[i for i,r in enumerate(rows) if r['split']=='train']
    queries=[i for i,r in enumerate(rows) if r['split']==split]
    if not gallery or not queries:
        raise ValueError('Artifact needs train gallery and '+split+' queries')
    labels=sorted({rows[i]['template_id'] for i in gallery})
    if not labels or any(not rows[i]['template_id'].strip() for i in gallery+queries):
        raise ValueError('Empty template_id')
    unknown={rows[i]['template_id'] for i in queries}-set(labels)
    if unknown:
        raise ValueError('Query templates absent from train gallery: '+', '.join(sorted(unknown)))
    for field in ('images_sha256','source_sha256','first_page_sha256'):
        train_hashes={rows[i][field] for i in gallery if rows[i].get(field)}
        if any(rows[i].get(field) in train_hashes for i in queries):
            raise ValueError('Cross-split duplicate content detected: '+field)
    predictions=[]
    for index in queries:
        similarities=np.clip(vectors[gallery]@vectors[index],-1,1)
        from .search import rank_templates, decide
        ranking=rank_templates([rows[i] for i in gallery],vectors[gallery],vectors[index:index+1])
        top=[r['template_id'] for r in ranking[:5]]
        winner=ranking[0]['template_id'];score=ranking[0]['score']
        reference_id=ranking[0]['document_id']
        reference_page=next(rows[i]['first_page'] for i in gallery if rows[i]['document_id']==reference_id)
        decision=decide(ranking,threshold,margin)
        accepted=decision['accepted']
        row=rows[index]
        predictions.append({'document_id':row['document_id'],'split':split,
            'expected':row['template_id'],'predicted':winner,'score':score,
            'correct':winner==row['template_id'],'accepted':accepted,
            'reference_id':reference_id,'first_page':row['first_page'],'reference_page':reference_page,
            'top5_templates':top,'top5_scores':[r['score'] for r in ranking[:5]],
            'margin':decision['margin'],'aggregation':'mean_cosine','support_count':ranking[0]['support_count'],
            'recall_at_5':row['template_id'] in top})
    total=len(predictions)
    per_template=[]
    for template in sorted({p['expected'] for p in predictions}):
        selected=[p for p in predictions if p['expected']==template]
        per_template.append({'template_id':template,'queries':len(selected),
            'recall_at_1':sum(p['correct'] for p in selected)/len(selected),
            'recall_at_5':sum(p['recall_at_5'] for p in selected)/len(selected)})
    accepted=[p for p in predictions if p['accepted']]
    metrics={'gallery_split':'train','query_split':split,'gallery_documents':len(gallery),
        'query_documents':total,'gallery_templates':len(labels),'ranking':'mean_cosine per template', 'evaluation_type':'independent_test',
        'recall_at_1':sum(p['correct'] for p in predictions)/total,
        'recall_at_5':sum(p['recall_at_5'] for p in predictions)/total,
        'macro_recall_at_1':sum(p['recall_at_1'] for p in per_template)/len(per_template),
        'macro_recall_at_5':sum(p['recall_at_5'] for p in per_template)/len(per_template),
        'effective_k':min(5,len(labels)),'threshold':threshold,'minimum_margin':margin,'accepted':len(accepted),
        'coverage':len(accepted)/total,
        'accepted_accuracy':sum(p['correct'] for p in accepted)/len(accepted) if accepted else None}
    return metrics,predictions,per_template


def csv_output(rows, columns):
    stream=io.StringIO(newline='')
    writer=csv.DictWriter(stream,fieldnames=columns,lineterminator='\n')
    writer.writeheader()
    for row in rows:
        writer.writerow({key:json.dumps(row[key],ensure_ascii=False) if isinstance(row[key],list) else row[key]
                         for key in columns})
    return '\ufeff'+stream.getvalue()


def evaluate(embeddings, output, *, split='test', threshold=None, margin=None, manifest=None, root=None):
    rows,vectors,metadata=load_embeddings(embeddings)
    if manifest is not None and file_sha256(Path(manifest)) != metadata['manifest_sha256']:
        raise ValueError('Manifest changed since embedding; regenerate embeddings')
    output=Path(output).resolve()
    if output.exists() and any(output.iterdir()):
        raise ValueError('Evaluation output is not empty; choose a new --output')
    metrics,predictions,per_template=retrieve(rows,vectors,split,threshold,margin)
    metrics['provenance']={**metadata,'embedding_file_sha256':file_sha256(Path(embeddings))}
    output.mkdir(parents=True,exist_ok=True)
    columns=tuple(predictions[0])
    _write_atomic(output/'predictions.csv',csv_output(predictions,columns))
    _write_atomic(output/'mistakes.csv',csv_output([p for p in predictions if not p['correct']],columns))
    _write_atomic(output/'per_template.csv',csv_output(per_template,tuple(per_template[0])))
    confusion=Counter((p['expected'],p['predicted']) for p in predictions)
    entries=[{'expected':a,'predicted':b,'count':count} for (a,b),count in sorted(confusion.items())]
    _write_atomic(output/'confusion.csv',csv_output(entries,('expected','predicted','count')))
    write_json(output/'metrics.json',metrics)
    # A small offline report for reviewing errors and their nearest train example.
    cards=[]
    root=Path(root or ROOT).resolve()
    previews={}
    for p in sorted(predictions,key=lambda p:(p['correct'],p['document_id'])):
        def preview(field):
            path=(root/p[field]).resolve()
            if not path.is_relative_to((root/'data').resolve()):
                raise ValueError('Report image escapes data/')
            if path not in previews:
                import base64
                from PIL import Image, ImageOps
                with Image.open(path) as source:
                    image=ImageOps.exif_transpose(source).convert('RGB')
                    try:
                        image.thumbnail((640,800))
                        stream=io.BytesIO()
                        image.save(stream,format='JPEG',quality=80)
                        previews[path]='data:image/jpeg;base64,'+base64.b64encode(stream.getvalue()).decode('ascii')
                    finally:
                        image.close()
            return '<img loading="lazy" src="'+previews[path]+'">'
        cards.append('<article><h3>'+html.escape(p['document_id'])+'</h3><p>Expected: '+html.escape(p['expected'])+
            '<br>Predicted: '+html.escape(p['predicted'])+f' · cosine {p["score"]:.4f} · '+
            ('đúng' if p['correct'] else 'SAI')+'</p><div>'+preview('first_page')+preview('reference_page')+'</div></article>')
    report='<!doctype html><meta charset="utf-8"><title>ViT baseline</title><style>body{font:14px system-ui;margin:24px;background:#f4f6f3}article{background:white;padding:16px;margin:16px 0;border-radius:10px}article div{display:flex;gap:12px}img{width:45%;max-height:500px;object-fit:contain}h3{overflow-wrap:anywhere}</style>'
    report+=f'<h1>ViT baseline · {html.escape(split)}</h1><p>Recall@1: {metrics["recall_at_1"]:.2%} · Recall@5: {metrics["recall_at_5"]:.2%}</p><p>Trái: query. Phải: reference train gần nhất. Trường hợp sai hiển thị trước.</p>'+''.join(cards)
    from invoice_ocr.viewers import write_page
    write_page(output.parent,'retrieval',report)
    print(f'{split}: {len(predictions)} queries; Recall@1={metrics["recall_at_1"]:.2%}; Recall@5={metrics["recall_at_5"]:.2%}',flush=True)
    print('Reports:',output,flush=True)
    return metrics


def main(argv=None):
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--embeddings',type=Path,default=ROOT/'outputs/vit-baseline/embeddings.npz')
    parser.add_argument('--output',type=Path)
    parser.add_argument('--split',choices=('test',),default='test')
    parser.add_argument('--threshold',type=float,help='Optional fixed cosine threshold; do not tune on test')
    parser.add_argument('--margin',type=float,help='Optional minimum difference between top-1 and top-2 group means')
    parser.add_argument('--manifest',type=Path,default=ROOT/'data/manifest.csv')
    parser.add_argument('--root',type=Path,default=ROOT)
    args=parser.parse_args(argv)
    evaluate(args.embeddings,args.output or args.embeddings.parent/args.split,
             split=args.split,threshold=args.threshold,margin=args.margin,manifest=args.manifest,root=args.root)


if __name__=='__main__':
    main()
