"""Frozen ViT gallery retrieval for an unseen first page."""
from .embed import MODEL, create_encoder, letterbox, normalized


def rank_templates(rows, vectors, query):
    import numpy as np
    vectors,query=normalized(vectors),normalized(query)
    if len(rows)!=len(vectors) or len(query)!=1 or len({r['document_id'] for r in rows})!=len(rows):
        raise ValueError('Gallery IDs must be unique and match vectors; expected one query')
    scores = np.clip(vectors @ query[0],-1,1)
    grouped = {}
    for row, score in zip(rows, scores):
        if row['split'] != 'train':
            raise ValueError('Gallery must contain train only')
        label = row['template_id']
        if not label: raise ValueError('Empty template_id')
        grouped.setdefault(label,[]).append({'document_id':row['document_id'],'score':float(score)})
    ranked=[]
    for label,members in grouped.items():
        members.sort(key=lambda item:(-item['score'],item['document_id']))
        ranked.append({'template_id':label,'score':sum(m['score'] for m in members)/len(members),
                       'support_count':len(members),'aggregation':'mean_cosine',
                       'document_id':members[0]['document_id'],'best_support_score':members[0]['score'],
                       'support_scores':members})
    return sorted(ranked,key=lambda row:(-row['score'],row['template_id']))


def decide(ranked,threshold=None,margin=None):
    import math
    if not ranked: raise ValueError('Empty template ranking')
    if threshold is not None and (not math.isfinite(threshold) or not -1<=threshold<=1):
        raise ValueError('Cosine threshold must be between -1 and 1')
    if margin is not None and (not math.isfinite(margin) or not 0<=margin<=2):
        raise ValueError('Margin must be between 0 and 2')
    gap=ranked[0]['score']-ranked[1]['score'] if len(ranked)>1 else None
    accepted=(threshold is None or ranked[0]['score']>=threshold) and (margin is None or gap is not None and gap>=margin)
    return {'accepted':bool(accepted),'margin':gap,'threshold':threshold,'minimum_margin':margin,
            'uncalibrated':True,'aggregation':'mean_cosine'}


def retrieve(root, rows, query, *, revision='main', threshold=None, margin=None, batch_size=8):
    import gc
    import numpy as np
    import torch
    if not torch.cuda.is_available():
        raise RuntimeError('Cloud CUDA GPU required')
    encode, provenance = create_encoder(MODEL, revision, 'cuda:0', 224)
    def batch(paths):
        images = [letterbox(p, 224) for p in paths]
        try:
            return encode(images)
        finally:
            for image in images:
                image.close()
    try:
        chunks = []
        for start in range(0, len(rows), batch_size):
            chunks.append(batch([root/r['first_page'] for r in rows[start:start+batch_size]]))
            print(f'ViT gallery {min(start+batch_size,len(rows))}/{len(rows)}', flush=True)
        query_vector = batch([query])
        ranked = rank_templates(rows, np.concatenate(chunks), query_vector)
        return {'ranking': ranked[:5], **decide(ranked,threshold,margin),'encoder': provenance,
                'query_embedding':normalized(query_vector)[0].tolist()}
    finally:
        del encode
        gc.collect()
        torch.cuda.empty_cache()
