"""Frozen ViT gallery retrieval for an unseen first page."""
from .embed import MODEL, create_encoder, letterbox, normalized


def rank_templates(rows, vectors, query, *, allow_reference=False):
    scores = normalized(vectors) @ normalized(query)[0]
    best = {}
    for row, score in zip(rows, scores):
        if row['split'] != 'train' and not (allow_reference and row['split']=='reference'):
            raise ValueError('Gallery must contain train only')
        label = row['template_id']
        if label not in best or score > best[label]['score']:
            best[label] = {'template_id': label, 'score': float(score),
                           'document_id': row['document_id']}
    return sorted(best.values(), key=lambda r: (-r['score'], r['template_id']))


def retrieve(root, rows, query, *, revision='main', threshold=None, margin=None, batch_size=8, allow_reference=False):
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
        ranked = rank_templates(rows, np.concatenate(chunks), query_vector,allow_reference=allow_reference)
        gap = ranked[0]['score']-ranked[1]['score'] if len(ranked)>1 else None
        accepted = ((threshold is None or ranked[0]['score'] >= threshold) and
                    (margin is None or gap is not None and gap >= margin))
        return {'ranking': ranked[:5], 'accepted': accepted, 'margin': gap,
                'threshold': threshold, 'minimum_margin': margin,
                'uncalibrated': threshold is None and margin is None, 'encoder': provenance,
                'query_embedding':normalized(query_vector)[0].tolist(),
                'reference_smoke_test':allow_reference}
    finally:
        del encode
        gc.collect()
        torch.cuda.empty_cache()
