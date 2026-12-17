"""Run with python ablation.py. Only changes in-memory position vectors."""
from test import Test
import csv
import numpy as np

lab = Test()
model = lab.model
enc = model.image_encoder
original = enc.position
assert original.shape == (50, 768)
out = lab.root / 'ablation_results'
out.mkdir(exist_ok=True)
summary, details = [], []

def save(name, rows):
    with (out / name).open('w', newline='', encoding='utf-8-sig') as f:
        csv.writer(f).writerows(rows)

def evaluate(name, images):
    scores = model.similarity(images, lab.texts)
    n = len(lab.gallery)
    assert scores.shape == (n,n) and np.isfinite(scores).all()
    np.testing.assert_allclose((images**2).sum(1), 1, atol=1e-5)
    np.savetxt(out / (name+'.csv'), scores, delimiter=',', fmt='%.9g')
    if name == 'baseline':
        prior = lab.root / 'experiment_results' / 'matrix.csv'
        if prior.exists():
            np.testing.assert_allclose(scores,np.loadtxt(prior,delimiter=',',skiprows=1)[:,1:],atol=5e-5)
    pos = np.diag(scores).mean()
    neg = scores[~np.eye(n,dtype=bool)].mean()
    row = [name,pos,neg,pos-neg,model.contrastive_loss(images,lab.texts)]
    for direction, matrix in [('I2T',scores),('T2I',scores.T)]:
        margins, hits = [], 0
        for i, values in enumerate(matrix):
            order = list(model.rank(values))
            rival = next(j for j in order if j != i)
            margin = values[i]-values[rival]
            margins.append(margin)
            hits += int(order[0]==i)
            details.append([name,direction,i+1,order[0]+1,order.index(i)+1,values[i],rival+1,values[rival],margin])
        row.extend([hits,np.mean(margins)])
    summary.append(row)
    print(*row,flush=True)

evaluate('baseline', lab.images)
try:
    for name, start in [('no_position',0),('no_patch_position',1)]:
        # Row 0 is the positional offset added to CLS. Keep the CLS token itself.
        enc.position = original.copy()
        enc.position[start:] = 0
        images = np.concatenate([model.encode_image(lab.root/'demo_data'/r['image']) for r in lab.gallery])
        evaluate(name,images)
finally:
    enc.position = original

save('summary.csv',[['condition','paired_mean','other_mean','gap','loss','I2T_hits','I2T_mean_margin','T2I_hits','T2I_mean_margin']]+summary)
save('queries.csv',[['condition','direction','query_id','top_id','correct_rank','correct_score','rival_id','rival_score','margin']]+details)
save('gallery.csv',[['id','image','text']]+[[i+1,r['image'],r['text']] for i,r in enumerate(lab.gallery)])
