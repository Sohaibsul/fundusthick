"""Over/under-fitting diagnostic: retrieval on the TRAINING visits vs the validation visits for one checkpoint.
Galleries differ in size, so each row also gives R@1 on a random training subset of the same size as validation
(gallery-size matched), which is the number to compare with validation. Writes results/fit_gap_<tag>.json."""
import argparse, json, os, sys
import numpy as np, torch
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from octcube_common import build_model, load_index, embed, ranks, V6  # noqa: E402


def r1(o, i):
    s = i @ o.t(); return float((ranks(s) < 1).mean()), float((ranks(s.t()) < 1).mean())


ap = argparse.ArgumentParser(); ap.add_argument('--ckpt', default=None); ap.add_argument('--split', choices=['folds', 'v4'], default='folds')
ap.add_argument('--test_fold', type=int, default=0); ap.add_argument('--tag', required=True); a = ap.parse_args()
df = load_index()
if a.split == 'v4': tr, va = df[df.v4_split == 'train'], df[df.v4_split == 'val']
else: vk = (a.test_fold + 1) % 5; tr, va = df[~df.fold.isin([a.test_fold, vk])], df[df.fold == vk]
model, _ = build_model(a.ckpt); to, ti = embed(model, tr.rid.tolist()); vo, vi = embed(model, va.rid.tolist())
out = dict(tag=a.tag, ckpt=a.ckpt, split=a.split, n_train=len(tr), n_val=len(va))
out['train_full_f2o'], out['train_full_o2f'] = r1(to, ti); out['val_f2o'], out['val_o2f'] = r1(vo, vi)
rng = np.random.default_rng(0); sub = []
for _ in range(20):
    ix = torch.from_numpy(rng.choice(len(tr), len(va), replace=False)); sub.append(r1(to[ix], ti[ix]))
out['train_matched_f2o'], out['train_matched_o2f'] = float(np.mean([s[0] for s in sub])), float(np.mean([s[1] for s in sub]))
json.dump(out, open(f'{V6}/stage_a/results/fit_gap_{a.tag}.json', 'w'), indent=1)
print(f"{a.tag}: train(full N={len(tr)}) f2o {100*out['train_full_f2o']:.1f} o2f {100*out['train_full_o2f']:.1f} | train(matched N={len(va)}) f2o {100*out['train_matched_f2o']:.1f} o2f {100*out['train_matched_o2f']:.1f} | val f2o {100*out['val_f2o']:.1f} o2f {100*out['val_o2f']:.1f}", flush=True)
