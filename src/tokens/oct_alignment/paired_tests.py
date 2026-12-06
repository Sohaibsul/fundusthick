"""Paired bootstrap on per-query R@1 hits (same queries, same gallery), from saved embeddings only (CPU).
  1. v4val head-to-head: v6 recipe retrained on the v4 split vs the v4 checkpoints (plain and dual-softmax)
  2. A2: zero-shot vs fine-tuned, pooled over all 5 test folds (each fold ranked within its own gallery)
Writes stage_a/results/paired_tests.txt."""
import os, numpy as np, torch
V6 = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', '..')); R = f'{V6}/stage_a/results'


def hits(path, dsl=False):
    z = np.load(path); o, i = torch.tensor(z['oct']), torch.tensor(z['ir']); s = i @ o.t()
    if dsl: s = torch.softmax(s / 0.05, 0) * torch.softmax(s / 0.05, 1)
    hit = lambda m: (((m >= m.diag().unsqueeze(1)).sum(1) - 1) == 0).numpy().astype(float)   # pessimistic ties, as in eval
    return z['rids'], hit(s), hit(s.t())


def paired(a, b, B=5000, seed=0):
    rng = np.random.default_rng(seed); n = len(a); d = np.array([(b[ix] - a[ix]).mean() for ix in (rng.integers(0, n, n) for _ in range(B))])
    return (b - a).mean(), np.percentile(d, 2.5), np.percentile(d, 97.5), float((d > 0).mean())


out = ['Paired bootstrap (5000 resamples of queries). delta = new - old, R@1 in points.', '']
for old in ('hardneg', 'finetuned_best', 'wiseft_a070'):
    for dsl in (False, True):
        ra, af, ao = hits(f'{R}/a0_{old}_emb.npz', dsl); rb, bf, bo = hits(f'{R}/a0_v6new_siglip_b64_hn_emb.npz', dsl); assert (ra == rb).all()
        for nm, a, b in (('f2o', af, bf), ('o2f', ao, bo)):
            m, lo, hi, p = paired(a, b)
            out.append(f"v4val N={len(a)} {'dual-softmax' if dsl else 'plain       '} {nm}: v6new vs {old:15s} {100*a.mean():5.1f} -> {100*b.mean():5.1f}  delta {100*m:+5.1f} [{100*lo:+.1f}, {100*hi:+.1f}]  P(delta>0) {p:.3f}")
out.append('')
zf, zo, ff, fo = [], [], [], []
for k in range(5):
    r1, a, b = hits(f'{R}/a2_zeroshot_fold{k}_emb.npz'); r2, c, d = hits(f'{R}/a2_test_fold{k}_emb.npz'); assert (r1 == r2).all()
    zf += list(a); zo += list(b); ff += list(c); fo += list(d)
for nm, a, b in (('f2o', zf, ff), ('o2f', zo, fo)):
    a, b = np.array(a), np.array(b); m, lo, hi, p = paired(a, b)
    out.append(f'A2 5 test folds pooled N={len(a)} {nm}: zero-shot {100*a.mean():.1f} -> fine-tuned {100*b.mean():.1f}  delta {100*m:+.1f} [{100*lo:+.1f}, {100*hi:+.1f}]  P(delta>0) {p:.3f}')
txt = '\n'.join(out); print(txt); open(f'{R}/paired_tests.txt', 'w').write(txt + '\n')
