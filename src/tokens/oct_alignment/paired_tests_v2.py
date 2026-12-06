"""Paired bootstrap for Stage A v2 (5 patient-level test folds, v2 index): v2-data model vs v1-data model vs zero-shot.
Every model is ranked within the same fold gallery; queries are pooled over the 5 folds. CPU only, from saved embeddings.
Writes stage_a/results_v2/paired_a2_v2.txt."""
import os, numpy as np, torch
V6 = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', '..')); R = f'{V6}/stage_a/results_v2'
def hits(path, dsl=False):
    z = np.load(path); o, i = torch.tensor(z['oct']), torch.tensor(z['ir']); s = i @ o.t()
    if dsl: s = torch.softmax(s / 0.05, 0) * torch.softmax(s / 0.05, 1)
    hit = lambda m: (((m >= m.diag().unsqueeze(1)).sum(1) - 1) == 0).numpy().astype(float)   # pessimistic ties, as in eval
    return z['rids'], hit(s), hit(s.t())


def paired(a, b, B=5000, seed=0):
    rng = np.random.default_rng(seed); n = len(a); d = np.array([(b[ix] - a[ix]).mean() for ix in (rng.integers(0, n, n) for _ in range(B))])
    return (b - a).mean(), np.percentile(d, 2.5), np.percentile(d, 97.5), float((d > 0).mean())   # same functions as paired_tests.py (not imported: that module runs on import)


M = {'zero-shot': 'v1models_zeroshot_fold{k}', 'v1-data model': 'v1models_a2_fold{k}', 'v2-data model': 'a2_test_fold{k}'}
out = ['Stage A v2: paired bootstrap (5000 resamples of queries pooled over the 5 test folds), R@1 in points, delta = second - first.', '']
for dsl in (False, True):
    H = {}
    for nm, pat in M.items():
        f, o, rid = [], [], []
        for k in range(5):
            r, a, b = hits(f'{R}/{pat.format(k=k)}_emb.npz', dsl); rid += list(r); f += list(a); o += list(b)
        H[nm] = (np.array(rid), np.array(f), np.array(o))
    for x, y in (('zero-shot', 'v2-data model'), ('v1-data model', 'v2-data model'), ('zero-shot', 'v1-data model')):
        assert (H[x][0] == H[y][0]).all()
        for d, nmd in ((1, 'f2o'), (2, 'o2f')):
            a, b = H[x][d], H[y][d]; m, lo, hi, p = paired(a, b)
            out.append(f"N={len(a)} {'dual-softmax' if dsl else 'plain       '} {nmd}: {x:13s} {100*a.mean():5.1f} -> {y:13s} {100*b.mean():5.1f}  delta {100*m:+5.1f} [{100*lo:+.1f}, {100*hi:+.1f}]  P(delta>0) {p:.3f}")
    out.append('')
txt = '\n'.join(out); print(txt); open(f'{R}/paired_a2_v2.txt', 'w').write(txt + '\n')
