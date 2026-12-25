"""Pooled paired comparisons on v3 (patient-cluster bootstrap 2000, seed 0; two-sided p = 2 x min share), Holm within the FundusThick rows."""
import numpy as np
from scipy.stats import pearsonr
from sklearn.metrics import roc_auc_score
Z = np.load('/mnt/cuanet/folder2/disk2/CUA-Net-v10_phase32/results/review/papers/P1_SCORES_v3.npz', allow_pickle=True)
y, pat = Z['y'], Z['pat']; yb = y >= 300
sc = lambda k: Z['P_' + k] if 'P_' + k in Z.files else Z['S_' + k]
def m(k, ii):
    o = {'auc': roc_auc_score(yb[ii], sc(k)[ii])}
    if 'S_' + k in Z.files: s = Z['S_' + k][ii]; o['r'] = pearsonr(y[ii], s)[0]; o['mae'] = np.abs(y[ii] - s).mean()
    return o
up = np.unique(pat); idx = {p: np.where(pat == p)[0] for p in up}; rng = np.random.default_rng(0); B = [np.concatenate([idx[p] for p in rng.choice(up, len(up))]) for _ in range(2000)]
A = np.arange(len(y)); P = [('FundusThick', o) for o in ['DeepRT', 'Varadarajan, clinical labels', 'Varadarajan, OCT-derived labels', 'Ebrahimi, single', 'Ebrahimi, seed average', 'FundusThick, single network']] + [('Ebrahimi, seed average', 'Ebrahimi, single'), ('FundusThick+', 'FundusThick'), ('FundusThick+', 'Varadarajan, clinical labels')]
rows = []
for a, b in P:
    pa, pb = m(a, A), m(b, A); bs = [(m(a, ii), m(b, ii)) for ii in B]
    for k in pa:
        if k not in pb: continue
        d = np.array([x[k] - z[k] for x, z in bs]); est = pa[k] - pb[k]; p = min(1.0, 2 * min((d <= 0).mean(), (d >= 0).mean()))
        rows.append((a, b, k, est, np.percentile(d, 2.5), np.percentile(d, 97.5), p))
ft = [i for i, r in enumerate(rows) if r[0] == 'FundusThick']; ps = sorted(ft, key=lambda i: rows[i][6]); adj = {}; mx = 0
for j, i in enumerate(ps): mx = max(mx, min(1, (len(ps) - j) * rows[i][6])); adj[i] = mx
for i, r in enumerate(rows): print(f'{r[0]} - {r[1]} | {r[2]} | {r[3]:+.3f} [{r[4]:+.3f}, {r[5]:+.3f}] | p {r[6]:.3f}' + (f' | Holm {adj[i]:.3f}' if i in adj else ''))
