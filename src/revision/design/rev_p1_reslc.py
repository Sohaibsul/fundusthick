"""REV P1-10: FundusThick-Base (seed 0) at 448 px input and with 25/50/75% of training patients, vs the same network at 224 px with 100%
(odf_ebrx). Out of fold, 759 labelled visits, per-network validation calibration; paired patient bootstrap (1000, seed 0)."""
import os, sys, numpy as np
from scipy.stats import pearsonr
from sklearn.metrics import roc_auc_score
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); import ev_odf as E
E.T = {k: E.T[k] for k in E.T.files}; T = E.T; R2I = E.R2I; OUT = '/mnt/cuanet/folder2/disk2/CUA-Net-v10_phase32/results/review/papers'
ARMS = [('224 px, 100% (thesis FundusThick-Base, seed 0)', 'odf_ebrx'), ('448 px, 100%', 'rev_res448'), ('224 px, 25% of training patients', 'rev_lc25'),
        ('224 px, 50%', 'rev_lc50'), ('224 px, 75%', 'rev_lc75')]
C = {t: E.cst_oof(E.load(t)).set_index('rid') for _, t in ARMS}; lab = {r: T['cst_label'][R2I[r]] for r in T['rid']}
rid = [r for r in T['rid'] if np.isfinite(lab[r]) and 100 <= lab[r] <= 1200 and all(r in c.index for c in C.values())]
y = np.array([lab[r] for r in rid]); yb = y >= 300; pat = np.array([T['patient'][R2I[r]] for r in rid])
up = np.unique(pat); pid = {p: np.where(pat == p)[0] for p in up}; rng = np.random.default_rng(0); B = [np.concatenate([pid[p] for p in rng.choice(up, len(up))]) for _ in range(1000)]
S = {t: C[t].loc[rid, 'cal'].values for _, t in ARMS}
def m(s, b=slice(None)): return roc_auc_score(yb[b], s[b]), pearsonr(y[b], s[b])[0], np.abs(y[b] - s[b]).mean()
L = ['# REV P1-10 resolution and learning curve (FundusThick-Base, seed 0)', '', f'{len(rid)} labelled visits, {yb.sum()} ci-DME', '',
     '| Variant | AUROC | r | MAE (um) | dAUROC vs 224/100% [95% CI] | dMAE [95% CI] |', '|---|---|---|---|---|---|']
for nm, t in ARMS:
    a, r_, e = m(S[t])
    if t == 'odf_ebrx': L.append(f'| {nm} | {a:.3f} | {r_:.3f} | {e:.1f} | – | – |'); continue
    d = np.array([np.subtract(m(S[t], b), m(S['odf_ebrx'], b)) for b in B if 0 < yb[b].mean() < 1]); lo, hi = np.percentile(d, [2.5, 97.5], 0); a0, _, e0 = m(S['odf_ebrx'])
    L.append(f'| {nm} | {a:.3f} | {r_:.3f} | {e:.1f} | {a - a0:+.3f} [{lo[0]:+.3f}, {hi[0]:+.3f}] | {e - e0:+.1f} [{lo[2]:+.1f}, {hi[2]:+.1f}] |')
open(f'{OUT}/REV_P1_RESLC.md', 'w').write('\n'.join(L) + '\n'); print('\n'.join(L))
