"""REV P1-15 / P1-2 / P1-14 results (protocol_log 2026-12-23): 2x2 loss x biomarker-head design on the Ebrahimi U-Net (3 seeds each,
out of fold, labelled visits), and the Varadarajan classifier trained with OCT-derived labels on all visits."""
import os, sys, numpy as np, pandas as pd
from scipy.stats import pearsonr
from sklearn.metrics import roc_auc_score
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); import ev_odf as E
E.T = {k: E.T[k] for k in E.T.files}; T = E.T; R2I = E.R2I; R = os.path.join(E.V7, 'stage_a', 'results'); OUT = '/mnt/cuanet/folder2/disk2/CUA-Net-v10_phase32/results/review/papers'
ARMS = {'MSE+SSIM, no biomarker head (Ebrahimi)': ['odf_ebr', 'odf_ebr_s1', 'odf_ebr_s2'], 'NLL+SSIM, no biomarker head (label-free)': [f'rev_nll_nobm_s{s}' for s in range(3)],
        'MSE+SSIM + biomarker head': [f'rev_mse_bm_s{s}' for s in range(3)], 'NLL+SSIM + biomarker head (FundusThick-Base)': ['odf_ebrx', 'odf_ebrx_s1', 'odf_ebrx_s2']}
C = {t: E.cst_oof(E.load(t)).set_index('rid') for tags in ARMS.values() for t in tags}
var0 = pd.read_csv(os.path.join(R, 'odf', 'varadarajan_oof.csv')).set_index('rid'); var1 = pd.read_csv(os.path.join(R, 'odf', 'varadarajan_octlab_oof.csv')).set_index('rid')
lab = {r: T['cst_label'][R2I[r]] for r in T['rid']}
rid = [r for r in T['rid'] if np.isfinite(lab[r]) and 100 <= lab[r] <= 1200 and all(r in c.index for c in C.values()) and r in var0.index and r in var1.index]
y = np.array([lab[r] for r in rid]); yb = y >= 300; pat = np.array([T['patient'][R2I[r]] for r in rid])
up = np.unique(pat); pid = {p: np.where(pat == p)[0] for p in up}; rng = np.random.default_rng(0); B = [np.concatenate([pid[p] for p in rng.choice(up, len(up))]) for _ in range(1000)]
def m(s): return roc_auc_score(yb, s), pearsonr(y, s)[0], np.abs(y - s).mean()
L = ['# REV P1-15 / P1-2 / P1-14', '', f'{len(rid)} labelled visits, {yb.sum()} ci-DME; single = mean over 3 single seeds; avg3 = average of the 3 seeds', '',
     '| Variant | AUROC single | r single | MAE single | AUROC avg3 | r avg3 | MAE avg3 |', '|---|---|---|---|---|---|---|']
S3 = {}
for nm, tags in ARMS.items():
    sing = np.array([m(C[t].loc[rid, 'cal'].values) for t in tags]).mean(0); a3 = np.mean([C[t].loc[rid, 'cal'].values for t in tags], 0); S3[nm] = a3
    L.append(f'| {nm} | ' + ' | '.join(f'{v:.3f}' if i < 2 else f'{v:.1f}' for i, v in enumerate(sing)) + ' | ' + ' | '.join(f'{v:.3f}' if i < 2 else f'{v:.1f}' for i, v in enumerate(m(a3))) + ' |')
ref = 'NLL+SSIM + biomarker head (FundusThick-Base)'
L += ['', 'Paired patient bootstrap of avg3 differences against FundusThick-Base (AUROC, r, MAE; 95% CI):']
for nm in ARMS:
    if nm == ref: continue
    d = np.array([[roc_auc_score(yb[b], S3[nm][b]) - roc_auc_score(yb[b], S3[ref][b]), pearsonr(y[b], S3[nm][b])[0] - pearsonr(y[b], S3[ref][b])[0], np.abs(y[b] - S3[nm][b]).mean() - np.abs(y[b] - S3[ref][b]).mean()] for b in B if 0 < yb[b].mean() < 1])
    lo, hi = np.percentile(d, [2.5, 97.5], 0); L.append(f'- {nm}: ' + '; '.join(f'{["AUROC", "r", "MAE"][i]} {d[:, i].mean():+.3f} [{lo[i]:+.3f}, {hi[i]:+.3f}]' for i in range(3)))
a0, a1 = roc_auc_score(yb, var0.loc[rid, 'p_cidme']), roc_auc_score(yb, var1.loc[rid, 'p_cidme'])
d = np.array([roc_auc_score(yb[b], var1.loc[rid, 'p_cidme'].values[b]) - roc_auc_score(yb[b], var0.loc[rid, 'p_cidme'].values[b]) for b in B if 0 < yb[b].mean() < 1])
L += ['', f'## P1-14 Varadarajan classifier: clinical labels (759 visits) AUROC {a0:.3f}; OCT-derived labels on all 3,038 visits AUROC {a1:.3f}; difference {a1 - a0:+.3f} [{np.percentile(d, 2.5):+.3f}, {np.percentile(d, 97.5):+.3f}]']
open(f'{OUT}/REV_P1_RES15.md', 'w').write('\n'.join(L) + '\n'); print('\n'.join(L))
