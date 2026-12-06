"""P1-E6 scorer (rules in protocol_log.md)."""
import numpy as np, pandas as pd
from sklearn.metrics import roc_auc_score
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
N = '/mnt/cuanet/folder2/disk2/CUA-Net-v10_phase32/results/stage_a_dme'
G = '/mnt/cuanet/folder2/disk2/data/idrid_grading/data_external/idrid/B.%20Disease%20Grading/B. Disease Grading/2. Groundtruths'
def lab(f):
    d = pd.read_csv(f'{G}/{f}'); return {str(n).strip() + '.jpg': int(g) for n, g in zip(d.iloc[:, 0], d.iloc[:, 2]) if pd.notna(g)}
L = {'train': lab('a. IDRiD_Disease Grading_Training Labels.csv'), 'test': lab('b. IDRiD_Disease Grading_Testing Labels.csv')}
def get(ch, sp):
    d = pd.read_csv(f'{N}/ft_{ch}_{sp}.csv'); d = d[d.filename.isin(L[sp])]; d['dme'] = d.filename.map(L[sp]); return d
F = ['ft_cst', 'ft_mean', 'ft_p95', 'ft_inner', 'ft_sd_c', 'ft_drt', 'ft_irf', 'ft_cst_spread']
print('TRAIN (selection)')
best = None
for ch in ('green', 'red', 'gray'):
    d = get(ch, 'train'); a = roc_auc_score(d.dme >= 1, d.ft_cst); a2 = roc_auc_score(d.dme == 2, d.ft_cst)
    print(f'  {ch:5s} n={len(d)} DME>=1 AUROC {a:.3f} | grade2 {a2:.3f} | prev {np.bincount(d.dme, minlength=3)}')
    if best is None or a > best[0]: best = (a, ch)
ch = best[1]; tr, te = get(ch, 'train'), get(ch, 'test'); y = (te.dme >= 1).values
rng = np.random.default_rng(0); B = [rng.integers(0, len(te), len(te)) for _ in range(2000)]
def ci(s): v = [roc_auc_score(y[i], s[i]) for i in B if 0 < y[i].mean() < 1]; return np.percentile(v, [2.5, 97.5])
s = te.ft_cst.values; lo, hi = ci(s)
print(f'TEST (once), channel {ch}: n={len(te)} DME>=1 AUROC {roc_auc_score(y, s):.3f} [{lo:.3f}, {hi:.3f}] | grade2 {roc_auc_score(te.dme == 2, s):.3f}')
sc = StandardScaler().fit(tr[F]); lr = LogisticRegression(max_iter=2000).fit(sc.transform(tr[F]), tr.dme >= 1); p = lr.predict_proba(sc.transform(te[F]))[:, 1]; lo, hi = ci(p)
print(f'TEST logistic(8 ft): AUROC {roc_auc_score(y, p):.3f} [{lo:.3f}, {hi:.3f}]')
print('P1E6_DONE')
