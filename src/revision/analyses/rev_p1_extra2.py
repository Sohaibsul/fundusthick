"""Ebrahimi single vs 15-seed average (paired patient bootstrap), and one-visit-per-eye results within each trial."""
import os, sys, numpy as np, pandas as pd
from scipy.stats import pearsonr
from sklearn.metrics import roc_auc_score
src = open(os.path.join(os.path.dirname(os.path.abspath(__file__)), 'rev_p1_cpu.py')).read(); g = {'__file__': __file__}
exec(src[:src.index('# ---- P1-13')], g)
y, yb, rid, pat, trial, M, B, T, R2I = g['y'], g['yb'], g['rid'], g['pat'], g['trial'], g['M'], g['B'], g['T'], g['R2I']
s1, s15 = M['Ebrahimi, single'], M['Ebrahimi, 15 seeds']
def m(s, b): return np.array([roc_auc_score(yb[b], s[b]), pearsonr(y[b], s[b])[0], np.abs(y[b] - s[b]).mean()])
al = np.arange(len(y)); d0 = m(s15, al) - m(s1, al); D = np.array([m(s15, b) - m(s1, b) for b in B if 0 < yb[b].mean() < 1])
lo, hi = np.percentile(D, [2.5, 97.5], 0); p = [2 * min((D[:, i] <= 0).mean(), (D[:, i] >= 0).mean()) for i in range(3)]
print('Ebrahimi 15 seeds - single: ' + '; '.join(f'{n} {d0[i]:+.3f} [{lo[i]:+.3f}, {hi[i]:+.3f}] p~{p[i]:.3f}' for i, n in enumerate(['AUROC', 'r', 'MAE'])))
# one visit per eye: first labelled visit in time per (patient, folder eye), as REV P1-16
I = pd.read_csv('/mnt/cuanet/folder2/disk2/CUA-Net-v6_2026/common/splits/olives_index_v2.csv').set_index('rid')
idx = pd.DataFrame({'rid': rid, 'i': np.arange(len(rid))}); idx['pat'] = pat; idx['eye'] = [I.loc[r, 'folder'].split('/')[-1][:2] for r in rid]
idx['vnum'] = [int(''.join(c for c in I.loc[r, 'visit'] if c.isdigit()) or 0) for r in rid]
first = idx.sort_values('vnum').groupby(['pat', 'eye']).i.first().values
print(f'one visit per eye: {len(first)} eyes, ci-DME {yb[first].sum()}')
for tr in ('Prime', 'TREX-DME'):
    f = first[trial[first] == tr]
    print(tr, f'n {len(f)} ci-DME {yb[f].sum()} | ' + ' | '.join(f'{k}: AUROC {roc_auc_score(yb[f], M[k][f]):.3f}' + (f' r {pearsonr(y[f], M[k][f])[0]:.3f} MAE {np.abs(y[f]-M[k][f]).mean():.1f}' if 'Varad' not in k else '')
          for k in ('Ebrahimi, 15 seeds', 'FundusThick (15)', 'Varadarajan (prob.)') if 0 < yb[f].mean() < 1))
