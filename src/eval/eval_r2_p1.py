"""True out-of-fold R^2 (1-SSE/SST) for CST, all Paper 1 models, patient bootstrap 2000 seed 0.
Writes stage_a/results/R2_P1.md. For comparison with Sukei 2024 (R^2 0.286, OLIVES IR)."""
import os, sys
import numpy as np, pandas as pd
import types
_src = open(os.path.join(os.path.dirname(os.path.abspath(__file__)), 'eval_odf.py')).read().replace('/media/sohaibsuleman/disk2', '/mnt/cuanet/folder2/disk2')
E = types.ModuleType('eval_odf'); E.__file__ = 'eval_odf.py'; exec(compile(_src, 'eval_odf.py', 'exec'), E.__dict__)  # old mount path remapped
R = os.path.join(os.path.dirname(__file__), '..', 'results')
ens = pd.read_csv(os.path.join(R, 'ens15_oof.csv')).set_index('rid'); hyb = pd.read_csv(os.path.join(R, 'hybrid_plus_ens15_oof.csv')).set_index('rid')
M = {'DeepRT': E.cst_metrics(E.cst_oof(E.load('odf_deeprt'))).set_index('rid'), 'Ebrahimi single': E.cst_metrics(E.cst_oof(E.load('odf_ebr'))).set_index('rid'),
     'FundusThick single': E.cst_metrics(E.cst_oof(E.load('odf_ebrtok_multi'))).set_index('rid'), 'FundusThick (15)': ens, 'FundusThick+': hyb}
rid = sorted(set.intersection(*[set(d.index) for d in M.values()])); y = ens.loc[rid, 'y'].values; pat = ens.loc[rid, 'pat'].values
up = np.unique(pat); idx = {p: np.where(pat == p)[0] for p in up}; rng = np.random.default_rng(0)
B = [np.concatenate([idx[p] for p in rng.choice(up, len(up))]) for _ in range(2000)]
def r2(y, p): return 1 - np.sum((y - p) ** 2) / np.sum((y - y.mean()) ** 2)
L = ['# CST R^2 out of fold (%d visits, %d patients)' % (len(rid), len(up)), '', '| Model | R^2 | 95% CI | r | r^2 | MAE |', '|---|---|---|---|---|---|']
for k, d in M.items():
    p = d.loc[rid, 'cal'].values; bs = [r2(y[b], p[b]) for b in B]; r = np.corrcoef(y, p)[0, 1]
    L.append('| %s | %.3f | [%.3f, %.3f] | %.3f | %.3f | %.1f |' % (k, r2(y, p), *np.percentile(bs, [2.5, 97.5]), r, r * r, np.abs(y - p).mean()))
open(os.path.join(R, 'R2_P1.md'), 'w').write('\n'.join(L) + '\n'); print('\n'.join(L))
