"""REV P1-3: main CST/DME and map metrics on the de-duplicated visits (193 exact duplicate pairs; one row kept, labelled row preferred)."""
import os, sys, numpy as np, pandas as pd
from scipy.stats import pearsonr
from sklearn.metrics import roc_auc_score
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); import ev_odf as E
E.T = {k: E.T[k] for k in E.T.files}; T = E.T; R2I = E.R2I; R = os.path.join(E.V7, 'stage_a', 'results'); OUT = '/mnt/cuanet/folder2/disk2/CUA-Net-v10_phase32/results/review/papers'
g = pd.read_csv(f'{OUT}/olives_dup_groups.csv', index_col=0)['dup_group']; lab = {r: T['cst_label'][R2I[r]] for r in T['rid']}
drop = set()
for _, members in g.groupby(g):
    m = list(members.index); keep = sorted(m, key=lambda r: (not np.isfinite(lab[r]), r))[0]; drop |= set(m) - {keep}
BASE = ['odf_ebr', 'odf_ebrtok', 'odf_ebrtok_zs', 'odf_ebrtok_rfg', 'odf_ebrtok_dinol']; ENS = BASE + [f'{t}_s{s}' for s in (1, 2) for t in BASE]
EBR = ['odf_ebr'] + [f'odf_ebr_s{s}' for s in range(1, 15)]
C = {t: E.cst_oof(E.load(t)).set_index('rid') for t in sorted(set(ENS + EBR + ['odf_deeprt', 'odf_ebrtok_multi']))}
var = pd.read_csv(os.path.join(R, 'odf', 'varadarajan_oof.csv')).set_index('rid'); hyb = pd.read_csv(os.path.join(R, 'hybrid_plus_ens15_oof.csv')).set_index('rid')
base = [r for r in T['rid'] if np.isfinite(lab[r]) and 100 <= lab[r] <= 1200 and all(r in c.index for c in C.values()) and r in var.index and r in hyb.index]
L = [f'# REV P1-3 de-duplicated results', '', f'duplicate rows dropped: {len(drop)} (of 3,038 -> {3038 - len(drop)} unique eye-visits); labelled visits: {len(base)} -> {len([r for r in base if r not in drop])}', '']
cal = lambda tags, rid: np.mean([C[t].loc[rid, 'cal'].values for t in tags], 0)
for nm, keep in (('all labelled visits (paper)', base), ('de-duplicated', [r for r in base if r not in drop])):
    y = np.array([lab[r] for r in keep]); yb = y >= 300
    M = {'DeepRT': C['odf_deeprt'].loc[keep, 'cal'].values, 'Varadarajan': var.loc[keep, 'p_cidme'].values, 'Ebrahimi, single': C['odf_ebr'].loc[keep, 'cal'].values,
         'Ebrahimi, 15 seeds': cal(EBR, keep), 'FundusThick-Multi': C['odf_ebrtok_multi'].loc[keep, 'cal'].values, 'FundusThick (15)': cal(ENS, keep), 'FundusThick+': hyb.loc[keep, 'cal'].values}
    L += [f'## {nm}: n = {len(keep)}, ci-DME {yb.sum()}', '', '| Method | AUROC | r | MAE |', '|---|---|---|---|']
    for k, s in M.items():
        L.append(f'| {k} | {roc_auc_score(yb, s):.3f} | ' + ('– | –' if k == 'Varadarajan' else f'{pearsonr(y, s)[0]:.3f} | {np.abs(y - s).mean():.1f}') + ' |')
    L.append(f'| Constant median | 0.500 | – | {np.abs(y - np.median(y)).mean():.1f} |'); L.append('')
open(f'{OUT}/REV_P1_DEDUP.md', 'w').write('\n'.join(L) + '\n'); print('\n'.join(L))
