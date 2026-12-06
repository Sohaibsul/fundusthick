"""P1-E7 scorer (protocol_log 2026-12-01): Messidor-2 referable DME, zero-shot, FundusThick (red) features. Nothing fitted on Messidor-2."""
import os, numpy as np, pandas as pd
from sklearn.metrics import roc_auc_score
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
R = '/mnt/cuanet/folder2/disk2/CUA-Net-v10_phase32/results/stage_a_dme'; M = '/mnt/cuanet/folder2/disk2/data/messidor2/messidor_data.csv'
G = '/mnt/cuanet/folder2/disk2/data/idrid_grading/data_external/idrid/B.%20Disease%20Grading/B. Disease Grading/2. Groundtruths'
F = ['ft_cst', 'ft_mean', 'ft_p95', 'ft_inner', 'ft_sd_c', 'ft_drt', 'ft_irf', 'ft_cst_spread']
lab = pd.read_csv(M); lab = lab[lab.adjudicated_gradable == 1].dropna(subset=['adjudicated_dme'])
lab['key'] = lab.image_id.map(lambda s: os.path.splitext(s)[0].lower()); Y = dict(zip(lab.key, lab.adjudicated_dme.astype(int)))


def load(ch):
    d = pd.read_csv(f'{R}/ft_{ch}_messidor2.csv'); d['key'] = d.filename.map(lambda s: os.path.splitext(s)[0].lower())
    d = d[d.key.isin(Y)].copy(); d['dme'] = d.key.map(Y); return d


d = load('red'); y = d.dme.values; assert len(d) == len(Y) == 1744, (len(d), len(Y)); rng = np.random.default_rng(0)
B = [rng.integers(0, len(d), len(d)) for _ in range(2000)]
ci = lambda s: np.percentile([roc_auc_score(y[i], s[i]) for i in B], [2.5, 97.5])
out = [f'P1-E7 Messidor-2 referable DME (n {len(d)}, DME {y.sum()}), FundusThick red channel, zero-shot']
s = d.ft_cst.values; lo, hi = ci(s); out.append(f'PRIMARY ft_cst AUROC {roc_auc_score(y, s):.3f} [{lo:.3f}, {hi:.3f}]')
lt = pd.read_csv(f'{G}/a. IDRiD_Disease Grading_Training Labels.csv'); tl = {str(n).strip() + '.jpg': int(g) for n, g in zip(lt.iloc[:, 0], lt.iloc[:, 2]) if pd.notna(g)}
tr = pd.read_csv(f'{R}/ft_red_train.csv'); tr = tr[tr.filename.isin(tl)]; assert len(tr) == 413, len(tr)
sc = StandardScaler().fit(tr[F]); lr = LogisticRegression(max_iter=2000).fit(sc.transform(tr[F]), tr.filename.map(tl) >= 1)
p = lr.predict_proba(sc.transform(d[F]))[:, 1]; lo, hi = ci(p); out.append(f'SECONDARY (a) logistic 8 ft (fit on IDRiD-train 413) AUROC {roc_auc_score(y, p):.3f} [{lo:.3f}, {hi:.3f}]')
g = load('green').set_index('key').loc[d.key]; sg = g.ft_cst.values; lo, hi = ci(sg); out.append(f'SECONDARY (b) green ft_cst AUROC {roc_auc_score(y, sg):.3f} [{lo:.3f}, {hi:.3f}]')
out.append(f'mean ft_cst (red): DME {s[y == 1].mean():.1f} um vs no DME {s[y == 0].mean():.1f} um')
open(f'{R}/P1-E7_messidor2_dme.txt', 'w').write('\n'.join(out) + '\n'); print('\n'.join(out))
