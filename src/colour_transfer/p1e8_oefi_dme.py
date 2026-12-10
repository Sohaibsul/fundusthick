"""P1-E8 scorer (protocol_log 2026-12-09): OEFI DME, zero-shot, FundusThick (red) features. Nothing fitted on OEFI."""
import os, numpy as np, pandas as pd
from sklearn.metrics import roc_auc_score
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
R = '/mnt/cuanet/folder2/disk2/CUA-Net-v10_phase32/results/stage_a_dme'; D = '/mnt/cuanet/folder2/disk2/data/oefi/repo'
G = '/mnt/cuanet/folder2/disk2/data/idrid_grading/data_external/idrid/B.%20Disease%20Grading/B. Disease Grading/2. Groundtruths'
F = ['ft_cst', 'ft_mean', 'ft_p95', 'ft_inner', 'ft_sd_c', 'ft_drt', 'ft_irf', 'ft_cst_spread']
lab = pd.read_csv(f'{D}/EYE FUNDUS.csv', encoding='utf-8-sig'); oct_ = pd.read_csv(f'{D}/OCT.csv', encoding='utf-8-sig')
eye = lambda n: '_'.join(n.split('_')[:2]); paired = set(oct_.Name.map(eye))


def load(ch):
    d = pd.read_csv(f'{R}/ft_{ch}_oefi.csv'); d['Name'] = d.filename.map(lambda s: os.path.splitext(s)[0])
    d = d.merge(lab[['Name', 'DME']], on='Name'); assert len(d) == 1548, len(d)
    d['eye'] = d.Name.map(eye); d['pat'] = d.Name.map(lambda n: n.split('_')[0]); return d


def pboot(pat, y, s, n=2000):
    rng = np.random.default_rng(0); up = np.unique(pat); idx = {p: np.nonzero(pat == p)[0] for p in up}; a = []
    for _ in range(n):
        i = np.concatenate([idx[p] for p in rng.choice(up, len(up))])
        if 0 < y[i].sum() < len(i): a.append(roc_auc_score(y[i], s[i]))
    return np.percentile(a, [2.5, 97.5])


def eyes(d, col):
    e = d[d.eye.isin(paired)].groupby('eye').agg(s=(col, 'mean'), y=('DME', 'max'), pat=('pat', 'first')); return e


d = load('red'); out = [f'P1-E8 OEFI DME, FundusThick red channel, zero-shot (images {len(d)}, DME {d.DME.sum()})']
e = eyes(d, 'ft_cst'); assert len(e) == 414, len(e); y, s, p = e.y.values, e.s.values, e.pat.values
lo, hi = pboot(p, y, s); out.append(f'PRIMARY 414 OCT-paired eyes (DME {y.sum()}, patients {len(set(p))}): ft_cst AUROC {roc_auc_score(y, s):.3f} [{lo:.3f}, {hi:.3f}]')
lo, hi = pboot(d.pat.values, d.DME.values, d.ft_cst.values); out.append(f'SECONDARY (a) all 1548 images: ft_cst AUROC {roc_auc_score(d.DME, d.ft_cst):.3f} [{lo:.3f}, {hi:.3f}]')
lt = pd.read_csv(f'{G}/a. IDRiD_Disease Grading_Training Labels.csv'); tl = {str(n).strip() + '.jpg': int(g) for n, g in zip(lt.iloc[:, 0], lt.iloc[:, 2]) if pd.notna(g)}
tr = pd.read_csv(f'{R}/ft_red_train.csv'); tr = tr[tr.filename.isin(tl)]; assert len(tr) == 413, len(tr)
sc = StandardScaler().fit(tr[F]); lr = LogisticRegression(max_iter=2000).fit(sc.transform(tr[F]), tr.filename.map(tl) >= 1)
d['lr'] = lr.predict_proba(sc.transform(d[F]))[:, 1]; el = eyes(d, 'lr').loc[e.index]
lo, hi = pboot(p, y, el.s.values); out.append(f'SECONDARY (b) logistic 8 ft (fit IDRiD-train 413) primary eyes AUROC {roc_auc_score(y, el.s):.3f} [{lo:.3f}, {hi:.3f}]')
g = eyes(load('green'), 'ft_cst').loc[e.index]; lo, hi = pboot(p, y, g.s.values); out.append(f'SECONDARY (c) green ft_cst primary eyes AUROC {roc_auc_score(y, g.s):.3f} [{lo:.3f}, {hi:.3f}]')
out.append(f'mean ft_cst primary eyes (red): DME {s[y == 1].mean():.1f} um vs no DME {s[y == 0].mean():.1f} um')
open(f'{R}/P1-E8_oefi_dme.txt', 'w').write('\n'.join(out) + '\n'); print('\n'.join(out))
