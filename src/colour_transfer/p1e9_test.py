"""P1-E9 test (protocol_log 2026-12-09): chosen fovea+hist preprocessing, scored once on IDRiD-test, Messidor-2, OEFI primary."""
import os, numpy as np, pandas as pd
from sklearn.metrics import roc_auc_score
R = '/mnt/cuanet/folder2/disk2/CUA-Net-v10_phase32/results/stage_a_dme'
G = '/mnt/cuanet/folder2/disk2/data/idrid_grading/data_external/idrid/B.%20Disease%20Grading/B. Disease Grading/2. Groundtruths'
def iboot(y, s):
    rng = np.random.default_rng(0); B = [rng.integers(0, len(y), len(y)) for _ in range(2000)]
    return np.percentile([roc_auc_score(y[i], s[i]) for i in B if 0 < y[i].sum() < len(i)], [2.5, 97.5])
def pboot(pat, y, s):
    rng = np.random.default_rng(0); up = np.unique(pat); idx = {p: np.nonzero(pat == p)[0] for p in up}; a = []
    for _ in range(2000):
        i = np.concatenate([idx[p] for p in rng.choice(up, len(up))])
        if 0 < y[i].sum() < len(i): a.append(roc_auc_score(y[i], s[i]))
    return np.percentile(a, [2.5, 97.5])
out = ['P1-E9 second round, fovea crop + histogram match, red channel, ft_cst AUROC (round 1 in brackets)']
lt = pd.read_csv(f'{G}/b. IDRiD_Disease Grading_Testing Labels.csv'); tl = {str(n).strip() + '.jpg': int(g) for n, g in zip(lt.iloc[:, 0], lt.iloc[:, 2]) if pd.notna(g)}
for f, tag in [('p1e9_test_idrid.csv', 'new'), ('ft_red_test.csv', 'r1')]:
    d = pd.read_csv(f'{R}/{f}'); d = d[d.filename.isin(tl)]; assert len(d) == 103; y = (d.filename.map(tl) >= 1).values; s = d.ft_cst.values
    lo, hi = iboot(y, s); out.append(f'IDRiD-test {tag} (n 103, DME {y.sum()}): {roc_auc_score(y, s):.3f} [{lo:.3f}, {hi:.3f}]')
lab = pd.read_csv('/mnt/cuanet/folder2/disk2/data/messidor2/messidor_data.csv'); lab = lab[lab.adjudicated_gradable == 1].dropna(subset=['adjudicated_dme'])
Y = dict(zip(lab.image_id.map(lambda s: os.path.splitext(s)[0].lower()), lab.adjudicated_dme.astype(int)))
for f, tag in [('p1e9_test_messidor2.csv', 'new'), ('ft_red_messidor2.csv', 'r1')]:
    d = pd.read_csv(f'{R}/{f}'); d['k'] = d.filename.map(lambda s: os.path.splitext(s)[0].lower()); d = d[d.k.isin(Y)]; assert len(d) == 1744, len(d)
    y = d.k.map(Y).values; s = d.ft_cst.values; lo, hi = iboot(y, s); out.append(f'Messidor-2 {tag} (n 1744, DME {y.sum()}): {roc_auc_score(y, s):.3f} [{lo:.3f}, {hi:.3f}]')
D = '/mnt/cuanet/folder2/disk2/data/oefi/repo'; fl = pd.read_csv(f'{D}/EYE FUNDUS.csv', encoding='utf-8-sig'); oc = pd.read_csv(f'{D}/OCT.csv', encoding='utf-8-sig')
eye = lambda n: '_'.join(n.split('_')[:2]); paired = set(oc.Name.map(eye))
for f, tag in [('p1e9_test_oefi.csv', 'new'), ('ft_red_oefi.csv', 'r1')]:
    d = pd.read_csv(f'{R}/{f}'); d['Name'] = d.filename.map(lambda s: os.path.splitext(s)[0]); d = d.merge(fl[['Name', 'DME']], on='Name'); assert len(d) == 1548
    d['eye'] = d.Name.map(eye); d['pat'] = d.Name.map(lambda n: n.split('_')[0])
    e = d[d.eye.isin(paired)].groupby('eye').agg(s=('ft_cst', 'mean'), y=('DME', 'max'), pat=('pat', 'first')); assert len(e) == 414
    lo, hi = pboot(e.pat.values, e.y.values, e.s.values); out.append(f'OEFI primary {tag} (414 eyes, DME {e.y.sum()}): {roc_auc_score(e.y, e.s):.3f} [{lo:.3f}, {hi:.3f}]')
    lo, hi = pboot(d.pat.values, d.DME.values, d.ft_cst.values); out.append(f'  OEFI all 1548 images {tag}: {roc_auc_score(d.DME, d.ft_cst):.3f} [{lo:.3f}, {hi:.3f}]')
open(f'{R}/P1-E9_test.txt', 'w').write('\n'.join(out) + '\n'); print('\n'.join(out))
