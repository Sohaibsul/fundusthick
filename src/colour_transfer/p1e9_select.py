"""P1-E9 selection on IDRiD-train only (protocol_log 2026-12-09)."""
import pandas as pd
from sklearn.metrics import roc_auc_score
R = '/mnt/cuanet/folder2/disk2/CUA-Net-v10_phase32/results/stage_a_dme'
G = '/mnt/cuanet/folder2/disk2/data/idrid_grading/data_external/idrid/B.%20Disease%20Grading/B. Disease Grading/2. Groundtruths'
lt = pd.read_csv(f'{G}/a. IDRiD_Disease Grading_Training Labels.csv'); tl = {str(n).strip() + '.jpg': int(g) for n, g in zip(lt.iloc[:, 0], lt.iloc[:, 2]) if pd.notna(g)}
out = []; res = {}
o = pd.read_csv(f'{R}/ft_red_train.csv'); o = o[o.filename.isin(tl)]; out.append(f'round-1 file ft_red_train.csv: {roc_auc_score(o.filename.map(tl) >= 1, o.ft_cst):.4f}')
for c in ['centre', 'fovea']:
    for n in ['meanstd', 'hist']:
        d = pd.read_csv(f'{R}/p1e9_{c}_{n}_train.csv'); d = d[d.filename.isin(tl)]; assert len(d) == 413
        res[(c, n)] = roc_auc_score(d.filename.map(tl) >= 1, d.ft_cst); out.append(f'{c:6s} {n:7s} IDRiD-train AUROC {res[(c, n)]:.4f}')
best = max(res, key=res.get); base = res[('centre', 'meanstd')]
if res[best] - base < 0.005: best = ('centre', 'meanstd')
out.append(f'CHOSEN: {best}'); open(f'{R}/P1-E9_select.txt', 'w').write('\n'.join(out) + '\n'); print('\n'.join(out))
