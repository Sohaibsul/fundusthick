"""Within-trial AUROC / r / MAE and trial-stratified AUROC for the label-free FundusThick (15) and the Varadarajan classifier with OCT-derived labels."""
import os, sys, numpy as np, pandas as pd
from scipy.stats import pearsonr
from sklearn.metrics import roc_auc_score
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); import ev_odf as E
E.T = {k: E.T[k] for k in E.T.files}; T = E.T; R2I = E.R2I; R = os.path.join(E.V7, 'stage_a', 'results')
TOKOLD = ['f', 'zs', 'rfg', 'dinol']; LF = ['odf_ebr', 'odf_ebr_s1', 'odf_ebr_s2'] + [f'rev_tok_{k}_nobm_s{s}' for k in TOKOLD for s in range(3)]
C = {t: E.cst_oof(E.load(t)).set_index('rid') for t in LF}; v1 = pd.read_csv(os.path.join(R, 'odf', 'varadarajan_octlab_oof.csv')).set_index('rid')
lab = {r: T['cst_label'][R2I[r]] for r in T['rid']}
rid = [r for r in T['rid'] if np.isfinite(lab[r]) and 100 <= lab[r] <= 1200 and all(r in c.index for c in C.values()) and r in v1.index]
y = np.array([lab[r] for r in rid]); yb = y >= 300; tr = np.array(['Prime' if T['arm'][R2I[r]] == 'Prime_FULL' else 'TREX' for r in rid])
S = {'Label-free FundusThick (15)': np.mean([C[t].loc[rid, 'cal'].values for t in LF], 0), 'Varadarajan, OCT-derived labels': v1.loc[rid, 'p_cidme'].values}
for nm, s in S.items():
    a = {t: roc_auc_score(yb[tr == t], s[tr == t]) for t in ('Prime', 'TREX')}; st = (a['Prime'] * (tr == 'Prime').sum() + a['TREX'] * (tr == 'TREX').sum()) / len(tr)
    extra = '' if 'Varadarajan' in nm else ' | ' + ' '.join(f'{t}: r {pearsonr(y[tr == t], s[tr == t])[0]:.3f} MAE {np.abs(y[tr == t] - s[tr == t]).mean():.1f}' for t in ('Prime', 'TREX'))
    print(f'{nm}: n {len(rid)} pooled {roc_auc_score(yb, s):.3f} Prime {a["Prime"]:.3f} TREX {a["TREX"]:.3f} stratified {st:.3f}{extra}')
