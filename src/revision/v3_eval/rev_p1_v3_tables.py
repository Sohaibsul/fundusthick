"""REV P1-1 tables on v3 targets (pre-registered: main tables move to v3 for every method; v1 to the supplement).
Same code paths as the paper: per-network validation-fold calibration (ev_odf.cst_oof), Hybrid+ = eval_odf_plus.hybrid_plus with the
token members, maps vs the refined (v3) targets, patient-cluster bootstrap 1000 seed 0 for CIs. usage: rev_p1_v3_tables.py <v1|v3>"""
import os, sys, numpy as np, pandas as pd
from scipy.stats import pearsonr
from sklearn.metrics import roc_auc_score, average_precision_score, roc_curve
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); import ev_odf as E
import rev_p1_cpu2_maps as MP
SET = sys.argv[1]; V7 = E.V7; RS = os.path.join(V7, 'stage_a', 'results'); V3 = '/mnt/cuanet/folder2/disk2/CUA-Net-v10_phase32/stage_a_v3'
E.T = {k: E.T[k] for k in E.T.files}; T = E.T; R2I = E.R2I
if SET == 'v3': E.RD = os.path.join(V3, 'results', 'odf'); TT = np.load(os.path.join(V3, 'cache', 'odf_targets.npz'), allow_pickle=True)['thick_fixed']
else: TT = T['thick_fixed']
TOK = ['f', 'zs', 'rfg', 'dinol']
def tg(kind, e=None, s=0):
    if SET == 'v1':
        base = {'ebr': 'odf_ebr', 'multi': 'odf_ebrtok_multi', 'deeprt': 'odf_deeprt', 'tok': 'odf_ebrtok' if e == 'f' else f'odf_ebrtok_{e}', 'lf': f'rev_tok_{e}_nobm'}[kind]
        if kind == 'lf': return f'{base}_s{s}'
    else:
        base = {'ebr': 'v3_ebr', 'multi': 'v3_multi', 'deeprt': 'v3_deeprt', 'tok': f'v3_ebrtok_{e}', 'lf': f'v3_lf_{e}'}[kind]
        if kind == 'lf': return f'{base}_s{s}'
    return base + ('' if s == 0 else f'_s{s}')
EBR3 = [tg('ebr', s=s) for s in range(3)]; TOKS = [tg('tok', e, s) for e in TOK for s in range(3)]
M = {'DeepRT': [tg('deeprt')], 'Ebrahimi, single': [tg('ebr')], 'Ebrahimi, seed average': [tg('ebr', s=s) for s in range(15)],
     'FundusThick, single network': [tg('multi')], 'FundusThick, token networks only': TOKS, 'FundusThick': EBR3 + TOKS,
     'FundusThick, without biomarker labels': EBR3 + [tg('lf', e, s) for e in TOK for s in range(3)]}
D = {t: E.load(t) for t in sorted(set(sum(M.values(), [])))}; C = {t: E.cst_oof(D[t]).set_index('rid') for t in D}
lab = {r: T['cst_label'][R2I[r]] for r in T['rid']}
rid = [r for r in T['rid'] if np.isfinite(lab[r]) and 100 <= lab[r] <= 1200 and all(r in c.index for c in C.values())]
y = np.array([lab[r] for r in rid]); yb = y >= 300; pat = np.array([T['patient'][R2I[r]] for r in rid])
tr = np.array(['Prime' if T['arm'][R2I[r]] == 'Prime_FULL' else 'TREX' for r in rid]); fold = np.array([T['fold'][R2I[r]] for r in rid])
S, P = {}, {}
for k, v in M.items(): S[k] = np.mean([C[t].loc[rid, 'cal'].values for t in v], 0)
# constant median of the training folds
med = {k: np.median([lab[r] for r in T['rid'] if np.isfinite(lab[r]) and 100 <= lab[r] <= 1200 and T['fold'][R2I[r]] != k]) for k in range(5)}
S['Constant median'] = np.array([med[f] for f in fold])
# Varadarajan (probabilities)
vcl = pd.read_csv(os.path.join(RS, 'odf', 'varadarajan_oof.csv')).set_index('rid'); vo = pd.read_csv(os.path.join(RS, 'odf', 'varadarajan_octlab_oof.csv' if SET == 'v1' else 'varadarajan_v3octlab_oof.csv')).set_index('rid')
P['Varadarajan, clinical labels'] = vcl.loc[rid, 'p_cidme'].values; P['Varadarajan, OCT-derived labels'] = vo.loc[rid, 'p_cidme'].values
# Hybrid+ (FundusThick+), same function as the paper
sys.modules['eval_odf'] = E; sys.path.insert(0, os.path.join(V7, 'stage_a', 'code')); import eval_odf_plus as PL   # paper code, review ev_odf paths
h = PL.hybrid_plus(D[tg('tok', 'f')], [PL.map_feats(D[t]) for t in TOKS]).set_index('rid')
S['FundusThick+'] = h.loc[rid, 'cal'].values; P['FundusThick+'] = h.loc[rid, 'prob'].values
def met(k, ix):
    s = S.get(k); p = P.get(k); sc = p if p is not None else s; o = {}
    yy, bb, tt = y[ix], yb[ix], tr[ix]; scc = sc[ix]
    o['auc'] = roc_auc_score(bb, scc) if k != 'Constant median' else 0.5
    o['auprc'] = average_precision_score(bb, scc) if k != 'Constant median' else bb.mean()
    for t in ('Prime', 'TREX'):
        m_ = tt == t; o[f'{t}_auc'] = roc_auc_score(bb[m_], scc[m_]) if k != 'Constant median' else 0.5
        if s is not None: o[f'{t}_r'] = pearsonr(yy[m_], s[ix][m_])[0] if k != 'Constant median' else np.nan; o[f'{t}_mae'] = np.abs(yy[m_] - s[ix][m_]).mean()
    o['strat'] = sum(o[f'{t}_auc'] * (tt == t).sum() for t in ('Prime', 'TREX')) / len(tt)
    if s is not None:
        ss = s[ix]; o['r'] = pearsonr(yy, ss)[0] if k != 'Constant median' else np.nan; o['mae'] = np.abs(yy - ss).mean(); o['rmse'] = np.sqrt(np.mean((yy - ss) ** 2))
        o['mae400'] = np.abs(yy - ss)[yy > 400].mean(); pr = ss >= 300
        mu_, my = ss.mean(), yy.mean(); o['ccc'] = 2 * np.cov(yy, ss, bias=True)[0, 1] / (yy.var() + ss.var() + (my - mu_) ** 2)
        X = np.column_stack([yy, ss]); n, kk = X.shape; gm = X.mean(); msr = kk * ((X.mean(1) - gm) ** 2).sum() / (n - 1); msc = n * ((X.mean(0) - gm) ** 2).sum() / (kk - 1)
        mse = ((X - X.mean(1, keepdims=True) - X.mean(0, keepdims=True) + gm) ** 2).sum() / ((n - 1) * (kk - 1)); o['icc'] = (msr - mse) / (msr + (kk - 1) * mse + kk * (msc - mse) / n)
    else: pr = p[ix] >= 0.5
    o['sens'] = 100 * (pr & bb).sum() / bb.sum(); o['spec'] = 100 * (~pr & ~bb).sum() / (~bb).sum()
    if k != 'Constant median': fpr, tpr, _ = roc_curve(bb, scc); o['sens90'] = 100 * tpr[fpr <= 0.10].max()
    return o
ALL = np.arange(len(y)); up = np.unique(pat); idx = {p_: np.where(pat == p_)[0] for p_ in up}; rng = np.random.default_rng(0); B = []
while len(B) < 1000:
    ii = np.concatenate([idx[p_] for p_ in rng.choice(up, len(up))])
    if all(yb[ii][tr[ii] == t].any() and (~yb[ii][tr[ii] == t]).any() for t in ('Prime', 'TREX')): B.append(ii)
ORDER = ['Constant median', 'DeepRT', 'Varadarajan, clinical labels', 'Varadarajan, OCT-derived labels', 'Ebrahimi, single', 'Ebrahimi, seed average',
         'FundusThick, single network', 'FundusThick, token networks only', 'FundusThick', 'FundusThick, without biomarker labels', 'FundusThick+']
R = {}
for k in ORDER:
    pt = met(k, ALL); bs = [met(k, ii) for ii in B] if k != 'Constant median' else []
    R[k] = {m: (pt[m], (np.nanpercentile([b[m] for b in bs], 2.5), np.nanpercentile([b[m] for b in bs], 97.5)) if bs else None) for m in pt}
# maps
MPR = MP.map_table(SET, E, TT, {k: M[k] for k in ['DeepRT', 'Ebrahimi, single', 'Ebrahimi, seed average', 'FundusThick, single network', 'FundusThick']})
import json; out = f'/mnt/cuanet/folder2/disk2/CUA-Net-v10_phase32/results/review/papers/P1_TABLES_{SET}.json'
json.dump(dict(n=len(y), n_pos=int(yb.sum()), prime=int((tr == 'Prime').sum()), prime_pos=int(yb[tr == 'Prime'].sum()), trex=int((tr == 'TREX').sum()), trex_pos=int(yb[tr == 'TREX'].sum()),
               cst={k: {m: [float(v[0]), None if v[1] is None else [float(v[1][0]), float(v[1][1])]] for m, v in d.items()} for k, d in R.items()}, maps=MPR), open(out, 'w'), indent=1)
for k in ORDER:
    d = R[k]; print(f"{k:40s} pooled {d['auc'][0]:.3f} strat {d['strat'][0]:.3f} P {d['Prime_auc'][0]:.3f} T {d['TREX_auc'][0]:.3f}" + (f" r {d['r'][0]:.3f} mae {d['mae'][0]:.1f} Pmae {d['Prime_mae'][0]:.1f} Tmae {d['TREX_mae'][0]:.1f} icc {d['icc'][0]:.3f}" if 'mae' in d else ''))
for k, v in MPR['rows'].items(): print('MAP', k, ' '.join(f'{x:.2f}' for x in v))
np.savez(f'/mnt/cuanet/folder2/disk2/CUA-Net-v10_phase32/results/review/papers/P1_SCORES_{SET}.npz', y=y, pat=pat, tr=tr, rid=np.array(rid, dtype=object),
         **{'S_' + k: v for k, v in S.items()}, **{'P_' + k: v for k, v in P.items()})
