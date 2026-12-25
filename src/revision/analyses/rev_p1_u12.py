"""REV P1-13 follow-up for the paper: U defined as U12 (aleatoric term from the 12 networks that predict a variance, epistemic term from all 15).
Referral table, matched-burden comparison with patient-bootstrap CIs (1000), AURC, Gaussian coverage, all with U12. Saved predictions only."""
import os, sys, numpy as np
src = open(os.path.join(os.path.dirname(os.path.abspath(__file__)), 'rev_p1_cpu.py')).read(); g = {'__file__': __file__}
exec(src[:src.index('# ---- P1-17')], g)
y, yb, pc, U12, B, fold, rid = g['y'], g['yb'], g['pc'], g['U12'], g['B'], g['fold'], g['rid']; c15, ebr = g['c15'], g['ebr']
def curve(score, idx):
    o = idx[np.argsort(-score[idx])]; n = len(o); res = []
    for f in np.linspace(0, 0.5, 501):
        nref = int(round(f * n)); ref = np.zeros(n, bool); ref[:nref] = True; kept_pos = (~ref) & (pc[o] >= 300)
        res.append(((ref | kept_pos).mean(), ((ref | kept_pos) & (y[o] >= 300)).sum() / max((y[o] >= 300).sum(), 1)))
    return np.array(res)
def sens_at(score, idx, burden=0.241):
    c = curve(score, idx); ok = c[:, 0] <= burden + 1e-9; return c[ok, 1].max() if ok.any() else np.nan
def aurc(score):                                       # most certain first; risk = ci-DME misclassification at 300 um among the kept visits
    o = np.argsort(score); err = ((pc[o] >= 300) != yb[o]).astype(float); return float(np.mean(np.cumsum(err) / np.arange(1, len(o) + 1)))
n = len(rid); L = ['# REV P1 U12 (paper definition of U)', '', f'n = {n}, ci-DME {yb.sum()}; corr(U12, predicted CST) r = {np.corrcoef(U12, pc)[0, 1]:.2f}',
     f'Gaussian +-1.96 U12 coverage {100 * np.mean(np.abs(y - pc) <= 1.96 * U12):.1f}%, mean half-width {1.96 * U12.mean():.1f} um; >400 um {100 * np.mean((np.abs(y - pc) <= 1.96 * U12)[y > 400]):.1f}%, ci-DME {100 * np.mean((np.abs(y - pc) <= 1.96 * U12)[yb]):.1f}%',
     f'AURC: U12 {aurc(U12):.3f}, FundusThick spread {aurc(c15.std(0)):.3f}, Ebrahimi seed spread {aurc(ebr.std(0)):.3f}, saved U {aurc(g["Usaved"]):.3f}', '',
     '## Referral by U12', '', '| kept | referred | ci-DME among referred | burden % | kept ci-DME detected | system sens % | random % | spec kept % | CST MAE kept |', '|---|---|---|---|---|---|---|---|---|']
o = np.argsort(-U12); P = yb.sum()
for keep in (1.0, 0.9, 0.8, 0.7):
    nref = int(round((1 - keep) * n)); ref = np.zeros(n, bool); ref[o[:nref]] = True; k = ~ref; kp = k & (pc >= 300)
    det = (kp & yb).sum(); sens = (det + (ref & yb).sum()) / P; rnd = (P * (1 - keep) + P * keep * ((pc >= 300) & yb).sum() / P) / P
    spec = ((~(pc >= 300)) & ~yb & k).sum() / max((~yb & k).sum(), 1)
    L.append(f'| {100 * keep:.0f}% | {nref} | ' + (f'{(ref & yb).sum()} ({100 * (ref & yb).sum() / max(nref, 1):.1f}%)' if nref else '–') + f' | {100 * (ref | kp).mean():.1f} | {det} / {(k & yb).sum()} | {100 * sens:.1f} | {100 * rnd:.1f} | {100 * spec:.1f} | {np.abs(y[k] - pc[k]).mean():.1f} |')
allix = np.arange(n); near = -np.abs(pc - 300); pol = {'U12': U12, 'predicted CST (thickest first)': pc, 'closest to 300 um': near}
base = {k: sens_at(v, allix) for k, v in pol.items()}
d = np.array([sens_at(U12, b) - sens_at(pc, b) for b in B]); lo, hi = np.nanpercentile(d, [2.5, 97.5])
L += ['', '## Matched total OCT burden 24.1%', '', *[f'- system sensitivity, rank by {k}: {100 * v:.1f}%' for k, v in base.items()],
      f'- U12 - CST: {100 * (base["U12"] - base["predicted CST (thickest first)"]):+.1f} points, patient bootstrap 95% CI [{100 * lo:+.1f}, {100 * hi:+.1f}] (1000 resamples, seed 0)']
OUT = g['OUT']; open(f'{OUT}/REV_P1_U12.md', 'w').write('\n'.join(L) + '\n'); print('\n'.join(L))
