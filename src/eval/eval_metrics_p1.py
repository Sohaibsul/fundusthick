"""Paper 1 extended metrics from the saved out-of-fold predictions (no training).
Maps (all test visits with a target): RMSE, MAE, SSIM and PSNR (maps scaled to [0,1] over 150-600 um, as SSIM needs a fixed range),
MAE in the ETDRS central 1 mm, inner (1-3 mm) and outer (3-6 mm) rings. CST (759 labelled visits): ICC(2,1), Lin's CCC, RMSE, MAE by
thickness range. ci-DME: AUPRC, PPV, NPV, F1, sensitivity at 90% specificity, paired DeLong tests, Brier score, calibration and decision
curves (probabilistic models). Uncertainty: coverage of the 95% interval CST +- 1.96 U, risk-coverage curve and AURC (DME error rate).
Writes stage_a/results/METRICS_P1.md and reports/paper_figs/paper1/fig_p1_calib.{pdf,png}."""
import os, sys
import numpy as np, pandas as pd, matplotlib
matplotlib.use('Agg'); import matplotlib.pyplot as plt
from scipy.stats import norm
from sklearn.metrics import roc_auc_score, average_precision_score
from scipy.ndimage import gaussian_filter


def ssim(a, b, data_range=1.0, sigma=1.5):
    """Standard SSIM (Wang et al. 2004) with a Gaussian window (sigma 1.5), K1 0.01, K2 0.03, mean over the map."""
    c1, c2 = (0.01 * data_range) ** 2, (0.03 * data_range) ** 2; f = lambda x: gaussian_filter(x, sigma)
    ma, mb = f(a), f(b); va, vb, cab = f(a * a) - ma ** 2, f(b * b) - mb ** 2, f(a * b) - ma * mb
    return float(np.mean(((2 * ma * mb + c1) * (2 * cab + c2)) / ((ma ** 2 + mb ** 2 + c1) * (va + vb + c2))))
sys.path.insert(0, os.path.dirname(__file__)); import eval_odf as E  # noqa: E402
V7 = E.V7; R = os.path.join(V7, 'stage_a', 'results'); FIG = os.path.join(V7, 'reports', 'paper_figs', 'paper1')
T = E.T; R2I = E.R2I; BASE = ['odf_ebr', 'odf_ebrtok', 'odf_ebrtok_zs', 'odf_ebrtok_rfg', 'odf_ebrtok_dinol']; ENS = BASE + [f'{t}_s{s}' for s in (1, 2) for t in BASE]


def maps(tag):
    mu = {}
    for k in range(5):
        z = np.load(os.path.join(R, 'odf', f'{tag}_fold{k}.npz'), allow_pickle=True)
        for i, r in enumerate(z['test_rid']): mu[r] = z['test_mu'][i].astype(np.float32)
    return mu


def map_metrics(mu):
    rows = []; G = 56; yy, xx = np.mgrid[0:G, 0:G]
    for r, m in mu.items():
        t = T['thick_fixed'][R2I[r]].astype(np.float32); ok = np.isfinite(t)
        if ok.sum() < 500: continue
        ys, xs = np.where(ok); side = xs.max() - xs.min() + 1; mm = 6.0 / side; cy, cx = (ys.min() + ys.max()) / 2, (xs.min() + xs.max()) / 2
        rad = np.hypot(yy - cy, xx - cx) * mm; e = np.abs(m - t)
        a = np.clip((np.where(ok, t, m) - 150) / 450, 0, 1); b = np.clip((m - 150) / 450, 0, 1); sl = (slice(ys.min(), ys.max() + 1), slice(xs.min(), xs.max() + 1))
        mse = np.mean(((a - b)[ok]) ** 2)
        rows.append([np.sqrt(np.mean(((m - t)[ok]) ** 2)), e[ok].mean(), ssim(a[sl], b[sl], data_range=1.0), 10 * np.log10(1 / max(mse, 1e-12)),
                     e[ok & (rad <= 0.5)].mean(), e[ok & (rad > 0.5) & (rad <= 1.5)].mean(), e[ok & (rad > 1.5) & (rad <= 3.0)].mean()])
    return np.nanmean(np.array(rows), 0), len(rows)


def ccc(y, p): return 2 * np.cov(y, p, bias=True)[0, 1] / (y.var() + p.var() + (y.mean() - p.mean()) ** 2)


def icc21(y, p):
    X = np.stack([y, p], 1); n, k = X.shape; gm = X.mean(); msr = k * ((X.mean(1) - gm) ** 2).sum() / (n - 1); msc = n * ((X.mean(0) - gm) ** 2).sum() / (k - 1)
    sse = ((X - X.mean(1, keepdims=True) - X.mean(0, keepdims=True) + gm) ** 2).sum(); mse = sse / ((n - 1) * (k - 1))
    return (msr - mse) / (msr + (k - 1) * mse + k * (msc - mse) / n)


def delong(y, s1, s2):
    """Paired DeLong test: AUROC difference s1 - s2 and two-sided p-value."""
    pos, neg = y == 1, y == 0; m, n = pos.sum(), neg.sum(); V = []
    for s in (s1, s2):
        a, b = s[pos], s[neg]; psi = (a[:, None] > b[None, :]) + 0.5 * (a[:, None] == b[None, :]); V.append((psi.mean(1), psi.mean(0), psi.mean()))
    s10 = np.cov(np.stack([V[0][0], V[1][0]])); s01 = np.cov(np.stack([V[0][1], V[1][1]])); S = s10 / m + s01 / n
    d = V[0][2] - V[1][2]; var = S[0, 0] + S[1, 1] - 2 * S[0, 1]; return d, 2 * (1 - norm.cdf(abs(d) / np.sqrt(var)))


def cls(y, s, thr=None):
    out = dict(auroc=roc_auc_score(y, s), auprc=average_precision_score(y, s))
    fpr_order = np.sort(s[y == 0]); t90 = fpr_order[int(np.ceil(0.9 * len(fpr_order))) - 1]; out['sens@90spec'] = np.mean(s[y == 1] > t90)
    if thr is not None:
        p = s >= thr; tp, fp, fn, tn = (p & (y == 1)).sum(), (p & (y == 0)).sum(), (~p & (y == 1)).sum(), (~p & (y == 0)).sum()
        out.update(ppv=tp / max(tp + fp, 1), npv=tn / max(tn + fn, 1), f1=2 * tp / max(2 * tp + fp + fn, 1), sens=tp / max(tp + fn, 1), spec=tn / max(tn + fp, 1))
    return out


def main():
    ens = pd.read_csv(os.path.join(R, 'ens15_oof.csv')).set_index('rid'); hyb = pd.read_csv(os.path.join(R, 'hybrid_plus_ens15_oof.csv')).set_index('rid')
    var = pd.read_csv(os.path.join(R, 'odf', 'varadarajan_oof.csv')).set_index('rid')
    deep = E.cst_metrics(E.cst_oof(E.load('odf_deeprt'))).set_index('rid'); ebr = E.cst_metrics(E.cst_oof(E.load('odf_ebr'))).set_index('rid'); one = E.cst_metrics(E.cst_oof(E.load('odf_ebrtok_multi'))).set_index('rid')
    rid = sorted(set(ens.index) & set(hyb.index) & set(var.index) & set(deep.index) & set(ebr.index) & set(one.index)); y = ens.loc[rid, 'y'].values; yb = (y >= 300).astype(int)
    L = ['# Paper 1: extended metrics (out of fold)', '']
    # maps
    L += ['## Thickness maps (all test visits with an OCT target)', '', '| Model | n | RMSE | MAE | SSIM | PSNR (dB) | MAE centre 1 mm | MAE inner ring | MAE outer ring |', '|---|---|---|---|---|---|---|---|---|']
    MU = {t: maps(t) for t in ENS + ['odf_deeprt', 'odf_ebrtok_multi']}; common = set.intersection(*[set(m) for m in MU.values()])
    ensmap = {r: np.mean([MU[t][r] for t in ENS], 0) for r in common}
    for nm, mu in (('DeepRT (Holmberg 2020)', {r: MU['odf_deeprt'][r] for r in common}), ('Ebrahimi 2026 U-Net', {r: MU['odf_ebr'][r] for r in common}),
                   ('FundusThick, single', {r: MU['odf_ebrtok_multi'][r] for r in common}), ('FundusThick, ensemble', ensmap)):
        v, n = map_metrics(mu); L.append(f'| {nm} | {n} | ' + ' | '.join(f'{x:.2f}' if i in (2,) else f'{x:.1f}' for i, x in enumerate(v)) + ' |')
    # CST agreement
    L += ['', '## CST agreement (759 labelled visits)', '', '| Model | Pearson r | ICC(2,1) | Lin CCC | RMSE | MAE | MAE <250 | MAE 250-300 | MAE 300-400 | MAE >400 |', '|---|---|---|---|---|---|---|---|---|---|']
    bins = [(0, 250), (250, 300), (300, 400), (400, 2000)]; ns = [((y >= a) & (y < b)).sum() for a, b in bins]
    for nm, d in (('DeepRT', deep), ('Ebrahimi U-Net', ebr), ('FundusThick, single', one), ('FundusThick, ensemble', ens), ('FundusThick+', hyb)):
        p = d.loc[rid, 'cal'].values; e = np.abs(p - y)
        L.append(f'| {nm} | {np.corrcoef(y, p)[0, 1]:.3f} | {icc21(y, p):.3f} | {ccc(y, p):.3f} | {np.sqrt(np.mean((p - y) ** 2)):.1f} | {e.mean():.1f} | ' + ' | '.join(f'{e[(y >= a) & (y < b)].mean():.1f}' for a, b in bins) + ' |')
    L += [f'Visits per range: {ns}']
    # classification
    S = {'DeepRT': deep.loc[rid, 'cal'].values, 'Varadarajan 2020': var.loc[rid, 'p_cidme'].values, 'Ebrahimi U-Net': ebr.loc[rid, 'cal'].values,
         'FundusThick, single': one.loc[rid, 'cal'].values, 'FundusThick, ensemble': ens.loc[rid, 'cal'].values, 'FundusThick+': hyb.loc[rid, 'prob'].values}
    TH = {'DeepRT': 300, 'Varadarajan 2020': 0.5, 'Ebrahimi U-Net': 300, 'FundusThick, single': 300, 'FundusThick, ensemble': 300, 'FundusThick+': 0.5}
    L += ['', f'## ci-DME ({yb.sum()} of {len(yb)} positive)', '', '| Model | AUROC | AUPRC | Sens@90% spec | Sens | Spec | PPV | NPV | F1 |', '|---|---|---|---|---|---|---|---|---|']
    for nm, s in S.items():
        c = cls(yb, s, TH[nm]); L.append(f'| {nm} | {c["auroc"]:.3f} | {c["auprc"]:.3f} | {100 * c["sens@90spec"]:.1f} | {100 * c["sens"]:.1f} | {100 * c["spec"]:.1f} | {100 * c["ppv"]:.1f} | {100 * c["npv"]:.1f} | {c["f1"]:.3f} |')
    L += ['', 'Paired DeLong tests (AUROC difference, two-sided p):']
    for a, b in (('FundusThick, ensemble', 'Varadarajan 2020'), ('FundusThick, ensemble', 'Ebrahimi U-Net'), ('FundusThick, ensemble', 'DeepRT'), ('FundusThick+', 'Varadarajan 2020'), ('FundusThick, ensemble', 'FundusThick, single')):
        d, p = delong(yb, S[a], S[b]); L.append(f'- {a} vs {b}: {d:+.3f}, p = {p:.4f}')
    # calibration, decision curve (probabilistic models)
    P = {'Varadarajan 2020': S['Varadarajan 2020'], 'FundusThick+': S['FundusThick+']}
    L += ['', '## Calibration of DME probabilities', '', '| Model | Brier score | Brier (prevalence-only) | ECE (10 bins) |', '|---|---|---|---|']
    for nm, p in P.items():
        bins_ = np.clip((p * 10).astype(int), 0, 9); ece = sum(abs(p[bins_ == k].mean() - yb[bins_ == k].mean()) * (bins_ == k).mean() for k in range(10) if (bins_ == k).any())
        L.append(f'| {nm} | {np.mean((p - yb) ** 2):.4f} | {np.mean((yb.mean() - yb) ** 2):.4f} | {ece:.3f} |')
    # uncertainty
    U = ens.loc[rid, 'sd'].values; pe = ens.loc[rid, 'cal'].values; cov95 = np.mean(np.abs(y - pe) <= 1.96 * U)
    o = np.argsort(U); err = ((pe >= 300) != (y >= 300)).astype(float)[o]; cs = np.arange(1, len(o) + 1); risk = np.cumsum(err) / cs; aurc = risk.mean()
    rnd = np.mean([np.mean(np.cumsum(err[np.random.default_rng(i).permutation(len(err))]) / cs) for i in range(200)]); orc = np.mean(np.cumsum(np.sort(err)) / cs)
    L += ['', '## Uncertainty', '', f'- Coverage of CST +- 1.96 U: {100 * cov95:.1f}% (nominal 95%)',
          f'- AURC of the DME error rate: ours {aurc:.4f}, random {rnd:.4f}, oracle {orc:.4f} (lower is better)',
          f'- DME error rate among the 80% most certain visits: {100 * risk[int(0.8 * len(o)) - 1]:.1f}% (all visits {100 * err.mean():.1f}%)']
    open(os.path.join(R, 'METRICS_P1.md'), 'w').write('\n'.join(L) + '\n'); print('\n'.join(L))
    # figure: calibration, decision curve, risk-coverage
    plt.rcParams.update({'font.size': 8, 'axes.spines.top': False, 'axes.spines.right': False}); fig, ax = plt.subplots(1, 3, figsize=(10.5, 3.0))
    col = {'Varadarajan 2020': '#2CA02C', 'FundusThick+': '#7A0019'}
    for nm, p in P.items():
        q = np.quantile(p, np.linspace(0, 1, 9)); idx = np.clip(np.searchsorted(q, p, side='right') - 1, 0, 7)
        mp = [p[idx == k].mean() for k in range(8) if (idx == k).any()]; fy = [yb[idx == k].mean() for k in range(8) if (idx == k).any()]
        ax[0].plot(mp, fy, 'o-', color=col[nm], ms=3.5, lw=1.2, label=nm)
    ax[0].plot([0, 1], [0, 1], color='0.6', ls='--', lw=0.8); ax[0].set(xlabel='Predicted DME probability', ylabel='Observed DME fraction', title='(a) Calibration'); ax[0].legend(frameon=False, fontsize=7)
    ts = np.linspace(0.02, 0.6, 59); prev = yb.mean()
    for nm, p in P.items():
        nb = [((p >= t) & (yb == 1)).mean() - ((p >= t) & (yb == 0)).mean() * t / (1 - t) for t in ts]; ax[1].plot(ts, nb, color=col[nm], lw=1.4, label=nm)
    ax[1].plot(ts, [prev - (1 - prev) * t / (1 - t) for t in ts], color='0.5', lw=0.9, ls=':', label='refer all to OCT'); ax[1].axhline(0, color='0.3', lw=0.8, label='refer none')
    ax[1].set(xlabel='Threshold probability', ylabel='Net benefit', title='(b) Decision curve', ylim=(-0.02, prev + 0.01)); ax[1].legend(frameon=False, fontsize=6.5)
    x = 100 * cs / len(cs); k0 = int(0.05 * len(cs)); ax[2].plot(x[k0:], 100 * risk[k0:], color='#C8102E', lw=1.5, label=f'uncertainty U (AURC {aurc:.3f})'); ax[2].axhline(100 * err.mean(), color='0.5', ls='--', lw=0.9, label=f'random ({rnd:.3f})')
    ax[2].plot(x[k0:], (100 * np.cumsum(np.sort(err)) / cs)[k0:], color='0.3', ls=':', lw=0.9, label=f'oracle ({orc:.3f})')
    ax[2].set(xlabel='Visits kept by the model (%)', ylabel='DME error rate among kept (%)', title='(c) Risk-coverage', ylim=(0, 25)); ax[2].legend(frameon=False, fontsize=6.5, loc='upper left')
    fig.tight_layout()
    for ext in ('pdf', 'png'): fig.savefig(os.path.join(FIG, f'fig_p1_calib.{ext}'), dpi=300, bbox_inches='tight')


if __name__ == '__main__':
    main()
