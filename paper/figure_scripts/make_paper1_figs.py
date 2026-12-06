"""Paper 1 (Stage A) result figures from the saved out-of-fold predictions (no model is run).
fig_p1_qualitative : IR fundus with the OCT cube box, OCT target thickness, ensemble prediction, |error|, predicted uncertainty, and the
                     per-B-scan DRT/ME probability drawn on the fundus next to the graders' labels (best-predicted labelled visits).
fig_p1_scatter     : predicted vs clinical CST and Bland-Altman (ens5, 759 visits).
fig_p1_roc         : ci-DME ROC curves of the re-implemented baselines and ours.
fig_p1_referral    : uncertainty-guided referral curves.
fig_p1_ablation    : component ablation (CST r with 95% CI, DME AUROC).
Writes pdf + png into reports/paper_figs/paper1/."""
import os, sys
import numpy as np, pandas as pd, matplotlib
matplotlib.use('Agg'); import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle
from sklearn.metrics import roc_curve, roc_auc_score
V7 = '/media/sohaibsuleman/disk2/CUA-Net-v7_novelty'; V6 = '/media/sohaibsuleman/disk2/CUA-Net-v6_2026'; R = os.path.join(V7, 'stage_a', 'results')
sys.path.insert(0, os.path.join(V7, 'stage_a', 'code')); import eval_odf as E  # noqa: E402
OUT = os.path.join(V7, 'reports', 'paper_figs', 'paper1'); os.makedirs(OUT, exist_ok=True)
plt.rcParams.update({'font.family': 'DejaVu Sans', 'font.size': 8, 'axes.spines.top': False, 'axes.spines.right': False, 'axes.titlesize': 8.5})
C = dict(ours='#C8102E', hyb='#7A0019', ebr='#1F77B4', deeprt='#7F7F7F', var='#2CA02C', grid='#E6E6E6')
TAGS = ['odf_ebr', 'odf_ebrtok', 'odf_ebrtok_zs', 'odf_ebrtok_rfg', 'odf_ebrtok_dinol']; TAGS15 = TAGS + [f'{t}_s{s}' for s in (1, 2) for t in TAGS]; T = np.load(os.path.join(V7, 'cache', 'odf_targets.npz'), allow_pickle=True)
R2I = {r: i for i, r in enumerate(T['rid'])}


def save(fig, name):
    for ext in ('pdf', 'png'): fig.savefig(os.path.join(OUT, f'{name}.{ext}'), dpi=300, bbox_inches='tight')
    plt.close(fig); print('saved', name)


def test_maps(tag):
    mu, sd, bp, rid = {}, {}, {}, []
    for k in range(5):
        z = np.load(os.path.join(R, 'odf', f'{tag}_fold{k}.npz'), allow_pickle=True)
        for i, r in enumerate(z['test_rid']): mu[r] = z['test_mu'][i].astype(np.float32); sd[r] = z['test_sd'][i].astype(np.float32); bp[r] = z['test_bp'][i]
    return mu, sd, bp


def qualitative():
    M = [test_maps(t) for t in TAGS]; common = set.intersection(*[set(m[0]) for m in M])
    lab = [r for r in common if np.isfinite(T['cst_label'][R2I[r]]) and (T['bm'][R2I[r]][:, 10] >= 0).any()]
    rows = []; bix = 7   # DRT/ME position in BM_USE
    for r in lab:
        tgt = T['thick_fixed'][R2I[r]].astype(np.float32); mus = np.stack([m[0][r] for m in M]); mu = mus.mean(0)
        ok = np.isfinite(tgt); gl = T['bm'][R2I[r]][:, 10]; pb = np.stack([m[2][r][:, bix] for m in M[1:]]).mean(0); v = gl >= 0
        agree = float(np.mean((pb[v] > 0.5) == (gl[v] == 1))) if v.any() else 0.0
        rows.append((r, float(np.nanmean(np.abs(mu - tgt)[ok])), T['cst_label'][R2I[r]], agree, int((gl == 1).sum())))
    df = pd.DataFrame(rows, columns=['rid', 'mae', 'cst', 'agree', 'npos']); df['score'] = df.mae + 40 * (1 - df.agree)
    dme = df[(df.cst >= 300) & (df.npos > 0)].nsmallest(2, 'score'); nod = df[(df.cst < 300) & (df.npos == 0)].nsmallest(2, 'score')
    med = df.iloc[[int((df.mae - df.mae.median()).abs().values.argmin())]]; bad = df.iloc[[int((df.mae - df.mae.quantile(0.95)).abs().values.argmin())]]
    pick = list(nod.rid) + list(dme.rid) + list(med.rid) + list(bad.rid); tagrow = ['best', 'best', 'best', 'best', 'median case', 'failure case (95th pct)']; print(df.set_index('rid').loc[pick])
    fig = plt.figure(figsize=(10.5, 2.0 * len(pick) + 0.5)); gs = fig.add_gridspec(len(pick) + 1, 6, height_ratios=[1] * len(pick) + [0.06], wspace=0.06, hspace=0.22)
    ax = np.array([[fig.add_subplot(gs[i, c]) for c in range(6)] for i in range(len(pick))])
    for i, r in enumerate(pick):
        j = R2I[r]; ir = np.load(os.path.join(V6, 'cache', 'olives_u8_v2', f'{r}.npz'))['ir']; tgt = T['thick_fixed'][j].astype(np.float32)
        mus = np.stack([m[0][r] for m in M]); sds = np.stack([m[1][r] for m in M]); mu = mus.mean(0)
        sd = np.sqrt((np.exp(sds) if sds.max() < 10 and sds.min() < 0 else sds ** 2).mean(0) + mus.var(0))
        ok = np.isfinite(tgt); err = np.where(ok, np.abs(mu - tgt), np.nan); box = (~np.isnan(tgt)); ys, xs = np.where(box)
        y0, y1, x0, x1 = ys.min(), ys.max(), xs.min(), xs.max(); crop = lambda a: a[y0:y1 + 1, x0:x1 + 1]
        ax[i, 0].imshow(ir); ax[i, 0].add_patch(Rectangle((x0 * 4, y0 * 4), (x1 - x0 + 1) * 4, (y1 - y0 + 1) * 4, fill=False, ec='#FFD60A', lw=1))
        im1 = ax[i, 1].imshow(crop(tgt), cmap='turbo', vmin=200, vmax=500); ax[i, 2].imshow(crop(np.where(ok, mu, np.nan)), cmap='turbo', vmin=200, vmax=500)
        im3 = ax[i, 3].imshow(crop(err), cmap='magma', vmin=0, vmax=80); im4 = ax[i, 4].imshow(crop(np.where(ok, sd, np.nan)), cmap='viridis', vmin=20, vmax=70)
        ax[i, 5].imshow(ir[y0 * 4:(y1 + 1) * 4, x0 * 4:(x1 + 1) * 4], cmap='gray')
        pb = np.stack([m[2][r][:, bix] for m in M[1:]]).mean(0); gl = T['bm'][j][:, 10]; rws = T['rows_fixed'][j]
        for b in range(49):
            yy = (rws[b] - y0) * 4 + 2
            if 0 <= yy < (y1 - y0 + 1) * 4:
                if pb[b] > 0.5: ax[i, 5].plot([0, (x1 - x0 + 1) * 4 - 1], [yy, yy], color='#E31A1C', lw=1.2, alpha=0.9)
                if gl[b] == 1: ax[i, 5].plot([(x1 - x0 + 1) * 4 + 2], [yy], marker='<', color='k', ms=2.5, clip_on=False)
        for a in ax[i]: a.set_xticks([]); a.set_yticks([]); [sp.set_visible(False) for sp in a.spines.values()]
        c = T['cst_label'][j]; ax[i, 0].set_ylabel(f"{tagrow[i] + chr(10) if i >= 4 else ''}{'ci-DME' if c >= 300 else 'no ci-DME'}\nCST {c:.0f} µm", fontsize=8)
        ax[i, 2].set_xlabel(f'map MAE {np.nanmean(err):.1f} µm', fontsize=7, labelpad=2)
    for a, t in zip(ax[0], ['IR fundus (input)\nbox = OCT area', 'OCT thickness\n(target)', 'Ours: predicted\nthickness', 'Absolute error', 'Ours: uncertainty σ', 'DRT/ME per B-scan\nred = ours, ◄ = graders']): a.set_title(t)
    for im, cols, lbl, tk in ((im1, slice(1, 3), 'retinal thickness (µm)', [200, 300, 400, 500]), (im3, slice(3, 4), 'error (µm)', [0, 40, 80]), (im4, slice(4, 5), 'σ (µm)', [20, 45, 70])):
        cax = fig.add_subplot(gs[len(pick), cols]); pos = cax.get_position(); cax.set_position([pos.x0 + 0.1 * pos.width, pos.y0, 0.8 * pos.width, pos.height])
        cb = fig.colorbar(im, cax=cax, orientation='horizontal', ticks=tk); cb.set_label(lbl, fontsize=7); cb.ax.tick_params(labelsize=6)
    save(fig, 'fig_p1_qualitative')


def scatter_ba():
    g = pd.read_csv(os.path.join(R, 'ens15_oof.csv')); y, p = g.y.values, g.cal.values; r = np.corrcoef(y, p)[0, 1]
    fig, ax = plt.subplots(1, 2, figsize=(7.2, 3.0)); d = y >= 300
    ax[0].scatter(y[~d], p[~d], s=6, alpha=0.5, c=C['ebr'], label='no ci-DME', lw=0); ax[0].scatter(y[d], p[d], s=8, alpha=0.7, c=C['ours'], label='ci-DME', lw=0)
    lim = [150, 650]; ax[0].plot(lim, lim, 'k--', lw=0.7); ax[0].axhline(300, color='0.6', lw=0.6, ls=':'); ax[0].axvline(300, color='0.6', lw=0.6, ls=':')
    ax[0].set(xlim=lim, ylim=lim, xlabel='Clinical CST (µm)', ylabel='Predicted CST from IR fundus (µm)', title=f'(a) Ensemble (15), 759 visits: r = {r:.3f}, MAE = {np.abs(y - p).mean():.1f} µm'); ax[0].legend(frameon=False, loc='upper left')
    m, df = (y + p) / 2, p - y; b, s = df.mean(), df.std(); ax[1].scatter(m, df, s=6, alpha=0.5, c=np.where(d, C['ours'], C['ebr']), lw=0)
    for v, ls in ((b, '-'), (b + 1.96 * s, '--'), (b - 1.96 * s, '--')): ax[1].axhline(v, color='k', lw=0.7, ls=ls)
    bb = dict(boxstyle='round,pad=0.15', fc='white', ec='none', alpha=0.9)
    ax[1].text(645, b + 1.96 * s + 8, f'+1.96 SD = {b + 1.96 * s:.0f} µm', ha='right', va='bottom', fontsize=6.5, bbox=bb)
    ax[1].text(645, b - 1.96 * s + 8, f'−1.96 SD = {b - 1.96 * s:.0f} µm', ha='right', va='bottom', fontsize=6.5, bbox=bb)
    ax[1].set(xlabel='Mean of clinical and predicted CST (µm)', ylabel='Predicted − clinical (µm)', title=f'(b) Bland–Altman: bias {b:+.1f} µm', xlim=lim)
    save(fig, 'fig_p1_scatter')


def roc():
    ens = pd.read_csv(os.path.join(R, 'ens15_oof.csv')).set_index('rid'); hyb = pd.read_csv(os.path.join(R, 'hybrid_plus_ens15_oof.csv')).set_index('rid')
    var = pd.read_csv(os.path.join(R, 'odf', 'varadarajan_oof.csv')).set_index('rid'); deep = E.cst_oof(E.load('odf_deeprt')).set_index('rid'); ebr = E.cst_oof(E.load('odf_ebr')).set_index('rid')
    rid = sorted(set(ens.index) & set(hyb.index) & set(var.index) & set(deep.index) & set(ebr.index)); y = (ens.loc[rid, 'y'].values >= 300).astype(int)
    S = [('Holmberg 2020 (DeepRT)', deep.loc[rid, 'cal'], C['deeprt'], '--'), ('Varadarajan 2020', var.loc[rid, 'p_cidme'], C['var'], '--'),
         ('Ebrahimi 2026 U-Net', ebr.loc[rid, 'cal'], C['ebr'], '--'), ('Ours: ensemble (no DME labels)', ens.loc[rid, 'cal'], C['ours'], '-'), ('Ours: Hybrid+', hyb.loc[rid, 'prob'], C['hyb'], '-')]
    fig, ax = plt.subplots(figsize=(3.6, 3.4))
    for n, s, c, ls in S:
        f, t, _ = roc_curve(y, s.values); ax.plot(f, t, color=c, ls=ls, lw=1.3 if ls == '-' else 1.0, label=f'{n} ({roc_auc_score(y, s.values):.3f})')
    ax.plot([0, 1], [0, 1], color='0.75', lw=0.6); ax.set(xlabel='1 − specificity', ylabel='Sensitivity', title=f'ci-DME from the IR fundus (n = {len(rid)}, same folds)')
    ax.legend(frameon=False, fontsize=6.5, loc='lower right'); save(fig, 'fig_p1_roc')


def referral():
    Cs = [E.cst_oof(E.load(t)).set_index('rid') for t in TAGS15]; rid = sorted(set.intersection(*[set(c.index) for c in Cs]))
    cal = np.stack([c.loc[rid, 'cal'].values for c in Cs]); sd = np.stack([np.nan_to_num(c.loc[rid, 'sd'].values) for c in Cs]); U = np.sqrt((sd ** 2).mean(0) + cal.var(0))
    y = np.array([T['cst_label'][R2I[r]] for r in rid]); ok = np.isfinite(y) & (y >= 100) & (y <= 1200); y, p, U = y[ok], cal.mean(0)[ok], U[ok]
    o = np.argsort(U); y, p = y[o], p[o]; d, pd_ = y >= 300, p >= 300; fr = np.linspace(0, 0.4, 41); sens, spec, mae = [], [], []
    for f in fr:
        n = int(round((1 - f) * len(y))); kd, kp = d[:n], pd_[:n]; sens.append(((kd & kp).sum() + d[n:].sum()) / d.sum()); spec.append((~kd & ~kp).sum() / max((~kd).sum(), 1)); mae.append(np.abs(y[:n] - p[:n]).mean())
    rnd = np.random.default_rng(0); rs = []
    for _ in range(200):
        q = rnd.permutation(len(y)); yy, pp = d[q], pd_[q]; rs.append([(((yy[:int(round((1 - f) * len(y)))] & pp[:int(round((1 - f) * len(y)))]).sum() + yy[int(round((1 - f) * len(y))):].sum()) / d.sum()) for f in fr])
    fig, ax = plt.subplots(1, 2, figsize=(7.2, 2.8)); x = 100 * fr
    ax[0].plot(x, 100 * np.array(sens), color=C['ours'], lw=1.6, label='refer by our uncertainty U'); ax[0].plot(x, 100 * np.mean(rs, 0), color='0.5', ls='--', lw=1, label='refer at random')
    ax[0].plot(x, 100 * np.array(spec), color=C['ebr'], lw=1.4, label='specificity among kept'); ax[0].axvline(20, color='0.7', ls=':', lw=0.8)
    ax[0].set(xlabel='Visits referred to OCT (%)', ylabel='%', title='(a) System ci-DME sensitivity / specificity', ylim=(70, 100)); ax[0].legend(frameon=False, fontsize=6.5, loc='lower right')
    ax[1].plot(x, mae, color=C['ours'], lw=1.6); ax[1].axvline(20, color='0.7', ls=':', lw=0.8); ax[1].set(xlabel='Visits referred to OCT (%)', ylabel='CST MAE among kept visits (µm)', title='(b) Error on the visits the model keeps')
    save(fig, 'fig_p1_referral')


def ablation():
    rows = [('Ebrahimi U-Net (base: MSE+SSIM)', 'odf_ebr'), ('+ NLL+SSIM, biomarker heads (no tokens)', 'odf_ebrx'), ('+ aligned OCTCube tokens (FundusThick)', 'odf_ebrtok'),
            ('tokens: OCTCube zero-shot', 'odf_ebrtok_zs'), ('tokens: RETFound-Green', 'odf_ebrtok_rfg'), ('tokens: DINOv2-L', 'odf_ebrtok_dinol'),
            ('tokens: 3 ViT layers', 'odf_ebrtok_ml'), ('encoder fine-tuned (LoRA)', 'odf_ebrlora'), ('tokens shuffled across patients', 'odf_ebrtok_shuf')]
    out = []
    for n, t in rows:
        g = E.cst_metrics(E.cst_oof(E.load(t))); v = E.mets(g); b = E.boot(g, E.mets, n=300); lo, hi = np.nanpercentile(b[:, 0], [2.5, 97.5]); out.append((n, v[0], lo, hi, v[2]))
    fig, ax = plt.subplots(1, 2, figsize=(7.4, 3.0), gridspec_kw=dict(width_ratios=[1.6, 1])); yy = np.arange(len(out))[::-1]
    col = [C['ebr'], '#6BAED6', C['ours'], '#F4A582', '#F4A582', '#F4A582', '#BDBDBD', '#BDBDBD', '#252525']
    for (n, r, lo, hi, a), y, c in zip(out, yy, col):
        ax[0].errorbar(r, y, xerr=[[r - lo], [hi - r]], fmt='o', color=c, ms=4, capsize=2, lw=1); ax[1].barh(y, a, color=c, height=0.6); ax[1].text(a + 0.002, y, f'{a:.3f}', va='center', fontsize=6.5)
    ax[0].set_yticks(yy); ax[0].set_yticklabels([o[0] for o in out]); ax[0].set(xlabel='CST Pearson r [95% CI]', title='(a) Clinical CST'); ax[0].axvline(out[0][1], color='0.8', lw=0.7, ls='--')
    ax[1].set_yticks(yy); ax[1].set_yticklabels([]); ax[1].set(xlim=(0.75, 0.94), xlabel='ci-DME AUROC', title='(b) ci-DME'); save(fig, 'fig_p1_ablation')
    pd.DataFrame(out, columns=['variant', 'r', 'lo', 'hi', 'auroc']).to_csv(os.path.join(OUT, 'ablation_values.csv'), index=False)


def data_examples():
    """Fig. 1: three OLIVES visits (no ci-DME, ci-DME, ci-DME with fluid): IR fundus with the OCT box and the B-scan through the fovea, and the OCT-derived target."""
    picks = [766, 2978, 1296]; fig, ax = plt.subplots(3, 3, figsize=(7.0, 6.6), gridspec_kw=dict(wspace=0.06, hspace=0.25))
    for i, r in enumerate(picks):
        j = R2I[r]; z = np.load(os.path.join(V6, 'cache', 'olives_u8_v2', f'{r}.npz')); ir, oct_ = z['ir'], z['oct']; tgt = T['thick_fixed'][j].astype(np.float32)
        ys, xs = np.where(np.isfinite(tgt)); y0, y1, x0, x1 = ys.min(), ys.max(), xs.min(), xs.max(); rws = T['rows_fixed'][j]; b = 24; yy = rws[b] * 4 + 2
        ax[i, 0].imshow(ir); ax[i, 0].add_patch(Rectangle((x0 * 4, y0 * 4), (x1 - x0 + 1) * 4, (y1 - y0 + 1) * 4, fill=False, ec='#FFD60A', lw=1))
        ax[i, 0].plot([x0 * 4, (x1 + 1) * 4], [yy, yy], color='#00B4D8', lw=1.1)
        ax[i, 1].imshow(oct_[b], cmap='gray', aspect='auto'); im = ax[i, 2].imshow(tgt[y0:y1 + 1, x0:x1 + 1], cmap='turbo', vmin=200, vmax=500)
        c = T['cst_label'][j]; ax[i, 0].set_ylabel(f"{'ci-DME' if c >= 300 else 'no ci-DME'}\nclinical CST {c:.0f} µm", fontsize=7.5)
        for a in ax[i]: a.set_xticks([]); a.set_yticks([]); [sp.set_visible(False) for sp in a.spines.values()]
    for a, t in zip(ax[0], ['IR fundus (model input)\nyellow: OCT area, cyan: B-scan', 'OCT B-scan through the fovea\n(training only)', 'OCT-derived thickness\n(training target)']): a.set_title(t)
    cax = fig.add_axes([0.70, 0.065, 0.19, 0.012]); cb = fig.colorbar(im, cax=cax, orientation='horizontal', ticks=[200, 350, 500]); cb.set_label('thickness (µm)', fontsize=7); cb.ax.tick_params(labelsize=6)
    save(fig, 'fig_p1_data')


if __name__ == '__main__':
    for f in sys.argv[1:] or ['qualitative', 'scatter_ba', 'roc', 'referral', 'ablation']: globals()[f]()

