"""P1 ROC and scatter/Bland-Altman figures from the v3 scores (same style as make_paper1_figs.py; final naming)."""
import numpy as np, matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
from sklearn.metrics import roc_curve, roc_auc_score
Z = np.load('/mnt/cuanet/folder2/disk2/CUA-Net-v10_phase32/results/review/papers/P1_SCORES_v3.npz', allow_pickle=True); OUT = '/mnt/cuanet/folder2/disk2/CUA-Net-v10_phase32/papers/p1/figs'
plt.rcParams.update({'font.family': 'DejaVu Sans', 'font.size': 8, 'axes.spines.top': False, 'axes.spines.right': False, 'axes.titlesize': 8.5})
C = dict(ours='#C8102E', hyb='#7A0019', ebr='#1F77B4', ebr15='#17BECF', deeprt='#7F7F7F', var='#2CA02C')
def save(fig, name):
    for ext in ('pdf', 'png'): fig.savefig(f'{OUT}/{name}.{ext}', dpi=300, bbox_inches='tight')
y = Z['y']; yb = (y >= 300).astype(int)
S = [('DeepRT', Z['S_DeepRT'], C['deeprt'], '--'), ('Varadarajan', Z['P_Varadarajan, clinical labels'], C['var'], '--'), ('Ebrahimi, single', Z['S_Ebrahimi, single'], C['ebr'], ':'),
     ('Ebrahimi, seed average', Z['S_Ebrahimi, seed average'], C['ebr15'], '--'), ('FundusThick', Z['S_FundusThick'], C['ours'], '-'), ('FundusThick+', Z['P_FundusThick+'], C['hyb'], '-')]
fig, ax = plt.subplots(figsize=(3.6, 3.4))
for n, s, c, ls in S:
    f, t, _ = roc_curve(yb, s); ax.plot(f, t, color=c, ls=ls, lw=1.3 if ls == '-' else 1.0, label=f'{n} ({roc_auc_score(yb, s):.3f})')
ax.plot([0, 1], [0, 1], color='0.75', lw=0.6); ax.set(xlabel='1 − specificity', ylabel='Sensitivity', title=f'ci-DME from the IR fundus (n = {len(y)}, same folds)')
ax.legend(frameon=False, fontsize=6.5, loc='lower right'); save(fig, 'fig_p1_roc')
p = Z['S_FundusThick']; r = np.corrcoef(y, p)[0, 1]; d = y >= 300
fig, ax = plt.subplots(1, 2, figsize=(7.2, 3.0))
ax[0].scatter(y[~d], p[~d], s=6, alpha=0.5, c=C['ebr'], label='no ci-DME', lw=0); ax[0].scatter(y[d], p[d], s=8, alpha=0.7, c=C['ours'], label='ci-DME', lw=0)
lim = [150, 650]; ax[0].plot(lim, lim, 'k--', lw=0.7); ax[0].axhline(300, color='0.6', lw=0.6, ls=':'); ax[0].axvline(300, color='0.6', lw=0.6, ls=':')
ax[0].set(xlim=lim, ylim=lim, xlabel='Clinical CST (µm)', ylabel='Predicted CST from IR fundus (µm)', title=f'(a) FundusThick, {len(y)} visits: r = {r:.3f}, MAE = {np.abs(y - p).mean():.1f} µm'); ax[0].legend(frameon=False, loc='upper left')
m, df = (y + p) / 2, p - y; b, s = df.mean(), df.std(ddof=1); ax[1].scatter(m, df, s=6, alpha=0.5, c=np.where(d, C['ours'], C['ebr']), lw=0)
for v, ls in ((b, '-'), (b + 1.96 * s, '--'), (b - 1.96 * s, '--')): ax[1].axhline(v, color='k', lw=0.7, ls=ls)
bb = dict(boxstyle='round,pad=0.15', fc='white', ec='none', alpha=0.9)
ax[1].text(645, b + 1.96 * s + 8, f'+1.96 SD = {b + 1.96 * s:.0f} µm', ha='right', va='bottom', fontsize=6.5, bbox=bb)
ax[1].text(645, b - 1.96 * s + 8, f'−1.96 SD = {b - 1.96 * s:.0f} µm', ha='right', va='bottom', fontsize=6.5, bbox=bb)
ax[1].set(xlabel='Mean of clinical and predicted CST (µm)', ylabel='Predicted − clinical (µm)', title=f'(b) Bland–Altman: bias {b:+.1f} µm', xlim=lim)
save(fig, 'fig_p1_scatter'); print('figs ok', r, b)
