import sys, numpy as np, pandas as pd, matplotlib
matplotlib.use('Agg'); import matplotlib.pyplot as plt
csv, out = sys.argv[1], sys.argv[2]
plt.rcParams.update({'font.family': 'DejaVu Sans', 'font.size': 8, 'axes.spines.top': False, 'axes.spines.right': False, 'axes.titlesize': 8.5})
d = pd.read_csv(csv)
ren = {'+ aligned OCTCube tokens (FundusThick)': '+ aligned OCTCube tokens (FundusThick-OCT)',
       '+ NLL+SSIM, biomarker heads (no tokens)': '+ NLL+SSIM, biomarker heads (FundusThick-Base)'}
d['variant'] = d.variant.replace(ren)
out_rows = list(d.itertuples(index=False))
fig, ax = plt.subplots(1, 2, figsize=(7.4, 3.0), gridspec_kw=dict(width_ratios=[1.6, 1])); yy = np.arange(len(out_rows))[::-1]
col = ['#1F77B4', '#6BAED6', '#C8102E', '#F4A582', '#F4A582', '#F4A582', '#BDBDBD', '#BDBDBD', '#252525']
for (n, r, lo, hi, a), y, c in zip(out_rows, yy, col):
    ax[0].errorbar(r, y, xerr=[[r - lo], [hi - r]], fmt='o', color=c, ms=4, capsize=2, lw=1); ax[1].barh(y, a, color=c, height=0.6); ax[1].text(a + 0.002, y, f'{a:.3f}', va='center', fontsize=6.5)
ax[0].set_yticks(yy); ax[0].set_yticklabels([o[0] for o in out_rows]); ax[0].set(xlabel='CST Pearson r [95% CI]', title='(a) Clinical CST'); ax[0].axvline(out_rows[0][1], color='0.8', lw=0.7, ls='--')
ax[1].set_yticks(yy); ax[1].set_yticklabels([]); ax[1].set(xlim=(0.75, 0.94), xlabel='ci-DME AUROC', title='(b) ci-DME')
fig.savefig(out, dpi=300, bbox_inches='tight'); fig.savefig(out.replace('.pdf', '.png'), dpi=150, bbox_inches='tight')
