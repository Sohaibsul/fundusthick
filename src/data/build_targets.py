"""Stage A v8 (2026-10-22): dense OCT-derived targets on the IR-fundus grid for every OLIVES eye-visit (no clinical label used).
Grid = 56 x 56 cells over the 224-px IR input (4 px per cell). The 6 x 6 mm OCT cube covers a square box of the fundus:
  fixed box : Spectralis geometry (20 deg cube inside the 30 deg IR image): side 2/3 of the image, centred, B-scan 1 at the bottom
              (the dominant VAM orientation, 93 % of visits)
  vam box   : per-visit position / size / orientation found by the Vessel-Anchored Matcher (register_vam.py), with its confidence
Targets per visit:
  thick_<box> (56, 56) float16 um, NaN outside the box or where the OCT extraction failed (oct_thickness.py maps, 49 x 126)
  rows_<box>  (49,) int16 grid row of every B-scan, cols_<box> (2,) first / last grid column of the box
  bm (49, 16) int8 B-scan-level OCT biomarker labels of OLIVES (192 TREX DME volumes; -1 = not labelled)
  cst_label (clinical CST, 759 visits; evaluation only), cst_oct (OCT-derived CST), fold, patient
Writes cache/odf_targets.npz (row order = olives_index_v2)."""
import os
import numpy as np, pandas as pd
from scipy import ndimage
V6 = '/media/sohaibsuleman/disk2/CUA-Net-v6_2026'; V7 = '/media/sohaibsuleman/disk2/CUA-Net-v7_novelty'; G = 56
LAB = os.path.expanduser('~/Desktop/CUA-Net/data/olives/labels/OLIVES_Dataset_Labels/full_labels/Biomarker_Clinical_Data_Images.csv')


def place(t, cy, cx, side, flip):
    """t (49, 126) -> (G, G) with the cube box of side `side` cells centred at (cy, cx); flip in 0..3 (VAM: 1 = rows reversed)."""
    if flip in (1, 3): t = t[::-1]
    if flip in (2, 3): t = t[:, ::-1]
    S = max(int(round(side)), 4); ok = np.isfinite(t).astype(np.float32); v = np.where(ok > 0, t, 0).astype(np.float32)
    zy, zx = S / t.shape[0], S / t.shape[1]
    vs, ms = ndimage.zoom(v, (zy, zx), order=1), ndimage.zoom(ok, (zy, zx), order=1); r = np.where(ms > 0.5, vs / np.maximum(ms, 1e-6), np.nan)
    out = np.full((G, G), np.nan, np.float32); y0, x0 = int(round(cy - S / 2)), int(round(cx - S / 2))
    ys, xs = slice(max(y0, 0), min(y0 + r.shape[0], G)), slice(max(x0, 0), min(x0 + r.shape[1], G))
    out[ys, xs] = r[ys.start - y0:ys.stop - y0, xs.start - x0:xs.stop - x0]
    rows = np.clip(np.round(y0 + (np.arange(49)[::-1] if flip in (1, 3) else np.arange(49)) / 48 * (S - 1)), 0, G - 1).astype(np.int16)
    return out, rows, np.array([max(x0, 0), min(x0 + S, G) - 1], np.int16)


def main():
    idx = pd.read_csv(os.path.join(V6, 'common', 'splits', 'olives_index_v2.csv')); cst = pd.read_csv(os.path.join(V7, 'stage_a', 'results', 'thickness_cst.csv')).set_index('rid')
    reg = pd.read_csv(os.path.join(V7, 'stage_a', 'results', 'vam_registration.csv')).set_index('rid')
    lab = pd.read_csv(LAB); bcols = list(lab.columns[2:18]); lab['folder'] = lab.iloc[:, 0].str.rsplit('/', n=1).str[0].str.lstrip('/'); lab['j'] = lab.iloc[:, 1].astype(int) - 1
    N = len(idx); out = {k: [] for k in ['thick_fixed', 'rows_fixed', 'cols_fixed', 'thick_vam', 'rows_vam', 'cols_vam']}
    bm = np.full((N, 49, 16), -1, np.int8); f2i = {f: i for i, f in enumerate(idx.folder)}; nl = 0
    for f, g in lab.groupby('folder'):
        if f not in f2i: continue
        nl += 1; bm[f2i[f], g.j.values] = g[bcols].values.astype(np.int8)
    for i, r in enumerate(idx.itertuples()):
        z = np.load(os.path.join(V7, 'cache', 'olives_thick', f'{r.rid}.npz')); t = z['thick'].astype(np.float32)
        t[(t < 150) | (t > 750)] = np.nan; t[z['q'].astype(np.float32) < 0.85] = np.nan       # extraction failures (1-2 % of values) are not targets
        a = place(t, G / 2, G / 2, G * 2 / 3, 1); [out[k].append(v) for k, v in zip(['thick_fixed', 'rows_fixed', 'cols_fixed'], a)]
        g = reg.loc[r.rid]; sc = G / 768; b = place(t, (g.y0 + g.side / 2) * sc, (g.x0 + g.side / 2) * sc, g.side * sc, int(g.flip))
        [out[k].append(v) for k, v in zip(['thick_vam', 'rows_vam', 'cols_vam'], b)]
    res = {k: np.stack(v) for k, v in out.items()}; res['thick_fixed'] = res['thick_fixed'].astype(np.float16); res['thick_vam'] = res['thick_vam'].astype(np.float16)
    np.savez(os.path.join(V7, 'cache', 'odf_targets.npz'), **res, bm=bm, bm_names=np.array(bcols), conf=reg.loc[idx.rid, 'conf'].values.astype(np.float32),
             cst_label=cst.loc[idx.rid, 'cst_label'].values.astype(np.float32), cst_oct=cst.loc[idx.rid, 'cst_oct'].values.astype(np.float32),
             fold=idx.fold.values, patient=idx.patient_id.values, rid=idx.rid.values, arm=idx.arm.values)
    cov = np.isfinite(res['thick_fixed']).mean((1, 2))
    print(f'targets: {N} visits | box coverage fixed {cov.mean():.2f} | biomarker-labelled volumes {nl} ({(bm[:, :, 0] >= 0).any(1).sum()} matched) | '
          f'biomarker prevalence (B-scan level) ' + ', '.join(f'{n[:12]} {np.mean(bm[:, :, k][bm[:, :, k] >= 0]):.2f}' for k, n in enumerate(bcols)))
    print('TARGETSDONE')


if __name__ == '__main__':
    main()
