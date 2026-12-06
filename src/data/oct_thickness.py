"""Stage A v8 (2026-10-22): retinal thickness maps from the raw OLIVES OCT volumes (CPU only, no labels used).

Every OLIVES eye-visit has a 49-B-scan Spectralis macular cube (B-scan 496 x 504 px, raw tif). For every B-scan column (A-scan):
  ILM  = first depth where the smoothed intensity rises above the vitreous noise level and stays high for 12 px
         (the 'stays high' test skips the thin posterior-hyaloid / vitreous membranes visible in many TREX DME scans)
  BM   = lower edge of the brightest band below the ILM (RPE / Bruch's-membrane complex; Spectralis CST is ILM -> BM)
  thickness = BM - ILM (px), x 3.87 um/px (Spectralis axial sampling, 496 px = 1.92 mm)
Boundaries are cleaned along the fast axis (running median, outlier columns interpolated). Output per visit:
  thick (49, 126) float16 um  : thickness map, fast axis averaged 4:1 (126 columns)
  ilm, bm (49, 504) int16     : boundaries (quality control / figures)
  q (49,) float16             : fraction of valid columns per B-scan
The OCT-derived CST (mean thickness in the central 1 mm disc around the fovea = thinnest point of the smoothed central map)
is then compared with the clinical CST labels of OLIVES (validation of the extraction, never used for training).
usage: oct_thickness.py [--limit N] [--workers 12]  -> cache/olives_thick/<rid>.npz + stage_a/results/thickness_vs_cst.txt"""
import argparse, os, sys
from multiprocessing import Pool
import numpy as np, pandas as pd
from PIL import Image
from scipy import ndimage
V6 = '/media/sohaibsuleman/disk2/CUA-Net-v6_2026'; V7 = '/media/sohaibsuleman/disk2/CUA-Net-v7_novelty'
sys.path.insert(0, os.path.join(V6, 'common'))
from olives_index_v2 import find_slices, ROOT  # noqa: E402
OUT = os.path.join(V7, 'cache', 'olives_thick'); UM_PX = 3.87; NB = 49; RPE_OFF = 4


def boundaries(img):
    """img (496, 504) uint8 -> ilm, bm (504,) float with NaN where not found."""
    a = img.astype(np.float32); a[470:, :60] = 0                                       # scale bar (bottom-left corner)
    s = ndimage.gaussian_filter(a, (2.5, 3.0)); H, W = s.shape
    bg = np.median(s[:30]); hi = np.percentile(s, 99.5); thr = bg + 0.30 * (hi - bg)
    above = s > thr; tissue = s > bg + 0.12 * (hi - bg)                              # retina incl. the dark foveal inner layers
    run = ndimage.uniform_filter1d(tissue.astype(np.float32), 12, axis=0, origin=-6)  # fraction of the next 12 rows that are tissue
    start = above & (run > 0.95)                                                      # vitreous membranes are followed by a dark gap
    ilm = np.where(start.any(0), start.argmax(0), -1).astype(np.float32)
    # RPE: thin, laterally continuous bright line -> ridge response (-d2/dy2) of an anisotropically smoothed image (wide along x,
    # so hyper-reflective dots and choroid texture are suppressed); the RPE is the DEEPEST strong ridge below the ILM
    # (inner-retina bands and exudates lie above it). BM = RPE ridge + RPE_OFF px (lower edge of the RPE / Bruch's complex).
    r = -ndimage.gaussian_filter(a, (2.0, 8.0), order=(2, 0)); r[r < 0] = 0; bm = np.full(W, np.nan, np.float32)
    for x in range(W):
        y0 = int(ilm[x])
        if y0 < 0 or y0 > H - 60: ilm[x] = np.nan; continue
        lo, hi_ = y0 + 20, min(y0 + 330, H - 20); col = r[lo:hi_, x]
        if col.size < 20: ilm[x] = np.nan; continue
        br = s[lo:hi_, x] > bg + 0.45 * (hi - bg)                                       # the RPE ridge lies on bright tissue, not on deep noise
        pk = np.nonzero((col[1:-1] >= col[:-2]) & (col[1:-1] >= col[2:]) & (col[1:-1] > 0.45 * col.max()) & br[1:-1])[0] + 1
        if pk.size == 0: continue
        bm[x] = lo + pk.max() + RPE_OFF
    return ilm, bm


def clean(v, k=21, tol=12):
    ok = np.isfinite(v)
    if ok.sum() < 50: return np.full_like(v, np.nan), 0.0
    xs = np.arange(v.size); f = np.interp(xs, xs[ok], v[ok]); med = ndimage.median_filter(f, k, mode='nearest')
    good = ok & (np.abs(f - med) < tol)
    if good.sum() < 50: return np.full_like(v, np.nan), float(good.mean())
    return ndimage.median_filter(np.interp(xs, xs[good], f[good]), 7, mode='nearest'), float(good.mean())


def volume(folder):
    sl = find_slices(os.path.join(ROOT, folder)); sl = sl[:NB] if len(sl) > 60 else sl
    ilm = np.zeros((NB, 504), np.int16); bm = np.zeros((NB, 504), np.int16); th = np.full((NB, 504), np.nan, np.float32); q = np.zeros(NB, np.float32)
    for i, p in enumerate(sl[:NB]):
        im = np.array(Image.open(p).convert('L'))
        if im.shape != (496, 504): im = np.array(Image.fromarray(im).resize((504, 496), Image.BILINEAR))
        a, b = boundaries(im); a, qa = clean(a); b, qb = clean(b); q[i] = min(qa, qb)
        if np.isfinite(a).all() and np.isfinite(b).all():
            ilm[i], bm[i] = a.round(), b.round(); th[i] = (b - a) * UM_PX
    n = len(sl[:NB])
    if n < NB: th[n:] = np.nan
    return ilm, bm, th, q, n


def cst_from_map(th):
    """Fovea = thinnest point of the smoothed central part of the map; CST = mean thickness within a 1 mm disc around it.
    Cube geometry (Spectralis 20 x 20 deg, ~5.9 x 5.9 mm): fast axis 504 px -> 11.7 um/px, 49 B-scans -> 123 um spacing."""
    t = th.astype(np.float32); ok = np.isfinite(t)
    if ok.mean() < 0.5: return np.nan, (np.nan, np.nan)
    f = np.where(ok, t, np.nanmedian(t)); sm = ndimage.gaussian_filter(f, (2.0, 2.0 * 123 / 11.7 / 4))
    H, W = t.shape; y0, y1, x0, x1 = H // 3, 2 * H // 3, W // 3, 2 * W // 3
    sub = sm[y0:y1, x0:x1]; cy, cx = np.unravel_index(sub.argmin(), sub.shape); cy += y0; cx += x0
    yy, xx = np.mgrid[0:H, 0:W]; d = np.hypot((yy - cy) * 123.0, (xx - cx) * 11.7 * (504 / W))
    m = (d <= 500) & ok
    return float(t[m].mean()) if m.any() else np.nan, (int(cy), int(cx))


def work(job):
    rid, folder = job; dst = os.path.join(OUT, f'{rid}.npz')
    if os.path.exists(dst): return rid
    try:
        ilm, bm, th, q, n = volume(folder)
    except Exception as e:  # noqa: BLE001
        print('FAIL', rid, folder, repr(e), flush=True); return rid
    th4 = np.nanmean(th.reshape(NB, 126, 4), 2) if np.isfinite(th).any() else np.full((NB, 126), np.nan)
    cst, fov = cst_from_map(th)
    np.savez(dst + '.tmp.npz', thick=th4.astype(np.float16), ilm=ilm, bm=bm, q=q.astype(np.float16), n=n, cst=np.float32(cst), fovea=np.array(fov, np.float32))
    os.replace(dst + '.tmp.npz', dst); return rid


def clinical_cst(idx):
    sys.path.insert(0, os.path.join(V6, 'stage_c', 'code')); from drss_clinical import per_visit
    cst = per_visit('CST', 'CST')
    trex = pd.read_csv(os.path.expanduser('~/Desktop/CUA-Net/data/olives/labels/OLIVES_Dataset_Labels/full_labels/Biomarker_Clinical_Data_Images.csv'))
    trex = trex[trex.iloc[:, 0].str.startswith('/TREX')]; tcst = {p.rsplit('/', 1)[0].lstrip('/'): float(c) for p, c in zip(trex.iloc[:, 0], trex['CST'])}
    return np.array([cst.get((r.patient_id.split('/')[1], r.eye, r.visit), np.nan) if r.arm == 'Prime_FULL' else tcst.get(r.folder, np.nan) for r in idx.itertuples()], float)


def main():
    ap = argparse.ArgumentParser(); ap.add_argument('--limit', type=int, default=0); ap.add_argument('--workers', type=int, default=12)
    ap.add_argument('--only_labelled', action='store_true'); a = ap.parse_args(); os.makedirs(OUT, exist_ok=True)
    idx = pd.read_csv(os.path.join(V6, 'common', 'splits', 'olives_index_v2.csv')); idx['cst_label'] = clinical_cst(idx)
    jobs = idx[idx.cst_label.between(100, 1200)] if a.only_labelled else idx
    if a.limit: jobs = jobs.sample(min(a.limit, len(jobs)), random_state=0)
    with Pool(a.workers) as p:
        for i, _ in enumerate(p.imap_unordered(work, list(zip(jobs.rid, jobs.folder)), chunksize=2)):
            if (i + 1) % 100 == 0: print('done', i + 1, '/', len(jobs), flush=True)
    rows = []
    for r in idx.itertuples():
        f = os.path.join(OUT, f'{r.rid}.npz')
        if os.path.exists(f): z = np.load(f); rows.append((r.rid, r.arm, r.patient_id, float(z['cst']), r.cst_label, float(np.mean(z['q']))))
    d = pd.DataFrame(rows, columns=['rid', 'arm', 'patient', 'cst_oct', 'cst_label', 'q']); d.to_csv(os.path.join(V7, 'stage_a', 'results', 'thickness_cst.csv'), index=False)
    v = d[np.isfinite(d.cst_oct) & d.cst_label.between(100, 1200)]
    lines = [f'OCT-derived CST vs OLIVES clinical CST: {len(v)} labelled visits ({v.patient.nunique()} patients); maps cached for {len(d)} visits']
    if len(v) > 5:
        for name, s in [('all', v), *[(k, g) for k, g in v.groupby('arm')]]:
            if len(s) < 5: continue
            r = np.corrcoef(s.cst_oct, s.cst_label)[0, 1]; b = np.polyfit(s.cst_oct, s.cst_label, 1)
            lines.append(f'  {name:12s} n {len(s):4d} | r {r:.3f} | MAE raw {np.mean(np.abs(s.cst_oct - s.cst_label)):.1f} um | bias {np.mean(s.cst_oct - s.cst_label):+.1f} um | '
                         f'linear fit label = {b[0]:.3f} x oct + {b[1]:.1f} | AUC(>=300 from oct CST) '
                         + (f'{__import__("sklearn.metrics", fromlist=["x"]).roc_auc_score(s.cst_label >= 300, s.cst_oct):.3f}' if 0 < (s.cst_label >= 300).mean() < 1 else 'n/a'))
    open(os.path.join(V7, 'stage_a', 'results', 'thickness_vs_cst.txt'), 'w').write('\n'.join(lines) + '\n'); print('\n'.join(lines)); print('THICKDONE', len(d))


if __name__ == '__main__':
    main()
