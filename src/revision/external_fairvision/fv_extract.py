"""REV P1-EXT (pre-registered): OCT-derived thickness reference and SLO crops for FairVision Validation and Test. No model is run here.
Per file -> results/fairvision/ref/<split>/<id>.npz: map37 (37x37 px thickness at the 496-row scale, NaN invalid), c_thick (central disc r=3),
invalid fraction; crops/<split>/<id>.png: 224x224 SLO crop (box = 37/56 of the crop)."""
import os, sys, numpy as np, cv2
from multiprocessing import Pool
from PIL import Image
from scipy import ndimage
N = '/mnt/cuanet/folder2/disk2/CUA-Net-v10_phase32'; D = f'{N}/data/fairvision_dr'; O = f'{N}/results/fairvision'
sys.path.insert(0, f'{N}/code'); from gtdp_boundaries import refine_v3
src = open(f'{N}/stage_a_v3/code/oct_thickness_gtdp.py').read(); g = {}
exec('import numpy as np\nfrom scipy import ndimage\nRPE_OFF = 4\n' + src[src.index('def clean'):src.index('def volume')], g); clean = g['clean']
BOX = (43, 31, 114, 138)                                           # x, y, w, h (Training median, pre-registered)
def bnd(img, depth=200, sig=(3.0, 10.0)):
    a = img.astype(np.float32); s = ndimage.gaussian_filter(a, (2.5, 3.0)); H, W = s.shape
    bg = np.median(s[:30]); hi = np.percentile(s, 99.5); thr = bg + 0.30 * (hi - bg); above = s > thr; tissue = s > bg + 0.12 * (hi - bg)
    run = ndimage.uniform_filter1d(tissue.astype(np.float32), 12, axis=0, origin=-6); start = above & (run > 0.95)
    ilm = np.where(start.any(0), start.argmax(0), -1).astype(np.float32)
    r = -ndimage.gaussian_filter(a, sig, order=(2, 0)); r[r < 0] = 0; bm = np.full(W, np.nan, np.float32)
    for x in range(W):
        y0 = int(ilm[x])
        if y0 < 0 or y0 > H - 60: ilm[x] = np.nan; continue
        lo, hi_ = y0 + 20, min(y0 + depth, H - 20); col = r[lo:hi_, x]
        if col.size < 20: continue
        br = s[lo:hi_, x] > bg + 0.45 * (hi - bg)
        pk = np.nonzero((col[1:-1] >= col[:-2]) & (col[1:-1] >= col[2:]) & (col[1:-1] > 0.45 * col.max()) & br[1:-1])[0] + 1
        if pk.size: bm[x] = lo + pk.max() + 4
    return ilm, bm
def crop(slo):
    x, y, w, h = BOX; cx, cy = x + w / 2, y + h / 2; cw, ch = w * 56 / 37, h * 56 / 37
    p = 40; s = cv2.copyMakeBorder(slo, p, p, p, p, cv2.BORDER_REPLICATE)
    x0, y0 = int(round(cx - cw / 2)) + p, int(round(cy - ch / 2)) + p
    return cv2.resize(s[y0:y0 + int(round(ch)), x0:x0 + int(round(cw))], (224, 224), interpolation=cv2.INTER_AREA)
def work(job):
    split, f = job; fid = f[5:10]; dst = f'{O}/ref/{split}/{fid}.npz'
    if os.path.exists(dst): return
    z = np.load(f'{D}/{split}/{f}'); o = z['oct_bscans']; th = np.full((o.shape[0], 504), np.nan, np.float32)
    for i in range(o.shape[0]):
        im = np.array(Image.fromarray(o[i]).resize((504, 496), Image.BILINEAR))
        a, b = bnd(im); a, _ = clean(a); b, _ = clean(b)
        if np.isfinite(a).sum() > 20 and np.isfinite(b).sum() > 20:
            a, b = refine_v3(im, a, b)
            if np.isfinite(a).all() and np.isfinite(b).all(): th[i] = b - a
    m126 = np.nanmean(th.reshape(o.shape[0], 126, 4), 2)
    ok = np.isfinite(m126).astype(np.float32); m0 = np.nan_to_num(m126)
    num = cv2.resize(m0 * ok, (37, 37), interpolation=cv2.INTER_AREA); den = cv2.resize(ok, (37, 37), interpolation=cv2.INTER_AREA)
    m37 = np.where(den > 0.5, num / np.maximum(den, 1e-6), np.nan).astype(np.float32)
    yy, xx = np.mgrid[0:37, 0:37]; disc = np.hypot(yy - 18, xx - 18) <= 3
    np.savez(dst, map37=m37, c_thick=np.float32(np.nanmean(m37[disc]) if np.isfinite(m37[disc]).any() else np.nan), invalid=np.float32(np.isnan(m37).mean()),
             slo_mean=np.float32(z['slo_fundus'].mean()), dr_class=int(z['dr_class']))
    cv2.imwrite(f'{O}/crops/{split}/{fid}.png', crop(z['slo_fundus']))
if __name__ == '__main__':
    jobs = []
    for split in ('Validation', 'Test'):
        os.makedirs(f'{O}/ref/{split}', exist_ok=True); os.makedirs(f'{O}/crops/{split}', exist_ok=True)
        jobs += [(split, f) for f in sorted(os.listdir(f'{D}/{split}')) if f.endswith('.npz')]
    with Pool(int(sys.argv[1]) if len(sys.argv) > 1 else 6) as p:
        for i, _ in enumerate(p.imap_unordered(work, jobs, chunksize=4)):
            if i % 200 == 0: print(i, len(jobs), flush=True)
    print('FVEXTRACTDONE', flush=True)
