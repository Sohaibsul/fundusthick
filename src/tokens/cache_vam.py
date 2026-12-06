"""Inputs of the Vessel-Anchored Matcher (VAM, Stage A novelty, 2026-10-21), one npz per OLIVES eye-visit (index v2, 3038 visits):
  ir   uint8 (384, 384)    : the near-infrared fundus image (Spectralis, 768 x 768), grey level, LANCZOS to 384
  enf  uint8 (2, 128, 128) : en-face projections of the OCT volume (49 B-scans x 256 x 256 from cache/olives_u8_v2):
                             ch 0 = mean over the full depth, ch 1 = mean over the deeper half (vessel shadows are strongest there).
                             Each B-scan row is first normalised (zero mean / unit std over the fast axis) to remove the per-B-scan
                             brightness banding, then the 49 x 256 map is resized to 128 x 128 (square 6 x 6 mm macular cube).
The OCT en-face map shows the retinal vessels of the scanned macular region; the same vessels are visible in the IR image, at a
position / scale that differs slightly between visits. Resumable, atomic. Writes CUA-Net-v7_novelty/cache/olives_vam/<rid>.npz."""
import os, sys
from multiprocessing import Pool
import numpy as np, pandas as pd
from PIL import Image
V7 = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', '..')); V6 = '/media/sohaibsuleman/disk2/CUA-Net-v6_2026'
SRC = os.path.join(V6, 'cache', 'olives_u8_v2'); OUT = os.path.join(V7, 'cache', 'olives_vam'); IDX = os.path.join(V6, 'common', 'splits', 'olives_index_v2.csv')


def enface(vol):
    v = vol.astype(np.float32); out = []
    for m in (v.mean(1), v[:, v.shape[1] // 2:, :].mean(1)):                       # (49, 256)
        m = (m - m.mean(1, keepdims=True)) / (m.std(1, keepdims=True) + 1e-6)      # per-B-scan normalisation
        m = np.clip(m, -3, 3); m = ((m + 3) / 6 * 255).astype(np.uint8)
        out.append(np.array(Image.fromarray(m).resize((128, 128), Image.BILINEAR)))
    return np.stack(out)


def work(job):
    rid, path = job; dst = os.path.join(OUT, f'{rid}.npz')
    if os.path.exists(dst): return 0
    ir = np.array(Image.open(path).convert('L').resize((384, 384), Image.LANCZOS), np.uint8)
    enf = enface(np.load(os.path.join(SRC, f'{rid}.npz'))['oct'])
    np.savez(dst + '.tmp.npz', ir=ir, enf=enf); os.replace(dst + '.tmp.npz', dst); return 1


def main():
    os.makedirs(OUT, exist_ok=True); idx = pd.read_csv(IDX)
    with Pool(int(sys.argv[1]) if len(sys.argv) > 1 else 6) as p: n = sum(p.imap_unordered(work, list(zip(idx.rid, idx.fundus_path)), chunksize=16))
    print('VAMCACHEDONE', len(idx), 'new', n, flush=True)


if __name__ == '__main__':
    main()
