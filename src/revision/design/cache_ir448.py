"""REV P1-10: IR images at 448 x 448 with the same transform as the 224 cache (Resize bicubic + CenterCrop) from the original fundus files."""
import os, numpy as np, pandas as pd
from PIL import Image
from torchvision import transforms
from multiprocessing import Pool
ROOT = '/mnt/cuanet/folder2/disk2/data/olives/olives/extracted/TREX_DME'; OUT = '/mnt/cuanet/folder2/disk2/CUA-Net-v7_novelty/cache/olives_ir448'
I = pd.read_csv('/mnt/cuanet/folder2/disk2/CUA-Net-v6_2026/common/splits/olives_index_v2.csv'); TR = transforms.Compose([transforms.Resize(448, interpolation=transforms.InterpolationMode.BICUBIC), transforms.CenterCrop(448)])
def work(x):
    rid, path = x; dst = f'{OUT}/{rid}.npy'
    if not os.path.exists(dst): np.save(dst, np.array(TR(Image.open(path).convert('RGB')), dtype=np.uint8))
os.makedirs(OUT, exist_ok=True)
jobs = [(r, os.path.join(ROOT, f, os.path.basename(p))) for r, f, p in zip(I.rid, I.folder, I.fundus_path)]
with Pool(4) as p: p.map(work, jobs, chunksize=16)
print('IR448DONE', len(os.listdir(OUT)))
