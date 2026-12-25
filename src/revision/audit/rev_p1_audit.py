"""REV P1-3 (protocol_log 2026-12-23): OLIVES flow from the public release to the 3,038 eye-visit index; duplicate check."""
import os, re, glob, hashlib, collections, numpy as np, pandas as pd
ROOT = '/mnt/cuanet/folder2/disk2/data/olives/olives/extracted/TREX_DME'; V6 = '/mnt/cuanet/folder2/disk2/CUA-Net-v6_2026'
IDX = pd.read_csv(f'{V6}/common/splits/olives_index_v2.csv'); OUT = '/mnt/cuanet/folder2/disk2/CUA-Net-v10_phase32/results/review/papers'
def is_slice(n):
    b = os.path.splitext(n)[0]; return 'fundus' not in b.lower() and (re.fullmatch(r'\d+', b) or re.fullmatch(r'[A-Za-z]+(?:_[A-Za-z]+)*_\d{6}', b)) is not None
fund = sorted(glob.glob(os.path.join(ROOT, '**', 'fundus_*.tif'), recursive=True))
rows = []
for f in fund:
    d = os.path.dirname(f); rel = os.path.relpath(d, ROOT); n = sum(is_slice(x) for x in os.listdir(d) if x.endswith('.tif'))
    rows.append(dict(folder=rel, n_oct=n, n_fundus_in_folder=len(glob.glob(os.path.join(d, 'fundus_*.tif'))), md5=hashlib.md5(open(f, 'rb').read()).hexdigest()))
F = pd.DataFrame(rows); F['in_index'] = F.folder.isin(set(IDX.folder))
L = ['# P1-3 OLIVES data flow and duplicate check', '',
     f'Public release (Prime_FULL + TREX DME, extracted): {len(F)} IR fundus files in {F.folder.nunique()} eye-visit folders',
     f'- folders with more than one IR file: {(F.drop_duplicates("folder").n_fundus_in_folder > 1).sum()}',
     f'- eye-visit folders with an OCT volume (>= 49 B-scans): {(F.drop_duplicates("folder").n_oct >= 49).sum()}; without: {(F.drop_duplicates("folder").n_oct < 49).sum()}',
     f'- OCT slice counts of folders without a full volume: {collections.Counter(F.drop_duplicates("folder").query("n_oct < 49").n_oct).most_common(6)}',
     f'Index used in the paper: {len(IDX)} eye-visits, {IDX.patient_id.nunique()} patients, {IDX.groupby(["patient_id", "eye"]).ngroups} eyes; per trial arm: {IDX.arm.value_counts().to_dict()}',
     f'- index folders found in the release: {IDX.folder.isin(set(F.folder)).sum()} of {len(IDX)}',
     f'- release folders with a full OCT volume but not in the index: {((F.drop_duplicates("folder").n_oct >= 49) & ~F.drop_duplicates("folder").in_index).sum()}']
# duplicates: identical IR files and identical cached OCT volumes among index rows
fi = F[F.in_index]; dup_ir = fi[fi.duplicated('md5', keep=False)]
L.append(f'- identical IR files among index visits: {dup_ir.md5.nunique()} groups covering {len(dup_ir)} files')
h = []
for r in IDX.rid:
    z = np.load(f'{V6}/cache/olives_u8_v2/{r}.npz'); h.append((hashlib.md5(z['oct'].tobytes()).hexdigest(), hashlib.md5(z['ir'].tobytes()).hexdigest()))
H = pd.DataFrame(h, columns=['oct', 'ir']); L += [f'- identical cached OCT volumes among index rows: {int(H.oct.duplicated().sum())}; identical cached IR images: {int(H.ir.duplicated().sum())}']
if H.oct.duplicated().any(): L.append('  duplicate OCT rids: ' + str(IDX.rid[H.oct.duplicated(keep=False)].tolist()[:40]))
if H.ir.duplicated().any(): L.append('  duplicate IR rids: ' + str(IDX.rid[H.ir.duplicated(keep=False)].tolist()[:40]))
open(f'{OUT}/REV_P1_AUDIT.md', 'w').write('\n'.join(L) + '\n'); print('\n'.join(L))
