"""REV P1-3b: what the 193 duplicate OCT/IR pairs in the OLIVES index are, and whether they cross folds or patients."""
import hashlib, collections, numpy as np, pandas as pd
V6 = '/mnt/cuanet/folder2/disk2/CUA-Net-v6_2026'; I = pd.read_csv(f'{V6}/common/splits/olives_index_v2.csv').set_index('rid')
T = np.load('/mnt/cuanet/folder2/disk2/CUA-Net-v7_novelty/cache/odf_targets.npz', allow_pickle=True); lab = dict(zip(T['rid'], T['cst_label'])); fold = dict(zip(T['rid'], T['fold']))
h = {r: hashlib.md5(np.load(f'{V6}/cache/olives_u8_v2/{r}.npz')['oct'].tobytes()).hexdigest() for r in I.index}
g = collections.defaultdict(list)
for r, x in h.items(): g[x].append(r)
D = [v for v in g.values() if len(v) > 1]; kinds = collections.Counter(); L = []
for v in D:
    a = I.loc[v]; kinds[' | '.join(['same patient' if a.patient_id.nunique() == 1 else 'DIFFERENT patients', 'same eye' if a.eye.nunique() == 1 else 'OD and OS',
                                     'same visit' if a.visit.nunique() == 1 else 'different visits', 'same arm' if a.arm.nunique() == 1 else 'different arms'])] += 1
cf = sum(len({fold[r] for r in v}) > 1 for v in D); cp = sum(I.loc[v].patient_id.nunique() > 1 for v in D)
nl = sum(np.isfinite(lab[r]) for v in D for r in v); both = sum(all(np.isfinite(lab[r]) for r in v) for v in D)
L += [f'duplicate groups: {len(D)}; sizes {dict(collections.Counter(len(v) for v in D))}', 'kinds: ' + str(dict(kinds)),
      f'groups across folds: {cf}; across patients: {cp}; labelled rows inside groups: {nl}; groups with every row labelled: {both}',
      f'unique eye-visits after removing duplicates: {len(I) - sum(len(v) - 1 for v in D)}', '', 'examples:', I.loc[D[0] + D[len(D) // 2] + D[-1], ['folder', 'patient_id', 'eye', 'visit', 'arm', 'fold']].to_string()]
pd.Series({r: k for k, v in enumerate(D) for r in v}, name='dup_group').to_csv('/mnt/cuanet/folder2/disk2/CUA-Net-v10_phase32/results/review/papers/olives_dup_groups.csv')
open('/mnt/cuanet/folder2/disk2/CUA-Net-v10_phase32/results/review/papers/REV_P1_DUPS.md', 'w').write('\n'.join(L) + '\n'); print('\n'.join(L))
