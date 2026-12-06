"""OLIVES index v2 = v1 (common/splits/olives_index.csv, unchanged rows and rids) + the eye-visits that v1 and v4 dropped.

Bugs fixed:
 (1) the OCT slice filter of src/stage_a/olives_dataset.py accepts 'TREXK_000000' (one underscore) but not 'TREX_DME_000000'
(two underscores), which is how 703 TREX DME eye-visits (GILA 182, TREX 173, Monthly 348) name their 49-50 slices. Those visits were
silently treated as "no OCT" and skipped. Here the same filter also accepts several letter groups before the number.
 (2) every TREX DME folder also holds '<PREFIX>_001.tif', a 768x768 copy of the visit's IR fundus image, which the v1/v4 filter took
     as an OCT slice (it sorted next to slice 1). OCT slices are '<PREFIX>_<6 digits>' (TREX DME) or '<number>' (Prime), so the copy
     is excluded. n_oct of the v1 TREX DME rows is recomputed (50 -> 49); their rids stay the same.
New rows get rid >= len(v1); a patient keeps its v1 fold, a patient not in v1 gets a fold by the same stratified rule.
v4_split of new rows is 'train_new' / 'val_new' after the patient's v4 side, so the old v4 validation gallery (351) stays identical.
Writes common/splits/olives_index_v2.csv (v1 file untouched)."""
import glob, os, random, re
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.expanduser('~/Desktop/CUA-Net/data/olives/extracted/TREX_DME')
V1 = os.path.join(HERE, 'splits', 'olives_index.csv'); OUT = os.path.join(HERE, 'splits', 'olives_index_v2.csv')


def is_slice(name):
    b = os.path.splitext(name)[0]
    return 'fundus' not in b.lower() and (re.fullmatch(r'\d+', b) or re.fullmatch(r'[A-Za-z]+(?:_[A-Za-z]+)*_\d{6}', b)) is not None


def find_slices(folder):
    fs = [f for f in glob.glob(os.path.join(folder, '*.tif')) if is_slice(os.path.basename(f))]
    return sorted(fs, key=lambda p: int(re.search(r'(\d+)$', os.path.splitext(os.path.basename(p))[0]).group(1)))


def parse(rel):
    parts = rel.split(os.sep)
    if parts[0] == 'TREX DME':
        return parts[1], 'TREXDME/' + re.fullmatch(r'(\d+)[A-Za-z]*', parts[2]).group(1), parts[4], parts[3]
    return parts[0], f'Prime/{parts[1]}', parts[3], parts[2]


def main():
    v1 = pd.read_csv(V1); have = set(v1.folder); rows = []
    v1['n_oct_v1'] = v1.n_oct; v1['n_oct'] = [len(find_slices(os.path.join(ROOT, f))) for f in v1.folder]
    for fp in sorted(glob.glob(os.path.join(ROOT, '**', 'fundus_*.tif'), recursive=True)):
        folder = os.path.dirname(fp); rel = os.path.relpath(folder, ROOT)
        if rel in have or any(r['folder'] == rel for r in rows[-2:]): continue
        sl = find_slices(folder)
        if not sl: continue
        arm, pid, eye, visit = parse(rel); rows.append(dict(folder=rel, arm=arm, patient_id=pid, eye=eye, visit=visit, fundus_path=fp, n_oct=len(sl), v4_pid=None))
    new = pd.DataFrame(rows).drop_duplicates('folder').sort_values('folder').reset_index(drop=True)
    new.insert(0, 'rid', range(len(v1), len(v1) + len(new)))
    fold = dict(zip(v1.patient_id, v1.fold)); unseen = sorted(set(new.patient_id) - set(fold))
    for trial in ('Prime', 'TREXDME'):
        ps = [p for p in unseen if p.startswith(trial)]; random.Random(1).shuffle(ps); cnt = v1[v1.patient_id.str.startswith(trial)].groupby('fold').patient_id.nunique().to_dict()
        for p in ps: k = min(range(5), key=lambda f: cnt.get(f, 0)); fold[p] = k; cnt[k] = cnt.get(k, 0) + 1
    new['fold'] = new.patient_id.map(fold)
    side = v1.groupby('patient_id').v4_split.agg(lambda s: 'val' if (s == 'val').any() else 'train').to_dict()
    new['v4_split'] = new.patient_id.map(lambda p: side.get(p, 'train') + '_new')
    new['n_oct_v1'] = 0; df = pd.concat([v1, new[v1.columns]], ignore_index=True); assert df.rid.is_unique and df.folder.is_unique
    df.to_csv(OUT, index=False)
    print('v1', len(v1), '+ new', len(new), '=', len(df), '| new by arm', new.arm.value_counts().to_dict(), '| new patients not in v1', len(unseen))
    print('v1 rows whose OCT volume lost the stray IR frame:', int((v1.n_oct != v1.n_oct_v1).sum()), '| n_oct counts', df.n_oct.value_counts().to_dict())
    print('per fold visits', df.fold.value_counts().sort_index().tolist(), '| new v4_split', new.v4_split.value_counts().to_dict(), '| saved', OUT)


if __name__ == '__main__':
    main()
