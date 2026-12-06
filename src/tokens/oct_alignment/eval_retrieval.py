"""Fixed Stage A retrieval evaluation (dedup records, pessimistic ties, both directions, CI, gallery size, chance).

Splits:
  v4val       the old v4 validation patients (351 unique eye-visits after dedup) - the only fair split for v4 checkpoints
  v4val_clean v4val minus visits whose true patient (fellow eye) was in v4 train
  fold:K      the v6 patient-level fold K (only for v6 models that never trained on it)
Saves <out>.json (metrics) and <out>_emb.npz (rids, oct, ir embeddings)."""
import argparse, json, os, sys
import numpy as np, torch
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from octcube_common import build_model, load_index, embed, retrieval_metrics, fmt  # noqa: E402


def split_rids(df, spec):
    if spec == 'v4val': d = df[df.v4_split == 'val']
    elif spec == 'v4val_clean':
        d = df[df.v4_split == 'val']; d = d[~d.patient_id.isin(df[df.v4_split.isin(['train', 'train_new'])].patient_id)]
    elif spec.startswith('fold:'): d = df[df.fold == int(spec[5:])]
    else: raise ValueError(spec)
    return d


def main():
    ap = argparse.ArgumentParser(); ap.add_argument('--ckpt', required=True); ap.add_argument('--split', required=True); ap.add_argument('--out', required=True); ap.add_argument('--tag', default='')
    a = ap.parse_args(); df = load_index(); d = split_rids(df, a.split)
    model, _ = build_model(a.ckpt); oe, ie = embed(model, d.rid.tolist())
    m = retrieval_metrics(oe, ie, d.patient_id.tolist()); m.update(ckpt=a.ckpt, split=a.split, tag=a.tag)
    if a.split == 'v4val':   # same embeddings, gallery restricted to visits without fellow-eye leakage
        keep = (~d.patient_id.isin(df[df.v4_split.isin(['train', 'train_new'])].patient_id)).values; k = torch.from_numpy(keep)
        m['clean'] = retrieval_metrics(oe[k], ie[k], d.patient_id[keep].tolist())
        print(f'[{a.tag}] v4val_clean', fmt(m['clean'], 'plain'))
    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
    json.dump(m, open(a.out + '.json', 'w'), indent=1); np.savez(a.out + '_emb.npz', rids=d.rid.values, oct=oe.numpy(), ir=ie.numpy())
    print(f'[{a.tag}] {a.split}', fmt(m, 'plain')); print(f'[{a.tag}] {a.split}', fmt(m, 'dsl')); print('EVALDONE', flush=True)


if __name__ == '__main__':
    main()
