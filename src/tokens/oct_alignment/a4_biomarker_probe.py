"""A4: OLIVES biomarker prediction from Stage A out-of-fold embeddings (what Stage C will consume), zero-shot vs fine-tuned.
Labels: Biomarker_Clinical_Data_Images.csv, per eye-visit = max over its labelled B-scans (as v4). Only biomarkers with >= 10
positive and >= 10 negative eye-visits are scored. Classifier: standardised L2 logistic regression (C=1, fixed, no tuning),
trained on 4 patient folds and scored on the 5th (the v6 folds), pooled out-of-fold AUROC with a patient-cluster bootstrap CI.
Writes results/a4_biomarkers.json and prints a table."""
import json, os, sys
import numpy as np, pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
V6 = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', '..')); R = f'{V6}/stage_a/results'
sys.path.insert(0, os.path.expanduser('~/Desktop/CUA-Net/src/stage_a'))
from olives_dataset import _folder_from_csv_path, ALL_BIOMARKERS  # noqa: E402

idx = pd.read_csv(f'{V6}/common/splits/olives_index.csv'); folders = set(idx.folder)
lab = pd.read_csv(os.path.expanduser('~/Desktop/CUA-Net/data/olives/labels/OLIVES_Dataset_Labels/full_labels/Biomarker_Clinical_Data_Images.csv'))
lab['folder'] = lab['Path (Trial/Arm/Folder/Visit/Eye/Image Name)'].apply(_folder_from_csv_path)
lab['folder'] = lab.folder.map(lambda x: x if x in folders else ('TREX DME/' + x if 'TREX DME/' + x in folders else None))
g = lab.dropna(subset=['folder']).groupby('folder')[ALL_BIOMARKERS].max()
g = g.join(idx.set_index('folder')[['rid', 'patient_id', 'fold']]).reset_index()
use = [b for b in ALL_BIOMARKERS if 10 <= g[b].sum() <= len(g) - 10]


def load(path):
    z = np.load(path, allow_pickle=True); m = dict(zip(z['rids'].tolist(), range(len(z['rids']))))
    ix = [m[r] for r in g.rid]; return z['oct'][ix], z['ir'][ix]


def zs_embeddings():
    parts = [np.load(f'{R}/a2_zeroshot_fold{k}_emb.npz') for k in range(5)]
    rids = np.concatenate([p['rids'] for p in parts]); m = dict(zip(rids.tolist(), range(len(rids))))
    o = np.concatenate([p['oct'] for p in parts]); i = np.concatenate([p['ir'] for p in parts]); ix = [m[r] for r in g.rid]; return o[ix], i[ix]


def oof_auc(X, y, folds, pats, n_boot=1000, seed=0):
    p = np.zeros(len(y))
    for k in range(5):
        tr, te = folds != k, folds == k
        if y[tr].min() == y[tr].max(): return None
        clf = make_pipeline(StandardScaler(), LogisticRegression(C=1.0, max_iter=5000)); clf.fit(X[tr], y[tr]); p[te] = clf.predict_proba(X[te])[:, 1]
    auc = roc_auc_score(y, p); rng = np.random.default_rng(seed); up = np.unique(pats); bs = []
    for _ in range(n_boot):
        sel = np.concatenate([np.nonzero(pats == u)[0] for u in rng.choice(up, len(up))])
        if y[sel].min() != y[sel].max(): bs.append(roc_auc_score(y[sel], p[sel]))
    return auc, float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5))


sets = {'zero-shot': zs_embeddings(), 'fine-tuned (A2 OOF)': load(f'{R}/oof_embeddings.npz')}
folds, pats = g.fold.values, g.patient_id.values; res = {}
print(f'labelled eye-visits {len(g)}, patients {g.patient_id.nunique()}; biomarkers scored: {len(use)}')
for name, (o, i) in sets.items():
    for feat, X in (('OCT', o), ('IR', i), ('OCT+IR', np.concatenate([o, i], 1))):
        r = {b: oof_auc(X, g[b].values.astype(int), folds, pats) for b in use}; res[f'{name} | {feat}'] = r
        print(f"{name:20s} {feat:7s} mean AUROC {np.mean([v[0] for v in r.values()]):.3f} | " + ' '.join(f"{b.split(' (')[0][:14]}={v[0]:.2f}" for b, v in r.items()))
json.dump({'n': len(g), 'patients': int(g.patient_id.nunique()), 'biomarkers': use, 'positives': {b: int(g[b].sum()) for b in use},
           'results': {k: {b: list(v) for b, v in r.items()} for k, r in res.items()}}, open(f'{R}/a4_biomarkers.json', 'w'), indent=1)
