"""Pooled 5-fold comparison for the Stage A novelty (reads CUA-Net-v7_novelty/stage_a/results/<tag>_fold<k>.json; CPU).
Methods on identical test queries (all 3038 OLIVES eye-visits, each tested by the model of its own fold):
  published OCTCube-IR zero-shot (Nature BME 2026 weights) | CLIP-style dual encoder on the middle B-scan (Sci Rep 2024 / Thesis-1 approach)
  CLIP-style on the en-face map (ablation) | fine-tuned OCTCube-IR (our previous Stage A) | VAM alone (novel) | VAM + fine-tuned OCTCube-IR (novel, fixed fusion)
R@1 / R@5 / R@10 / MRR / patient-level R@1 pooled over folds; paired bootstrap (query resampling) of R@1 against the previous best.
Writes CUA-Net-v7_novelty/stage_a/results/VAM_SUMMARY.md and vam_summary.json."""
import json, os
import numpy as np, pandas as pd, torch
HERE = os.path.dirname(os.path.abspath(__file__)); V7 = os.path.abspath(os.path.join(HERE, '..', '..')); V6 = '/media/sohaibsuleman/disk2/CUA-Net-v6_2026'; RES = os.path.join(V7, 'stage_a', 'results')
import sys; sys.path.insert(0, HERE)
from vam import metrics  # noqa: E402


def zeroshot_hits(k, rids, pid):
    z = np.load(os.path.join(V6, 'stage_a', 'results_v2', f'v1models_zeroshot_fold{k}_emb.npz')); ix = {r: i for i, r in enumerate(z['rids'].tolist())}; j = [ix[r] for r in rids]
    return metrics(torch.from_numpy(z['ir'][j]).float() @ torch.from_numpy(z['oct'][j]).float().t(), pid, n_boot=0)


def main():
    df = pd.read_csv(os.path.join(V6, 'common', 'splits', 'olives_index_v2.csv')); M = {}
    rows = [('Published OCTCube-IR, zero-shot (Nature BME 2026)', None, 'zs'), ('CLIP-style dual encoder, middle B-scan (Sci Rep 2024 / Thesis 1)', 'clip_mid', 'alone'),
            ('CLIP-style dual encoder, en-face (ablation)', 'clip_enf', 'alone'), ('Fine-tuned OCTCube-IR (our previous Stage A)', 'vam', 'global_finetuned'),
            ('VAM: vessel-anchored matcher alone (novel)', 'vam', 'alone'), ('VAM + fine-tuned OCTCube-IR (novel, final)', 'vam', 'fused')]
    for name, tag, key in rows:
        acc = {'f2o': [], 'o2f': [], 'pat': [], 'r5': [], 'r10': [], 'mrr': []}; ok = True
        for k in range(5):
            if key == 'zs':
                src = next((f for f in (os.path.join(RES, f'{t}_fold{k}.json') for t in ('vam', 'clip_enf', 'clip_mid')) if os.path.exists(f)), None)
                if src is None: ok = False; break
                te = df[df.fold == k]; r = zeroshot_hits(k, te.rid.values, te.patient_id.values)
            else:
                p = os.path.join(RES, f'{tag}_fold{k}.json')
                if not os.path.exists(p): ok = False; break
                r = json.load(open(p))[key]
            n = len(r['f2o_hits']); acc['f2o'] += r['f2o_hits']; acc['o2f'] += r['o2f_hits']
            for a_, b_ in (('pat', 'f2o_patient_R@1'), ('r5', 'f2o_R@5'), ('r10', 'f2o_R@10'), ('mrr', 'f2o_MRR')): acc[a_].append((r[b_], n))
        if ok: M[name] = acc
    w = lambda lst: sum(v * n for v, n in lst) / sum(n for _, n in lst)
    L = ['# Stage A novelty: Vessel-Anchored Matcher (VAM) vs baselines on OLIVES (5 patient folds, identical test queries)', '',
         '| Method | Queries | Fundus->OCT R@1 | OCT->fundus R@1 | R@5 (f->o) | R@10 (f->o) | MRR (f->o) | Patient-level R@1 |', '|---|---|---|---|---|---|---|---|']
    out = {}
    for name, acc in M.items():
        f, o = np.array(acc['f2o']), np.array(acc['o2f']); out[name] = dict(n=len(f), f2o=float(f.mean()), o2f=float(o.mean()), r5=w(acc['r5']), r10=w(acc['r10']), mrr=w(acc['mrr']), pat=w(acc['pat']))
        L.append(f"| {name} | {len(f)} | {100*f.mean():.1f} | {100*o.mean():.1f} | {100*w(acc['r5']):.1f} | {100*w(acc['r10']):.1f} | {w(acc['mrr']):.3f} | {100*w(acc['pat']):.1f} |")
    L += ['', 'Paired bootstrap (5000 query resamples), R@1 difference in points:', '']; rng = np.random.default_rng(0)
    base = 'Fine-tuned OCTCube-IR (our previous Stage A)'
    for name in M:
        for ref in ([base, 'Published OCTCube-IR, zero-shot (Nature BME 2026)'] if name.startswith('VAM') else []) + (['CLIP-style dual encoder, en-face (ablation)'] if name.startswith('VAM: ') else []):
            if ref not in M: continue
            for d in ('f2o', 'o2f'):
                a, b = np.array(M[ref][d], float), np.array(M[name][d], float); n = len(a); ds = [(b[ix] - a[ix]).mean() for ix in (rng.integers(0, n, n) for _ in range(5000))]
                lo, hi = np.percentile(ds, [2.5, 97.5]); out.setdefault('paired', {})[f'{name} vs {ref} ({d})'] = [float(b.mean() - a.mean()), float(lo), float(hi)]
                L.append(f"- {name} vs {ref}, {d}: {100*(b.mean()-a.mean()):+.1f} [{100*lo:+.1f}, {100*hi:+.1f}]")
    open(os.path.join(RES, 'VAM_SUMMARY.md'), 'w').write('\n'.join(L) + '\n'); json.dump(out, open(os.path.join(RES, 'vam_summary.json'), 'w'), indent=1); print('\n'.join(L))


if __name__ == '__main__':
    main()
