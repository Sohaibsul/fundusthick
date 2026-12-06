"""Pick the A1 recipe with the best validation mean R@1 (fold 1). Only validation numbers are read; the test fold is never looked at."""
import glob, json, os, sys
V6 = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', '..'))
C = os.environ.get('STAGE_A_CKPT', os.path.join(V6, 'stage_a', 'checkpoints')); R = os.environ.get('STAGE_A_RESULTS', os.path.join(V6, 'stage_a', 'results'))
cands = []
for d in sorted(glob.glob(f'{C}/a1_*')):
    if os.path.exists(f'{d}/DONE') and os.path.exists(f'{d}/history.json'):
        h = json.load(open(f'{d}/history.json')); cands.append((max(r['plain_mean_R@1'] for r in h), os.path.basename(d)[3:], json.load(open(f'{d}/args.json'))))
if not cands: sys.exit('no finished A1 runs')
best = max(cands, key=lambda c: c[0]); keep = ('loss', 'batch', 'chunk', 'lr', 'wd', 'warmup', 'epochs', 'patience', 'unfreeze_vis', 'unfreeze_txt', 'hardneg_from', 'k_per_patient')
out = dict(recipe=best[1], val_mean_R1=best[0], args={k: best[2][k] for k in keep}, all={c[1]: c[0] for c in cands})
os.makedirs(R, exist_ok=True); json.dump(out, open(f'{R}/a1_best.json', 'w'), indent=1); print(json.dumps(out))
print(' '.join(f'--{k} {v}' for k, v in out['args'].items()))
