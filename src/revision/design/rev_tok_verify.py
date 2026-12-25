"""Acceptance check of the regenerated tokens (protocol_log 2026-12-23 17:50): saved seed-0 token networks re-run on the new tokens;
accept if |CST_new - CST_saved| < 1 um for >= 99% of test visits, per encoder."""
import os, subprocess, numpy as np, json
V7 = '/mnt/cuanet/folder2/disk2/CUA-Net-v7_novelty/stage_a'; PY = '/home/sohaib/fedrated/folder1/dr_fl_lora/venv/bin/python'; res = {}
for enc, tag in (('f', 'odf_ebrtok'), ('zs', 'odf_ebrtok_zs'), ('rfg', 'odf_ebrtok_rfg'), ('dinol', 'odf_ebrtok_dinol')):
    d = []
    for k in range(5):
        chk = f'revtokcheck_{enc}'
        if not os.path.exists(f'{V7}/results/odf/{chk}_fold{k}.npz'):
            subprocess.run([PY, 'train_odf_rev.py', '--arch', 'ebrtok', '--enc', enc, '--loss', 'nll_ssim', '--bm_w', '0.5', '--test_fold', str(k), '--epochs', '0',
                            '--load_tag', tag, '--tag', chk], cwd=f'{V7}/code', stdout=open(f'{V7}/logs/{chk}_f{k}.log', 'w'), stderr=subprocess.STDOUT)
        a = np.load(f'{V7}/results/odf/{tag}_fold{k}.npz'); b = np.load(f'{V7}/results/odf/{chk}_fold{k}.npz')
        assert (a['test_rid'] == b['test_rid']).all(); d.append(np.abs(a['test_cst'].astype(float) - b['test_cst'].astype(float)))
    d = np.concatenate(d); res[enc] = dict(n=len(d), within_1um=float(np.mean(d < 1)), max_diff=float(d.max()), median=float(np.median(d)), accepted=bool(np.mean(d < 1) >= 0.99))
    print(enc, res[enc], flush=True)
json.dump(res, open('/mnt/cuanet/folder2/disk2/CUA-Net-v10_phase32/results/review/papers/REV_P1_TOKEN_CHECK.json', 'w'), indent=1)
print('ACCEPTED' if all(r['accepted'] for r in res.values()) else 'REJECTED')
