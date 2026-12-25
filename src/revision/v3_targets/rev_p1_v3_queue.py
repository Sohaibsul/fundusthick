"""REV P1-1 v3 retraining queue (protocol_log pre-registration). usage: rev_p1_v3_queue.py worker n_workers"""
import os, sys, subprocess, time
V7 = '/mnt/cuanet/folder2/disk2/CUA-Net-v7_novelty/stage_a'; V3 = '/mnt/cuanet/folder2/disk2/CUA-Net-v10_phase32/stage_a_v3'
PY = '/home/sohaib/fedrated/folder1/dr_fl_lora/venv/bin/python'; W, NW = int(sys.argv[1]), int(sys.argv[2])
J = []
for e in ('f', 'zs', 'rfg', 'dinol'):
    for s in range(3): J.append((f'v3_ebrtok_{e}' + ('' if s == 0 else f'_s{s}'), ['--arch', 'ebrtok', '--enc', e, '--loss', 'nll_ssim', '--bm_w', '0.5', '--seed', str(s)]))
for s in range(3, 15): J.append((f'v3_ebr_s{s}', ['--arch', 'ebrahimi', '--loss', 'mse_ssim', '--bm_w', '0', '--seed', str(s)]))
J.append(('v3_multi', ['--arch', 'ebrtok', '--enc', 'multi', '--loss', 'nll_ssim', '--bm_w', '0.5', '--seed', '0']))
J.append(('v3_deeprt', ['--arch', 'deeprt', '--loss', 'l1', '--bm_w', '0', '--lr', '0.001', '--batch', '10', '--opt', 'sgd', '--seed', '0']))
for e in ('f', 'zs', 'rfg', 'dinol'):
    for s in range(3): J.append((f'v3_lf_{e}_s{s}', ['--arch', 'ebrtok', '--enc', e, '--loss', 'nll_ssim', '--bm_w', '0', '--seed', str(s)]))
JOBS = [(t, a, k) for t, a in J for k in range(5)]
os.makedirs(f'{V3}/logs/rev', exist_ok=True)
for j, (tag, args, k) in enumerate(JOBS):
    if j % NW != W: continue
    out = f'{V3}/results/odf/{tag}_fold{k}.npz'
    for t in range(3):
        if os.path.exists(out): break
        subprocess.run(['systemd-run', '--user', '--scope', '-q', '-p', 'MemoryMax=7G', '-p', 'MemorySwapMax=0', PY, 'train_odf_v3rev.py', '--test_fold', str(k),
                        '--epochs', '60', '--patience', '10', '--tag', tag] + args, cwd=f'{V7}/code', stdout=open(f'{V3}/logs/rev/{tag}_f{k}.log', 'w'), stderr=subprocess.STDOUT)
        if not os.path.exists(out): time.sleep(90)
    print(time.strftime('%m-%d %H:%M'), tag, k, 'OK' if os.path.exists(out) else 'FAILED', flush=True)
if W == 0:                                            # Varadarajan with v3 OCT-derived labels (worker 0 only)
    for k in range(5):
        for t in range(3):
            r = subprocess.run(['systemd-run', '--user', '--scope', '-q', '-p', 'MemoryMax=6G', '-p', 'MemorySwapMax=0', PY, 'train_dme_cls_v3rev.py', '--test_fold', str(k)],
                               cwd=f'{V7}/code', stdout=open(f'{V3}/logs/rev/varad_v3_f{k}.log', 'w'), stderr=subprocess.STDOUT)
            if r.returncode == 0: break
            time.sleep(90)
        print(time.strftime('%m-%d %H:%M'), 'varadarajan_v3octlab', k, 'rc', r.returncode, flush=True)
print('REVV3WORKERDONE', W, flush=True)
