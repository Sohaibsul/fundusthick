"""REV P1-15 / P1-2 training queue (protocol_log 2026-12-23 17:10). usage: rev_p1_train_queue.py <worker> <n_workers>
Jobs = (tag, seed, loss, bm_w) x 5 folds; a job is done when results/odf/<tag>_fold<k>.npz exists; each run capped at 6 GB RAM, 3 tries."""
import os, sys, subprocess, time
V7 = '/mnt/cuanet/folder2/disk2/CUA-Net-v7_novelty/stage_a'; PY = '/home/sohaib/fedrated/folder1/dr_fl_lora/venv/bin/python'
ARMS = [('rev_nll_nobm', 'nll_ssim', 0.0), ('rev_mse_bm', 'mse_ssim', 0.5)]
JOBS = []
for s in (0, 1, 2):
    for base, loss, bm in ARMS: JOBS.append((f'{base}_s{s}', s, loss, bm))
    if s > 0: JOBS.append((f'odf_ebrx_s{s}', s, 'nll_ssim', 0.5))
JOBS = [(t, s, l, b, k) for (t, s, l, b) in JOBS for k in range(5)]
w, W = int(sys.argv[1]), int(sys.argv[2])
for j, (tag, s, loss, bm, k) in enumerate(JOBS):
    if j % W != w: continue
    out = f'{V7}/results/odf/{tag}_fold{k}.npz'
    for t in range(3):
        if os.path.exists(out): break
        with open(f'{V7}/logs/{tag}_f{k}.log', 'w') as lg:
            subprocess.run(['systemd-run', '--user', '--scope', '-q', '-p', 'MemoryMax=6G', '-p', 'MemorySwapMax=0', PY, 'train_odf_rev.py', '--arch', 'ebrahimi',
                            '--loss', loss, '--bm_w', str(bm), '--test_fold', str(k), '--epochs', '60', '--patience', '10', '--seed', str(s), '--tag', tag],
                           cwd=f'{V7}/code', stdout=lg, stderr=subprocess.STDOUT)
        if not os.path.exists(out): time.sleep(60)
print('REVP1TRAINDONE', w)
