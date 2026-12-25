"""12 label-free token networks (bm_w 0), recipe of the originals (ebrtok, nll_ssim, 60 epochs, patience 10), seeds 0-2 x 5 folds."""
import os, sys, subprocess, time
V7 = '/mnt/cuanet/folder2/disk2/CUA-Net-v7_novelty/stage_a'; PY = '/home/sohaib/fedrated/folder1/dr_fl_lora/venv/bin/python'
JOBS = [(f'rev_tok_{e}_nobm_s{s}', e, s, k) for s in (0, 1, 2) for e in ('f', 'zs', 'rfg', 'dinol') for k in range(5)]
w, W = int(sys.argv[1]), int(sys.argv[2])
for j, (tag, e, s, k) in enumerate(JOBS):
    if j % W != w: continue
    out = f'{V7}/results/odf/{tag}_fold{k}.npz'
    for t in range(3):
        if os.path.exists(out): break
        subprocess.run(['systemd-run', '--user', '--scope', '-q', '-p', 'MemoryMax=7G', '-p', 'MemorySwapMax=0', PY, 'train_odf_rev.py', '--arch', 'ebrtok', '--enc', e,
                        '--loss', 'nll_ssim', '--bm_w', '0', '--test_fold', str(k), '--epochs', '60', '--patience', '10', '--seed', str(s), '--tag', tag],
                       cwd=f'{V7}/code', stdout=open(f'{V7}/logs/{tag}_f{k}.log', 'w'), stderr=subprocess.STDOUT)
        if not os.path.exists(out): time.sleep(60)
print('REVTOKTRAINDONE', w)
