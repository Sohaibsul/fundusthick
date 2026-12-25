"""REV P1-10: FundusThick-Base (ebrahimi, nll_ssim, bm 0.5, seed 0) at 448 input, and with 25/50/75% of training patients; 5 folds each."""
import os, subprocess, time
V7 = '/mnt/cuanet/folder2/disk2/CUA-Net-v7_novelty/stage_a'; PY = '/home/sohaib/fedrated/folder1/dr_fl_lora/venv/bin/python'
JOBS = [('rev_res448', ['--res', '448'])] + [(f'rev_lc{int(f * 100)}', ['--train_frac', str(f)]) for f in (0.25, 0.5, 0.75)]
for tag, extra in JOBS:
    for k in range(5):
        out = f'{V7}/results/odf/{tag}_fold{k}.npz'
        for t in range(3):
            if os.path.exists(out): break
            subprocess.run(['systemd-run', '--user', '--scope', '-q', '-p', 'MemoryMax=7G', '-p', 'MemorySwapMax=0', PY, 'train_odf_rev.py', '--arch', 'ebrahimi', '--loss', 'nll_ssim',
                            '--bm_w', '0.5', '--test_fold', str(k), '--epochs', '60', '--patience', '10', '--seed', '0', '--tag', tag] + extra,
                           cwd=f'{V7}/code', stdout=open(f'{V7}/logs/{tag}_f{k}.log', 'w'), stderr=subprocess.STDOUT)
            if not os.path.exists(out): time.sleep(60)
print('REVRESDONE')
