"""Same post-hoc read-out as p1e1_rescore_unet.run_bounds: fluid kept inside the longest contiguous retina run (classes 1..7) per column."""
import numpy as np
def inside_mask(reg):
    H, W = reg.shape; inside = np.zeros_like(reg, bool)
    for x in range(W):
        r = (reg[:, x] >= 1) & (reg[:, x] <= 7); d = np.diff(np.concatenate([[0], r.astype(int), [0]])); st, en = np.where(d == 1)[0], np.where(d == -1)[0]
        if len(st): k = np.argmax(en - st); inside[st[k]:en[k], x] = True
    return inside
