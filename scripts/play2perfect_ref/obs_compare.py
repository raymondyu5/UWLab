import sys, numpy as np
a, b = np.load(sys.argv[1]), np.load(sys.argv[2])
for k in a.files:
    if k not in b.files: continue
    d = np.abs(a[k] - b[k]); i = np.unravel_index(d.argmax(), d.shape) if d.size else None
    print(f"{k:12s} shape {a[k].shape} max|diff| {d.max():.3e} mean|diff| {d.mean():.3e} argmax {i}")
