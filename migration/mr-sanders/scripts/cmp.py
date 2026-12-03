"""cmp.py A B [glob]: every file matching glob (default *.exr) under A against B's: identical, or
luminance mean of each, relative mean change, max abs difference, share of pixels that differ."""
import pathlib, sys
import numpy as np, OpenImageIO as oiio
L = np.array([0.2126, 0.7152, 0.0722])
def load(p):
    a = oiio.ImageBuf(str(p)).get_pixels(oiio.FLOAT)
    return np.asarray(a, dtype=np.float64)
A, B = pathlib.Path(sys.argv[1]), pathlib.Path(sys.argv[2])
pat = sys.argv[3] if len(sys.argv) > 3 else '*.exr'
for fa in sorted(A.rglob(pat)):
    rel = fa.relative_to(A); fb = B / rel
    if not fb.exists(): print(f'{rel}: missing in B'); continue
    a, b = load(fa), load(fb)
    if a.shape != b.shape: print(f'{rel}: shape {a.shape} vs {b.shape}'); continue
    if np.array_equal(a, b, equal_nan=True): print(f'{str(rel):48s} IDENTICAL'); continue
    c = min(3, a.shape[-1]); la, lb = a[..., :c] @ L[:c] / L[:c].sum(), b[..., :c] @ L[:c] / L[:c].sum()
    d = np.abs(a - b)
    print(f'{str(rel):48s} differs  mean {la.mean():.6g} -> {lb.mean():.6g} (rel {lb.mean()/la.mean()-1:+.2e}) '
          f'maxabs {np.nanmax(d):.3g} mean|d| {np.nanmean(np.abs(lb-la)):.3g} px {np.any(a != b, axis=-1).mean():.2%}')
