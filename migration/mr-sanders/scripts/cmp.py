"""cmp.py A B [glob]: every file matching glob (default *.exr) under A or B against the other's: identical, missing
from one side, or luminance mean of each, relative mean change, max abs difference, share of pixels that differ.
Ends with 'identical N/M' over the files on either side; exits 1 unless all M (at least one) are identical."""
import pathlib, sys
import numpy as np, OpenImageIO as oiio
L = np.array([0.2126, 0.7152, 0.0722])
def load(p):
    a = oiio.ImageBuf(str(p)).get_pixels(oiio.FLOAT)
    return np.asarray(a, dtype=np.float64)
A, B = pathlib.Path(sys.argv[1]), pathlib.Path(sys.argv[2])
pat = sys.argv[3] if len(sys.argv) > 3 else '*.exr'
rels = sorted({f.relative_to(d) for d in (A, B) for f in d.rglob(pat)})
same = 0
for rel in rels:
    fa, fb = A / rel, B / rel
    if not fa.exists(): print(f'{rel}: missing in A'); continue
    if not fb.exists(): print(f'{rel}: missing in B'); continue
    a, b = load(fa), load(fb)
    if a.shape != b.shape: print(f'{rel}: shape {a.shape} vs {b.shape}'); continue
    if np.array_equal(a, b, equal_nan=True): print(f'{str(rel):48s} IDENTICAL'); same += 1; continue
    c = min(3, a.shape[-1]); la, lb = a[..., :c] @ L[:c] / L[:c].sum(), b[..., :c] @ L[:c] / L[:c].sum()
    d = np.abs(a - b)
    print(f'{str(rel):48s} differs  mean {la.mean():.6g} -> {lb.mean():.6g} (rel {lb.mean()/la.mean()-1:+.2e}) '
          f'maxabs {np.nanmax(d):.3g} mean|d| {np.nanmean(np.abs(lb-la)):.3g} px {np.any(a != b, axis=-1).mean():.2%}')
print(f'identical {same}/{len(rels)}')
sys.exit(not rels or same < len(rels))
