"""means.py A B [BLOCK]: two arms' seed images (A/s<k>.exr, B/s<k>.exr, same k): the ratio of B's mean luminance to A's
with its paired standard error and z, and the largest |z| over BLOCKxBLOCK px blocks (paired across seeds)."""
import pathlib, sys
import numpy as np, OpenImageIO as oiio
L = np.array([0.2126, 0.7152, 0.0722])
def lum(p):
    a = np.asarray(oiio.ImageBuf(str(p)).get_pixels(oiio.FLOAT), dtype=np.float64)
    return a[..., :3] @ L
A, B = pathlib.Path(sys.argv[1]), pathlib.Path(sys.argv[2]); bs = int(sys.argv[3]) if len(sys.argv) > 3 else 24
ks = sorted(set(p.stem for p in A.glob('s*.exr')) & set(p.stem for p in B.glob('s*.exr')))
a = np.stack([lum(A / f'{k}.exr') for k in ks]); b = np.stack([lum(B / f'{k}.exr') for k in ks])
n = len(ks); ma, mb = a.mean(axis=(1, 2)), b.mean(axis=(1, 2))
d = mb - ma; r = mb.mean() / ma.mean(); se = d.std(ddof=1) / np.sqrt(n) / ma.mean()
h, w = a.shape[1] // bs * bs, a.shape[2] // bs * bs
blk = lambda x: x[:, :h, :w].reshape(n, h // bs, bs, w // bs, bs).mean(axis=(2, 4))
db = blk(b) - blk(a); zb = db.mean(0) / (db.std(0, ddof=1) / np.sqrt(n) + 1e-30)
print(f'{A.parent.name:14s} {B.name}/{A.name}: ratio {r:.5f} +- {se:.5f} (z {(r - 1) / se if se > 0 else 0:+.2f}), '
      f'{n} seeds, max |z| over {zb.size} blocks {np.abs(zb).max():.2f}')
