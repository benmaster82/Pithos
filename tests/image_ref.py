"""PIL against test_image: every picture of a folder decoded (and resized bicubic to the sizes listed), the largest
pixel difference and how many differ.  python -I tests/image_ref.py test_image.exe folder [w h ...]"""
import os, subprocess, sys, tempfile
import numpy as np
from PIL import Image
exe, folder = sys.argv[1:3]
sizes = [tuple(map(int, sys.argv[i:i + 2])) for i in range(3, len(sys.argv), 2)]
bad = 0
for name in sorted(os.listdir(folder)):
    path = os.path.join(folder, name)
    ref = Image.open(path).convert("RGB")
    for size in [None] + sizes:
        out = os.path.join(tempfile.gettempdir(), "pithos_test_image.rgb")
        r = subprocess.run([exe, path, out] + ([str(size[0]), str(size[1])] if size else []), capture_output=True, text=True)
        if r.returncode:
            print(f"{name} {size}: {r.stderr.strip()}"); bad += 1; continue
        w, h = map(int, r.stdout.split())
        want = np.asarray(ref.resize(size, Image.Resampling.BICUBIC) if size else ref).astype(int)
        got = np.fromfile(out, dtype=np.uint8).reshape(h, w, 3).astype(int)
        d = np.abs(got - want)
        print(f"{name:28s} {str(size):12s} {w}x{h}: largest difference {d.max()}, {int((d > 0).sum())} values differ")
        bad += int(d.max() > 0)
print("ALL IDENTICAL" if not bad else f"{bad} differ")
