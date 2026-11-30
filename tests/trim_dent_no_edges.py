"""Chip (trim_dent.dent_trim) on a part with no sharp edge at all: a round pebble beside a box, one mesh, two islands.
Before 2026-11-30 the pebble's island (no runs to chip) stopped the whole object with "need at least one array to
concatenate" (run_spacing measured the spacing of no runs); now it is simply left unchipped and the box is chipped.

    blender -b --python tests/trim_dent_no_edges.py

Loads this checkout as `quick_infill` (whatever copy is enabled is set aside for the run).
"""
import importlib
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.dirname(HERE))
for name in [n for n in sys.modules if n.rsplit(".", 1)[-1].lower() == "quick_infill"]:
    del sys.modules[name]
qi = importlib.import_module(os.path.basename(HERE))
td = importlib.import_module(qi.__name__ + ".trim_dent")
bu = importlib.import_module(qi.__name__ + ".blender_meshlib_utils")
from meshlib import mrmeshpy as mm   # noqa: E402
from meshlib import mrmeshnumpy as mn   # noqa: E402

fails = []


def check(ok, msg):
    print(("PASS " if ok else "FAIL ") + msg)
    if not ok:
        fails.append(msg)


sc = bu.STL_EXPORT_SCALE
pebble = mm.makeSphere(mm.SphereParams())          # (unit sphere: smooth all round, no sharp edge)
box = mm.makeCube(mm.Vector3f(2.0, 2.0, 1.0), mm.Vector3f(3.0, -1.0, -0.5))
V = np.concatenate([mn.getNumpyVerts(pebble), mn.getNumpyVerts(box)]).astype(np.float32) * sc
F1 = mn.getNumpyFaces(pebble.topology)
F2 = mn.getNumpyFaces(box.topology) + len(mn.getNumpyVerts(pebble))
m = mn.meshFromFacesVerts(np.concatenate([F1, F2]).astype(np.int32), V)
try:
    info = {}
    out = td.dent_trim(m, 0.05, [], 1.0, td.AMOUNT, sc, face_dents=[], dent_amount=0.0, auto=True, info=info)
    res = out[0] if isinstance(out, tuple) else out
    check(True, "a part with no sharp edge does not stop the chip (%d islands, %s strokes)"
          % (info.get("islands", -1), info.get("strokes")))
    check(res.topology.numValidFaces() > 0 and (info.get("strokes") or 0) > 0, "the box beside it is chipped")
except Exception as ex:   # noqa: BLE001
    check(False, "dent_trim raised: %r" % ex)
print("ALL OK" if not fails else "FAILED %d: %s" % (len(fails), "; ".join(fails)))
sys.stdout.flush()
os._exit(0)
