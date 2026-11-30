"""Chip (trim_dent.dent_trim) deletes a tiny loose sliver: a box (the stone), a round pebble and a thin 72-face sliver
(like the one a scrape cut left inside a plank's mesh, Alex 2026-12-01), one mesh, three islands. The sliver (under
SLIVER_SHARE of the box's area) must go, the box must still be chipped, the pebble (a normal-sized part) must stay, and
the result must be closed (no holes).

    blender -b --python tests/trim_dent_sliver.py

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
pebble = mm.makeSphere(mm.SphereParams())          # (unit sphere at the origin: a normal-sized second part)
box = mm.makeCube(mm.Vector3f(2.0, 2.0, 1.0), mm.Vector3f(3.0, -1.0, -0.5))
sp = mm.SphereParams()
sp.numMeshVertices = 38                            # (72 faces, like the scrape's sliver)
sliver = mm.makeSphere(sp)
SLIVER_AT = np.array([4.0, 2.0, 0.0])
parts = [(mn.getNumpyVerts(pebble), mn.getNumpyFaces(pebble.topology)),
         (mn.getNumpyVerts(box), mn.getNumpyFaces(box.topology)),
         (mn.getNumpyVerts(sliver) * np.array([0.25, 0.04, 0.02]) + SLIVER_AT, mn.getNumpyFaces(sliver.topology))]
Vs, Fs, n = [], [], 0
for v, f in parts:
    Vs.append(v)
    Fs.append(f + n)
    n += len(v)
V = (np.concatenate(Vs) * sc).astype(np.float32)
m = mn.meshFromFacesVerts(np.concatenate(Fs).astype(np.int32), V)
print("sliver faces:", len(parts[2][1]))
try:
    info = {}
    out = td.dent_trim(m, 0.05, [], 1.0, td.AMOUNT, sc, face_dents=[], dent_amount=0.0, auto=True, info=info)
    res = out[0] if isinstance(out, tuple) else out
    print("info: islands %s, slivers %s, strokes %s" % (info.get("islands"), info.get("slivers"), info.get("strokes")))
    RV = np.asarray(mn.getNumpyVerts(res), np.float64) / sc
    comps = mm.MeshComponents.getAllComponents(mm.MeshPart(res))
    check(info.get("slivers") == 1, "one sliver found (%s)" % info.get("slivers"))
    check(not len(RV) or np.linalg.norm(RV - SLIVER_AT, axis=1).min() > 0.5, "the sliver is gone")
    check((info.get("strokes") or 0) > 0, "the box is still chipped (%s strokes)" % info.get("strokes"))
    check(len(RV) and np.linalg.norm(RV, axis=1).min() < 1.0, "the pebble is kept")
    check(len(comps) == 2, "two parts left, box and pebble (%d)" % len(comps))
    check(len(res.topology.findHoleRepresentiveEdges()) == 0, "the result is closed (no holes)")
except Exception as ex:   # noqa: BLE001
    import traceback
    traceback.print_exc()
    check(False, "dent_trim raised: %r" % ex)
print("ALL OK" if not fails else "FAILED %d: %s" % (len(fails), "; ".join(fails)))
sys.stdout.flush()
os._exit(0)
