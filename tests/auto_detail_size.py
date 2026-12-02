"""-b: Auto Detail on a part too big for the Stone voxel, and the voxel grid check (Alex 2026-12-02: Fill with Auto
Detail on a whole merged infill, ~153 x 145 x 132 mm, remeshed it at Stone's 0.075: a 7e9-voxel grid filled the GPU
and crashed Blender; "auto-detail should realize if something is too big and use the coarse or large preset ... it
could even like step up from between coarse and large"; then "if it's too big for Stone, it'd be nice if it
stepped up gradually. So it goes Stone and steps up smoothly to Coarse").

    blender -b --python tests/auto_detail_size.py -- <merged.npz> <row_parts.npz>

merged.npz: the big part (v: vertices in Blender units, world space; t: triangles), e.g. Alex's PR_MergedInfill.
row_parts.npz: the pillar-row parts (as tests/auto_detail.py). Checks:
  1. the big part: Auto Detail picks the smallest voxel above Stone's that fits (0.127 for PR_MergedInfill, worked
     out here by a plain 0.001 scan) from its size, without voxelising it; Fill (Coarse preset, Smart + Auto Detail
     on) finishes, the result carries that voxel's tag and no meshlib offset finer than it ran;
  2. a few normal stones get the tag they got before this change (main 5b8a3f0);
  3. the step up: a box just too big for Stone gets a voxel just above 0.075, growing boxes get growing voxels (no
     jump at Stone, Coarse or anywhere), a bigger one between Coarse and Large, Large's at most; and the grid check:
     an over-budget offset, voxel boolean and weighted shell raise VoxelGridTooBig and meshlib is never called.
Loads the Quick Infill this file sits in (whatever copy is enabled is set aside). Nothing is saved."""
import importlib
import os
import sys
import time

import addon_utils
import bpy
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
PKG_DIR = os.path.dirname(HERE)
fails = []


def check(ok, msg):
    print(("PASS " if ok else "FAIL ") + msg, flush=True)
    if not ok:
        fails.append(msg)


for name in list(bpy.context.preferences.addons.keys()):
    if name.lower().endswith("quick_infill") or name.endswith(".ashlarize"):
        addon_utils.disable(name, default_set=False)
sys.path.insert(0, os.path.dirname(PKG_DIR))
for name in [n for n in sys.modules if n.split(".")[0] == os.path.basename(PKG_DIR)]:
    del sys.modules[name]
qi = importlib.import_module(os.path.basename(PKG_DIR))
qi.register()
print("loaded", qi.__file__, flush=True)
ou = importlib.import_module(qi.__name__ + ".offset_utils")
td = importlib.import_module(qi.__name__ + ".trim_dent")
st = importlib.import_module(qi.__name__ + ".support_tools")
bmu = importlib.import_module(qi.__name__ + ".blender_meshlib_utils")
from meshlib import mrmeshpy as mm  # noqa: E402
from meshlib import mrmeshnumpy as mn  # noqa: E402

args = sys.argv[sys.argv.index("--") + 1:]
big = np.load(args[0])
rows = np.load(args[1])

# every meshlib voxel call is logged (voxel size); "refuse" makes any call a failure (the guard must stop it first)
calls = []
refuse = [False]
_real = {k: getattr(mm, k) for k in ("generalOffsetMesh", "voxelBooleanIntersect", "voxelBooleanUnite",
                                     "voxelBooleanSubtract")}


def _logged(k):
    def f(*a, **kw):
        p = kw.get("params")
        calls.append((k, float(p.voxelSize) if p is not None else float(a[2]) if len(a) > 2 else None))
        if refuse[0]:
            raise AssertionError("meshlib %s was called" % k)
        return _real[k](*a, **kw)
    return f


for _k in _real:
    setattr(mm, _k, _logged(_k))

STONE, COARSE, LARGE = (ou.RESOLUTION_PRESETS[k] for k in ('STONE', 'COARSE', 'LARGE'))
R = td.SIZE_REACH


def scan_voxel(size):
    """The smallest voxel (0.001 steps up from Stone's) whose grid with the reach fits: size_voxel's answer, by hand."""
    k = int(round(STONE[0] * 1000))
    while k < int(round(LARGE[0] * 1000)) and ou.grid_voxels(size, k / 1000.0, R) > ou.VOXEL_BUDGET:
        k += 1
    return k / 1000.0


# ---- 1. the big part ----
m = mn.meshFromFacesVerts(big["t"].astype(np.int32), (big["v"] * bmu.STL_EXPORT_SCALE).astype(np.float32))
size = ou.mesh_size(m)
stone_grid = ou.grid_voxels(size, ou.RESOLUTION_PRESETS['STONE'][0])
calls.clear()
info = {}
t0 = time.time()
tag, vox = td.detail_tag(m, ou.AUTO_UNIT, info)
want = scan_voxel(size)
check(abs(vox - want) < 1e-9 and abs(vox - 0.127) < 1e-9 and STONE[0] < vox < COARSE[0]   # (0.127: 2.0e9 voxels, 0.126: 2.04e9) and tag == ou.nearest_resolution_tag(want) == 'COARSE'
      and not calls,
      "big part %s mm (Stone grid %.1e > %.0e): Auto Detail picks %s %.3f from its size (expected %.3f), ratio %.4f, "
      "%d voxel calls, %.2fs" % (np.round(size, 1), stone_grid, ou.VOXEL_BUDGET, tag, vox, want, info.get("ratio", -1),
                                 len(calls), time.time() - t0))

s = bpy.context.scene.quick_infill_settings
bpy.ops.quick_infill.offset_preset(preset_name='COARSE')
s.smart_resolution, s.auto_detail = True, True
s.replace_original, s.process_islands, s.apply_modifiers_on_export, s.ask_above_seconds = True, False, False, 0.0
for o in list(bpy.data.objects):
    bpy.data.objects.remove(o)
me = bpy.data.meshes.new("PR_MergedInfill")
me.from_pydata(big["v"].astype(float).tolist(), [], big["t"].tolist())
ob = bpy.data.objects.new("PR_MergedInfill", me)
bpy.context.scene.collection.objects.link(ob)
ob.select_set(True)
bpy.context.view_layer.objects.active = ob
calls.clear()
t0 = time.time()
r = bpy.ops.quick_infill.grow_shrink('EXEC_DEFAULT')
out = bpy.context.active_object
n_out = len(out.data.polygons) if out is not None and out.type == 'MESH' else 0
tags = set()
att = out.data.attributes.get("qi_res_tag") if n_out else None
if att is not None:
    vals = [0] * n_out
    att.data.foreach_get("value", vals)
    tags = {ou.RESOLUTION_TAG_ORDER[i] for i in set(vals) if 0 <= i < len(ou.RESOLUTION_TAG_ORDER)}
finest = min((v for _k, v in calls if v), default=None)
check('FINISHED' in r and n_out > 0 and tags == {tag} and finest is not None and abs(finest - vox) < 1e-6,
      "Fill, Coarse preset, Auto Detail on: %s in %.1fs, %d -> %d faces, tagged %s, %d offsets, finest voxel %s"
      % (sorted(r), time.time() - t0, len(big["t"]), n_out, sorted(tags), len(calls), finest))

# ---- 2. normal stones keep their tag (main 5b8a3f0, detail_tag on these parts) ----
BEFORE = {"Cube_Plinth_001": "STONE", "Cube_Arch1_Stone_I_00": "DETAIL", "Cube_Arch1_Stone_I_01": "FINE",
          "Cube_Arch1_Stone_O1_02": "DETAIL", "Cube_Capital_007": "STONE", "Cube_GothicPreview": "STONE"}
names = {str(x).split("|")[1]: str(x).split("|")[0] for x in rows["names"]}
for name, want in BEFORE.items():
    k = names[name]
    pm = mn.meshFromFacesVerts(rows[k + "_t"].astype(np.int32), (rows[k + "_v"] * 10.0).astype(np.float32))
    got = td.detail_tag(pm, ou.AUTO_UNIT)
    check(got[0] == want, "%s: %s %.3f (before: %s)" % (name, got[0], got[1], want))

# ---- 3. the step up from Stone through Coarse to Large, and the grid check ----
# a cube just too big for Stone (with the reach): a voxel just above Stone's, its ratio just above Stone's
edge = (ou.VOXEL_BUDGET ** (1 / 3) - 2 * ou.GRID_PAD) * STONE[0] - 2 * R - 1.0   # a cube Stone fits ...
while ou.grid_voxels((edge,) * 3, STONE[0], R) <= ou.VOXEL_BUDGET:
    edge += 0.01                                   # ... grown to the first one 0.01 mm too big
v_in, r_in = td.size_voxel((edge,) * 3)
v_ok = td.size_voxel((edge - 0.01,) * 3)
check(v_ok == STONE and abs(v_in - (STONE[0] + 0.001)) < 1e-9 and STONE[1] < r_in < COARSE[1]
      and ou.nearest_resolution_tag(v_in) == 'STONE',
      "a %.2f mm cube fits Stone %s; %.2f mm just over it: voxel %.3f, ratio %.4f, tagged %s"
      % (edge - 0.01, v_ok, edge, v_in, r_in, ou.nearest_resolution_tag(v_in)))
# growing boxes, Stone's size up to past Large's: the voxel never drops and never jumps (each step at most the 0.001
# rounding plus what the size step itself needs), matches the plain scan, and passes Coarse's on the way
sides = np.arange(60.0, 640.0, 0.5)
vs = [td.size_voxel((x, 0.9 * x, 0.8 * x))[0] for x in sides]
scan_ok = all(abs(v - scan_voxel((x, 0.9 * x, 0.8 * x))) < 1e-9 for x, v in zip(sides[::8], vs[::8]))
steps = np.diff(vs)
check(min(steps) >= 0 and max(steps) <= 0.003 and vs[0] == STONE[0] and vs[-1] == LARGE[0] and scan_ok
      and any(STONE[0] < v < COARSE[0] for v in vs) and any(COARSE[0] < v < LARGE[0] for v in vs),
      "sizes %.0f..%.0f mm: voxel %.3f..%.3f, never down, biggest step %.3f per 0.5 mm, %d distinct voxels, "
      "the scan agrees" % (sides[0], sides[-1], vs[0], vs[-1], max(steps), len(set(vs))))
# a box Coarse's grid does not fit (3e9 at 0.25) but Large's does: the smallest voxel in between that fits
side = (3.0e9 ** (1 / 3)) * COARSE[0]
v_step, ratio = td.size_voxel((side, side, side))
check(COARSE[0] < v_step < LARGE[0] and ou.grid_voxels((side,) * 3, v_step, R) <= ou.VOXEL_BUDGET
      < ou.grid_voxels((side,) * 3, v_step - 0.001, R) and COARSE[1] < ratio < LARGE[1]
      and ou.nearest_resolution_tag(v_step) in ('COARSE', 'LARGE'),
      "a %.0f mm box: voxel %.3f (grid with the offset reach %.2e), between Coarse and Large; ratio %.3f; tagged %s"
      % (side, v_step, ou.grid_voxels((side,) * 3, v_step, R), ratio, ou.nearest_resolution_tag(v_step)))
# the stepped-up voxel leaves room for Fill at the Distance slider's max (grow 4, then shrink 4 on the grown box)
try:
    ou.check_voxel_grid((side,) * 3, v_step, 4.0)
    ou.check_voxel_grid((side + 8.0,) * 3, v_step, 4.0)
    err = None
except ou.VoxelGridTooBig as e:
    err = str(e)
check(err is None, "Fill's two offsets at the stepped-up voxel pass the grid check (%s)" % err)
huge = (side * 3,) * 3
check(td.size_voxel(huge)[0] == LARGE[0], "a box too big for Large too: Large's voxel (the offset then refuses it)")

# the voxel booleans are sparse (OpenVDB): the big part with a copy at Stone is a 7.7e9 dense box but passes
# (measured: 5.5 s, 11 GB RAM); FixUndercuts' CPU grid at Stone too (measured: 58 s, 20 GB)
try:
    nb = ou.check_voxel_band((m, m), 0.075)
    ou.check_voxel_grid(size, 0.075, budget=ou.CPU_GRID_BUDGET)
    err = None
except ou.VoxelGridTooBig as e:
    nb, err = 0, str(e)
check(err is None, "the big part's voxel boolean (%.1e band voxels) and FixUndercuts grid at Stone pass (%s)"
      % (nb, err))

cube = mm.makeCube(mm.Vector3f(1000.0, 1000.0, 1000.0), mm.Vector3f(0, 0, 0))   # 1 m: 2.4e12 voxels at 0.075
refuse[0] = True
calls.clear()
for what, fn in (("cuda_offset", lambda: ou.cuda_offset(cube, 0.075, 0.0)),
                 ("cuda_offset at Large", lambda: ou.cuda_offset(cube, LARGE[0], 0.2)),
                 ("voxel boolean", lambda: st.intersect_meshes(cube, cube, 0.075)),
                 ("FixUndercuts grid", lambda: ou.check_voxel_grid(ou.mesh_size(cube), 0.075,
                                                                   budget=ou.CPU_GRID_BUDGET)),
                 ("weighted shell", lambda: ou.weighted_dist_shell(cube, cube, 0.075, 1.0))):
    try:
        fn()
        err = None
    except ou.VoxelGridTooBig as e:
        err = str(e)
    except Exception as e:       # (a meshlib call: the logged stand-in raised)
        err = "WRONG %s: %s" % (type(e).__name__, e)
    check(err is not None and not err.startswith("WRONG") and "1000 x 1000 x 1000 mm" in err,
          "%s refused before meshlib: %s" % (what, err))
check(not calls, "meshlib never called for them (%d calls)" % len(calls))
refuse[0] = False
small = mm.makeCube(mm.Vector3f(10.0, 10.0, 10.0), mm.Vector3f(0, 0, 0))
check(ou.face_count(ou.cuda_offset(small, 0.075, 0.2)) > 0, "a normal size still offsets")

print("RESULT", "ALL PASS" if not fails else "FAIL %d" % len(fails), flush=True)
os._exit(1 if fails else 0)
