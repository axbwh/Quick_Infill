"""Trim Edges test: Chip (chisel strokes on the sharp edges, dents on the flat faces, Trim Thin), Only Cut Edges, Round, through the real
operator. Background Blender only, on copies; nothing is saved.

    blender -b <file with sp_cut stones>.blend --python tests/trim_edges_chip.py -- <stone> [<stone> ...]

Checks: each result is closed and manifold, inside the original, changed (Chip), fewer or equal
changes with Only Cut Edges; Round (old) is gone and an old file opens on Round. Prints PASS / FAIL lines and times.
"""
import bpy, sys, time, importlib, addon_utils
import numpy as np

names = sys.argv[sys.argv.index("--") + 1:]
if not hasattr(bpy.types.Scene, "quick_infill_settings"):   # (a copy loaded before this test is used as is)
    mod = next(m.__name__ for m in addon_utils.modules() if m.__name__.endswith("Quick_Infill"))
    addon_utils.enable(mod, default_set=False)
from meshlib import mrmeshpy as mm
from meshlib import mrmeshnumpy as mn

sc = bpy.context.scene
s = sc.quick_infill_settings
s.replace_original, s.process_islands, s.apply_modifiers_on_export, s.ask_above_seconds = True, False, False, 0.0
fails = []


def check(ok, msg):
    print(("PASS " if ok else "FAIL ") + msg)
    if not ok:
        fails.append(msg)


def ml_of(ob):
    me = ob.data; me.calc_loop_triangles()
    co = np.array([ob.matrix_world @ v.co for v in me.vertices], np.float32)
    tr = np.array([t.vertices[:] for t in me.loop_triangles], np.int32)
    return mn.meshFromFacesVerts(tr, co)


def sharp_thin(m, angle=45.0):
    """Convex edges with an inside angle under `angle` whose two ends are thinner (meshlib ray
    thickness) than 0.12 BU (the old flat chip's thickness): the sharp, fragile points a print would lose."""
    m = mm.Mesh(m); m.pack()
    V = np.array(mn.getNumpyVerts(m), float); F = np.array(mn.getNumpyFaces(m.topology), np.int64)
    th = np.array(mm.computeRayThicknessAtVertices(m).vec, float)[:len(V)]
    T = 0.12
    c = np.cross(V[F[:, 1]] - V[F[:, 0]], V[F[:, 2]] - V[F[:, 0]])
    nr = c / (np.linalg.norm(c, axis=1, keepdims=True) + 1e-30)
    cen = V[F].mean(1)
    faces = {}
    for i, (a, b, c_) in enumerate(F):
        for e in ((a, b), (b, c_), (c_, a)):
            faces.setdefault((min(e), max(e)), []).append(i)
    n = 0
    for (a, b), fs in faces.items():
        if len(fs) != 2:
            continue
        f1, f2 = fs
        if (cen[f2] - cen[f1]) @ nr[f1] >= 0:      # not convex
            continue
        inside = 180.0 - np.degrees(np.arccos(np.clip(nr[f1] @ nr[f2], -1, 1)))
        if inside < angle and th[a] < T and th[b] < T:
            n += 1
    return n


def run(method, only_cut=False):
    s.trim_edges_method = method
    s.trim_edges_only_cut = only_cut
    copies = []
    for n in names:
        src = bpy.data.objects[n]
        cp = src.copy(); cp.data = src.data.copy(); sc.collection.objects.link(cp); copies.append((src, cp))
    for o in bpy.context.selected_objects:
        o.select_set(False)
    for _, cp in copies:
        cp.select_set(True)
    bpy.context.view_layer.objects.active = copies[0][1]
    t0 = time.perf_counter()
    r = bpy.ops.quick_infill.trim_edges('EXEC_DEFAULT')
    dt = time.perf_counter() - t0
    check('FINISHED' in r, "%s only_cut=%s: operator finished (%.3f s for %d stones)" % (method, only_cut, dt, len(copies)))
    out = []
    for src, cp in copies:
        O, T = ml_of(src), ml_of(cp)
        vO, vT = abs(O.volume()), abs(T.volume())
        holes = len(T.topology.findHoleRepresentiveEdges())
        selfx = len(mm.findSelfCollidingTriangles(mm.MeshPart(T)))
        lost = 100 * (vO - vT) / vO
        out.append(lost)
        check(holes == 0 and selfx == 0, "%s %s: closed and not self-crossing (holes %d, crossings %d)"
              % (method, src.name, holes, selfx))
        # sharp thin points left: convex edges sharper than 45 deg whose ends are thinner than the chip
        # thickness (0.12). Reported, before -> after (the old Round way for comparison).
        print("SHARP %s only_cut=%s %s: %d -> %d" % (method, only_cut, src.name, sharp_thin(O), sharp_thin(T)))
        if method in ("CHIP", "ROUND"):
            pts = mn.getNumpyVerts(T)
            vc = mn.fromNumpyArray(np.ascontiguousarray(pts, np.float32))
            if not isinstance(vc, mm.VertCoords):
                tmp = mm.VertCoords(); tmp.vec = vc; vc = tmp
            outside = float(np.array(mm.findSignedDistances(O, vc).vec).max())
            # (Chip ends with Trim Thin, a voxel shrink and regrow: within half a Stone voxel)
            tol = 0.004 if method == "CHIP" else 1e-3
            check(outside < tol, "%s %s: inside the original (max %.5f)" % (method, src.name, outside))
            check(lost >= -0.05 if method == "CHIP" else lost >= -0.01, "%s %s: volume lost %.2f %% (never gains)" % (method, src.name, lost))
        bpy.data.objects.remove(cp)
    return out


chip = run("CHIP")
check(any(v > 0.1 for v in chip), "Chip chipped something (%s)" % ", ".join("%.2f" % v for v in chip))
cut = run("CHIP", only_cut=True)
# (the cut faces' edges are chiselled in full either way; the strokes are drawn at random in another order, so the
# totals wander a little: 2.02 vs 1.87 % on Tna_Stone_006, 2026-11-23)
check(all(c <= a + 0.3 for c, a in zip(cut, chip)), "Only Cut Edges takes no more than all edges (%s vs %s %%)"
      % (["%.2f" % c for c in cut], ["%.2f" % a for a in chip]))
lean = run("ROUND")
for n, a in zip(names, lean):
    print("ROUND %s: volume lost %.2f %%" % (n, a))
check([e.identifier for e in s.bl_rna.properties["trim_edges_method"].enum_items] == ["ROUND", "CHIP"],
      "Trim Edges has Round and Chip only (Round (old) taken out)")
check(abs(s.bl_rna.properties["trim_edges_chip_size"].default - 1.0) < 1e-6
      and abs(s.bl_rna.properties["trim_edges_chip_amount"].default - 8.0) < 1e-6
      and abs(s.bl_rna.properties["trim_edges_chip_dent_size"].default - 0.5) < 1e-6
      and abs(s.bl_rna.properties["trim_edges_chip_dents"].default - 16.0) < 1e-6,
      "Chip Size 1 (Carve's Standard chisel), Amount 8, Dent Size 0.5, Dents 16 by default")
tops = importlib.import_module(type(s).__module__.rsplit(".", 1)[0] + ".tools_operators")
check(len(tops.chip_meshes(bpy.context)) > 0, "Dent Meshes found (%d damage meshes, Dent_L)" % len(tops.chip_meshes(bpy.context)))
# Alex 2026-11-23: chisel strokes on the long sharp edges and the corners, dents on the flat faces
td = importlib.import_module(type(s).__module__.rsplit(".", 1)[0] + ".trim_dent")
info = {}
td.dent_chip(ml_of(bpy.data.objects[names[0]]), [], 1.0, 2.5, 1.0, info=info, face_dents=tops.chip_meshes(bpy.context),
             dent_size=0.5, dent_amount=16.0)
check(info.get("strokes", 0) > 0 and info.get("corner_strokes", 0) > 0 and info.get("dents", 0) > 0,
      "Chip on %s: %d chisel strokes on the edges, %d on corners, %d dents on %d flat faces"
      % (names[0], info.get("strokes", 0), info.get("corner_strokes", 0), info.get("dents", 0), info.get("flat_faces", 0)))
# Alex 2026-11-23 "make sure each island gets chipped individually": two stones in one mesh, each chipped on its own
if len(names) >= 2:
    A, B = ml_of(bpy.data.objects[names[0]]), ml_of(bpy.data.objects[names[1]])
    VA, FA = mn.getNumpyVerts(A) * 10.0, mn.getNumpyFaces(A.topology)          # (x10: Quick Infill's units)
    VB, FB = (mn.getNumpyVerts(B) + np.array([5.0, 0, 0], np.float32)) * 10.0, mn.getNumpyFaces(B.topology)
    both = mn.meshFromFacesVerts(np.concatenate([FA, FB + len(VA)]).astype(np.int32), np.concatenate([VA, VB]))
    info2 = {}
    out2, tag2 = td.dent_trim(both, 0.075, [], 1.0, 2.5, 10.0, info=info2, face_dents=tops.chip_meshes(bpy.context),
                              auto=True)
    per = info2.get("per_island", [])
    n_out = len(mm.MeshComponents.getAllComponents(mm.MeshPart(out2)))
    check(info2.get("islands") == 2 and len(per) == 2 and all(p_.get("strokes", 0) > 0 for p_ in per)
          and n_out >= 2 and out2.topology.findHoleRepresentiveEdges().__len__() == 0,
          "two islands in one mesh: each chipped on its own (%s strokes, tags %s), %d pieces after, closed"
          % ([p_.get("strokes") for p_ in per], [p_.get("tag") for p_ in per], n_out))
# Alex 2026-11-23 "skip hidden faces": no dent where another stone of the run lies over the face (a foot's top under
# its plinth). A slab with a block standing on the middle of its top: dents round the block, none under it.
def box_mesh(lo, hi):
    lo, hi = np.array(lo, np.float32) * 10.0, np.array(hi, np.float32) * 10.0
    V = np.array([[x, y, z] for z in (lo[2], hi[2]) for y in (lo[1], hi[1]) for x in (lo[0], hi[0])], np.float32)
    F = np.array([[0, 2, 1], [1, 2, 3], [4, 5, 6], [5, 7, 6], [0, 1, 4], [1, 5, 4], [2, 6, 3], [3, 6, 7],
                  [0, 4, 2], [2, 4, 6], [1, 3, 5], [3, 7, 5]], np.int32)
    return mn.meshFromFacesVerts(F, V)


slab, block = box_mesh((0, 0, 0), (2.0, 2.0, 0.4)), box_mesh((0.5, 0.5, 0.42), (1.5, 1.5, 1.4))
fd = tops.chip_meshes(bpy.context)
under = {}
# (six seeds together: since 2026-11-29 a big top takes a few layered dents, not 60, and one seed may put none in the
# middle)
for label, cov in (("alone", None), ("under a block", td.cover_of(slab, [block], 10.0))):
    tot = [0, 0, 0]
    for sd in range(3, 9):
        ic = {}
        got = td.place_dents(slab, fd, 0.5, 16.0, 10.0, seed=sd, info=ic, cover=cov)
        cen = np.array([np.asarray(v_).mean(0) / 10.0 for v_, _f in got]).reshape(-1, 3)
        top = cen[cen[:, 2] > 0.3] if len(cen) else cen
        tot[0] += len(top)
        tot[1] += int(((top[:, 0] > 0.5) & (top[:, 0] < 1.5) & (top[:, 1] > 0.5) & (top[:, 1] < 1.5)).sum())
        tot[2] += ic.get("covered_skips", 0)
    under[label] = tuple(tot)
check(under["alone"][1] > 0 and under["under a block"][1] == 0 and under["under a block"][0] > 0
      and under["under a block"][2] > 0,
      "hidden faces (6 seeds): a slab's top alone takes %d dents (%d where the block would stand); with the block on it %d, "
      "none under the block (%d spots skipped)" % (under["alone"][0], under["alone"][1], under["under a block"][0],
                                                   under["under a block"][2]))
# Alex 2026-11-23 "bottom faces should count as obscured": the slab's underside, on the ground, takes no dents
bot = {}
for label, gz in (("off the ground", None), ("on the ground", 0.0)):
    got = td.place_dents(slab, fd, 0.5, 16.0, 10.0, seed=3, info={}, ground=gz)
    cen = np.array([np.asarray(v_).mean(0) / 10.0 for v_, _f in got]).reshape(-1, 3)
    # (on the underside: low, and in from the slab's four sides, whose own dents also sit low)
    under_ = (cen[:, 2] < 0.1) & (cen[:, 0] > 0.15) & (cen[:, 0] < 1.85) & (cen[:, 1] > 0.15) & (cen[:, 1] < 1.85)
    bot[label] = (int(under_.sum()) if len(cen) else 0, len(cen))
check(bot["off the ground"][0] > 0 and bot["on the ground"][0] == 0 and bot["on the ground"][1] > 0,
      "bottom faces: the slab's underside takes %d dents with no ground given, %d on the ground (%d dents elsewhere)"
      % (bot["off the ground"][0], bot["on the ground"][0], bot["on the ground"][1]))
# Alex 2026-11-29 "top facing and large flat surface are too busy ... a couple (1-3) 2-3 times larger (but not deeper)
# stone damage ... as a first stone damage pass, then 0-3 current large stone damage, and about the same amount of small":
# a 1 x 1.3 x 0.5 slab's top takes 1-3 wide dents (plan 2-3x a plain one, no deeper), at most 3 + 3 + 4 in all.
# The plain dents to compare with: a 0.4 cube's top (0.16 BU2, under WIDE_PATCH: the old rate).
fs = tops.chip_meshes(bpy.context, small=True)
print("NOTE small dent meshes (Dent_S): %d" % len(fs))
quoin, cube = box_mesh((0, 0, 0), (1.0, 1.3, 0.5)), box_mesh((0, 0, 0), (0.4, 0.4, 0.4))


def top_dents(mesh, z_top, sd, small):
    ic = {}
    got = td.place_dents(mesh, fd, 0.5, 16.0, 10.0, seed=sd, info=ic, dents_s=small)
    res_ = []
    for (v_, _f), pas, nn in zip(got, ic["dent_pass"], ic["dent_normal"]):
        v_ = np.asarray(v_, float) / 10.0
        if nn[2] > 0.9:                                     # (a dent on the top face)
            res_.append((pas, max(np.ptp(v_[:, 0]), np.ptp(v_[:, 1])), z_top - float(v_[:, 2].min())))
    return res_


plain = [d_ for sd in range(12) for d_ in top_dents(cube, 0.4, sd, fs)]
wide, n_top, n_wide = [], [], []
for sd in range(12):
    got = top_dents(quoin, 0.5, sd, fs)
    n_top.append(len(got))
    n_wide.append(sum(1 for d_ in got if d_[0] == 0))
    wide += [d_ for d_ in got if d_[0] == 0]
    plain += [d_ for d_ in got if d_[0] == 1]               # (its plain large ones: the same face, full size)
p_plan = float(np.median([d_[1] for d_ in plain])) if plain else 0.0
p_deep = max([d_[2] for d_ in plain]) if plain else 0.0
ratio = [d_[1] / p_plan for d_ in wide] if p_plan else [0.0]
check(len(plain) > 0 and all(1 <= k_ <= 3 for k_ in n_wide) and all(k_ <= 10 for k_ in n_top)
      and td.WIDE_SCALE[0] * 0.9 <= float(np.median(ratio)) <= td.WIDE_SCALE[1] * 1.07 and max(d_[2] for d_ in wide) <= p_deep * 1.05,
      "layered damage: a 1 x 1.3 slab's top, 12 seeds: %s wide dents, %s dents in all (<= 10); wide plan %.2f-%.2f x a "
      "plain dent's (median %.2f, plain %.3f BU); wide depth max %.3f BU vs plain max %.3f BU"
      % (n_wide, n_top, min(ratio), max(ratio), float(np.median(ratio)), p_plan, max(d_[2] for d_ in wide), p_deep))
# no Dent_S: the small pass takes Dent_L at SMALL_OF_L
got_ = [d_ for sd in range(12) for d_ in top_dents(quoin, 0.5, sd, None) if d_[0] == 2]
check(not got_ or float(np.median([d_[1] for d_ in got_])) < 0.6 * p_plan,
      "layered damage without Dent_S: %d small dents from Dent_L made smaller (median plan %.3f BU vs plain %.3f)"
      % (len(got_), float(np.median([d_[1] for d_ in got_])) if got_ else 0.0, p_plan))
# Auto Detail is worked out once per stone: by Chip itself, island by island, not by the pipeline as well
calls = []
_dt = td.detail_tag
td.detail_tag = lambda *a_, **k_: (calls.append(1), _dt(*a_, **k_))[1]
try:
    s.smart_resolution, s.auto_detail, s.trim_edges_chip_auto = True, True, True
    run("CHIP")
finally:
    td.detail_tag = _dt
check(len(calls) == len(names), "Auto Detail: each stone's resolution worked out once (%d times for %d stones)"
      % (len(calls), len(names)))
# One click (Ashlarize's Chip button, Alex 2026-11-24: "a single button ... on all selected objects and their islands"):
# Chip with Auto Detail whatever Method, Only Cut Edges and Islands say, and none of those settings changed
_auto_was = bool(s.trim_edges_chip_auto)
s.trim_edges_method, s.trim_edges_only_cut, s.process_islands, s.trim_edges_chip_auto = 'ROUND', True, True, False
one = []
for n in names:
    src = bpy.data.objects[n]
    cp = src.copy(); cp.data = src.data.copy(); sc.collection.objects.link(cp); one.append((src, cp))
for o in bpy.context.selected_objects:
    o.select_set(False)
for _src, cp in one:
    cp.select_set(True)
bpy.context.view_layer.objects.active = one[0][1]
calls = []
td.detail_tag = lambda *a_, **k_: (calls.append(1), _dt(*a_, **k_))[1]
try:
    r1 = bpy.ops.quick_infill.trim_edges('EXEC_DEFAULT', one_click=True)
finally:
    td.detail_tag = _dt
lost1 = [100 * (abs(ml_of(a_).volume()) - abs(ml_of(b_).volume())) / abs(ml_of(a_).volume()) for a_, b_ in one]
check('FINISHED' in r1 and all(x > 0.5 for x in lost1) and len(calls) == len(names)
      and (s.trim_edges_method, s.trim_edges_only_cut, s.process_islands, s.trim_edges_chip_auto) == ('ROUND', True, True, False),
      "one click: Chip with Auto Detail on %d stones (%s %% taken, resolution worked out %d times), with Method on Round, "
      "Only Cut Edges and Islands on: all three left as they were" % (len(names), ", ".join("%.2f" % x for x in lost1), len(calls)))
s.trim_edges_only_cut, s.process_islands, s.trim_edges_chip_auto = False, False, _auto_was
s.trim_edges_chip_dents = 0.0
nodent = run("CHIP")
check(sum(nodent) < sum(chip), "Dents 0: the edges only, less taken (%.2f vs %.2f %%)" % (sum(nodent), sum(chip)))
s.trim_edges_chip_dents = 16.0
# the same stones get the same chips each time (the seed comes from the stone's shape)
again = run("CHIP")
# (exact: the stones are chipped on several threads at once; a module setting one changed for a moment changed the
# other's dents, 1 run in 6 differed before trim_dent.flat_regions took it as an argument)
check(all(abs(x - y) < 1e-6 for x, y in zip(chip, again)), "Chip gives the same result twice (%s vs %s)" % (chip, again))
s.trim_edges_chip_amount = 0.0
none = run("CHIP")
check(sum(none) < sum(chip), "Amount 0 (no strokes, the dents only) takes less than the default (%.2f vs %.2f %%)" % (sum(none), sum(chip)))
s.trim_edges_chip_amount = 8.0
s["trim_edges_method"] = 2                      # a file saved with Round (old)
settings_mod = sys.modules[type(s).__module__]
settings_mod._old_round_to_round()
check(s.trim_edges_method == "ROUND", "a file saved with Round (old) opens on Round")
print("RESULT", "FAIL %d" % len(fails) if fails else "ALL PASS")
