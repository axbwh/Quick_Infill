"""-b: the sidebar (tabs on the side, quick access, Alex 2026-12-01) and Fill / Clean.

    blender -b --python tests/sidebar_ui.py

Draws every tab into a recording layout (no window needed) and checks: every button runs an operator
that exists and has a tooltip, every field and switch has a tooltip, every icon is one Blender knows;
the quick-access column holds the eight tools Alex named; the presets and Auto Decimation are on every
tab and Ask Before Jobs only behind the gear on Presets. Then runs Fill on two boxes with a gap (closed) and Clean on a box
beside a thin plate (the plate goes), and the boxes keep their outside. Loads the Quick Infill this
file sits in (its parent folder's package). Nothing is saved."""
import importlib
import os
import sys

import addon_utils
import bpy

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
qi = importlib.import_module(os.path.basename(PKG_DIR))
qi.register()
print("loaded", qi.__file__, flush=True)
sb = importlib.import_module(os.path.basename(PKG_DIR) + ".sidebar")
s = bpy.context.scene.quick_infill_settings
ICONS = set(bpy.types.UILayout.bl_rna.functions["label"].parameters["icon"].enum_items.keys())


class Rec:
    """A stand-in for UILayout: records every operator, prop, popover and icon drawn."""

    def __init__(self, log):
        self.__dict__["log"] = log

    def __setattr__(self, k, v):                # scale_y, active, alignment, ...
        pass

    def _child(self, *a, **k):
        return Rec(self.log)
    row = column = box = split = grid_flow = _child

    def separator(self, *a, **k):
        pass

    def label(self, text="", icon='NONE', **k):
        self.log.append(("label", text, icon))

    def operator(self, idname, text=None, icon='NONE', **k):
        self.log.append(("op", idname, icon, text))
        return Rec(self.log)

    def prop(self, data, attr, text=None, icon='NONE', **k):
        self.log.append(("prop", (data, attr), icon, text))

    def popover(self, panel, text="", icon='NONE', **k):
        self.log.append(("popover", panel, icon, text))


def drawn(tab):
    s.sidebar_tab = tab
    log = []
    sb.QUICKINFILL_PT_sidebar.draw(type("P", (), {"layout": Rec(log)})(), bpy.context)
    return log


def op_tip(idname):
    mod, name = idname.split(".")
    try:
        rna = getattr(getattr(bpy.ops, mod), name).get_rna_type()
    except Exception:
        return None
    return rna.description


def check_tab(tab, s_methods=()):
    log = drawn(tab)
    bad_ops = sorted({e[1] for e in log if e[0] == "op" and not op_tip(e[1])})
    check(not bad_ops, "%s: every button runs an operator with a tooltip %s" % (tab, bad_ops or ""))
    bad_props = []
    for e in log:
        if e[0] != "prop":
            continue
        data, attr = e[1]
        p = data.bl_rna.properties.get(attr)
        if p is None or not p.description:
            bad_props.append(attr)
        elif p.type == 'ENUM' and any(not i.description for i in p.enum_items):
            bad_props.append(attr + " (an item)")
    check(not bad_props, "%s: every field and switch has a tooltip %s" % (tab, bad_props or ""))
    bad_icons = sorted({e[2] for e in log if e[2] not in ICONS})
    check(not bad_icons, "%s: every icon exists %s" % (tab, bad_icons or ""))
    props = {e[1][1] for e in log if e[0] == "prop"}
    ops = [e[1] for e in log if e[0] == "op"]
    check({"shared_voxel_size", "decimate_mode", "decimation_ratio", "smart_resolution"} <= props
          and "quick_infill.offset_preset" in ops, "%s: the presets and Auto Decimation are at the top" % tab)
    check("ask_above_seconds" not in props and "show_job_options" in props and not any(e[0] == "popover" for e in log),
          "%s: Ask Before Jobs is hidden behind the gear on Presets (no pop-up)" % tab)
    return log, ops, props


for tab in ('OFFSET', 'SUPPORT', 'INFILL'):
    s.trim_edges_method = 'CHIP'
    s.undercut_smart = True
    log, ops, props = check_tab(tab)
    if tab == 'OFFSET':
        for m in ('ROUND',):
            s.trim_edges_method = m
            check_tab(tab)
        check(all(o in ops for o in ("quick_infill.grow", "quick_infill.shrink", "quick_infill.remesh",
                                     "quick_infill.grow_shrink", "quick_infill.shrink_grow")),
              "Offset: Grow, Shrink, Remesh, Fill, Clean")
    if tab == 'SUPPORT':
        s.undercut_smart = False
        s.show_remove_scoop = True
        check_tab(tab)
        check("quick_infill.shrink_from_view" in ops, "Support: Shrink from View")
        s.undercut_smart = True
        _sp = {e[1][1] for e in drawn('SUPPORT') if e[0] == "prop"}
        check("undercut_floor" not in _sp, "Support: no Floor (it is Smart Scoop's, in Ashlarize)")
    if tab == 'INFILL':
        check("quick_infill.heal_cavity" in ops and "quick_infill.print_check" in ops
              and "quick_infill.make_manifold" in ops, "Infill: Cavity Infill and Print Check")

side = []
sb.draw_side(Rec(side), s)
quick = [e[1] for e in side if e[0] == "op"]
check(quick == ["quick_infill.voxel_intersect", "quick_infill.voxel_union", "quick_infill.voxel_diff",
                "quick_infill.trim_thin", "quick_infill.trim_edges", "quick_infill.fix_undercuts",
                "quick_infill.fix_undercuts_from_view", "quick_infill.create_outline"],
      "quick access: the eight tools, in order")
check(any(e[0] == "prop" and e[1][1] == "sidebar_tab" for e in side), "the tabs are in the side column")
check([e[1] for e in side if e[0] == "label"] == ["Tabs", "Bool", "Trim", "Scoop", "2D"],
      "side column: headers Tabs, Bool, Trim, Scoop, 2D")
narrow = []
sb.draw_top(Rec(narrow), s, True)
wide = []
sb.draw_top(Rec(wide), s, False)
check(all(e[2] in ICONS for e in narrow) and [e[:2] for e in narrow] == [e[:2] for e in wide],
      "narrow sidebar: the top has the same buttons and fields, re-flowed")
s.show_job_options = True
log = drawn('OFFSET')
props = [e[1][1] for e in log if e[0] == "prop"]
check("ask_above_seconds" in props and props.index("ask_above_seconds") < props.index("show_job_options")
      and props.index("ask_above_seconds") < props.index("shared_voxel_size"),
      "the gear opened: Ask Before Jobs above the Presets")
check(sum(1 for e in log if e[0] == "prop" and e[1][1] == "replace_original") == 2,
      "Replace, Islands, Modifiers are tiles (icon, then name)")
s.show_job_options = False
ops = [e[1] for e in log if e[0] == "op"]
check(ops.index("quick_infill.remesh") == ops.index("quick_infill.shrink") + 2,
      "Offset: Remesh right beside Grow and Shrink")
check(sb.HEADING_ICON["Trim Edges"] == sb.TRIM_EDGES_ICON and ("label", "", sb.TRIM_EDGES_ICON) in log
      and ("label", "Trim Edges", 'NONE') in log, "Trim Edges' heading has the Trim Edges icon")
check([c[1] for c in sb.OFFSET_GRID[1]] == ["Fill", "Clean", "Trim"], "Offset grid: Fill, Clean, Trim (Thin) under Grow, Shrink, Remesh")
bpy.ops.quick_infill.offset_preset(preset_name='COARSE')
from importlib import import_module as _im
_st = _im(os.path.basename(PKG_DIR) + ".settings")
check(abs(s.shared_voxel_size - 0.25) < 1e-6 and abs(s.decimation_ratio - 0.03) < 1e-6 and abs(s.distance - 0.2) < 1e-6
      and _st.get_active_offset_preset(s) == 'COARSE',
      "Coarse preset: voxel 0.25, ratio 0.03, distance 0.2, lit (%.3f, %.3f, %.3f)" % (s.shared_voxel_size,
                                                                                       s.decimation_ratio, s.distance))
bpy.ops.quick_infill.offset_preset(preset_name='LARGE')
check(abs(s.shared_voxel_size - 0.4) < 1e-6 and abs(s.decimation_ratio - 0.3) < 1e-6 and abs(s.distance - 3.0) < 1e-6
      and _st.get_active_offset_preset(s) == 'LARGE', "Large preset: voxel 0.4, ratio 0.3, distance 3, lit")
_ou = _im(os.path.basename(PKG_DIR) + ".offset_utils")
check([_ou.nearest_resolution_tag(v) for v in (0.4, 0.25, 0.2, 0.075)] == ['LARGE', 'COARSE', 'COARSE', 'STONE']
      and _ou.RESOLUTION_TAG_ORDER[:5] == ['STONE', 'DETAIL', 'FINE', 'MINI', 'COARSE'],
      "tags: 0.4 is Large, 0.25 and 0.2 Coarse; the old tag numbers stay")
bpy.ops.quick_infill.offset_preset(preset_name='STONE')
_heads = []
for _tab in ('OFFSET', 'SUPPORT', 'INFILL'):
    _l = drawn(_tab)
    _item = next(i for i in s.bl_rna.properties["sidebar_tab"].enum_items if i.identifier == _tab)
    _want = sb.HEADING_ICON.get(_item.name, _item.icon)
    _heads.append(all(("label", "", i) in _l for i in ((_want,) if isinstance(_want, str) else _want)))
    for _name, _icon in sb.HEADING_ICON.items():
        if ("label", _name, 'NONE') in _l:
            _heads.append(all(("label", "", i) in _l for i in ((_icon,) if isinstance(_icon, str) else _icon)))
    if _tab == 'SUPPORT':
        _ops = [e[1] for e in _l if e[0] == "op"]
        _heads.append(_ops.count("quick_infill.fix_undercuts") == 1)       # (only in the side column)
check(all(_heads), "every heading has its tools' icons (Offset: Trim Edges, Create Outline; Support: Fix Undercuts, "
                   "From View, which are only in the side column) (%d)" % len(_heads))
_missing = [k for k in sb.SETTINGS_WHERE if "Settings: " not in (op_tip(k) or "")]
_side = [q[0] for q in sb.QUICK if not isinstance(q, str)] + [c[0] for line in sb.OFFSET_GRID for c in line]
check(not _missing and all(k in sb.SETTINGS_WHERE for k in _side),
      "every icon's tooltip says where its settings are %s" % (_missing or ""))
check(dict(q for q in sb.QUICK if not isinstance(q, str))["quick_infill.create_outline"] != 'MESH_PLANE', "Create Outline has an outline icon")

# ---- Fill / Clean (Blender units; Quick Infill reads 1 unit as 10 mm) ----
# Fill on two boxes 0.3 apart: one piece, the gap filled, the outside where it was.
# Clean on a box and, beside it, a plate 0.3 thick: the plate is gone, the box keeps its size.
# (Separate boxes: a mesh whose parts overlap crashes meshlib's offset in -b, plain Grow too.)
import bmesh  # noqa: E402
import numpy as np  # noqa: E402


def boxes(name, parts):
    bm = bmesh.new()
    for c, d in parts:
        m = bmesh.ops.create_cube(bm, size=1.0)
        bmesh.ops.scale(bm, vec=d, verts=m["verts"])
        bmesh.ops.translate(bm, vec=c, verts=m["verts"])
    me = bpy.data.meshes.new(name)
    bm.to_mesh(me)
    ob = bpy.data.objects.new(name, me)
    bpy.context.scene.collection.objects.link(ob)
    return ob


def run(op, ob):
    bpy.ops.object.select_all(action='DESELECT')
    ob.select_set(True)
    bpy.context.view_layer.objects.active = ob
    r = getattr(bpy.ops.quick_infill, op)('EXEC_DEFAULT')
    out = bpy.context.active_object
    v = np.array([out.matrix_world @ x.co for x in out.data.vertices]) if out is not ob else np.zeros((0, 3))
    return r, out, v


s.smart_resolution = False
s.shared_voxel_size = 0.1
s.distance = 0.4
s.decimate_mode = 'OFF'
s.replace_original = False
s.process_islands = False
s.ask_above_seconds = 0.0
s.apply_modifiers_on_export = False

ob = boxes("Gap", (((-0.265, 0, 0.25), (0.5, 0.5, 0.5)), ((0.265, 0, 0.25), (0.5, 0.5, 0.5))))   # a 0.3 mm gap at x = 0
r, out, v = run("grow_shrink", ob)
gap = v[(np.abs(v[:, 0]) < 0.02) & (v[:, 2] > 0.05) & (v[:, 2] < 0.45) & (np.abs(v[:, 1]) < 0.2)] if len(v) else v
check('FINISHED' in r and out.name.startswith("Gap_Fill") and len(v) and len(gap) == 0,
      "Fill closes the 0.3 mm gap (%d vertices left in it), %s" % (len(gap), out.name))
check(len(v) and abs(v[:, 0].min() + 0.515) < 0.012 and abs(v[:, 0].max() - 0.515) < 0.012,
      "Fill: the outside stays where it was (x %.3f to %.3f, was -0.515 to 0.515)"
      % (v[:, 0].min(), v[:, 0].max()) if len(v) else "Fill gave nothing")

ob = boxes("Plate", (((0, 0, 0.25), (0.5, 0.5, 0.5)), ((0.5, 0, 0.25), (0.03, 0.4, 0.4))))   # a box and a 0.3 mm plate
r, out, v = run("shrink_grow", ob)
check('FINISHED' in r and out.name.startswith("Plate_Clean") and len(v) and v[:, 0].max() < 0.27,
      "Clean takes the 0.3 mm plate off (x up to %.2f, the plate was at 0.5)" % (v[:, 0].max() if len(v) else 0))
check(len(v) and abs(v[:, 0].min() + 0.25) < 0.012 and abs(v[:, 2].min()) < 0.012 and abs(v[:, 2].max() - 0.5) < 0.012,
      "Clean: the box keeps its size (x from %.3f, z %.3f to %.3f)"
      % (v[:, 0].min(), v[:, 2].min(), v[:, 2].max()) if len(v) else "Clean gave nothing")

# a flat polygon: both run in its plane and give back a polygon about the same size
bpy.ops.object.select_all(action='DESELECT')
bpy.ops.mesh.primitive_plane_add(size=1.0)
pl = bpy.context.active_object
r = bpy.ops.quick_infill.shrink_grow('EXEC_DEFAULT')
out = bpy.context.active_object
v = np.array([out.matrix_world @ x.co for x in out.data.vertices])
check('FINISHED' in r and np.allclose(v[:, 2], 0) and abs(np.ptp(v[:, 0]) - 1.0) < 0.005,
      "a flat polygon: Clean keeps it flat and 1 unit wide (%.3f)" % np.ptp(v[:, 0]))

print("RESULT", "FAIL %d" % len(fails) if fails else "ALL OK", flush=True)
