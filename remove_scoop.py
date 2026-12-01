"""
Remove Scoop: cut the printing support scoop (the 45-60 degree wedge that Fix
Undercuts builds under a stone) off the bottom of each island, flat, so the
stone gets a flat contact face and can be used either way up.

Default cut height (method View, Alex 2026-11-09): look down at the stone at 35 degrees from
its four sides; the scoop hides under the face, and the lowest face each view sees is where the
stone really bears (same outline the stone packer packs with). Method Contact, the older rule:
the cut height uses the same contact-area rule as the SystemHEX stone packer's
flat cuts (stone_pack/core.py, _end_profiles / cut_depth): slice the mesh with
a flat plane at depth d up from the bottom, measure the outline area of the
section and compare it with the stone's full footprint (length x depth of its
smallest bounding rectangle, so it works however the stone is turned). The cut
goes at the lowest d where the section reaches the Contact share (default 90%).

Only faces crossing the cut plane change: every face above it keeps its exact
vertices (no remesh), so the stone's front, sides and damage stay intact. The
new cap faces get the face attribute "sp_cut" (the same name the stone packer
writes on its cut faces), which drives Stone Damage on the cut face only.

Optional follow-ups, in Alex's order: Stone Damage on the cut face (needs the
Stone_Damage node group in the file), then Quick Infill's Trim Edges.
"""

import bmesh
import bpy
import numpy as np
from mathutils import Vector
from bpy.types import Operator

from .tools_operators import selected_meshes
from .blender_meshlib_utils import select_results, link_new_object, STL_EXPORT_SCALE

CUT_ATTR = "sp_cut"
DAMAGE_GROUP = "Stone_Damage"
DAMAGE_CUT_GROUP = "Stone_Damage_Cut"
STEP = 0.01            # BU between trial cut heights
MAX_CUT = 0.5          # BU: never cut more than this off the bottom (stone_pack caps flat cuts at 0.35-0.5)
MAX_CUT_SHARE = 0.45   # ...nor more than this share of the stone's height


# ---------------------------------------------------------------------------
# Geometry
# ---------------------------------------------------------------------------

def _cross(a, b):
    return a[0] * b[1] - a[1] * b[0]


def _hull2d(p):
    """Convex hull (monotone chain) of (n, 2) points."""
    p = np.unique(np.round(p, 6), axis=0)
    if len(p) < 3:
        return p

    def half(pts):
        h = []
        for q in pts:
            while len(h) >= 2 and _cross(h[-1] - h[-2], q - h[-2]) <= 0:
                h.pop()
            h.append(q)
        return h[:-1]
    return np.array(half(p) + half(p[::-1]))


def _hull_area(p):
    h = _hull2d(p)
    if len(h) < 3:
        return 0.0
    x, y = h[:, 0], h[:, 1]
    return 0.5 * abs(float(np.dot(x, np.roll(y, 1)) - np.dot(y, np.roll(x, 1))))


def _footprint_area(xy):
    """Area of the smallest bounding rectangle of the points (= length x depth of
    the stone in its own frame, like the packer's L * D)."""
    h = _hull2d(xy)
    best = None
    for i in range(len(h)):
        e = h[(i + 1) % len(h)] - h[i]
        n = float(np.linalg.norm(e))
        if n < 1e-9:
            continue
        u = e / n
        w = np.array([-u[1], u[0]])
        a = float(np.ptp(h @ u) * np.ptp(h @ w))
        if best is None or a < best:
            best = a
    return best or 0.0


def contact_profile(v, edges):
    """Contact share of a flat cut at each trial height up from the bottom.
    v: (n, 3) world vertices of one island; edges: (m, 2) vertex indices.
    Returns (heights, shares)."""
    z = v[:, 2]
    zmin, H = float(z.min()), float(np.ptp(z))
    full = _footprint_area(v[:, :2])
    if H <= 1e-6 or full <= 1e-9:
        return np.zeros(0), np.zeros(0)
    top = min(MAX_CUT, MAX_CUT_SHARE * H)
    heights = np.arange(STEP * 0.5, top + 1e-9, STEP)
    a, b = v[edges[:, 0]], v[edges[:, 1]]
    shares = []
    for d in heights:
        za, zb = a[:, 2] - (zmin + d), b[:, 2] - (zmin + d)
        m = (za * zb) < 0
        if m.sum() < 3:
            shares.append(0.0)
            continue
        t = (za[m] / (za[m] - zb[m]))[:, None]
        pts = a[m] + t * (b[m] - a[m])
        shares.append(_hull_area(pts[:, :2]) / full)
    return heights, np.array(shares)


def contact_cut_height(v, edges, target):
    """Height above the island's lowest point where a flat cut reaches `target`
    contact share; if it never does (within the cap), where it comes closest."""
    heights, shares = contact_profile(v, edges)
    if not len(heights):
        return 0.0
    hit = np.nonzero(shares >= target)[0]
    i = int(hit[0]) if len(hit) else int(np.argmax(shares))
    return float(heights[i])


VIEW_BAND = 0.3       # BU: a hit counts as that side's face within this depth of the side
VIEW_RES = 0.02       # BU between ray columns


def view_cut_height(v, faces, angle=30.0, share=0.5):
    """Height above the island's lowest point where the scoop ends, seen the way Alex reads it:
    look down at the stone at `angle` degrees from each of its four sides (front, back, left,
    right of its smallest bounding rectangle). The scoop hides under the face, so the lowest
    face each view sees is where the stone really bears. The cut goes at the `share` quantile of
    those bottom points (0.5 = median), so the scoop is gone on every side.
    v: (n, 3) world vertices of one island; faces: list of vertex-index tuples."""
    import math
    from mathutils.bvhtree import BVHTree
    z = v[:, 2]
    zmin = float(z.min())
    H = float(np.ptp(z))
    if H <= 1e-6:
        return 0.0
    h = _hull2d(v[:, :2])
    best = None
    for i in range(len(h)):                               # smallest bounding rectangle axes
        e = h[(i + 1) % len(h)] - h[i]
        n = float(np.linalg.norm(e))
        if n < 1e-9:
            continue
        u = e / n
        w = np.array([-u[1], u[0]])
        a = float(np.ptp(h @ u) * np.ptp(h @ w))
        if best is None or a < best[0]:
            best = (a, u, w)
    if best is None:
        return 0.0
    _a, u, w = best
    bvh = BVHTree.FromPolygons([tuple(x) for x in v], [tuple(int(i) for i in f) for f in faces])
    ang = math.radians(angle)
    lows = []
    for axis, along in ((w, u), (-w, u), (u, w), (-u, w)):
        # view from the side facing -axis, looking along +axis and down
        proj = v[:, :2] @ axis
        start = float(proj.min())
        al = v[:, :2] @ along
        lo, hi = float(al.min()), float(al.max())
        d = Vector((axis[0] * math.cos(ang), axis[1] * math.cos(ang), -math.sin(ang)))
        nz = int(math.ceil(H / VIEW_RES)) + 12
        for t in np.arange(lo + VIEW_RES / 2, hi, VIEW_RES):
            for k in range(nz):
                z0 = zmin + (k + 0.5) * VIEW_RES
                xy = along * t + axis * (start - 2.0 * math.cos(ang))
                o = Vector((xy[0], xy[1], z0 + 2.0 * math.sin(ang)))
                hit, nrm, _i, _d = bvh.ray_cast(o, d, 6.0)
                if hit is None:
                    continue
                if (hit.x * axis[0] + hit.y * axis[1]) - start > VIEW_BAND or nrm.z < -0.5:
                    continue
                lows.append(hit.z - zmin)
                break                    # rays sweep upwards: the first side hit is the lowest seen
    if not lows:
        return 0.0
    cut = float(np.quantile(np.array(lows), share))
    return min(cut, MAX_CUT, MAX_CUT_SHARE * H)


def _rect_axes(xy):
    """Unit axes (u, w) of the smallest bounding rectangle of 2D points."""
    h = _hull2d(xy)
    best = None
    for i in range(len(h)):
        e = h[(i + 1) % len(h)] - h[i]
        n = float(np.linalg.norm(e))
        if n < 1e-9:
            continue
        u = e / n
        w = np.array([-u[1], u[0]])
        a = float(np.ptp(h @ u) * np.ptp(h @ w))
        if best is None or a < best[0]:
            best = (a, u, w)
    return (best[1], best[2]) if best else (np.array([1.0, 0.0]), np.array([0.0, 1.0]))


def fill_scoop_object(obj, angle=30.0, low_share=0.5, smooth=False):
    """Alex 2026-11-09: not a flat cut. Look down at each island from its four sides at `angle`
    (meshlib FixUndercuts.find with the up direction tilted towards that side, the same test
    Fix Undercuts uses); faces none of the four views can see, in the lower `low_share` of the
    stone, are the scoop. They are deleted and the hole is filled smoothly with meshlib's
    fillHoleNicely, the way a 3D-scan defect is repaired. New faces get the sp_cut attribute.
    Replaces obj's mesh (world-space round trip). Returns the number of faces removed."""
    import math
    from .meshlib_utils import get_meshlib, get_mrmeshnumpy
    from .blender_meshlib_utils import blender_to_meshlib, meshlib_to_blender_mesh, swap_mesh_keep_transforms
    mm, _ = get_meshlib()
    mn = get_mrmeshnumpy()
    mesh, face_map = blender_to_meshlib(obj, with_face_map=True)
    V = mn.getNumpyVerts(mesh).astype(np.float64)
    F = mn.getNumpyFaces(mesh.topology).astype(np.int64)
    nf = len(F)
    # islands on the triangle list (union-find on shared vertices)
    parent = np.arange(len(V))

    def find(a):
        while parent[a] != a:
            parent[a] = parent[parent[a]]
            a = parent[a]
        return a
    for a, b, c in F:
        ra, rb, rc = find(a), find(b), find(c)
        parent[rb] = ra
        parent[find(rc)] = ra
    root = np.array([find(a) for a in F[:, 0]])
    ang = math.radians(angle)
    scoop = np.zeros(nf, bool)
    cz = V[F].mean(1)[:, 2]
    for r in np.unique(root):
        fi = np.nonzero(root == r)[0]
        vi = np.unique(F[fi])
        u, w = _rect_axes(V[vi, :2])
        hidden = np.ones(nf, bool)
        for side in (w, -w, u, -u):
            up = mm.Vector3f(float(-side[0] * math.cos(ang)), float(-side[1] * math.cos(ang)), float(math.sin(ang)))
            fp = mm.FixUndercuts.FindParams() if hasattr(mm.FixUndercuts, 'FindParams') else mm.FixUndercuts.FixParams().findParameters
            fp.upDirection = up
            bs = mm.FaceBitSet()
            mm.FixUndercuts.find(mesh, fp, bs)
            und = np.zeros(nf, bool)
            for f in range(nf):
                if bs.test(mm.FaceId(f)):
                    und[f] = True
            hidden &= und
        z0, z1 = V[vi, 2].min(), V[vi, 2].max()
        sel = np.zeros(nf, bool)
        sel[fi] = True
        scoop |= sel & hidden & (cz <= z0 + low_share * (z1 - z0))
    n_del = int(scoop.sum())
    if not n_del:
        return 0
    bs = mm.FaceBitSet()
    bs.resize(nf, False)
    for f in np.nonzero(scoop)[0]:
        bs.set(mm.FaceId(int(f)), True)
    mesh.topology.deleteFaces(bs)
    # fill every hole smoothly
    edges = np.linalg.norm(V[F[:, 0]] - V[F[:, 1]], axis=1)
    st = mm.FillHoleNicelySettings()
    st.smoothCurvature = bool(smooth)
    try:
        st.subdivideSettings.maxEdgeLen = float(np.median(edges))
    except Exception:
        pass
    patch = []
    for e in mesh.topology.findHoleRepresentiveEdges():
        try:
            pf = mm.fillHoleNicely(mesh, e, st)
            patch.append(pf)
        except Exception as ex:
            print("Remove Scoop fill", ex)
    valid = mesh.topology.getValidFaces()
    tags = []
    for f in range(mesh.topology.faceSize()):
        fid = mm.FaceId(f)
        if valid.test(fid):
            tags.append(any(pf.size() > f and pf.test(fid) for pf in patch))
    me = meshlib_to_blender_mesh(mesh, obj.name)
    if len(me.polygons) == len(tags):
        at = me.attributes.new(CUT_ATTR, 'BOOLEAN', 'FACE')
        at.data.foreach_set('value', np.array(tags, bool))
    old = swap_mesh_keep_transforms(obj, me)
    if old.users == 0:
        bpy.data.meshes.remove(old)
    return n_del


def _islands(bm):
    """Vertex lists of each connected part."""
    bm.verts.index_update()
    seen = np.zeros(len(bm.verts), bool)
    out = []
    for start in bm.verts:
        if seen[start.index]:
            continue
        stack, part = [start], []
        seen[start.index] = True
        while stack:
            vv = stack.pop()
            part.append(vv)
            for e in vv.link_edges:
                o = e.other_vert(vv)
                if not seen[o.index]:
                    seen[o.index] = True
                    stack.append(o)
        out.append(part)
    return out


def remove_scoop_bmesh(bm, matrix_world, target=0.9, offset=0.0, method='VIEW', angle=30.0, share=0.5):
    """Cut the scoop off every island of bm (local coordinates) in place and tag
    the cap faces with the boolean face attribute CUT_ATTR.
    target: contact share 0.5-1.0. offset: world units added to the cut height.
    Returns the number of islands cut."""
    mw = np.array(matrix_world)
    inv = matrix_world.inverted()
    n_local = (inv.to_3x3().inverted().transposed() @ Vector((0.0, 0.0, 1.0))).normalized()
    layer = bm.faces.layers.bool.get(CUT_ATTR) or bm.faces.layers.bool.new(CUT_ATTR)
    cut = 0
    for part in _islands(bm):
        idx = {vv: i for i, vv in enumerate(part)}
        co = np.array([vv.co[:] for vv in part])
        wv = co @ mw[:3, :3].T + mw[:3, 3]
        edges = np.array([(idx[e.verts[0]], idx[e.verts[1]])
                          for e in {e for vv in part for e in vv.link_edges}], dtype=np.int64)
        if len(edges) < 3:
            continue
        if method == 'VIEW':
            fl = [tuple(idx[x] for x in f.verts) for f in {f for vv in part for f in vv.link_faces}]
            h = view_cut_height(wv, fl, angle, share) + offset
        else:
            h = contact_cut_height(wv, edges, target) + offset
        zmin, zmax = float(wv[:, 2].min()), float(wv[:, 2].max())
        if h <= 0.0 or zmin + h >= zmax:
            continue
        p = inv @ Vector((0.0, 0.0, zmin + h))
        geom = list(part) + list({e for vv in part for e in vv.link_edges}) + \
            list({f for vv in part for f in vv.link_faces})
        res = bmesh.ops.bisect_plane(bm, geom=geom, plane_co=p, plane_no=n_local, clear_inner=True, dist=1e-6)
        cut_edges = [e for e in res['geom_cut'] if isinstance(e, bmesh.types.BMEdge) and e.is_valid and e.is_boundary]
        if cut_edges:
            filled = bmesh.ops.holes_fill(bm, edges=cut_edges, sides=0)
            faces = filled['faces']
            if faces:
                tri = bmesh.ops.triangulate(bm, faces=faces, quad_method='BEAUTY', ngon_method='BEAUTY')
                for f in tri['faces']:
                    f[layer] = True
        cut += 1
    bm.normal_update()
    return cut


# ---------------------------------------------------------------------------
# Stone Damage on the cut face
# ---------------------------------------------------------------------------

def damage_cut_group():
    """A copy of the file's Stone_Damage node group whose dents go only on faces
    tagged sp_cut (the original picks every face not facing down). None if the
    file has no Stone_Damage group."""
    ng = bpy.data.node_groups.get(DAMAGE_CUT_GROUP)
    if ng is not None:
        return ng
    src = bpy.data.node_groups.get(DAMAGE_GROUP)
    if src is None:
        return None
    ng = src.copy()
    ng.name = DAMAGE_CUT_GROUP
    attr = ng.nodes.new('GeometryNodeInputNamedAttribute')
    attr.data_type = 'BOOLEAN'
    attr.inputs['Name'].default_value = CUT_ATTR
    hooked = 0
    for n in ng.nodes:
        if n.bl_idname == 'GeometryNodeGroup' and n.node_tree and 'Scatter' in n.node_tree.name and 'Selection' in n.inputs:
            ng.links.new(attr.outputs['Attribute'], n.inputs['Selection'])
            hooked += 1
    if not hooked:
        bpy.data.node_groups.remove(ng)
        return None
    return ng


def apply_damage_cut(obj, depsgraph):
    """Run Stone_Damage_Cut on obj and bake the result into its mesh."""
    ng = damage_cut_group()
    if ng is None:
        return False
    mod = obj.modifiers.new("SP_DamageCut", 'NODES')
    mod.node_group = ng
    # keep it at the top of the stack so it runs on the cut mesh only
    while obj.modifiers.find(mod.name) > 0:
        obj.modifiers.move(obj.modifiers.find(mod.name), obj.modifiers.find(mod.name) - 1)
    others = [(m, m.show_viewport) for m in obj.modifiers if m != mod]
    for m, _ in others:
        m.show_viewport = False
    depsgraph.update()
    new = bpy.data.meshes.new_from_object(obj.evaluated_get(depsgraph), preserve_all_data_layers=True, depsgraph=depsgraph)
    obj.modifiers.remove(mod)
    for m, vis in others:
        m.show_viewport = vis
    old = obj.data
    for mat in old.materials:
        new.materials.append(mat)
    new.name = old.name
    obj.data = new
    if old.users == 0:
        bpy.data.meshes.remove(old)
    return True


# ---------------------------------------------------------------------------
# Operator
# ---------------------------------------------------------------------------

def remove_scoop_objects(context, objs, s):
    """Cut + optional damage on objs. Returns (result objects, islands cut, damaged?)."""
    offset = float(s.scoop_offset) / STL_EXPORT_SCALE      # mm -> Blender units
    target = float(s.scoop_contact) / 100.0
    results, islands = [], 0
    for obj in objs:
        src = obj.data
        if s.replace_original:
            if src.users > 1:
                obj.data = src.copy()
            target_obj, me = obj, obj.data
        else:
            me = src.copy()
            me.name = obj.name + "_NoScoop"
            target_obj = link_new_object(obj.name + "_NoScoop", me, list(obj.users_collection) or [context.scene.collection])
            target_obj.matrix_world = obj.matrix_world.copy()
        if s.scoop_method == 'FILL':
            # View Angle is in support-angle terms (90 = straight at the side): tilt down from it
            islands += 1 if fill_scoop_object(target_obj, 90.0 - float(s.scoop_angle)) else 0
            results.append(target_obj)
            continue
        bm = bmesh.new()
        bm.from_mesh(me)
        islands += remove_scoop_bmesh(bm, obj.matrix_world, target, offset, s.scoop_method,
                                      90.0 - float(s.scoop_angle), float(s.scoop_share) / 100.0)
        bm.to_mesh(me)
        bm.free()
        me.update()
        results.append(target_obj)
    damaged = False
    if s.scoop_damage:
        dg = context.evaluated_depsgraph_get()
        damaged = all(apply_damage_cut(o, dg) for o in results) if results else False
    return results, islands, damaged


class QUICKINFILL_OT_remove_scoop(Operator):
    bl_idname = "quick_infill.remove_scoop"
    bl_label = "Remove Scoop"
    bl_description = ("Take the scoop off the bottom of each selected stone.\n"
                      "Filled in, or cut off flat where the scoop ends (see Method), with every face above it "
                      "left untouched. Damage Cut and Trim Edges (always Round) then finish the new face")
    bl_options = {'REGISTER', 'UNDO'}

    def execute(self, context):
        s = context.scene.quick_infill_settings
        objs = selected_meshes(context)
        if not objs:
            self.report({'ERROR'}, "No mesh selected.")
            return {'CANCELLED'}
        if context.mode != 'OBJECT':
            bpy.ops.object.mode_set(mode='OBJECT')
        results, islands, damaged = remove_scoop_objects(context, objs, s)
        select_results(results)
        if islands == 0:
            self.report({'WARNING'}, "No scoop found on the selected mesh(es).")
            return {'FINISHED'}
        msg = f"Removed {islands} scoop(s) from {len(results)} object(s)"
        if s.scoop_damage and not damaged:
            self.report({'WARNING'}, "Stone Damage skipped: this file has no 'Stone_Damage' node group")
        if s.scoop_trim:
            # always Round, never Flat Chip (Alex 2026-11-17: "It should use round always");
            # the Trim Edges button keeps whichever method is picked
            keep = s.trim_edges_method
            s.trim_edges_method = 'ROUND'
            try:
                r = bpy.ops.quick_infill.trim_edges('EXEC_DEFAULT')
            finally:
                s.trim_edges_method = keep
            msg += ", Trim Edges " + ("done" if 'FINISHED' in r else "failed")
        self.report({'INFO'}, msg)
        return {'FINISHED'}


def draw_remove_scoop(col, s):
    col.separator()
    col.prop(s, "show_remove_scoop", text="Remove Scoop", emboss=False,
             icon='DOWNARROW_HLT' if s.show_remove_scoop else 'RIGHTARROW')
    if not s.show_remove_scoop:
        return
    draw_remove_scoop_settings(col, s)
    col.operator("quick_infill.remove_scoop", text="Remove Scoop", icon='MOD_BOOLEAN')


def draw_remove_scoop_settings(col, s):
    """Remove Scoop's settings alone (the sidebar draws its button as a tile beside Shrink from View)."""
    col.row(align=True).prop(s, "scoop_method", expand=True)
    if s.scoop_method == 'FILL':
        col.prop(s, "scoop_angle", text="View Angle")
    elif s.scoop_method == 'VIEW':
        col.prop(s, "scoop_angle", text="View Angle")
        col.prop(s, "scoop_share", text="Bottom Line", slider=True)
    else:
        col.prop(s, "scoop_contact", text="Contact", slider=True)
    col.prop(s, "scoop_offset", text="Offset (mm)")
    row = col.row(align=True)
    row.prop(s, "scoop_damage", text="Damage Cut", toggle=True)
    row.prop(s, "scoop_trim", text="Trim Edges", toggle=True)


classes = (QUICKINFILL_OT_remove_scoop,)


def register():
    for cls in classes:
        bpy.utils.register_class(cls)


def unregister():
    for cls in reversed(classes):
        bpy.utils.unregister_class(cls)
