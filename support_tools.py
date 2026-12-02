"""
Support tools for Quick Infill: Fix Undercuts (world or view directions),
Shrink from View, and the voxel booleans (Intersect / Union / Diff).
"""

import math

import bpy
import mathutils
import numpy as np
from bpy.types import Operator
from bpy.props import FloatProperty

from .meshlib_utils import get_meshlib, get_mrmeshnumpy, progress_callback, check_cancelled, reraise_if_cancelled
from .offset_utils import ANGLE_PRESETS, AUTO_DETAIL, auto_decimate, face_count, check_voxel_grid, check_voxel_band, mesh_size, CPU_GRID_BUDGET
from .blender_meshlib_utils import (
    process_objects, estimate_seconds, ToolCost, blender_to_meshlib, meshlib_to_blender_mesh, select_results, swap_mesh_keep_transforms,
    link_new_object, free_unused_meshes, remove_objects,
)
from .tools_operators import selected_meshes, report_process, pipeline_spec
from .job_runner import ModalJobMixin
from .settings import (get_active_angle_preset, smart_angle, stringing_status, get_active_stringing_preset,
                       STRINGING_PRESETS, SMART_LIP_60)

DIAG = 0.7071067811865476  # sqrt(2)/2
# Several directions at a positive angle are fixed on one voxel grid. False = the
# old route (meshlib FixUndercuts per direction + voxel intersections).
FAST_UNDERCUTS = True
Z_UP = (0, 0, 1)


# ---------------------------------------------------------------------------
# Directions
# ---------------------------------------------------------------------------

def get_selected_directions(s) -> list:
    """Enabled direction tuples. (0, 0, 1) is the special straight-on 'Z' entry."""
    table = (
        (s.dir_z, Z_UP),
        (s.dir_x_pos, (1, 0, 0)), (s.dir_x_neg, (-1, 0, 0)),
        (s.dir_y_pos, (0, 1, 0)), (s.dir_y_neg, (0, -1, 0)),
        (s.dir_xpos_ypos, (DIAG, DIAG, 0)), (s.dir_xpos_yneg, (DIAG, -DIAG, 0)),
        (s.dir_xneg_ypos, (-DIAG, DIAG, 0)), (s.dir_xneg_yneg, (-DIAG, -DIAG, 0)),
    )
    return [d for on, d in table if on]


def world_up_vector(direction, angle_degrees):
    """Tilt from world Z toward a horizontal direction. Z_UP = pure Z."""
    if direction == Z_UP:
        return (0.0, 0.0, 1.0)
    a = math.radians(angle_degrees)
    return (direction[0] * math.sin(a), direction[1] * math.sin(a), math.cos(a))


def view_up_vector_fn(view_rotation):
    """Up-vector function for screen-space directions (x = right, y = up, Z_UP = toward the viewer)."""
    forward = (view_rotation @ mathutils.Vector((0, 0, 1))).normalized()
    right = view_rotation @ mathutils.Vector((1, 0, 0))
    up = view_rotation @ mathutils.Vector((0, 1, 0))

    def fn(direction, angle_degrees):
        if direction == Z_UP:
            return tuple(forward)
        tilt = (right * direction[0] + up * direction[1]).normalized()
        a = math.radians(angle_degrees)
        return tuple((forward * math.cos(a) + tilt * math.sin(a)).normalized())
    return fn


def _vec3(t):
    mm, _ = get_meshlib()
    return mm.Vector3f(float(t[0]), float(t[1]), float(t[2]))


# Kept for callers of the old helpers
def compute_up_vector(horizontal_axis, angle_degrees):
    return _vec3(world_up_vector(tuple(horizontal_axis), angle_degrees))


def compute_view_space_up_vector(screen_direction, view_rotation, angle_degrees):
    return _vec3(view_up_vector_fn(view_rotation)(tuple(screen_direction), angle_degrees))


# ---------------------------------------------------------------------------
# meshlib operations
# ---------------------------------------------------------------------------

def shrink_top_faces_along_normals(mesh, up_vector, shrink_amount, angle_threshold=30.0):
    """Move vertices of up-facing faces inward along their normals, but only where
    the vertex normal is within angle_threshold of up_vector. Vectorised."""
    mm, _ = get_meshlib()
    mn = get_mrmeshnumpy()
    up = np.array([up_vector.x, up_vector.y, up_vector.z], dtype=np.float64)

    params = mm.FixUndercuts.FixParams()
    params.findParameters.upDirection = mm.Vector3f(-up[0], -up[1], -up[2])
    top_faces = mm.FaceBitSet()
    mm.FixUndercuts.find(mesh, params.findParameters, top_faces)
    if top_faces.count() == 0:
        return mesh

    verts = mn.getNumpyVerts(mesh)
    normals = mn.toNumpyArray(mm.computePerVertNormals(mesh))
    top = mn.getNumpyBitSet(mm.getIncidentVerts(mesh.topology, top_faces))
    top = np.pad(top, (0, max(0, len(verts) - top.size)))[:len(verts)]
    move = top & (normals @ up >= math.cos(math.radians(angle_threshold)))
    if not move.any():
        return mesh
    verts = verts.copy()
    verts[move] -= normals[move] * float(shrink_amount)
    faces = mn.getNumpyFaces(mesh.topology)
    return mn.meshFromFacesVerts(faces.astype(np.int32), verts.astype(np.float32), duplicateNonManifoldVertices=False)


def fix_undercuts_for_direction(mesh, up_vector, voxel_size, shrink_amount=0.0, shrink_angle=30.0):
    """Fix undercuts for one direction (in place). Returns (mesh, undercut_count)."""
    mm, _ = get_meshlib()
    params = mm.FixUndercuts.FixParams()
    params.findParameters.upDirection = up_vector
    params.voxelSize = voxel_size
    cb = progress_callback()
    if cb is not None:
        params.cb = cb
    check_cancelled()
    undercuts = mm.FaceBitSet()
    mm.FixUndercuts.find(mesh, params.findParameters, undercuts)
    count = undercuts.count()
    if count > 0:
        check_voxel_grid(mesh_size(mesh), voxel_size, budget=CPU_GRID_BUDGET)   # (fix fills an OpenVDB grid; find does not)
        try:
            mm.FixUndercuts.fix(mesh, params)
        except Exception as e:
            reraise_if_cancelled(e)
            raise
        check_cancelled()
    if shrink_amount > 0:
        mesh = shrink_top_faces_along_normals(mesh, up_vector, shrink_amount, shrink_angle)
    return mesh, count


def intersect_meshes(mesh_a, mesh_b, voxel_size):
    mm, _ = get_meshlib()
    check_voxel_band((mesh_a, mesh_b), voxel_size)
    return mm.voxelBooleanIntersect(mesh_a, mesh_b, voxel_size)


def union_meshes(mesh_a, mesh_b, voxel_size):
    mm, _ = get_meshlib()
    check_voxel_band((mesh_a, mesh_b), voxel_size)
    return mm.voxelBooleanUnite(mesh_a, mesh_b, voxel_size)


def diff_meshes(mesh_a, mesh_b, voxel_size):
    mm, _ = get_meshlib()
    check_voxel_band((mesh_a, mesh_b), voxel_size)
    return mm.voxelBooleanSubtract(mesh_a, mesh_b, voxel_size)


def fix_undercuts_multi(mesh, directions, angle, voxel_size, shrink_amount, shrink_angle, up_fn=world_up_vector,
                        floor_z=None):
    """Fix undercuts from every direction and combine the results.

    Positive angle: per-direction results are voxel-intersected. Negative angle:
    they are voxel-unioned and the straight-on Z direction is applied to the
    merged result afterwards. Returns (mesh, total_undercuts).
    floor_z: a floor (mm) the fill goes down to and stops at, on the one-grid route
    (undercut_volume.floor_in_reach); None: no floor.
    """
    mm, _ = get_meshlib()
    abs_angle = abs(float(angle))
    union_mode = float(angle) < 0.0

    if abs_angle == 0 or directions == [Z_UP]:
        return fix_undercuts_for_direction(mesh, _vec3(up_fn(Z_UP, 0.0)), voxel_size, shrink_amount, shrink_angle)

    if FAST_UNDERCUTS and not union_mode and len(directions) > 1:
        # All directions on one voxel grid (see undercut_volume.py): 5 to 50 times
        # faster than fixing each direction with meshlib and voxel-intersecting the meshes.
        from .undercut_volume import fix_undercuts_mesh
        ups = [up_fn(d, abs_angle) for d in directions]
        return fix_undercuts_mesh(mesh, ups, voxel_size, shrink_amount, shrink_angle, floor_z=floor_z), len(directions)

    apply_z_after = union_mode and Z_UP in directions
    process_dirs = [d for d in directions if d != Z_UP] if apply_z_after else list(directions)

    # Directions run one after another and are combined in order. Running them in
    # parallel was measured to give no speed-up (meshlib already uses every core
    # inside each fix), and a tree-shaped combine changed results by up to 0.5%.
    total = 0
    combine = union_meshes if union_mode else intersect_meshes
    result = None
    for direction in process_dirs:
        m, c = fix_undercuts_for_direction(mm.copyMesh(mesh), _vec3(up_fn(direction, abs_angle)), voxel_size,
                                           shrink_amount, shrink_angle)
        total += c
        check_cancelled()
        result = m if result is None else combine(result, m, voxel_size)

    if apply_z_after:
        result, c = fix_undercuts_for_direction(result, _vec3(up_fn(Z_UP, 0.0)), voxel_size, shrink_amount, shrink_angle)
        total += c
    return result, total


# Kept for callers of the old names
def fix_undercuts_single_mesh(mesh, directions, angle, voxel_size, shrink_amount, shrink_angle):
    return fix_undercuts_multi(mesh, directions, angle, voxel_size, shrink_amount, shrink_angle)


def fix_undercuts_from_view_single_mesh(mesh, directions, angle, voxel_size, shrink_amount, shrink_angle, view_rotation):
    return fix_undercuts_multi(mesh, directions, angle, voxel_size, shrink_amount, shrink_angle, view_up_vector_fn(view_rotation))


# ---------------------------------------------------------------------------
# Operators
# ---------------------------------------------------------------------------

def _view_rotation(context):
    rv3d = getattr(context, "region_data", None)
    if rv3d is not None and hasattr(rv3d, "view_rotation"):
        return rv3d.view_rotation.copy()
    for area in (context.screen.areas if context.screen else []):
        if area.type == 'VIEW_3D':
            return area.spaces.active.region_3d.view_rotation.copy()
    return None


class _Together:
    """The meshes of one Fix Undercuts run, for a scoop that rests on the other objects: a copy of
    each (the work on one object reads the others while they are being worked on themselves)."""

    def __init__(self):
        self.srcs, self.copies = [], []                  # the pipeline's own meshes, and their copies
        self.los = self.his = np.zeros((0, 3))           # the boxes of the copies

    def load(self, run):
        mm, _ = get_meshlib()
        los, his = [], []
        for job in run.jobs:
            copy = mm.copyMesh(job.src)
            box = copy.computeBoundingBox()
            self.srcs.append(job.src)
            self.copies.append(copy)
            los.append((box.min.x, box.min.y, box.min.z))
            his.append((box.max.x, box.max.y, box.max.z))
        self.los, self.his = np.array(los, dtype=np.float64).reshape(-1, 3), np.array(his, dtype=np.float64).reshape(-1, 3)

    def others(self, mesh):
        """The other objects as (meshes, box lows, box highs), or None when `mesh` is not one of the run's own."""
        i = next((k for k, src in enumerate(self.srcs) if src is mesh), None)
        if i is None:
            return None
        keep = np.arange(len(self.srcs)) != i
        return [m for k, m in enumerate(self.copies) if k != i], self.los[keep], self.his[keep]


def undercut_floor_z(s, objs):
    """The floor (mm, meshlib space) Smart scoops go down to, or None (Alex 2026-11-17: "treat the
    ground floor or ... an arbitrary plane in Z, such as the bottom of a blank, as ... a floor"):
    Ground = Z 0 (or the lowest point of the selected objects if they go below it), Height = Floor Height."""
    from .blender_meshlib_utils import STL_EXPORT_SCALE
    mode = getattr(s, "undercut_floor", 'NONE')
    if mode == 'HEIGHT':
        return float(s.undercut_floor_z) * STL_EXPORT_SCALE
    if mode == 'GROUND' and objs:
        from mathutils import Vector
        low = min(min((o.matrix_world @ Vector(c)).z for c in o.bound_box) for o in objs)
        return min(0.0, low) * STL_EXPORT_SCALE        # the world floor, or lower if the objects go below it
    return None


def smart_scoop(s, view=False):
    """(on, angle, rest) of the Smart setting: on, the angle its Stringing stands for, and whether
    the scoops of several objects rest on each other (not from a view: that is not how it prints)."""
    on = bool(getattr(s, "undercut_smart", False))
    if not on:
        return False, float(s.undercut_angle), False
    return True, smart_angle(s.undercut_stringing), not view


def _fix_undercuts_spec(op, context, view_rotation=None):
    s = context.scene.quick_infill_settings
    objs = selected_meshes(context)
    if not objs:
        op.report({'ERROR'}, "No mesh selected.")
        return None
    directions = get_selected_directions(s) or [Z_UP]
    shrink_amount = float(s.shrink_amount) if s.auto_shrink else 0.0
    shrink_angle = float(s.shrink_angle_threshold)
    smart, angle, rest = smart_scoop(s, view=view_rotation is not None)
    up_fn = view_up_vector_fn(view_rotation) if view_rotation is not None else world_up_vector
    counts = []
    # Smart with several objects: each scoop stops at the others and joins them. That needs the
    # fill on one grid (several directions), and each object worked whole, not island by island
    together = _Together() if rest and len(objs) > 1 and len(directions) > 1 and FAST_UNDERCUTS else None
    # No floor in Quick Infill's own Fix Undercuts (Alex 2026-12-01: "just always be none"): the Floor is
    # Ashlarize's Smart Scoop's setting, in that tool's bar
    floor_z = None

    def operation(mesh, res):
        others = together.others(mesh) if together is not None else None
        if others is not None and others[0]:
            from .undercut_volume import fix_undercuts_resting
            ups = [up_fn(d, angle) for d in directions]
            counts.append(len(directions))
            return fix_undercuts_resting(mesh, others, ups, res, shrink_amount, shrink_angle, floor_z=floor_z)
        m, c = fix_undercuts_multi(mesh, directions, angle, res, shrink_amount, shrink_angle, up_fn,
                                   floor_z=floor_z if smart else None)
        counts.append(c)
        return m

    def finish(pr):
        where = "view direction(s)" if view_rotation is not None else "direction(s)"
        if pr.results:
            if sum(counts) == 0:
                op.report({'INFO'}, f"No undercuts found on {len(pr.results)} mesh(es).")
            else:
                how = (f", Smart: {s.undercut_stringing:.2f} mm per layer, {stringing_status(s.undercut_stringing)}"
                       if smart else "")
                if together is not None:
                    how += ", each scoop resting on the objects around it"
                op.report({'INFO'}, f"Fixed undercuts on {len(pr.results)} object(s) from {len(directions)} {where}{how}")
        if pr.collapsed:
            op.report({'WARNING'}, f"Fix Undercuts: {len(pr.collapsed)} object(s) produced no geometry and were left unchanged")
        if pr.errors:
            op.report({'ERROR'}, f"Fix Undercuts failed on {len(pr.errors)} object(s): {pr.error_summary()}")
        select_results([r[0] for r in pr.results])
        return {'FINISHED'} if pr.results else {'CANCELLED'}

    if together is not None:
        return pipeline_spec(objs, operation, "_NoUndercuts", s, finish, on_prepared=together.load, islands=False)
    return pipeline_spec(objs, operation, "_NoUndercuts", s, finish)


def _fix_undercuts_estimate(context):
    s = context.scene.quick_infill_settings
    dirs = get_selected_directions(s) or [Z_UP]
    n = 1 if (abs(smart_scoop(s)[1]) == 0 or dirs == [Z_UP]) else len(dirs)
    # scale 1.7: held-out check (13 runs) came out at 0.45-0.86x without it, median 0.58x
    cost = ToolCost(offsets=0, decimates=1, booleans=max(0, n - 1), undercut_dirs=n, scale=1.7)
    return estimate_seconds(selected_meshes(context), float(s.shared_voxel_size), cost=cost,
                            decimate=s.decimate_mode != "OFF", islands=s.process_islands,
                            apply_modifiers=s.apply_modifiers_on_export, smart=s.smart_resolution)


class QUICKINFILL_OT_fix_undercuts(ModalJobMixin, Operator):
    bl_idname = "quick_infill.fix_undercuts"
    bl_label = "Fix Undercuts"
    bl_description = ("Fill the undercuts of the selected meshes, so they print without supports.\n"
                      "Seen from every lit direction, tilted by Angle. Each object is worked on its own.\n"
                      "With Smart the tilt comes from Stringing, and with several objects selected each scoop "
                      "stops at the objects around it and joins them, so it rests on the object below")
    bl_options = {'REGISTER', 'UNDO'}

    def job_estimate(self, context):
        return _fix_undercuts_estimate(context)

    def job_setup(self, context):
        return _fix_undercuts_spec(self, context)


class QUICKINFILL_OT_fix_undercuts_from_view(ModalJobMixin, Operator):
    bl_idname = "quick_infill.fix_undercuts_from_view"
    bl_label = "From View"
    bl_description = ("Fill the undercuts of the selected meshes as seen from the current view.\n"
                      "The lit directions are taken across the screen, tilted by Angle (with Smart: by what "
                      "Stringing stands for). Each object is worked on its own")
    bl_options = {'REGISTER', 'UNDO'}

    def job_estimate(self, context):
        return _fix_undercuts_estimate(context)

    def job_setup(self, context):
        rot = _view_rotation(context)
        if rot is None:
            self.report({'ERROR'}, "No 3D viewport found.")
            return None
        return _fix_undercuts_spec(self, context, rot)

class QUICKINFILL_OT_shrink_from_view(Operator):
    """Shrink top-facing faces based on the current viewport direction"""
    bl_idname = "quick_infill.shrink_from_view"
    bl_label = "Shrink from View"
    bl_description = "Shrink top-facing faces on selected mesh(es) based on viewport direction. With multiple selections, processes each object individually"
    bl_options = {'REGISTER', 'UNDO'}

    def execute(self, context):
        s = context.scene.quick_infill_settings
        objs = selected_meshes(context)
        if not objs:
            self.report({'ERROR'}, "No mesh selected.")
            return {'CANCELLED'}
        rot = _view_rotation(context)
        if rot is None:
            self.report({'ERROR'}, "No 3D viewport found.")
            return {'CANCELLED'}
        try:
            up = _vec3((rot @ mathutils.Vector((0, 0, 1))).normalized())
            amount, angle = float(s.shrink_amount), float(s.shrink_angle_threshold)
            pr = process_objects(objs, lambda mesh, res: shrink_top_faces_along_normals(mesh, up, amount, angle),
                                 "_Shrunk", resolution=None, auto_decimate=False,
                                 replace_original=s.replace_original, settings=s, smart=False)
        except Exception as e:
            self.report({'ERROR'}, f"Shrink from View failed: {e}")
            import traceback
            traceback.print_exc()
            return {'CANCELLED'}
        select_results([r[0] for r in pr.results])
        report_process(self, pr, "Updated" if s.replace_original else "Created", "Shrink from View")
        return {'FINISHED'} if pr.results else {'CANCELLED'}


def _voxel_boolean_combine(op, context, combine_fn, op_label, suffix):
    """Combine every other selected mesh into the active one, one at a time."""
    s = context.scene.quick_infill_settings
    voxel_size = float(s.shared_voxel_size)
    meshes = selected_meshes(context)
    if len(meshes) < 2:
        op.report({'ERROR'}, f"Select at least 2 mesh objects to {op_label.lower()}.")
        return {'CANCELLED'}
    active = context.active_object if context.active_object in meshes else meshes[0]
    others = [o for o in meshes if o != active]

    result = blender_to_meshlib(active, s.apply_modifiers_on_export)
    initial_faces = face_count(result)
    for obj in others:
        other = blender_to_meshlib(obj, s.apply_modifiers_on_export)
        initial_faces += face_count(other)
        result = combine_fn(result, other, voxel_size)

    if face_count(result) == 0:
        op.report({'ERROR'}, f"{op_label} resulted in an empty mesh. Objects may not overlap.")
        return {'CANCELLED'}
    if s.decimate_mode != "OFF":
        mode = AUTO_DETAIL if (s.smart_resolution and getattr(s, "auto_detail", False)) else s.decimate_mode
        result = auto_decimate(result, initial_faces, voxel_size, mode, s.decimation_ratio)

    new_mesh = meshlib_to_blender_mesh(result, active.name + suffix)
    if s.replace_original:
        old = swap_mesh_keep_transforms(active, new_mesh)
        remove_objects(others)
        free_unused_meshes([old])
        result_obj = active
    else:
        result_obj = link_new_object(active.name + suffix, new_mesh, list(active.users_collection) or [context.scene.collection])
    select_results([result_obj])
    op.report({'INFO'}, f"{op_label} completed on {len(meshes)} objects. Result: '{result_obj.name}'")
    return {'FINISHED'}


class _VoxelBoolBase:
    bl_options = {'REGISTER', 'UNDO'}

    @classmethod
    def poll(cls, context):
        return sum(1 for o in context.selected_objects if o.type == 'MESH') >= 2

    def execute(self, context):
        try:
            return _voxel_boolean_combine(self, context, self.combine, self.bl_label, self.suffix)
        except Exception as e:
            self.report({'ERROR'}, f"{self.bl_label} failed: {e}")
            import traceback
            traceback.print_exc()
            return {'CANCELLED'}


class QUICKINFILL_OT_voxel_intersect(_VoxelBoolBase, Operator):
    """Keep only where the selected meshes overlap.\nA voxel boolean at the voxel size: the result goes to the active object"""
    bl_idname = "quick_infill.voxel_intersect"
    bl_label = "Voxel Intersect"
    suffix = "_Intersect"
    combine = staticmethod(intersect_meshes)


class QUICKINFILL_OT_voxel_union(_VoxelBoolBase, Operator):
    """Join the selected meshes into one.\nA voxel boolean at the voxel size: the result goes to the active object"""
    bl_idname = "quick_infill.voxel_union"
    bl_label = "Voxel Union"
    suffix = "_Union"
    combine = staticmethod(union_meshes)


class QUICKINFILL_OT_voxel_diff(_VoxelBoolBase, Operator):
    """Cut the other selected meshes out of the active one.\nA voxel boolean at the voxel size, one mesh at a time"""
    bl_idname = "quick_infill.voxel_diff"
    bl_label = "Voxel Diff"
    suffix = "_Diff"
    combine = staticmethod(diff_meshes)


class QUICKINFILL_OT_support_angle_preset(Operator):
    bl_idname = "quick_infill.support_angle_preset"
    bl_label = "Angle Preset"
    bl_description = "Set the support undercut angle"

    angle: FloatProperty(name="Angle", default=60.0)

    @classmethod
    def description(cls, context, properties):
        return f"Set the Angle to {properties.angle:g} degrees"

    def execute(self, context):
        context.scene.quick_infill_settings.undercut_angle = self.angle
        return {'FINISHED'}


class QUICKINFILL_OT_stringing_preset(Operator):
    bl_idname = "quick_infill.stringing_preset"
    bl_label = "Stringing Preset"
    bl_description = "Set Stringing, in mm per layer"

    lip: FloatProperty(name="Stringing", default=SMART_LIP_60)

    @classmethod
    def description(cls, context, properties):
        what = next((text for lip, text in STRINGING_PRESETS if abs(lip - properties.lip) < 0.005), "")
        return f"Set Stringing to {properties.lip:.2f} mm per layer.\n{what}"

    def execute(self, context):
        context.scene.quick_infill_settings.undercut_stringing = self.lip
        return {'FINISHED'}


def draw_support_tools(layout, context):
    """The Support tab of the sidebar."""
    s = context.scene.quick_infill_settings
    col = layout.column(align=True)

    def prop_with_suffix(attr, label, suffix):
        split = col.split(factor=0.85, align=True)
        c = split.column(align=True)
        c.use_property_split = False
        c.use_property_decorate = False
        c.prop(s, attr, text=label)
        split.label(text=suffix)

    col.label(text="Directions:")
    for row_props in (("dir_xneg_ypos", "dir_y_pos", "dir_xpos_ypos"),
                      ("dir_x_neg", "dir_z", "dir_x_pos"),
                      ("dir_xneg_yneg", "dir_y_neg", "dir_xpos_yneg")):
        row = col.row(align=True)
        for p in row_props:
            row.prop(s, p, text=s.bl_rna.properties[p].name, toggle=True)
    col.separator()
    draw_undercut_angle(col, s)
    col.separator()
    # (Fix Undercuts and From View are in the side column; their icons head this tab, Alex 2026-12-01)
    if s.undercut_smart:                     # what the scoop prints like, on one line
        row = col.row(align=True)
        row.active = False
        row.alignment = 'CENTER'
        row.label(text=stringing_status(s.undercut_stringing))
    col.separator()
    col.prop(s, "auto_shrink", text="Auto Shrink", toggle=True)
    prop_with_suffix("shrink_amount", "Shrink Amount", "mm")
    prop_with_suffix("shrink_angle_threshold", "Shrink Angle", "°")
    # Shrink from View and Remove Scoop side by side as tiles (Alex 2026-12-01: Remove Scoop was hidden away);
    # Remove Scoop's settings under its own heading, opened by its gear
    from .sidebar import tile, heading, is_narrow, HEADING_ICON
    from .remove_scoop import draw_remove_scoop_settings
    col.separator()
    row = col.row(align=False)
    wrap = 13 if is_narrow(context) else 0              # (two to a row)
    # short names, one line each (Alex 2026-12-01); the tooltips keep Shrink from View and Remove Scoop
    tile(row, "quick_infill.shrink_from_view", "View Shrink", 'FULLSCREEN_EXIT', wrap=wrap)
    tile(row, "quick_infill.remove_scoop", "Descoop", HEADING_ICON["Descoop"], wrap=wrap)
    c = heading(col, "Descoop", gear=(s, "show_remove_scoop"))
    if s.show_remove_scoop:
        draw_remove_scoop_settings(c, s)


def draw_undercut_angle(col, s):
    """The Smart toggle, and under it the Stringing slider with its presets and the Floor, or the
    Angle with its presets. (Ashlarize's popup draws the same rows.) What the Smart scoop prints
    like goes under Fix Undercuts and From View."""
    col.prop(s, "undercut_smart", text="Smart", icon='OUTLINER_OB_LIGHT', toggle=True)
    col.separator(factor=0.2)
    if s.undercut_smart:                     # Smart reads Stringing; the Angle is not used
        col.prop(s, "undercut_stringing", text="Stringing", slider=True)
        col.separator(factor=0.2)
        active = get_active_stringing_preset(s)
        row = col.row(align=True)
        for lip, _ in STRINGING_PRESETS:
            row.operator("quick_infill.stringing_preset", text=f"{lip:.2f}".rstrip("0"), depress=(active == lip)).lip = lip
        return
    col.row(align=True).prop(s, "undercut_angle", text="Angle")
    col.separator(factor=0.2)
    active = get_active_angle_preset(s)
    row = col.row(align=True)
    for a in ANGLE_PRESETS:
        op = row.operator("quick_infill.support_angle_preset", text=str(int(a)), depress=(active == str(int(a))))
        op.angle = a


classes = (
    QUICKINFILL_OT_support_angle_preset,
    QUICKINFILL_OT_stringing_preset,
    QUICKINFILL_OT_fix_undercuts,
    QUICKINFILL_OT_fix_undercuts_from_view,
    QUICKINFILL_OT_voxel_intersect,
    QUICKINFILL_OT_voxel_union,
    QUICKINFILL_OT_voxel_diff,
    QUICKINFILL_OT_shrink_from_view,
)


def register():
    for cls in classes:
        bpy.utils.register_class(cls)


def unregister():
    for cls in reversed(classes):
        bpy.utils.unregister_class(cls)
