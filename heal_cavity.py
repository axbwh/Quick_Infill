"""
Create Cavity Infill: builds an infill object (<name>Infill) that fills
resin-trapping cavities. Uses the Infill settings (resolution, grow, shrink
multiplier, working resolution), which are separate from the voxel tools.
"""

import bpy
from bpy.types import Operator

from .meshlib_utils import get_meshlib
from .offset_utils import (
    cuda_offset, carve_weighted, compute_voxel_size, decimate_mesh, auto_decimate, face_count, AUTO_DETAIL,
)
from .blender_meshlib_utils import (
    blender_to_meshlib, meshlib_to_blender_mesh, link_new_object, select_results, estimate_seconds, ToolCost,
)
from .meshlib_utils import JobCancelled
from .job_runner import ModalJobMixin, JobSpec


def build_infill(src_mesh, s, report=None, auto=False):
    """meshlib mesh in -> infill meshlib mesh out, using the Infill settings `s`. auto: the result decimated by Auto
    Detail's error (offset_utils.AUTO_DETAIL), not back to the source's face count."""
    mm, _ = get_meshlib()
    working_res = int(float(s.target_res) * 1_000_000)
    resolution = float(s.resolution)
    grow = float(s.grow)
    shrink_mult = float(s.shrink_mult)

    initial_faces = face_count(src_mesh)
    initial_verts = src_mesh.topology.numValidVerts()
    if initial_verts > working_res:
        src_mesh = decimate_mesh(src_mesh, reduction_ratio=working_res / initial_verts)
        if report:
            report({'INFO'}, f"Decimated mesh: {initial_verts} → {src_mesh.topology.numValidVerts()} vertices")

    vox = resolution if s.voxel_mode == 'RESOLUTION' else compute_voxel_size(src_mesh, working_res, resolution)

    if s.method == "NAIVE":
        grown = cuda_offset(src_mesh, vox, grow)
        out = cuda_offset(grown, vox, -grow * shrink_mult)
    else:
        grown = cuda_offset(src_mesh, vox, grow)
        shrunk = cuda_offset(grown, vox, -grow)
        # fixed_voxel (set by Fill and Support): the skin uses the same voxel, not one from the mesh's box
        out = carve_weighted(shrunk, src_mesh, vox, shrink_mult, max_vertices=working_res,
                             target_resolution=None if getattr(s, "fixed_voxel", False) else working_res)

    if s.trim_thin:
        out = cuda_offset(cuda_offset(out, vox, -vox), vox, vox)

    # Cavity Infill's rule is the shared Auto Decimation's Original mode: back to the source's face
    # count if it grew (always, whatever the Auto Decimation setting says)
    # (always, whatever the Auto Decimation setting says); with Auto Detail on, as far as its error allows instead
    return auto_decimate(out, initial_faces, vox, AUTO_DETAIL if auto else "ORIGINAL", None)


class _InfillSettingsSnapshot:
    """Plain copy of the Infill settings, safe to read from the worker thread."""

    def __init__(self, s):
        for k in ("target_res", "resolution", "grow", "shrink_mult", "voxel_mode", "method", "trim_thin"):
            setattr(self, k, getattr(s, k))


class QUICKINFILL_OT_heal_cavity(ModalJobMixin, Operator):
    bl_idname = "quick_infill.heal_cavity"
    bl_label = "Heal Cavity"
    bl_description = ("Fill the cavities inside each selected mesh with a new infill object.\n"
                      "Uses the Infill presets and settings, not the shared voxel size")
    bl_options = {'REGISTER', 'UNDO'}

    def _objects(self, context):
        objs = [o for o in context.selected_objects if o.type == 'MESH']
        # Active object first, so a single click behaves as before.
        if context.active_object in objs:
            objs.remove(context.active_object)
            objs.insert(0, context.active_object)
        return objs

    def job_estimate(self, context):
        mm, _ = get_meshlib()
        s = context.scene.quick_infill_settings
        # Naive: grow + shrink; Accurate: grow + shrink + weighted shell + boolean; Trim Thin: 2 more offsets.
        offsets = (2 if s.method == 'NAIVE' else 3) + (2 if s.trim_thin else 0)
        # scale: fitted on 16 real runs (the weighted shell's cost isn't in the shared terms)
        cost = ToolCost(offsets=offsets, decimates=1, booleans=0 if s.method == 'NAIVE' else 1,
                        scale=0.53 if s.method == 'NAIVE' else 4.08)
        total = 0.0
        for obj in self._objects(context):
            vox = float(s.resolution)
            if s.voxel_mode == 'TARGET_VOXELS':
                src = blender_to_meshlib(obj, s.apply_modifiers_on_export)
                vox = max(float(mm.suggestVoxelSize(mm.MeshPart(src), float(s.target_res) * 1e6)), vox)
            total += estimate_seconds([obj], vox, grow=float(s.grow), cost=cost, apply_modifiers=s.apply_modifiers_on_export)
        return total
    def job_setup(self, context):
        s = context.scene.quick_infill_settings
        objs = self._objects(context)
        if not objs:
            self.report({'ERROR'}, "No mesh selected.")
            return None
        snap = _InfillSettingsSnapshot(s)
        apply_mods = s.apply_modifiers_on_export
        auto = bool(s.smart_resolution and getattr(s, "auto_detail", False))
        state = {"inputs": [], "outputs": [], "failed": [], "notes": []}

        def prepare():
            for obj in objs:
                try:
                    state["inputs"].append((obj, obj.name, blender_to_meshlib(obj, apply_mods)))
                except Exception as e:
                    state["failed"].append((obj.name, e))

        def compute(control):
            for obj, name, src in state["inputs"]:
                try:
                    if control is not None:
                        control.check()
                    out = build_infill(src, snap, lambda lvl, msg: state["notes"].append(msg), auto=auto)
                    if face_count(out) == 0:
                        raise RuntimeError("the infill came out empty")
                    state["outputs"].append((obj, name, out))
                except JobCancelled:
                    raise
                except Exception as e:
                    state["failed"].append((name, e))
                    print(f"[Quick Infill] Heal Cavity error on '{name}': {e}")
                finally:
                    if control is not None:
                        control.item_done()

        def finish():
            created = []
            for obj, name, out in state["outputs"]:
                try:
                    colls = list(obj.users_collection) or [bpy.context.scene.collection]
                except ReferenceError:
                    colls = [bpy.context.scene.collection]
                created.append(link_new_object(name + "Infill", meshlib_to_blender_mesh(out, name + "Infill"), colls))
            bpy.context.view_layer.update()
            for msg in state["notes"]:
                self.report({'INFO'}, msg)
            if created:
                select_results(created)
                self.report({'INFO'}, "Heal Cavity completed. Created " + ", ".join(f"'{o.name}'" for o in created))
            if state["failed"]:
                self.report({'ERROR'}, "Heal Cavity failed: " + "; ".join(f"{n}: {e}" for n, e in state["failed"][:3]))
            return {'FINISHED'} if created else {'CANCELLED'}

        return JobSpec(prepare, compute, finish, items=len(objs))


classes = (QUICKINFILL_OT_heal_cavity,)        # (read by sidebar.add_settings_where)


def register():
    bpy.utils.register_class(QUICKINFILL_OT_heal_cavity)


def unregister():
    bpy.utils.unregister_class(QUICKINFILL_OT_heal_cavity)
