"""
Presets and reusable meshlib operations for Quick Infill.

All sizes here are in meshlib space: Blender geometry is scaled by
STL_EXPORT_SCALE (10x) on the way into meshlib (see pipeline.py), so a voxel
size of 0.075 here is 0.0075 Blender units.
"""

from typing import Optional
import numpy as np

from .meshlib_utils import (
    get_meshlib, get_mrmeshnumpy, CUDA_LOCK, progress_callback, check_cancelled, reraise_if_cancelled,
)

# ---------------------------------------------------------------------------
# Presets (single source of truth; the UI reads these)
# ---------------------------------------------------------------------------

# Voxel tool presets: voxel size, offset distance, Trim Edges X, decimation ratio.
OFFSET_PRESETS = {
    'STONE': {"voxel": 0.075, "distance": 0.7, "x": 0.25, "ratio": 0.0175},
    'DETAIL': {"voxel": 0.05, "distance": 0.3, "x": 0.4, "ratio": 0.03},
    'FINE': {"voxel": 0.03, "distance": 0.2, "x": 0.25, "ratio": 0.02},
    'MINI': {"voxel": 0.025, "distance": 0.2, "x": 0.25, "ratio": 0.04},
    # Alex 2026-12-01: "a coarse preset ... 0.25, ratio 0.03, distance 0.2" (last, so the tag indices stay)
    # ratio raised to 0.2 (Alex 2026-12-01)
    'COARSE': {"voxel": 0.25, "distance": 0.2, "x": 0.25, "ratio": 0.2},
    # Alex 2026-12-01: "large preset ... 0.4 resolution. Ratio probably 0.3. And distance 3"
    'LARGE': {"voxel": 0.4, "distance": 3.0, "x": 0.25, "ratio": 0.3},
}

# Resolution tags: (voxel size, decimation ratio). Order defines the tag index
# stored in the per-face "qi_res_tag" attribute; COARSE is last so existing
# stored indices for Stone/Detail/Fine/Mini stay valid.
RESOLUTION_PRESETS = {k: (v["voxel"], v["ratio"]) for k, v in OFFSET_PRESETS.items()}   # (Coarse was 0.2, 0.01)
RESOLUTION_TAG_ORDER = list(RESOLUTION_PRESETS.keys())

# Voxel sizes above this are always bucketed as Coarse.
COARSE_RESOLUTION_THRESHOLD = 0.1

# Cavity Infill presets (its own resolution / grow / shrink settings).
INFILL_PRESETS = {
    'BUILDING_FAST': {"voxel_mode": 'TARGET_VOXELS', "target_res": 0.5, "resolution": 0.1, "grow": 0.75,
                      "shrink_mult": 2.0, "method": 'NAIVE', "trim_thin": True},
    'BUILDING_ACCURATE': {"voxel_mode": 'TARGET_VOXELS', "target_res": 3.0, "resolution": 0.1, "grow": 1.0,
                          "shrink_mult": 1.2, "method": 'ACCURATE', "trim_thin": True},
    'MINI_LARGE_HOLES': {"voxel_mode": 'RESOLUTION', "target_res": 1.0, "resolution": 0.1, "grow": 1.0,
                         "shrink_mult": 1.5, "method": 'ACCURATE', "trim_thin": True},
    'MINI_ACCURATE': {"voxel_mode": 'RESOLUTION', "target_res": 2.0, "resolution": 0.075, "grow": 0.35,
                      "shrink_mult": 1.2, "method": 'ACCURATE', "trim_thin": True},
}

ANGLE_PRESETS = (10.0, 15.0, 30.0, 45.0, 60.0, 90.0)


class MeshCollapsedError(Exception):
    """An operation left no geometry (e.g. Trim Thin on a part thinner than a voxel).

    Only this exception means "collapsed"; any other exception is a real error
    and must never cause the source object to be deleted.
    """


def nearest_resolution_tag(voxel_size: float) -> str:
    """Bucket a voxel size into the closest known resolution tag.

    Anything above COARSE_RESOLUTION_THRESHOLD is Coarse or Large. A small epsilon
    keeps float32 round-off (0.1 read back as 0.100000001) out of Coarse.
    """
    voxel_size = float(voxel_size)
    coarse_tags = ('COARSE', 'LARGE')
    if voxel_size > COARSE_RESOLUTION_THRESHOLD + 1e-6:      # Coarse or Large, whichever is nearer
        return min(coarse_tags, key=lambda name: abs(RESOLUTION_PRESETS[name][0] - voxel_size))
    fine_tags = [name for name in RESOLUTION_TAG_ORDER if name not in coarse_tags]
    return min(fine_tags, key=lambda name: abs(RESOLUTION_PRESETS[name][0] - voxel_size))


def voxel_size_to_decimation_ratio(voxel_size: float) -> float:
    """Fallback ratio from voxel size (0.025 -> 0.01 ... clamped 0.01-0.2)."""
    return max(0.01, min(0.2, float(voxel_size) / 5.0))


def should_auto_decimate_faces(initial_faces: int, final_faces: int, voxel_size: Optional[float] = None,
                               mode: str = "VOXEL_RATIO", ratio: Optional[float] = None) -> tuple:
    """Return (decimate?, target_faces) for the shared decimate modes.

    OFF: never. ORIGINAL: back to the original face count if it grew.
    VOXEL_RATIO: keep `ratio` of the final faces (falls back to a voxel-size mapping).
    """
    if mode == "OFF":
        return False, final_faces
    if mode == "ORIGINAL":
        if final_faces > initial_faces:
            return True, initial_faces
        return False, final_faces
    target_ratio = ratio if ratio is not None else (voxel_size_to_decimation_ratio(voxel_size) if voxel_size is not None else 0.015)
    target_faces = max(1, int(final_faces * float(target_ratio)))
    if target_faces < final_faces:
        return True, target_faces
    return False, final_faces


# ---------------------------------------------------------------------------
# Mesh helpers
# ---------------------------------------------------------------------------

def face_count(mesh) -> int:
    return mesh.topology.numValidFaces()


def bbox_of(mesh):
    """(min xyz, max xyz) numpy arrays. Much faster than computeBoundingBox() on big meshes."""
    mn = get_mrmeshnumpy()
    v = mn.getNumpyVerts(mesh)
    if len(v) == 0:
        z = np.zeros(3)
        return z, z
    return v.min(axis=0), v.max(axis=0)


# ---------------------------------------------------------------------------
# Voxel grid size: the one limit every voxel call checks first
# ---------------------------------------------------------------------------

# The most voxels one voxel offset may use. meshlib's offset (cuda_offset: HoleWindingRule + CUDA winding number) fills
# a dense grid: about 4 bytes a voxel on the GPU and 4.3 in RAM. Measured on Alex's PC (RTX 5090 32 GB, 9950X3D,
# 94 GB RAM, meshlib 3.2, 2026-12-02, 6-8 GB of the GPU already in use): Alex's PR_MergedInfill (153 x 145 x 132,
# 208k faces) offsets fine up to 5.7e9 voxels (voxel 0.08: 13 s, 22 GB GPU, 23 GB RAM); at 6.9e9 (voxel 0.075, Stone:
# what Auto Detail tried) it crashes Blender with the GPU full (EXCEPTION_ACCESS_VIOLATION in MRVoxels, no Python
# error), and so does a plain 6.9e9 cube, while a 4.5e9 cube (past 2^32) works: GPU memory, not an index limit.
# 2e9 is about a third of the crash: 5 s, 8 GB GPU, 9 GB RAM.
VOXEL_BUDGET = 2_000_000_000
GPU_BYTES_PER_VOXEL = 4.0     # measured 3.9-4.0 (GPU memory used / voxels, PR_MergedInfill at 0.1 .. 0.08)
GPU_SHARE = 0.8               # ... and the grid must fit in this share of the GPU memory meshlib reports free
#                               (getCudaAvailableMemory; under Windows' WDDM it reports about the whole card even with
#                               9 GB in use by others, so on Alex's PC VOXEL_BUDGET is the limit that bites)
GRID_PAD = 3                  # voxels meshlib adds round the box on each side (about)
# The voxel booleans (voxelBooleanUnite/Intersect/Subtract) are OpenVDB level sets on the CPU: sparse, a band about
# BAND_VOXELS thick round each surface, not a dense box. Measured: PR_MergedInfill united with a shifted copy at 0.075
# (a 7.7e9 dense box, 1.5e8 band voxels) took 5.5 s and 11 GB RAM (most of it the 42M-face result), so they are
# limited by surface (area / voxel^2 x BAND_VOXELS) instead: BAND_BUDGET is about 30 GB.
BAND_VOXELS = 6               # meshToLevelSet's narrow band: 3 voxels each side of the surface
BAND_BUDGET = 400_000_000
# FixUndercuts.fix (Support) fills the undercuts in an OpenVDB grid on the CPU: PR_MergedInfill at 0.075 (a 6.9e9
# dense box) took 58 s and 20 GB RAM. Its dense box is limited to this (about 35 GB RAM at that rate).
CPU_GRID_BUDGET = 12_000_000_000


class VoxelGridTooBig(ValueError):
    """A voxel call refused before meshlib was called: its grid would be over VOXEL_BUDGET (or the free GPU memory).
    A normal error: the object is left as it was and the message says why."""


def voxel_grid(size, voxel: float, reach: float = 0.0):
    """(nx, ny, nz) of the grid a voxel call on a box this size (xyz, the mesh's units) makes; reach: how far it goes
    out past the box (the offset distance; 0 for a remesh)."""
    size = np.maximum(np.asarray(size, dtype=np.float64), 0.0)
    return tuple(int(n) for n in np.ceil((size + 2.0 * abs(float(reach))) / float(voxel)) + 2 * GRID_PAD)


def grid_voxels(size, voxel: float, reach: float = 0.0) -> int:
    nx, ny, nz = voxel_grid(size, voxel, reach)
    return nx * ny * nz


def mesh_size(*meshes):
    """xyz size of the box round these meshes (meshlib meshes or point clouds)."""
    mn = get_mrmeshnumpy()
    pts = [mn.getNumpyVerts(m) for m in meshes if m is not None]
    pts = [p for p in pts if len(p)]
    if not pts:
        return np.zeros(3)
    return np.max([p.max(axis=0) for p in pts], axis=0) - np.min([p.min(axis=0) for p in pts], axis=0)


def _too_big_fix(voxel):
    return ("Work it in smaller parts" if voxel >= OFFSET_PRESETS['LARGE']["voxel"] - 1e-9 else
            "Use a coarser preset (Coarse, Large) or Auto Detail")


def check_voxel_grid(size, voxel: float, reach: float = 0.0, gpu: bool = False, budget: int = VOXEL_BUDGET) -> int:
    """Raise VoxelGridTooBig if a voxel call on a box this size would be over budget (VOXEL_BUDGET: the dense GPU
    offsets) or (gpu) over GPU_SHARE of the free GPU memory; else the grid's voxel count. Called before every meshlib
    voxel call Quick Infill makes: nothing oversized reaches meshlib (it crashes Blender instead of raising)."""
    voxel = float(voxel)
    if not voxel > 0.0:
        raise VoxelGridTooBig("voxel size %r: must be above 0" % voxel)
    dims = voxel_grid(size, voxel, reach)
    n = dims[0] * dims[1] * dims[2]
    s = np.asarray(size, dtype=np.float64)          # (the mesh's units: mm, Blender units x 10)
    what = "%.4g x %.4g x %.4g mm at voxel %.4g%s is a %d x %d x %d grid (%.1e voxels)" % (
        s[0], s[1], s[2], voxel, (" and offset %.3g" % reach) if reach else "", dims[0], dims[1], dims[2], n)
    if n > budget:
        raise VoxelGridTooBig("too big for this voxel size: %s, over the limit of %.1e. %s"
                              % (what, budget, _too_big_fix(voxel)))
    if gpu:
        try:
            free = float(get_meshlib()[1].getCudaAvailableMemory())
        except Exception:
            free = 0.0
        if free and n * GPU_BYTES_PER_VOXEL > GPU_SHARE * free:
            raise VoxelGridTooBig("not enough free GPU memory: %s needs about %.1f GB, %.1f GB free. Close what uses "
                                  "the GPU or use a coarser preset" % (what, n * GPU_BYTES_PER_VOXEL / 1e9, free / 1e9))
    return n


def check_voxel_band(meshes, voxel: float) -> int:
    """check_voxel_grid for the voxel booleans (sparse OpenVDB level sets, see BAND_BUDGET): raise VoxelGridTooBig if
    the band round these meshes' surfaces (area / voxel^2 x BAND_VOXELS) is over BAND_BUDGET; else its voxel count."""
    voxel = float(voxel)
    if not voxel > 0.0:
        raise VoxelGridTooBig("voxel size %r: must be above 0" % voxel)
    area = sum(float(m.area()) for m in meshes if m is not None)
    n = int(area / (voxel * voxel) * BAND_VOXELS)
    if n > BAND_BUDGET:
        s = mesh_size(*meshes)
        raise VoxelGridTooBig("too big for this voxel size: %.4g x %.4g x %.4g mm with %.4g mm2 of surface at voxel "
                              "%.4g is %.1e voxels round the surface, over the limit of %.1e. %s"
                              % (s[0], s[1], s[2], area, voxel, n, BAND_BUDGET, _too_big_fix(voxel)))
    return n


def ensure_not_collapsed(mesh):
    if face_count(mesh) == 0:
        raise MeshCollapsedError()
    return mesh


def cuda_offset(mesh, resolution: float, distance: float):
    """CUDA winding-number offset. Positive distance grows, negative shrinks, 0 re-voxelises.

    Serialised with CUDA_LOCK so only one CUDA job touches the GPU at a time. Raises VoxelGridTooBig (meshlib not
    called) if the grid is over VOXEL_BUDGET or the free GPU memory.
    """
    mm, mc = get_meshlib()
    check_cancelled()
    size = mesh_size(mesh)
    p = mm.GeneralOffsetParameters()
    p.voxelSize = float(resolution)
    p.signDetectionMode = mm.SignDetectionMode.HoleWindingRule
    cb = progress_callback()
    if cb is not None:
        p.callBack = cb
    with CUDA_LOCK:
        check_voxel_grid(size, resolution, distance, gpu=True)   # (the GPU memory free now, other CUDA jobs done)
        try:
            p.fwn = mc.FastWindingNumber(mesh)
            return mm.generalOffsetMesh(mp=mesh, offset=float(distance), params=p)
        except Exception as e:
            reraise_if_cancelled(e)
            raise


# Cavity Infill (Accurate) carves the closed-up mesh back with a skin that is
# one voxel thick where it lies on the model and thicker where it bridges a gap.
# True = build that skin from an inward offset (the even part) plus meshlib's
# point-based weighted shell (the thick part): about 8 times faster than the
# triangle-based weighted shell, and on a wall of 150 stones the carved result
# differs by 0.013 mm on average (0.06 mm at the 99th percentile) at a 0.34 mm voxel.
FAST_SHELL = True
# Only surface points whose weight is above this (mm) go into the point shell. A
# ball of radius one voxel round a point of the closed-up mesh lies inside the
# one-voxel skin the inward offset already took away, so a weight ~0 ball carves
# nothing. Square tower: half the points left out, the point shell 1.2 s -> 0.6 s
# per wall face, the carved result moves 0.001 mm on average (0.08 mm at most).
SHELL_MIN_WEIGHT = 0.01


def _vert_scalars(values):
    mm, _ = get_meshlib()
    sc = mm.VertScalars()
    # meshlib 3.2 wants its allocator-typed vector here; 3.1 has only std_vector_float
    vec_type = getattr(mm, "std_vector_float_Allocator_float", None) or mm.std_vector_float
    sc.vec = vec_type(np.asarray(values, dtype=np.float32).tolist())
    return sc


def _shell_inputs(mesh_to_offset, reference_mesh, voxel_size, shrink_mult, max_vertices, target_resolution):
    """(working mesh, per-vertex weights, voxel size) shared by both shell routes."""
    mm, _ = get_meshlib()
    MAX_VERTICES = max_vertices if max_vertices is not None else 1_000_000

    working_mesh = mesh_to_offset
    working_ref = reference_mesh
    if mesh_to_offset.points.size() > MAX_VERTICES:
        ratio = (MAX_VERTICES // 2) / mesh_to_offset.points.size()
        working_mesh = decimate_mesh(mesh_to_offset, reduction_ratio=ratio)
    if reference_mesh.points.size() > MAX_VERTICES:
        ratio = (MAX_VERTICES // 2) / reference_mesh.points.size()
        working_ref = decimate_mesh(reference_mesh, reduction_ratio=ratio)

    sd = mm.findSignedDistances(working_ref, working_mesh)
    n = working_mesh.points.size()
    weights = np.abs(np.fromiter((float(d) for d in sd), dtype=np.float64, count=n)) * float(shrink_mult)

    if target_resolution is not None and max_vertices is not None:
        target_voxel_count = min(int(max_vertices), int(target_resolution))
        suggested = mm.suggestVoxelSize(mm.MeshPart(working_mesh), target_voxel_count)
        adaptive_voxel_size = max(float(voxel_size), suggested)
    else:
        adaptive_voxel_size = float(voxel_size)
    return working_mesh, weights, adaptive_voxel_size


def weighted_dist_shell(mesh_to_offset, reference_mesh, voxel_size: float, shrink_mult: float,
                        max_vertices: Optional[int] = None, target_resolution: Optional[float] = None):
    """Variable-width shell, thicker where farther from reference_mesh (Cavity Infill, Accurate)."""
    mm, _ = get_meshlib()
    working_mesh, weights, adaptive_voxel_size = _shell_inputs(mesh_to_offset, reference_mesh, voxel_size, shrink_mult,
                                                               max_vertices, target_resolution)
    params = mm.WeightedShell.ParametersMetric()
    params.voxelSize = float(adaptive_voxel_size)
    params.offset = float(adaptive_voxel_size)
    params.dist.maxWeight = float(weights.max()) if len(weights) else 1.0
    check_voxel_grid(mesh_size(working_mesh), adaptive_voxel_size, adaptive_voxel_size + params.dist.maxWeight)
    return mm.WeightedShell.meshShell(working_mesh, _vert_scalars(weights), params)


def carve_weighted(mesh_to_offset, reference_mesh, voxel_size: float, shrink_mult: float,
                   max_vertices: Optional[int] = None, target_resolution: Optional[float] = None):
    """mesh_to_offset minus the weighted shell (see FAST_SHELL)."""
    mm, _ = get_meshlib()
    if not FAST_SHELL:
        shell = weighted_dist_shell(mesh_to_offset, reference_mesh, voxel_size, shrink_mult, max_vertices, target_resolution)
        return mm.boolean(mesh_to_offset, shell, mm.BooleanOperation.DifferenceAB).mesh

    working_mesh, weights, av = _shell_inputs(mesh_to_offset, reference_mesh, voxel_size, shrink_mult,
                                              max_vertices, target_resolution)
    # Even part of the skin: everything within one (shell) voxel of the surface.
    thin = cuda_offset(mesh_to_offset, av, -av)
    if face_count(thin) == 0 or len(weights) == 0 or float(weights.max()) <= 1e-6:
        return thin
    # Thick part: balls of radius av + weight round the surface points.
    mn = get_mrmeshnumpy()
    check_cancelled()
    pts = mn.getNumpyVerts(working_mesh).astype(np.float32)
    keep = weights > SHELL_MIN_WEIGHT
    if not keep.any():
        return thin
    if not keep.all():
        pts, weights = np.ascontiguousarray(pts[keep]), weights[keep]
    cloud = mn.pointCloudFromPoints(pts)
    params = mm.WeightedShell.ParametersMetric()
    params.voxelSize = float(av)
    params.offset = float(av)
    params.dist.maxWeight = float(weights.max())
    check_voxel_grid(pts.max(axis=0) - pts.min(axis=0), av, av + params.dist.maxWeight)
    shell = mm.WeightedShell.pointsShell(cloud, _vert_scalars(weights), params)
    check_cancelled()
    if face_count(shell) == 0:
        return thin
    return mm.boolean(thin, shell, mm.BooleanOperation.DifferenceAB).mesh


def compute_voxel_size(mesh, target_voxels: int, min_resolution: float) -> float:
    """Suggested voxel size for a target voxel count, never finer than min_resolution."""
    mm, _ = get_meshlib()
    suggested = mm.suggestVoxelSize(mm.MeshPart(mesh), float(target_voxels))
    return max(float(suggested), float(min_resolution))


# Above this many faces, decimate in parallel parts. One setting for every Quick Infill decimation
# (Alex 2026-11-18: all tools decimate the same way). It was 200k; stones give 30k to 250k faces after
# an offset, so most were decimated on one thread. 20k (Trim Edges' setting since 2026-11-17): about
# 3x faster on stones, results move by at most ~0.6 voxel (Ashlarize-library/trim-thin-speed).
PARALLEL_DECIMATE_FACES = 20_000


AUTO_DETAIL = "AUTO_DETAIL"   # a decimation mode: Auto Detail (trim_dent.detail_tag / decimate_flat), set by the pipeline
AUTO_UNIT = 10.0              # Quick Infill's meshes are in Blender units x 10 (blender_meshlib_utils.STL_EXPORT_SCALE)


def auto_resolution(mesh, fallback=None):
    """Auto Detail's voxel size for a mesh, from its own shape (Alex 2026-11-23: every offset tool follows the smart
    resolution worked out for Chip): trim_dent.detail_tag; the fallback if that fails."""
    try:
        from .trim_dent import detail_tag
        return float(detail_tag(mesh, AUTO_UNIT)[1])
    except Exception:
        if fallback is None:
            raise
        return fallback


def auto_decimate(mesh, initial_faces: int, voxel_size: Optional[float], mode: str, ratio: Optional[float]):
    """The Auto Decimation every tool uses on its result: should_auto_decimate_faces' rule, then
    decimate_mesh (maxError 10 voxels, the shared parallel split). Returns the mesh (decimated in
    place, or as it was). Mode AUTO_DETAIL: as far as an error allows instead (trim_dent.decimate_flat: 0.01 BU,
    or 1.5 x the voxel if more), no face ratio: flat faces go down to a few triangles, detail keeps what it needs."""
    if mode == AUTO_DETAIL and voxel_size:
        from . import trim_dent as td
        return td.decimate_flat(mesh, max(td.DEC_TOL * AUTO_UNIT, td.DEC_VOX * float(voxel_size)))
    do, target = should_auto_decimate_faces(initial_faces, face_count(mesh), voxel_size=voxel_size,
                                            mode=mode, ratio=ratio)
    if do:
        mesh = decimate_mesh(mesh, target_face_count=target, resolution=voxel_size)
    return mesh


def decimate_mesh(mesh, target_face_count: Optional[int] = None, reduction_ratio: Optional[float] = None,
                  max_error: Optional[float] = None, resolution: Optional[float] = None):
    """Decimate with meshlib and return the result: use the returned mesh (usually the same mesh,
    decimated in place; a copy decimated on one thread if the parallel parts crossed).

    resolution: voxel size in meshlib units. maxError defaults to 10x the
    voxel size - the value the tools have always used, kept so results don't
    change. (An old comment claimed resolution was in Blender units; it is not.)
    Above PARALLEL_DECIMATE_FACES faces it decimates in parallel parts. If that leaves triangles
    crossing each other (the parts' seams can fold: 1 shrunk stone in 30), it is done again on one
    thread, the way it always was.
    """
    mm, _ = get_meshlib()
    current_faces = face_count(mesh)
    if target_face_count is None and reduction_ratio is None:
        reduction_ratio = 0.5

    if target_face_count is not None:
        target = int(target_face_count)
    else:
        target = max(1, int(current_faces * float(reduction_ratio)))

    settings = mm.DecimateSettings()
    settings.maxDeletedFaces = max(0, current_faces - target)
    if max_error is not None:
        settings.maxError = float(max_error)
    elif resolution is not None:
        settings.maxError = float(resolution) * 10.0
    else:
        lo, hi = bbox_of(mesh)
        settings.maxError = float(np.linalg.norm(hi - lo)) * 0.005
    settings.packMesh = True
    parallel = current_faces > PARALLEL_DECIMATE_FACES
    backup = mm.Mesh(mesh) if parallel else None
    if parallel:
        settings.subdivideParts = 16

    check_cancelled()
    mm.decimateMesh(mesh, settings)
    check_cancelled()  # a cancelled decimation stops early without raising
    if parallel and len(mm.findSelfCollidingTriangles(mm.MeshPart(mesh))) > 0:
        settings.subdivideParts = 1
        mm.decimateMesh(backup, settings)
        check_cancelled()
        return backup
    return mesh


def target_faces_for_density(mesh, faces_per_sq_unit: float, min_faces: int = 200, max_faces: Optional[int] = None) -> int:
    """Target face count from bounding-box surface area, for roughly consistent density."""
    lo, hi = bbox_of(mesh)
    dx, dy, dz = (hi - lo).tolist()
    surface_area = max(1e-6, 2.0 * (dx * dy + dy * dz + dz * dx))
    target_faces = int(max(float(min_faces), surface_area * float(faces_per_sq_unit)))
    if max_faces is not None:
        target_faces = min(target_faces, int(max_faces))
    return target_faces
