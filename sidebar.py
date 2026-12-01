"""The Quick Infill sidebar (Alex 2026-12-01: "redo the tabs on quick infill ... like Ashlarize with
the icons on the side").

On the left a thin column: the three tabs (Offset, Support, Infill), then the quick-access tools.
On the right the presets and Auto Decimation, always there, then the open tab. Ask Before Jobs is
under the gear on the Presets line, as more options below Auto Decimation (no pop-up). The same pattern as Ashlarize's sidebar; Quick Infill does not
import Ashlarize.
"""

import bpy
from bpy.types import Panel

from . import support_tools, print_check_ops
from .offset_utils import OFFSET_PRESETS
from .settings import get_active_offset_preset, get_active_building_preset

SIDE_UNITS = 1.7               # width of the icon column, in UI units (as Ashlarize's)
# Narrower than this (sidebar width / UI scale) the rows re-flow: the voxel sizes in two rows, the
# output switches without icons, the Trim Edges fields one to a line (Ashlarize does the same)
NARROW_BELOW = 380

# Every heading carries the icon of the tool or tab it belongs to, the same icon as that tool's button or
# tab, so it is clear what uses what (Alex 2026-12-01). The tab headings carry their tab's own icon.
HEADING_ICON = {
    "More Options": 'PREFERENCES',          # the gear that opens it
    "Presets": 'MOD_REMESH',
    "Auto Decimation": 'MOD_DECIM',
    "Trim Edges": 'MOD_BOOLEAN',            # = TRIM_EDGES_ICON, the quick-access button
    "Infill Presets": 'MOD_FLUIDSIM',       # Create Cavity Infill's icon (and the Infill tab's)
    "Infill Settings": 'MOD_FLUIDSIM',
    "Print Check": 'VIEWZOOM',              # the Print Check button's icon
    "Descoop": 'SELECT_SUBTRACT',           # Remove Scoop: its tile and heading in the Support tab
}

TRIM_EDGES_ICON = 'MOD_BOOLEAN'
# The presets in the order Alex uses them most (2026-12-01); any other preset after them
PRESET_ORDER = ['STONE', 'DETAIL', 'FINE', 'LARGE', 'COARSE', 'MINI']
PRESET_ORDER += [k for k in OFFSET_PRESETS if k not in PRESET_ORDER]

# Quick access, top to bottom: (operator, icon), and a group's small header as a string (Alex 2026-12-01:
# "have a header bool, trim, scoop ... and 2D for the create outline"). Each button's tooltip is its operator's.
QUICK = (
    "Bool",
    ("quick_infill.voxel_intersect", 'SELECT_INTERSECT'),
    ("quick_infill.voxel_union", 'SELECT_EXTEND'),
    ("quick_infill.voxel_diff", 'SELECT_DIFFERENCE'),
    "Trim",
    ("quick_infill.trim_thin", 'MOD_WARP'),
    ("quick_infill.trim_edges", TRIM_EDGES_ICON),
    "Scoop",
    ("quick_infill.fix_undercuts", 'MOD_SMOOTH'),
    ("quick_infill.fix_undercuts_from_view", 'HIDE_OFF'),
    "2D",
    ("quick_infill.create_outline", 'MOD_OUTLINE'),      # (Alex 2026-12-01: "a better icon ... than just a square")
)

_QUICK_ICON = dict(q for q in QUICK if not isinstance(q, str))
# The tab headings show the side column's tools that read that tab's settings (Alex 2026-12-01: "headers ...
# take multiple icons ... it shows you like these are the 2 tools in the sidebar that use this"):
HEADING_ICON["Offset Tools"] = (_QUICK_ICON["quick_infill.trim_edges"],       # Distance: Trim Edges (Round)
                                _QUICK_ICON["quick_infill.create_outline"])   # and Create Outline
HEADING_ICON["Support Tools"] = (_QUICK_ICON["quick_infill.fix_undercuts"],
                                 _QUICK_ICON["quick_infill.fix_undercuts_from_view"])

# The Offset tab's grid of six (Alex 2026-12-01): Grow, Shrink, Remesh, then Fill (grow then shrink), Clean
# (shrink then grow) and Trim Thin (also in the side column). (operator, name, icon)
OFFSET_GRID = (
    (("quick_infill.grow", "Grow", 'FULLSCREEN_ENTER'), ("quick_infill.shrink", "Shrink", 'FULLSCREEN_EXIT'),
     ("quick_infill.remesh", "Remesh", 'ALIASED')),
    (("quick_infill.grow_shrink", "Fill", 'PROP_CON'),
     ("quick_infill.shrink_grow", "Clean", 'PROP_OFF'),
     ("quick_infill.trim_thin", "Trim", 'MOD_WARP')),      # (hover: Trim Thin)
)


# Where each button's settings are, added to its tooltip (Alex 2026-12-01: "the tooltip when hovering any
# icons should tell you where the options are for it"). Set on the operators before they register.
TOP = "Voxel Size and Auto Decimation at the top"
SETTINGS_WHERE = {
    "quick_infill.voxel_intersect": TOP,
    "quick_infill.voxel_union": TOP,
    "quick_infill.voxel_diff": TOP,
    "quick_infill.grow": "Distance in the Offset tab; " + TOP,
    "quick_infill.shrink": "Distance in the Offset tab; " + TOP,
    "quick_infill.grow_shrink": "Distance in the Offset tab; " + TOP,
    "quick_infill.shrink_grow": "Distance in the Offset tab; " + TOP,
    "quick_infill.remesh": TOP,
    "quick_infill.trim_thin": TOP,
    "quick_infill.trim_edges": "the Offset tab: Trim Edges, and Distance (Round); " + TOP,
    "quick_infill.fix_undercuts": "the Support tab (Directions, Smart or Angle, Auto Shrink); " + TOP,
    "quick_infill.fix_undercuts_from_view": "the Support tab (Directions, Smart or Angle, Auto Shrink); " + TOP,
    "quick_infill.shrink_from_view": "Shrink Amount and Shrink Angle, above it in the Support tab",
    "quick_infill.remove_scoop": "the gear on Descoop, in the Support tab",
    "quick_infill.create_outline": "Distance in the Offset tab, and Auto Decimation at the top",
    "quick_infill.heal_cavity": "the Infill tab, under Infill Presets and Infill Settings",
    "quick_infill.print_check": "the Infill tab, under Print Check",
    "quick_infill.seal_cavities": "the Infill tab, under Print Check",
    "quick_infill.make_manifold": "Intersect With, under it in the Infill tab",
}
WHERE_MARK = "\nSettings: "


def add_settings_where(classes):
    """Add 'Settings: where' to the tooltip of each of these operator classes that SETTINGS_WHERE names."""
    for cls in classes:
        where = SETTINGS_WHERE.get(getattr(cls, "bl_idname", ""))
        if where is None:
            continue
        tip = getattr(cls, "bl_description", None) or (cls.__doc__ or "").strip()
        if WHERE_MARK not in tip:
            cls.bl_description = tip.rstrip(".") + "." + WHERE_MARK + where


def suffixed(layout, s, attr, label, suffix):
    """A field with its unit after it."""
    split = layout.split(factor=0.85, align=True)
    c = split.column(align=True)
    c.use_property_split = False
    c.use_property_decorate = False
    c.prop(s, attr, text=label)
    split.label(text=suffix)


def heading(col, text, first=False, gear=None, icon=None):
    """A section: a line (except the first), its name greyed, then an aligned column.
    gear: (data, bool property): a gear at the right of the name that shows or hides more options."""
    if not first:
        col.separator(factor=0.6)
        col.separator(type='LINE')
    row = col.row()
    icon = HEADING_ICON.get(text, 'NONE') if icon is None else icon
    icons = (icon,) if isinstance(icon, str) else tuple(icon)
    for i in icons:                          # the icons at full strength; several: each tool that uses the section
        if i == 'NONE':
            continue
        ic = row.row()
        ic.ui_units_x = 1.0
        ic.label(text="", icon=i)
    sub = row.row()
    sub.active = False
    sub.label(text=text)
    if gear is not None:
        g = row.row()
        g.alignment = 'RIGHT'
        g.prop(gear[0], gear[1], text="", icon='PREFERENCES', emboss=getattr(gear[0], gear[1]))
    return col.column(align=True)


def tile(layout, op, text, icon, wrap=0):
    """A tile: a wide icon button with its name under it (the same operator), as Ashlarize's
    Walls / Floor / Roof / Repack. wrap: on a narrow sidebar, a name longer than this many letters goes
    on two lines, uncut (0: never). The tooltip keeps the operator's full name."""
    col = layout.column(align=True)
    top = col.column(align=True)
    top.scale_y = 1.5
    top.operator(op, text="", icon=icon)
    lines = text.split(" ", 1) if wrap and len(text) > wrap and " " in text else [text]
    names = col.column(align=True)
    names.scale_y = 0.8 if len(lines) > 1 else 1.0
    for line in lines:
        names.operator(op, text=line, emboss=False)
    return col


def prop_tile(layout, data, attr, text, icon):
    """A switch drawn as a tile: the icon on top, its name under it (both switch it)."""
    col = layout.column(align=True)
    top = col.column(align=True)
    top.scale_y = 1.5
    top.prop(data, attr, text="", icon=icon, toggle=True)
    col.prop(data, attr, text=text, toggle=True, emboss=False)
    return col


def draw_side(col, s):
    """The tab icons under a "Tabs" header (Alex 2026-12-01: "so you can tell these are the tabs"),
    then the quick-access tools."""
    row = col.row()
    row.active = False
    row.alignment = 'CENTER'
    row.label(text="Tabs")
    c = col.column(align=True)
    c.scale_y = 1.5
    c.prop(s, "sidebar_tab", expand=True, icon_only=True)
    c = None
    for item in QUICK:
        if isinstance(item, str):            # a group: its small header, then its buttons
            col.separator(factor=0.6)
            row = col.row()
            row.active = False
            row.alignment = 'CENTER'
            row.label(text=item)
            c = col.column(align=True)
            c.scale_y = 1.5
            continue
        op, icon = item
        c.operator(op, text="", icon=icon)


def is_narrow(context):
    region = getattr(context, "region", None)
    if region is None:
        return False
    return region.width / (context.preferences.system.ui_scale or 1.0) < NARROW_BELOW


def grid(layout, columns):
    return layout.grid_flow(row_major=True, columns=columns, even_columns=True, even_rows=True, align=True)


def draw_top(col, s, narrow=False):
    """More Options (the gear's), Presets and Auto Decimation: on every tab."""
    if s.show_job_options:                   # the gear on the Presets line opens them above it (no pop-up)
        c = heading(col, "More Options", first=True)
        if narrow:                           # (its name on a line of its own, uncut)
            c.label(text="Ask Before Jobs Over")
            suffixed(c, s, "ask_above_seconds", "", "s")
        else:
            suffixed(c, s, "ask_above_seconds", "Ask Before Jobs Over", "s")
    c = heading(col, "Presets", first=not s.show_job_options, gear=(s, "show_job_options"))
    row = grid(c, 3) if narrow else c.row(align=True)        # (narrow: five do not fit on one line)
    active = get_active_offset_preset(s)
    for key in PRESET_ORDER:
        row.operator("quick_infill.offset_preset", text=key.title(), depress=(active == key)).preset_name = key
    c.separator(factor=0.5)
    c.prop(s, "shared_voxel_size", text="Voxel Size")
    row = grid(c, 3 if narrow else 6)
    for size in (0.025, 0.05, 0.1, 0.2, 0.3, 0.4):
        row.operator("quick_infill.voxel_preset", text="%g" % size).size = size
    c.separator(factor=0.5)
    row = c.row(align=True)
    row.prop(s, "smart_resolution", text="Smart Res", toggle=True)
    sub = row.row(align=True)
    sub.active = s.smart_resolution
    sub.prop(s, "auto_detail", text="Auto Detail", toggle=True)
    row.operator("quick_infill.select_by_resolution_tag", text="", icon='VIEWZOOM')
    row.operator("quick_infill.pick_resolution_tag", text="", icon='EYEDROPPER')

    c = heading(col, "Auto Decimation")
    c.row(align=True).prop(s, "decimate_mode", expand=True)
    sub = c.column(align=True)
    sub.active = s.decimate_mode == 'VOXEL_RATIO'
    sub.prop(s, "decimation_ratio", text="Ratio")
    c.separator(factor=0.5)
    row = c.row(align=False)                 # tiles, as Grow / Shrink / Remesh (Alex 2026-12-01)
    prop_tile(row, s, "replace_original", "Replace", 'PASTEDOWN')
    prop_tile(row, s, "process_islands", "Islands", 'GEOMETRY_SET')
    prop_tile(row, s, "apply_modifiers_on_export", "Modifiers",
              'MODIFIER_ON' if s.apply_modifiers_on_export else 'MODIFIER_OFF')


def title_bar(col, s):
    """The open tab's name, as a heading like Trim Edges' (Alex 2026-12-01: no box). Its icons: the side
    column's tools that use the tab's settings (HEADING_ICON), else the tab's own icon."""
    item = next(i for i in s.bl_rna.properties["sidebar_tab"].enum_items if i.identifier == s.sidebar_tab)
    heading(col, item.name, icon=HEADING_ICON.get(item.name, item.icon))


def draw_offset(col, context, s):
    c = col.column(align=True)
    suffixed(c, s, "distance", "Distance", "mm")
    c.separator()
    narrow = is_narrow(context)
    for line in OFFSET_GRID:
        row = c.row(align=False)
        for cell in line:
            if cell is None:                 # the sixth cell, empty: the grid keeps its three columns
                row.column().label(text="")
            else:
                tile(row, *cell, wrap=7 if narrow else 0)           # (three to a row)
        c.separator(factor=0.5)

    c = heading(col, "Trim Edges")
    c.row(align=True).prop(s, "trim_edges_method", expand=True)
    if s.trim_edges_method == 'CHIP':
        row = grid(c, 1 if is_narrow(context) else 2)
        row.prop(s, "trim_edges_chip_size", text="Size")
        row.prop(s, "trim_edges_chip_amount", text="Amount")
        row.prop(s, "trim_edges_chip_dent_size", text="Dent Size")
        row.prop(s, "trim_edges_chip_dents", text="Dents")
        row = c.row(align=True)
        row.prop(s, "trim_edges_chip_auto", text="Auto", toggle=True)
        row.prop(s, "trim_edges_only_cut", toggle=True)
        c.prop(s, "trim_edges_chip_meshes", text="")
    else:
        c.prop(s, "trim_edges_x", text="X")
        c.prop(s, "trim_edges_density", text="Trim Density")


def draw_support(col, context, s):
    support_tools.draw_support_tools(col, context)


def draw_infill(col, context, s):
    c = col.column(align=True)
    row = c.row(align=True)
    row.scale_y = 1.4
    row.operator("quick_infill.heal_cavity", text="Create Cavity Infill", icon='MOD_FLUIDSIM')

    c = heading(col, "Infill Presets")
    active = get_active_building_preset(s)
    for name, keys in (("Building:", (("Fast", 'BUILDING_FAST'), ("Accurate", 'BUILDING_ACCURATE'))),
                       ("Mini:", (("Large Holes", 'MINI_LARGE_HOLES'), ("Accurate", 'MINI_ACCURATE')))):
        row = c.split(factor=0.3, align=True)
        row.label(text=name)
        row = row.row(align=True)
        for text, key in keys:
            row.operator("quick_infill.infill_preset", text=text, depress=(active == key)).preset_name = key

    c = heading(col, "Infill Settings")
    split = c.split(factor=0.4, align=True)
    split.label(text="Voxel Mode")
    split.prop(s, "voxel_mode", text="")
    split = c.split(factor=0.4, align=True)
    split.label(text="Method")
    split.prop(s, "method", text="")
    c.separator(factor=1.0)
    suffixed(c, s, "target_res", "Working Res", "M")
    if s.voxel_mode == 'RESOLUTION':
        suffixed(c, s, "resolution", "Resolution", "mm")
    suffixed(c, s, "grow", "Grow", "mm")
    c.prop(s, "shrink_mult")
    c.separator(factor=1.0)
    c.prop(s, "trim_thin")

    c = heading(col, "Print Check")
    print_check_ops.draw_print_check(c, context)


TAB_DRAW = {'OFFSET': draw_offset, 'SUPPORT': draw_support, 'INFILL': draw_infill}


class QUICKINFILL_PT_sidebar(Panel):
    bl_label = "Quick Infill"
    bl_idname = "QUICKINFILL_PT_sidebar"
    bl_space_type = 'VIEW_3D'
    bl_region_type = 'UI'
    bl_category = "Quick Infill"

    def draw(self, context):
        s = context.scene.quick_infill_settings
        row = self.layout.row()
        side = row.column()
        side.ui_units_x = SIDE_UNITS         # a fixed width: the sidebar can be dragged narrow or wide
        draw_side(side, s)
        body = row.column()
        draw_top(body, s, is_narrow(context))
        title_bar(body, s)
        TAB_DRAW[s.sidebar_tab](body, context, s)


classes = (QUICKINFILL_PT_sidebar,)


def register():
    for cls in classes:
        bpy.utils.register_class(cls)


def unregister():
    for cls in reversed(classes):
        bpy.utils.unregister_class(cls)
