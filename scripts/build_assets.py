"""Builds every modelled asset, saves EventHorizon.blend and exports real-time meshes.

    blender -b --factory-startup --python scripts/build_assets.py

Ship space is metres: +X starboard, +Y forward, +Z up. Asteroids come from the Geometry
Nodes group ``EH_Asteroid``; the hull, cockpit and stations are parametric bmesh parts.
"""
import math
import os
import sys
import bmesh
import bpy
import numpy as np
from mathutils import Matrix, Vector
from mathutils.bvhtree import BVHTree
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import configuration as cfg
import cockpit_model
import landing_model
from procedural_generation import ROCK_VARIANTS

# name: (rgb, metallic, roughness, emission, panel size m, shader kind, lamp id)
# kinds: 0 generic, 2 ceramic tile, 3 display, 4 lamp, 5 radiator, 6 canopy glass, 7 chipped and stained paint
MATERIALS = {
    "hull_white": ((.50, .50, .485), 0.0, .46, 0, 2.3, 0, 0),
    "hull_grey": ((.21, .215, .22), .25, .50, 0, 1.5, 0, 0),
    "hull_dark": ((.055, .058, .063), .35, .48, 0, 1.1, 0, 0),
    "metal": ((.46, .44, .42), 1.0, .33, 0, 0, 0, 0),
    "metal_dark": ((.13, .13, .135), .9, .42, 0, 0, 0, 0),
    "bell": ((.27, .22, .19), 1.0, .36, 0, 0, 0, 0),
    "tile": ((.040, .041, .045), 0.0, .82, 0, 0, 2, 0),
    "foil": ((.68, .46, .20), 1.0, .30, 0, .55, 0, 0),
    "tank": ((.44, .44, .43), 0.0, .40, 0, 3.1, 0, 0),
    "coil": ((.58, .31, .17), 1.0, .30, 0, 0, 0, 0),
    "radiator": ((.045, .045, .05), .1, .55, 0, 0, 5, 0),
    "accent": ((.55, .15, .025), 0.0, .48, 0, 0, 0, 0),
    "marking": ((.025, .026, .028), 0.0, .55, 0, 0, 0, 0),
    "ext_glass": ((.006, .008, .010), 0.0, .06, 0, 0, 0, 0),
    "window": ((1.0, .78, .50), 0, .3, .55, 0, 4, 0),
    "nav_red": ((1.0, .06, .04), 0, .3, 5, 0, 4, 0),
    "nav_green": ((.05, 1.0, .25), 0, .3, 4, 0, 4, 0),
    "strobe": ((1.0, 1.0, 1.0), 0, .3, 4, 0, 4, 1),
    "warp_glow": ((.35, .66, 1.0), 0, .3, 2.6, 0, 4, 3),
    "engine_glow": ((.50, .68, 1.0), 0, .3, 2.2, 0, 4, 4),
    "solar": ((.012, .018, .045), .4, .18, 0, .62, 0, 0),
    "white_old": ((.36, .345, .32), 0.0, .66, 0, 2.6, 0, 0),
    # cockpit
    "ck_frame": ((.050, .052, .056), .25, .50, 0, 0, 0, 0),
    "ck_panel": ((.034, .036, .039), .10, .60, 0, 0, 0, 0),
    "ck_shell": ((.130, .148, .138), 0.0, .62, 0, 0, 7, 0),
    "ck_trim": ((.30, .30, .295), .7, .38, 0, 0, 0, 0),
    "ck_soft": ((.020, .020, .021), 0.0, .92, 0, 0, 0, 0),
    "ck_seat": ((.085, .070, .055), 0.0, .80, 0, 0, 0, 0),
    "ck_bezel": ((.012, .012, .013), 0.0, .35, 0, 0, 0, 0),
    "ck_switch": ((.40, .40, .38), .4, .40, 0, 0, 0, 0),
    "ck_yellow": ((.55, .33, .03), 0.0, .55, 0, 0, 0, 0),
    "ck_paint": ((.200, .232, .212), .05, .52, 0, 0, 7, 0),
    "ck_rail": ((.345, .375, .345), .05, .50, 0, 0, 7, 0),
    "ck_pad": ((.200, .022, .016), 0.0, .66, 0, 0, 0, 0),
    "ck_edge": ((.40, .42, .45), .80, .34, 0, 0, 0, 0),
    "ck_dark": ((.022, .024, .028), .05, .42, 0, 0, 0, 0),
    "ck_key": ((.10, .105, .115), 0.0, .50, 0, 0, 0, 0),
    "ck_copper": ((.44, .20, .10), .45, .36, 0, 0, 0, 0),
    "ck_label": ((.62, .66, .68), 0.0, .60, 0, 0, 0, 0),
    "ck_floor": ((.050, .053, .058), .2, .60, 0, 0, 0, 0),
    "ck_keylight": ((.27, .30, .32), 0.0, .48, 0, 0, 0, 0),
    "ck_cable": ((.150, .022, .016), 0.0, .50, 0, 0, 0, 0),
    "ck_red": ((.50, .035, .020), 0.0, .42, 0, 0, 0, 0),
    "ck_fabric": ((.060, .105, .140), 0.0, .88, 0, 0, 0, 0),
    "ck_lamp": ((.80, .90, 1.0), 0, .3, .16, 0, 4, 0),
    "led_green": ((.20, 1.0, .35), 0, .3, .50, 0, 4, 0),
    "screen": ((.01, .01, .01), 0, .16, 1.0, 0, 3, 0),
    "led_cyan": ((.25, .80, .95), 0, .3, .55, 0, 4, 0),
    "led_white": ((.95, .90, .80), 0, .3, .50, 0, 4, 0),
    "led_amber": ((1.0, .52, .10), 0, .3, .70, 0, 4, 0),
    "led_alarm": ((1.0, .10, .05), 0, .3, 2.0, 0, 4, 2),
    "canopy": ((1, 1, 1), 0, .03, 0, 0, 6, 0),
}


def material(name):
    """Blender material mirroring the real-time parameters, for EEVEE and Cycles."""
    m = bpy.data.materials.get("EH_" + name)
    if m:
        return m
    rgb, metal, rough, emis, panel, kind, _ = MATERIALS[name]
    m = bpy.data.materials.new("EH_" + name)
    m.use_nodes = True
    nt = m.node_tree
    b = next(n for n in nt.nodes if n.type == "BSDF_PRINCIPLED")
    b.inputs["Base Color"].default_value = (*rgb, 1)
    b.inputs["Metallic"].default_value = metal
    b.inputs["Roughness"].default_value = rough
    if emis:
        b.inputs["Emission Color"].default_value = (*rgb, 1)
        b.inputs["Emission Strength"].default_value = emis * (1 if kind == 3 else 3)
    if kind == 6:
        b.inputs["Transmission Weight"].default_value = 1
        b.inputs["IOR"].default_value = 1.02
    if panel or kind == 2:
        co = nt.nodes.new("ShaderNodeTexCoord")
        size = panel or .42
        br = nt.nodes.new("ShaderNodeTexBrick")
        br.inputs["Scale"].default_value = 1.0
        br.inputs["Brick Width"].default_value = size
        br.inputs["Row Height"].default_value = size * .55
        br.inputs["Mortar Size"].default_value = .014
        br.inputs["Color1"].default_value = (*[c * .82 for c in rgb], 1)
        br.inputs["Color2"].default_value = (*[min(1, c * 1.10) for c in rgb], 1)
        br.inputs["Mortar"].default_value = (*[c * .35 for c in rgb], 1)
        mp = nt.nodes.new("ShaderNodeMapping")
        mp.inputs["Rotation"].default_value = (math.radians(90), math.radians(8), math.radians(90))
        nz = nt.nodes.new("ShaderNodeTexNoise")
        nz.inputs["Scale"].default_value = .8
        nz.inputs["Detail"].default_value = 9
        mr = nt.nodes.new("ShaderNodeMapRange")
        mr.inputs["To Min"].default_value = max(.08, rough - .14)
        mr.inputs["To Max"].default_value = min(1, rough + .24)
        bp = nt.nodes.new("ShaderNodeBump")
        bp.inputs["Strength"].default_value = .35
        bp.inputs["Distance"].default_value = .02
        L = nt.links.new
        L(co.outputs["Object"], mp.inputs["Vector"])
        L(mp.outputs["Vector"], br.inputs["Vector"])
        L(co.outputs["Object"], nz.inputs["Vector"])
        L(nz.outputs[0], mr.inputs["Value"])
        L(mr.outputs[0], b.inputs["Roughness"])
        L(br.outputs["Color"], b.inputs["Base Color"])
        L(br.outputs["Fac"] if "Fac" in br.outputs else br.outputs[1], bp.inputs["Height"])
        bp.invert = True
        L(bp.outputs["Normal"], b.inputs["Normal"])
    m.use_fake_user = True
    return m


class Part:
    """Accumulates geometry of one named component, several materials allowed."""

    def __init__(self, name, collection, smooth=35, origin=(0, 0, 0)):
        self.name, self.col, self.smooth = name, collection, smooth
        self.bm = bmesh.new()
        self.uv = self.bm.loops.layers.uv.new("UVMap")
        self.mats = []

    def _mi(self, mat):
        if mat not in self.mats:
            self.mats.append(mat)
        return self.mats.index(mat)

    def add(self, verts, faces, mat, m=None):
        i = self._mi(mat)
        vs = [self.bm.verts.new((m @ Vector(v)) if m else v) for v in verts]
        out = []
        for f in faces:
            face = self.bm.faces.new([vs[k] for k in f])
            face.material_index = i
            face.smooth = True
            out.append(face)
        if m is not None and m.determinant() < 0:
            bmesh.ops.reverse_faces(self.bm, faces=out)
        return vs, out

    def box(self, c, s, mat, bevel=0.0, rot=None, taper=(1, 1)):
        """Box at *c* with full size *s*. taper scales the +Y end in (x, z)."""
        x, y, z = (k / 2 for k in s)
        v = []
        for sy in (-1, 1):
            tx, tz = taper if sy > 0 else (1, 1)
            v += [(-x * tx, sy * y, -z * tz), (x * tx, sy * y, -z * tz), (x * tx, sy * y, z * tz), (-x * tx, sy * y, z * tz)]
        f = [(0, 1, 2, 3), (7, 6, 5, 4), (0, 4, 5, 1), (1, 5, 6, 2), (2, 6, 7, 3), (3, 7, 4, 0)]
        m = Matrix.Translation(c) @ (rot.to_4x4() if rot is not None else Matrix())
        vs, fs = self.add(v, f, mat, m)
        if bevel:
            es = list({e for fc in fs for e in fc.edges})
            r = bmesh.ops.bevel(self.bm, geom=es, offset=bevel, segments=2, profile=.6, affect="EDGES", clamp_overlap=True)
            for fc in r["faces"]:
                fc.material_index = self._mi(mat)
                fc.smooth = True
        return vs

    def lathe(self, profile, mat, m=None, seg=32, arc=(0, 2 * math.pi)):
        """Revolve [(axial y, radius)] about Y."""
        full = arc[1] - arc[0] > 6.28
        n = seg if full else seg + 1
        v = [(r * math.cos(a), y, r * math.sin(a)) for y, r in profile
             for a in (arc[0] + (arc[1] - arc[0]) * k / seg for k in range(n))]
        f = []
        for i in range(len(profile) - 1):
            for k in range(seg):
                a, b = i * n + k, i * n + (k + 1) % n
                f.append((a, a + n, b + n, b))
        return self.add(v, f, mat, m)

    def cyl(self, p0, p1, r, mat, seg=12, r1=None, caps=True):
        p0, p1 = Vector(p0), Vector(p1)
        d = p1 - p0
        q = Vector((0, 1, 0)).rotation_difference(d.normalized()).to_matrix().to_4x4()
        r1 = r if r1 is None else r1
        prof = [(0, r), (d.length, r1)]
        if caps:
            prof = [(0, 1e-4)] + prof + [(d.length, 1e-4)]
        return self.lathe(prof, mat, Matrix.Translation(p0) @ q, seg)

    def loft(self, sections, mat, cap=True):
        """Loft octagonal hull sections [(y, half width, z low, z high, chamfer)]."""
        v, f = [], []
        for y, w, a, b, c in sections:
            v += [(-w + c, y, a), (w - c, y, a), (w, y, a + c), (w, y, b - c), (w - c, y, b), (-w + c, y, b), (-w, y, b - c), (-w, y, a + c)]
        for i in range(len(sections) - 1):
            for k in range(8):
                a, b = i * 8 + k, i * 8 + (k + 1) % 8
                f.append((a, a + 8, b + 8, b))
        if cap:
            f.append(tuple(range(8)))
            n = (len(sections) - 1) * 8
            f.append(tuple(n + k for k in reversed(range(8))))
        return self.add(v, f, mat)

    def quad_uv(self, pts, uvs, mat):
        _, fs = self.add(pts, [(0, 1, 2, 3)], mat)
        for loop, uv in zip(fs[0].loops, uvs):
            loop[self.uv].uv = uv
        return fs[0]

    def text(self, s, size, m, mat):
        """Extruded stencil text; local X runs along the text, local Z is outward."""
        c = bpy.data.curves.new("t", "FONT")
        c.body, c.size, c.align_x, c.align_y = s, size, "CENTER", "CENTER"
        o = bpy.data.objects.new("t", c)
        bpy.context.scene.collection.objects.link(o)
        bpy.context.view_layer.update()
        me = o.evaluated_get(bpy.context.evaluated_depsgraph_get()).to_mesh()
        self.add([v.co[:] for v in me.vertices], [tuple(p.vertices) for p in me.polygons], mat, m)
        o.to_mesh_clear()
        bpy.data.objects.remove(o)
        bpy.data.curves.remove(c)

    def finish(self, recalc=True, subdivide=0):
        bm = self.bm
        if recalc:
            bmesh.ops.recalc_face_normals(bm, faces=bm.faces)
        if subdivide:       # extra vertices let baked occlusion vary across big plates
            for _ in range(5):
                es = [e for e in bm.edges if e.calc_length() > subdivide]
                if not es:
                    break
                bmesh.ops.subdivide_edges(bm, edges=es, cuts=1)
        me = bpy.data.meshes.new(self.name)
        bm.to_mesh(me)
        bm.free()
        for n in self.mats:
            me.materials.append(material(n))
        me.set_sharp_from_angle(angle=math.radians(self.smooth))
        o = bpy.data.objects.new(self.name, me)
        self.col.objects.link(o)
        return o


def collection(name, parent=None):
    c = bpy.data.collections.new(name)
    (parent or bpy.context.scene.collection).children.link(c)
    return c


# ------------------------------------------------------------------ spacecraft exterior
def build_hull(col):
    V, R = Vector, Matrix.Rotation
    # Command module
    p = Part("Hull_CommandModule", col)
    p.loft([(11.6, 2.5, -1.7, 2.1, .8), (12.4, 3.1, -2.0, 2.6, .9), (16.6, 3.3, -2.1, 2.9, .95), (19.6, 3.15, -2.0, 2.95, .95),
            (20.6, 2.95, -1.9, 1.75, .7), (24.2, 2.05, -1.4, 1.22, .5), (26.6, 1.15, -.95, .45, .32), (27.6, .55, -.62, -.02, .2)], "hull_white")
    p.loft([(12.6, 2.25, -2.42, -1.9, .22), (16.6, 2.45, -2.55, -1.9, .22), (21.0, 2.1, -2.3, -1.6, .22), (25.2, 1.2, -1.55, -1.0, .18), (27.4, .5, -.85, -.5, .1)], "tile")
    p.loft([(17.2, 3.34, .55, .95, .02), (19.7, 3.19, .55, .95, .02)], "accent")
    p.box((0, 27.9, -.32), (.42, .9, .42), "hull_dark", .05)
    for x in (-.32, .32):
        p.cyl((x, 27.3, -.2), (x * 1.6, 30.2, .02), .035, "metal", 8, .012)
    p.cyl((0, 27.8, -.32), (0, 31.4, -.32), .05, "metal", 8, .015)
    for sx in (-1, 1):
        m = Matrix.Translation((sx * 3.33, 14.9, 1.0)) @ R(math.radians(90) * sx, 4, "Z") @ R(math.radians(90), 4, "X")
        p.text("ISV MERIDIAN", .62, m, "marking")
        m = Matrix.Translation((sx * 3.33, 14.9, .35)) @ R(math.radians(90) * sx, 4, "Z") @ R(math.radians(90), 4, "X")
        p.text("EH-07  DEEP SPACE SURVEY", .25, m, "marking")
        for y in (13.2, 14.0, 16.9):
            p.box((sx * 3.29, y, -.55), (.06, .42, .30), "window", .02)
            p.box((sx * 3.26, y, -.55), (.10, .56, .44), "hull_dark", .03)
        p.box((sx * 3.2, 18.4, -.9), (.30, 1.3, .8), "hull_grey", .06)          # avionics access hatches
    p.finish(subdivide=1.3)

    # Canopy fairing: faceted dark glazing with frames, matching the interior strut layout
    p = Part("Hull_Canopy", col)
    base = [(-2.1, 20.5, 1.72), (-1.72, 22.4, 1.52), (-.72, 23.85, 1.38), (.72, 23.85, 1.38), (1.72, 22.4, 1.52), (2.1, 20.5, 1.72)]
    top = [(-1.35, 20.35, 2.98), (-1.12, 21.7, 2.88), (-.5, 22.55, 2.76), (.5, 22.55, 2.76), (1.12, 21.7, 2.88), (1.35, 20.35, 2.98)]
    for i in range(5):
        p.add([base[i], base[i + 1], top[i + 1], top[i]], [(0, 1, 2, 3)], "ext_glass")
    p.add(top, [(0, 1, 2, 3, 4, 5)], "hull_grey")
    for i in range(6):
        p.cyl(base[i], top[i], .085, "hull_grey", 8)
    for a in (base, top):
        for i in range(5):
            p.cyl(a[i], a[i + 1], .085, "hull_grey", 8)
    p.finish()

    # Habitation / laboratory drum with collar, windows, airlock and docking port
    p = Part("Hull_Habitat", col)
    p.lathe([(11.9, 1.9), (11.4, 2.5), (10.9, 2.5), (10.7, 3.1), (10.1, 3.42), (6.6, 3.45), (6.5, 3.52), (6.1, 3.52), (6.0, 3.45), (1.0, 3.45), (.5, 3.1), (.1, 2.2), (.1, .5)], "hull_white", seg=40)
    p.lathe([(10.15, 3.5), (10.15, 3.56), (9.9, 3.56), (9.9, 3.5)], "accent", seg=40)
    p.lathe([(5.8, 3.47), (5.8, 3.55), (1.3, 3.55), (1.3, 3.47)], "tile", seg=20, arc=(math.pi * 1.15, math.pi * 1.85))
    for k in range(5):
        for sx in (0, math.pi):
            a = sx + math.radians(8)
            p.box((3.43 * math.cos(a), 2.2 + 1.7 * k, 3.43 * math.sin(a)), (.12, .52, .34), "window", .03)
            p.box((3.40 * math.cos(a), 2.2 + 1.7 * k, 3.40 * math.sin(a)), (.14, .70, .50), "hull_dark", .04)
    up = R(math.radians(90), 4, "X")
    p.lathe([(3.2, 1.25), (4.15, 1.25), (4.25, 1.15), (4.25, .98), (4.1, .95), (4.1, .1)], "hull_grey", Matrix.Translation((0, 8.2, 0)) @ up, 28)
    p.lathe([(4.26, 1.12), (4.38, 1.12), (4.38, 1.02), (4.26, 1.02)], "metal", Matrix.Translation((0, 8.2, 0)) @ up, 28)
    for k in range(3):
        a = k * 2.0944
        p.box((1.0 * math.cos(a), 8.2 + 1.0 * math.sin(a), 4.42), (.3, .3, .22), "metal", .03, R(a, 3, "Z"))
    p.box((3.55, 8.4, -.6), (.5, 1.9, 2.3), "hull_grey", .12)                      # airlock housing
    p.lathe([(0, .72), (.1, .72), (.13, .62), (.05, .55), (.05, .05)], "hull_dark", Matrix.Translation((3.8, 8.4, -.6)) @ R(math.radians(-90), 4, "Z"), 24)
    p.cyl((3.95, 7.6, -1.5), (3.95, 7.6, .3), .03, "ck_yellow", 6)
    p.cyl((3.95, 9.2, -1.5), (3.95, 9.2, .3), .03, "ck_yellow", 6)
    for k in range(9):                                                               # external equipment
        a = math.radians(60 + 11 * (k % 5) + (k // 5) * 170)
        p.box((3.55 * math.cos(a), 1.4 + (k * 1.37) % 4.6, 3.55 * math.sin(a)), (.5, .8 + .2 * (k % 3), .30), "hull_grey" if k % 2 else "hull_dark", .05, R(-a, 3, "Y") if False else R(math.pi / 2 - a, 3, "Y"))
    p.finish(subdivide=1.3)

    # Spine truss and utility conduits
    p = Part("Hull_Truss", col)
    c4 = [(1.45, 1.45), (-1.45, 1.45), (-1.45, -1.45), (1.45, -1.45)]
    for x, z in c4:
        p.cyl((x, .6, z), (x, -25, z), .13, "metal_dark", 10)
    ys = [0.0 - 2.5 * k for k in range(11)]
    for j, y in enumerate(ys):
        for k in range(4):
            a, b = c4[k], c4[(k + 1) % 4]
            p.cyl((a[0], y, a[1]), (b[0], y, b[1]), .075, "metal_dark", 8)
            if j < 10:
                q, r = (a, b) if j % 2 else (b, a)
                p.cyl((q[0], y, q[1]), (r[0], y - 2.5, r[1]), .055, "metal", 8)
    p.cyl((0, .4, 0), (0, -25, 0), .72, "hull_grey", 20)
    for a, r in ((.5, .16), (2.1, .11), (3.9, .14), (5.2, .09)):
        p.cyl((.95 * math.cos(a), .3, .95 * math.sin(a)), (.95 * math.cos(a), -25, .95 * math.sin(a)), r, "coil" if r < .12 else "metal", 10)
    p.finish()

    p = Part("Hull_Tanks", col)
    for k in range(4):
        a = math.radians(45 + 90 * k)
        x, z = 3.35 * math.cos(a), 3.35 * math.sin(a)
        prof = [(-5.0 - 1.55 * math.cos(t), 1.55 * math.sin(t)) for t in np.linspace(.03, math.pi / 2, 9)]
        prof = [(-5.5 + 1.5 - 1.5 * (1 - math.sin(t)), 1.5 * math.cos(t)) for t in np.linspace(math.pi / 2 - .02, 0, 9)] + \
               [(-12.0 - 1.5 * math.sin(t), 1.5 * math.cos(t)) for t in np.linspace(0, math.pi / 2 - .02, 9)]
        p.lathe(prof, "tank" if k % 2 else "foil", Matrix.Translation((x, 0, z)), 28)
        for y in (-6.0, -11.2):
            p.lathe([(y, 1.51), (y, 1.60), (y - .3, 1.60), (y - .3, 1.51)], "metal_dark", Matrix.Translation((x, 0, z)), 28)
            p.cyl((x * .72, y - .15, z * .72), (1.45 * math.copysign(1, x), y - .15, 1.45 * math.copysign(1, z)), .10, "metal", 8)
    p.finish()

    # Warp assembly: two segmented field rings carried on swept pylons
    for idx, y0 in enumerate((-3.5, -15.5)):
        p = Part(f"Warp_Ring_{idx + 1}", col)
        RR, N = 13.5, 72
        gaps = 3
        for g in range(gaps):
            a0 = 2 * math.pi * g / gaps + .075 + math.pi / 6
            a1 = 2 * math.pi * (g + 1) / gaps - .075 + math.pi / 6
            prof = [(-.95, -.10), (-.62, .42), (.62, .42), (.95, -.10), (.70, -.52), (-.70, -.52)]
            n = N // gaps
            v, f = [], []
            for k in range(n + 1):
                a = a0 + (a1 - a0) * k / n
                v += [((RR + dr) * math.cos(a), y0 + dy, (RR + dr) * math.sin(a)) for dy, dr in prof]
            for k in range(n):
                for j in range(6):
                    b = (j + 1) % 6
                    f.append((k * 6 + j, k * 6 + b, k * 6 + 6 + b, k * 6 + 6 + j))
            f += [tuple(range(6)), tuple(n * 6 + j for j in reversed(range(6)))]
            p.add(v, f, "hull_grey")
            # Field coils and the inner emitter strip
            nc = 11
            for k in range(nc):
                a = a0 + (a1 - a0) * (k + .5) / nc
                rot = R(-a, 3, "Y")
                p.box(((RR + .02) * math.cos(a), y0, (RR + .02) * math.sin(a)), (1.18, 1.36, .62), "hull_dark" if k % 3 else "hull_white", .08, rot)
                for dy in (-.86, .86):
                    p.box(((RR - .06) * math.cos(a), y0 + dy, (RR - .06) * math.sin(a)), (.52, .34, 1.35), "coil", .05, rot)
            for k in range(nc - 1):
                aa = [a0 + (a1 - a0) * (k + .74 + .52 * u / 4) / nc for u in range(5)]
                for u in range(4):
                    q = []
                    for a, yy in ((aa[u], -.16), (aa[u + 1], -.16), (aa[u + 1], .16), (aa[u], .16)):
                        q.append(((RR - .535) * math.cos(a), y0 + yy, (RR - .535) * math.sin(a)))
                    p.add(q, [(0, 1, 2, 3)], "warp_glow")
            for e in (a0, a1):                                                       # end caps
                p.box((RR * math.cos(e), y0, RR * math.sin(e)), (1.35, 2.1, .42), "metal_dark", .1, R(-e, 3, "Y"))
        for g in range(gaps):                                                       # pylons at segment middles
            a = 2 * math.pi * (g + .5) / gaps + math.pi / 6
            c, s = math.cos(a), math.sin(a)
            inner = Vector((2.0 * c, y0 + (1.7 if idx else -1.7), 2.0 * s))
            outer = Vector(((RR - .5) * c, y0, (RR - .5) * s))
            t = Vector((-s, 0, c))
            v = []
            for q, w, d in ((inner, 1.7, .32), (inner.lerp(outer, .5), 1.15, .22), (outer, .85, .16)):
                v += [q + Vector((0, w, 0)), q + t * d, q - Vector((0, w, 0)), q - t * d]
            f = [(4 * i + j, 4 * i + (j + 1) % 4, 4 * i + 4 + (j + 1) % 4, 4 * i + 4 + j) for i in range(2) for j in range(4)]
            p.add(v, f + [(0, 1, 2, 3), (11, 10, 9, 8)], "hull_white")
            p.cyl(inner + t * .55, outer + t * .22, .07, "coil", 8)
            p.lathe([(-1.4, .9), (-1.2, 1.15), (1.2, 1.15), (1.4, .9)], "hull_dark", Matrix.Translation((2.2 * c, inner.y, 2.2 * s)), 14)
        p.finish(recalc=True, subdivide=1.6)

    # Radiators
    p = Part("Hull_Radiators", col)
    for k in range(4):
        a = math.radians(45 + 90 * k)
        c, s = math.cos(a), math.sin(a)
        rot = Matrix(((c, 0, -s), (0, 1, 0), (s, 0, c)))
        for j in range(3):
            r = 4.3 + 2.55 * j
            p.box((r * c, -23.6, r * s), (2.35, 5.6 - .5 * j, .09), "radiator", 0, rot)
            for e in (-1, 1):
                p.box((r * c, -23.6 + e * (2.85 - .25 * j), r * s), (2.4, .12, .17), "metal", 0, rot)
        p.cyl((1.6 * c, -23.6, 1.6 * s), (10.6 * c, -23.6, 10.6 * s), .10, "metal", 8)
    p.finish(subdivide=1.5)

    # Propulsion block, bells and thrust structure
    p = Part("Hull_Engines", col)
    p.loft([(-24.6, 2.0, -2.0, 2.0, .8), (-25.4, 3.0, -2.6, 3.2, 1.0), (-28.4, 3.2, -2.7, 3.4, 1.1), (-29.4, 2.6, -2.2, 2.9, .9)], "hull_white")
    p.loft([(-26.2, 3.3, -2.75, 3.4, 1.12), (-26.9, 3.32, -2.78, 3.45, 1.12)], "accent", False)
    from renderer_constants import ENGINES
    for x, y, z in ENGINES:
        T = Matrix.Translation((x, 0, z))
        p.lathe([(-29.2, .75), (-29.7, .85), (-29.9, .42), (-30.2, .34), (-30.6, .50), (-31.3, .80), (-32.2, 1.02), (y, 1.17)], "bell", T, 36)
        p.lathe([(y, 1.17), (y, 1.10), (-32.2, .95), (-31.3, .73), (-30.7, .46)], "metal_dark", T, 36)
        p.lathe([(-30.72, .47), (-30.70, .01)], "engine_glow", T, 24)
        for k in range(6):
            a = k * math.pi / 3
            p.lathe([(-31.0 - .5 * k / 6, 1.0), (-31.05 - .5 * k / 6, 1.0)], "metal", T, 8) if False else None
            p.cyl((x + .8 * math.cos(a), -29.5, z + .8 * math.sin(a)), (x + .98 * math.cos(a), -32.0, z + .98 * math.sin(a)), .035, "metal", 6)
    p.finish(subdivide=1.4)

    # Reaction control clusters, dish, sensors, antennas, lamps
    p = Part("Hull_Systems", col)
    for y, r in ((12.0, 2.75), (-27.2, 3.05)):
        for k in range(4):
            a = math.radians(45 + 90 * k)
            b = Vector((r * math.cos(a), y, r * math.sin(a)))
            o = Vector((math.cos(a), 0, math.sin(a)))
            p.box(b + o * .1, (.62, .8, .62), "hull_dark", .08, R(-a, 3, "Y"))
            for d in (Vector((0, 1, 0)), Vector((0, -1, 0)), Vector((-o.z, 0, o.x)), Vector((o.z, 0, -o.x))):
                q = b + o * .30 + d * .32
                p.cyl(q, q + d * .34, .075, "bell", 12, .16, caps=False)
    dish = Matrix.Translation((0, 3.4, 6.6)) @ R(math.radians(-38), 4, "X") @ R(math.radians(90), 4, "X")
    p.lathe([(.62 * (r / 1.7) ** 2, r) for r in np.linspace(.03, 1.7, 9)] + [(.58 * (r / 1.7) ** 2 - .05, r) for r in np.linspace(1.7, .03, 9)], "hull_white", dish, 36)
    p.cyl((0, 3.4, 3.3), (0, 3.4, 6.5), .11, "metal", 10)
    f = dish @ Vector((0, 1.35, 0))
    for k in range(3):
        p.cyl(dish @ Vector((1.2 * math.cos(k * 2.09), .32, 1.2 * math.sin(k * 2.09))), f, .025, "metal", 6)
    p.cyl(f, dish @ Vector((0, 1.55, 0)), .10, "metal_dark", 10)
    for x in (-1.6, 1.6):
        p.cyl((x, 1.0, 3.0), (x * 2.2, -.8, 7.4), .03, "metal", 6, .012)
    p.lathe([(0, .02), (.02, .52), (.55, .52), (.75, .34), (.8, .02)], "hull_dark", Matrix.Translation((0, 21.8, -2.15)) @ R(math.radians(-90), 4, "X"), 20)
    p.box((0, 6.0, -3.75), (1.5, 2.6, .7), "hull_dark", .1)                           # belly sensor array
    for k in range(3):
        p.cyl((0, 5.2 + .8 * k, -4.05), (0, 5.2 + .8 * k, -4.22), .26, "ext_glass", 16)
    lamp = lambda c, m, s=.17: (p.box(c, (s, s, s), m, .03))
    for y in (-3.5, -15.5):
        lamp((-13.96, y, .02), "nav_red")
        lamp((13.96, y, .02), "nav_green")
    lamp((0, -28.9, 3.52), "strobe")
    lamp((0, 11.2, -2.62), "strobe")
    lamp((0, 16.0, 2.98), "strobe", .13)
    p.finish()


# ------------------------------------------------------------------ cockpit interior
# ------------------------------------------------------------------ stations
def build_station(col):
    """Erebus: a spun-down research ring with a missing arc and torn solar wings."""
    R = Matrix.Rotation
    p = Part("Station_Erebus", col)
    p.lathe([(-34, .3), (-34, 4.5), (-30, 6.5), (-12, 6.5), (-10, 5), (10, 5), (12, 7), (28, 7), (32, 4), (40, 3), (40, .3)], "white_old", seg=32)
    p.lathe([(-20, 6.55), (-20, 7.0), (-16, 7.0), (-16, 6.55)], "hull_dark", seg=32)
    p.lathe([(15, 7.05), (15, 7.3), (17, 7.3), (17, 7.05)], "accent", seg=32)
    v, f, n, arc = [], [], 56, 5.05
    RR, r = 52, 5.2
    for k in range(n + 1):
        a = .5 + arc * k / n
        v += [((RR + r * math.cos(b)) * math.cos(a), r * .9 * math.sin(b), (RR + r * math.cos(b)) * math.sin(a)) for b in (2 * math.pi * j / 14 for j in range(14))]
    f = [(k * 14 + j, k * 14 + (j + 1) % 14, k * 14 + 14 + (j + 1) % 14, k * 14 + 14 + j) for k in range(n) for j in range(14)]
    p.add(v, f, "white_old")
    for k in range(18):
        a = .5 + arc * (k + .5) / 18
        p.box((RR * math.cos(a), 0, RR * math.sin(a)), (11.2, 11, 1.1), "hull_grey" if k % 2 else "hull_dark", .2, R(-a, 3, "Y"))
        if k in (4, 5, 11):
            p.box(((RR - 5.4) * math.cos(a + .06), 1.2, (RR - 5.4) * math.sin(a + .06)), (.4, 1.6, 1.4), "window", .05, R(-a, 3, "Y"))
    for a in (.9, 2.3, 3.7, 5.1):
        c, s = math.cos(a), math.sin(a)
        for o in (-1.4, 1.4):
            p.cyl((5 * c, o, 5 * s), (47 * c, o, 47 * s), .55, "metal_dark", 10)
        for k in range(9):
            q0, q1 = 6 + 4.5 * k, 10.5 + 4.5 * k
            p.cyl((q0 * c, -1.4 if k % 2 else 1.4, q0 * s), (q1 * c, 1.4 if k % 2 else -1.4, q1 * s), .25, "metal", 6)
    rng = np.random.default_rng(4)
    for k in range(26):                                                         # torn ends and drifting plates
        e = .5 if k % 2 else .5 + arc
        a = e + (-1 if k % 2 else 1) * abs(rng.normal(0, .10))
        rot = R(rng.uniform(0, 6), 3, "X") @ R(rng.uniform(0, 6), 3, "Z")
        p.box((RR * math.cos(a) + rng.normal(0, 4), rng.normal(0, 4), RR * math.sin(a) + rng.normal(0, 4)), tuple(rng.uniform(.3, 3.2, 3) * [1, 1, .15]), "hull_grey" if k % 3 else "metal_dark", 0, rot)
    for sx in (-1, 1):
        p.cyl((0, -26, 0), (sx * 60, -26, 0), .6, "metal", 10)
        for j in range(5):
            if (sx, j) == (1, 3):
                continue
            tilt = .4 + (.5 if (sx, j) == (1, 4) else 0)
            p.box((sx * (16 + 10 * j), -26, 0), (9.2, 20, .25), "solar", 0, R(tilt, 3, "Y") if sx > 0 else R(.4, 3, "Y"))
    p.lathe([(2.4 * (q / 8) ** 2, q) for q in np.linspace(.1, 8, 9)] + [(2.3 * (q / 8) ** 2 - .2, q) for q in np.linspace(8, .1, 9)], "white_old", Matrix.Translation((0, 42, 0)), 32)
    p.box((0, -34.5, 0), (.8, .8, .8), "strobe", .1)
    p.finish(subdivide=5)


def build_satellite(col):
    R = Matrix.Rotation
    p = Part("Satellite_Relay", col)
    p.box((0, 0, 0), (2.2, 3.4, 2.2), "foil", .08)
    p.box((0, 1.9, 0), (1.7, .5, 1.7), "hull_dark", .06)
    for sx in (-1, 1):
        p.cyl((sx * 1.1, 0, 0), (sx * 9.6, 0, 0), .06, "metal", 8)
        for j in range(4 if sx < 0 else 3):
            p.box((sx * (2.8 + 2.05 * j), 0, 0), (1.9, 2.9, .05), "solar", 0, R(.35, 3, "X"))
    d = Matrix.Translation((0, 2.4, .2)) @ R(.35, 4, "X")
    p.lathe([(.7 * (q / 1.9) ** 2, q) for q in np.linspace(.05, 1.9, 9)] + [(.66 * (q / 1.9) ** 2 - .05, q) for q in np.linspace(1.9, .05, 9)], "white_old", d, 32)
    for k in range(3):
        a = k * 2.094
        p.cyl(d @ Vector((1.4 * math.cos(a), .4, 1.4 * math.sin(a))), d @ Vector((0, 1.7, 0)), .025, "metal", 6)
    p.cyl((.7, -1.7, .7), (1.5, -5.2, 1.4), .03, "metal", 6)
    p.cyl((-.7, -1.7, .7), (-1.9, -4.3, .9), .03, "metal", 6)
    p.box((0, -1.85, 0), (.9, .3, .9), "bell", .05)
    p.finish(subdivide=1.0)


# ------------------------------------------------------------------ asteroid Geometry Nodes
def asteroid_nodes():
    """Geometry Nodes group: icosphere displaced by coarse lobes, facets, craters and grit."""
    g = bpy.data.node_groups.new("EH_Asteroid", "GeometryNodeTree")
    s = g.interface.new_socket
    s("Geometry", in_out="OUTPUT", socket_type="NodeSocketGeometry")
    for n, t, v in (("Seed", "NodeSocketFloat", 0.0), ("Subdivisions", "NodeSocketInt", 4), ("Elongation", "NodeSocketVector", (1, 1, 1)), ("Roughness", "NodeSocketFloat", 1.0)):
        s(n, in_out="INPUT", socket_type=t).default_value = v
    N, L = g.nodes.new, g.links.new
    gi, go = N("NodeGroupInput"), N("NodeGroupOutput")
    ico = N("GeometryNodeMeshIcoSphere")
    L(gi.outputs["Subdivisions"], ico.inputs["Subdivisions"])
    pos = N("GeometryNodeInputPosition")

    def math_(op, a, b, c=None):
        m = N("ShaderNodeMath")
        m.operation = op
        for i, x in enumerate((a, b, c)):
            if x is None:
                continue
            if isinstance(x, (int, float)):
                m.inputs[i].default_value = x
            else:
                L(x, m.inputs[i])
        return m.outputs[0]

    def noise(scale, detail, offs, rough=.55):
        n = N("ShaderNodeTexNoise")
        n.noise_dimensions = "4D"
        n.inputs["Scale"].default_value = scale
        n.inputs["Detail"].default_value = detail
        n.inputs["Roughness"].default_value = rough
        L(pos.outputs[0], n.inputs["Vector"])
        L(math_("ADD", gi.outputs["Seed"], offs), n.inputs["W"])
        return math_("SUBTRACT", n.outputs[0], .5)

    def voronoi(scale, offs, feature="SMOOTH_F1"):
        n = N("ShaderNodeTexVoronoi")
        n.voronoi_dimensions = "4D"
        n.feature = feature
        n.inputs["Scale"].default_value = scale
        if "Smoothness" in n.inputs:
            n.inputs["Smoothness"].default_value = .35
        L(pos.outputs[0], n.inputs["Vector"])
        L(math_("ADD", gi.outputs["Seed"], offs), n.inputs["W"])
        return n.outputs["Distance"]
    h = math_("MULTIPLY", noise(.75, 1.0, 3.1), 1.55)
    h = math_("ADD", h, math_("MULTIPLY", math_("SUBTRACT", voronoi(1.05, 9.7), .45), .50))       # broad facets
    crater = math_("MINIMUM", math_("SUBTRACT", math_("MULTIPLY", voronoi(1.9, 21.3, "F1"), 1.0), .34), 0.0)
    h = math_("ADD", h, math_("MULTIPLY", crater, .85))                                               # bowl craters
    h = math_("ADD", h, math_("MULTIPLY", math_("MULTIPLY", noise(2.6, 5.0, 40.0), .34), gi.outputs["Roughness"]))
    r = math_("MAXIMUM", math_("ADD", h, 1.0), .25)
    sc = N("ShaderNodeVectorMath")
    sc.operation = "SCALE"
    L(pos.outputs[0], sc.inputs[0])
    L(r, sc.inputs["Scale"])
    el = N("ShaderNodeVectorMath")
    el.operation = "MULTIPLY"
    L(sc.outputs[0], el.inputs[0])
    L(gi.outputs["Elongation"], el.inputs[1])
    sp = N("GeometryNodeSetPosition")
    L(ico.outputs["Mesh"], sp.inputs["Geometry"])
    L(el.outputs[0], sp.inputs["Position"])
    sm = N("GeometryNodeSetShadeSmooth")
    L(sp.outputs[0], sm.inputs[0])
    L(sm.outputs[0], go.inputs[0])
    for i, n in enumerate(g.nodes):
        n.location = (220 * (i % 9), -260 * (i // 9))
    g.use_fake_user = True
    return g


def rock_material(group):
    """Dark, mottled regolith for the .blend. Added after export, because the simulator shades rocks itself."""
    m = bpy.data.materials.new("EH_rock")
    m.use_nodes = True
    N, L = m.node_tree.nodes.new, m.node_tree.links.new
    b = next(n for n in m.node_tree.nodes if n.type == "BSDF_PRINCIPLED")
    b.inputs["Roughness"].default_value = .95
    big, fine, ramp, bump = N("ShaderNodeTexNoise"), N("ShaderNodeTexNoise"), N("ShaderNodeValToRGB"), N("ShaderNodeBump")
    co = N("ShaderNodeTexCoord")
    for n, s in ((big, 2.2), (fine, 26.0)):
        n.inputs["Scale"].default_value, n.inputs["Detail"].default_value = s, 8
        L(co.outputs["Object"], n.inputs["Vector"])
    ramp.color_ramp.elements[0].position, ramp.color_ramp.elements[1].position = .32, .72
    ramp.color_ramp.elements[0].color, ramp.color_ramp.elements[1].color = (.045, .040, .036, 1), (.17, .15, .13, 1)
    bump.inputs["Strength"].default_value, bump.inputs["Distance"].default_value = .5, .03
    L(big.outputs[0], ramp.inputs[0])
    L(ramp.outputs[0], b.inputs["Base Color"])
    L(fine.outputs[0], bump.inputs["Height"])
    L(bump.outputs[0], b.inputs["Normal"])
    out = next(n for n in group.nodes if n.type == "GROUP_OUTPUT")
    link = out.inputs[0].links[0]
    src = link.from_socket
    sm = group.nodes.new("GeometryNodeSetMaterial")
    sm.inputs["Material"].default_value = m
    group.links.new(src, sm.inputs[0])
    group.links.new(sm.outputs[0], out.inputs[0])


def build_rocks(col):
    g = asteroid_nodes()
    rng = np.random.default_rng(2024)
    ids = {i.name: i.identifier for i in g.interface.items_tree if i.in_out == "INPUT"}
    out = []
    for i in range(ROCK_VARIANTS + 1):
        nucleus = i == ROCK_VARIANTS
        me = bpy.data.meshes.new(f"Asteroid_{i:02d}")
        o = bpy.data.objects.new("Comet_Nucleus" if nucleus else f"Asteroid_{i:02d}", me)
        col.objects.link(o)
        o.location = (90 + 4 * (i % 5), -20 + 4 * (i // 5), 0)
        m = o.modifiers.new("EH_Asteroid", "NODES")
        m.node_group = g
        el = Vector((1.55, .82, .74)) if nucleus else Vector(rng.uniform([.8, .62, .55], [1.35, 1.0, .95]))
        o["eh_el"] = el
        for n, v in (("Seed", float(i) * 13.7 + 2), ("Elongation", el), ("Roughness", float(rng.uniform(.7, 1.3)))):
            _set_input(m, ids[n], v)
        out.append((o, m, ids["Subdivisions"]))
    return out


def _set_input(mod, ident, value):
    """Geometry Nodes modifier inputs moved from custom properties to RNA in recent versions."""
    try:
        if ident in mod.keys():
            mod[ident] = value
            return
    except Exception:
        pass
    getattr(mod.properties.inputs, ident).value = value


# ------------------------------------------------------------------ export
def soup(objects):
    """Triangle soup with smooth corner normals and material attributes."""
    dg = bpy.context.evaluated_depsgraph_get()
    P, N, C, M, X = [], [], [], [], []
    for o in objects:
        e = o.evaluated_get(dg)
        me = e.to_mesh()
        me.calc_loop_triangles()
        nt = len(me.loop_triangles)
        if not nt:
            continue
        lt = np.empty(nt * 3, np.int32)
        me.loop_triangles.foreach_get("loops", lt)
        mi = np.empty(nt, np.int32)
        me.loop_triangles.foreach_get("material_index", mi)
        vi = np.empty(len(me.loops), np.int32)
        me.loops.foreach_get("vertex_index", vi)
        co = np.empty(len(me.vertices) * 3, np.float32)
        me.vertices.foreach_get("co", co)
        no = np.empty(len(me.loops) * 3, np.float32)
        me.corner_normals.foreach_get("vector", no)
        P.append(co.reshape(-1, 3)[vi[lt]])
        N.append(no.reshape(-1, 3)[lt])
        uv = np.zeros((len(me.loops), 2), np.float32)
        if me.uv_layers:
            me.uv_layers[0].uv.foreach_get("vector", uv.ravel() if False else (tmp := np.empty(len(me.loops) * 2, np.float32)))
            uv = tmp.reshape(-1, 2)
        names = [m.name[3:] for m in me.materials if m] or ["metal"]
        tab = np.array([[*MATERIALS[n][0], *MATERIALS[n][1:]] for n in names], np.float32)   # rgb metal rough emis panel kind id
        t = np.repeat(tab[np.clip(mi, 0, len(names) - 1)], 3, 0)
        C.append(t[:, :4])
        M.append(np.column_stack([t[:, 4:7], np.ones(len(t))]))
        X.append(np.column_stack([uv[lt], t[:, 7:9]]))
        e.to_mesh_clear()
    return [np.concatenate(a).astype(np.float32) for a in (P, N, C, M, X)]


def bake_ao(P, N, rays, dist, floor=.08):
    """Hemisphere occlusion per unique corner."""
    key = np.round(np.column_stack([P * 400, N * 12])).astype(np.int64)
    _, first, inv = np.unique(key, axis=0, return_index=True, return_inverse=True)
    tree = BVHTree.FromPolygons([tuple(p) for p in P.tolist()], [(i, i + 1, i + 2) for i in range(0, len(P), 3)])
    k = np.arange(rays) + .5
    z, a = np.sqrt(1 - k / rays), k * 2.399963
    r = np.sqrt(1 - z * z)
    ao = np.empty(len(first))
    for j, f in enumerate(first):
        n = Vector(N[f])
        t = n.orthogonal().normalized()
        b = n.cross(t)
        o = Vector(P[f]) + n * dist * .004
        s = 0.0
        for q in range(rays):
            h = tree.ray_cast(o, t * (r[q] * math.cos(a[q])) + b * (r[q] * math.sin(a[q])) + n * z[q], dist)
            s += 1.0 if h[0] is None else (h[3] / dist) ** .7 * .8
        ao[j] = floor + (1 - floor) * s / rays
    return ao[inv.ravel()].astype(np.float32), len(first)


def export(objects, path, ao=0, dist=1.0, normalise=False, eye=None):
    P, N, C, M, X = soup(objects)
    if eye is not None:         # nearest first, so hidden surfaces are rejected before they are shaded
        o = np.argsort(np.linalg.norm(P.reshape(-1, 3, 3) - eye, axis=2).min(1), kind="stable")
        P, N, C, M, X = (a.reshape(len(o), 3, -1)[o].reshape(len(o) * 3, -1) for a in (P, N, C, M, X))
    if normalise:
        P /= np.linalg.norm(P, axis=1).max()
    if ao:
        M[:, 3], _ = bake_ao(P, N, ao, dist)
    os.makedirs(os.path.dirname(path), exist_ok=True)
    np.savez_compressed(path, pos=P, nrm=N, col=C, prm=M, ext=X)
    print(f"EXPORT {os.path.basename(path)}: {len(P) // 3} tris")


def build_landing(root, A):
    """Lander and rover. Returns their collections so the .blend can lay them out."""
    out = [collection(n, root) for n in ("Lander Halcyon", "Halcyon Cabin", "Halcyon Glass", "Rover Sandpiper", "Rover Wheel")]
    lander, cabin, glass, rover, wheel = out
    landing_model.build_lander(Part, lander)
    landing_model.build_cabin(Part, cabin, glass)
    landing_model.build_rover(Part, rover)
    landing_model.build_wheel(Part, wheel)
    bpy.context.view_layer.update()
    export(lander.objects, f"{A}/landing/lander.npz", 24, 1.6)
    export(cabin.objects, f"{A}/landing/cabin.npz", 28, .5, eye=landing_model.Lander.EYE)
    export(glass.objects, f"{A}/landing/cabin_glass.npz")
    export(rover.objects, f"{A}/landing/rover.npz", 28, .8, eye=landing_model.Rover.EYE)
    export(wheel.objects, f"{A}/landing/wheel.npz", 20, .25)
    return out


def main():
    bpy.ops.wm.read_factory_settings(use_empty=True)
    A = os.path.join(cfg.ROOT, "assets")
    root = collection("EVENT HORIZON")
    if "landing" in sys.argv:           # quick rebuild of the landing craft only; the .blend is left alone
        build_landing(root, A)
        print("LANDING ASSETS OK")
        sys.exit()
    hull, cock, glass = collection("Spacecraft Exterior", root), collection("Cockpit", root), collection("Cockpit Glass", root)
    stat, sat, rock = collection("Erebus Station", root), collection("Relay Satellite", root), collection("Asteroids", root)
    build_hull(hull)
    cockpit_model.build(Part, cock, glass)
    build_station(stat)
    build_satellite(sat)
    rocks = build_rocks(rock)
    bpy.context.view_layer.update()
    export(hull.objects, f"{A}/spacecraft/hull.npz", 24, 5.0)
    export(cock.objects, f"{A}/spacecraft/cockpit.npz", 32, .45, eye=cockpit_model.EYE)
    export(glass.objects, f"{A}/spacecraft/canopy.npz")
    export(stat.objects, f"{A}/stations/station.npz", 14, 14.0)
    export(sat.objects, f"{A}/stations/satellite.npz", 20, 2.0)
    for lod, sub in enumerate((6, 4, 3)):
        for i, (o, m, ident) in enumerate(rocks):
            _set_input(m, ident, sub)
            o.data.update_tag()
            o.update_tag()
        bpy.context.view_layer.update()
        for i, (o, m, ident) in enumerate(rocks):
            if i < ROCK_VARIANTS:
                export([o], f"{A}/asteroids/rock_{i:02d}_lod{lod}.npz", normalise=True)
            elif lod == 0:
                export([o], f"{A}/asteroids/nucleus.npz", normalise=True)
    for c, at in zip(build_landing(root, A), ((-60, 0, 0), (-60, 0, 0), (-60, 0, 0), (-60, 14, 0), (-56, 14, .42))):
        for o in c.objects:
            o.location = at
    rock_material(rocks[0][1].node_group)
    for o in stat.objects:
        o.location = (0, 220, 0)
    for o in sat.objects:
        o.location = (60, 0, 0)
    print("ASSETS OK")


if __name__ == "__main__":
    main()
    import project_setup
    project_setup.setup()
