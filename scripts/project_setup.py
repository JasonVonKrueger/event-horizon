"""Scene, viewport and text-block setup for EventHorizon.blend."""
import math
import os
import bpy
import configuration as cfg

LAUNCHER = '''"""EVENT HORIZON launcher. Press Run Script (Alt+P) once, then use the EVENT HORIZON tab
in the 3D viewport sidebar (N) or the Start Event Horizon button in its header."""
import os, sys, importlib, bpy
root = os.path.dirname(bpy.data.filepath)
sys.path.insert(0, os.path.join(root, "scripts"))
import main
importlib.reload(main)
main.register()
'''


def setup():
    sc = bpy.context.scene
    sc.name = "EVENT HORIZON"
    r = sc.render
    r.engine = "BLENDER_EEVEE"
    r.resolution_x, r.resolution_y, r.resolution_percentage = 3840, 2160, 100
    r.film_transparent = True
    sc.view_settings.view_transform = "AgX"
    sc.unit_settings.system = "METRIC"
    w = bpy.data.worlds.new("EH_Space")
    sc.world = w
    w.use_nodes = True
    bg = next((n for n in w.node_tree.nodes if n.type == "BACKGROUND"), None)
    if bg:
        bg.inputs[0].default_value = (0, 0, 0, 1)
    sun = bpy.data.objects.new("EH_Sun", bpy.data.lights.new("EH_Sun", "SUN"))
    sun.data.energy, sun.data.angle = 6.0, math.radians(.53)
    sun.rotation_euler = (math.radians(55), 0, math.radians(125))
    cam = bpy.data.objects.new("EH_Camera", bpy.data.cameras.new("EH_Camera"))
    cam.location, cam.rotation_euler = (55, -52, 20), (math.radians(78), 0, math.radians(47))
    cam.data.clip_end = 5000
    for o in (sun, cam):
        sc.collection.objects.link(o)
    sc.camera = cam
    t = bpy.data.texts.new("START_EVENT_HORIZON.py")
    t.write(LAUNCHER)
    t.use_module = True             # registers on load when the user allows script execution
    for n in ("README.md", "CONTROLS.md"):
        p = os.path.join(cfg.ROOT, n)
        if os.path.exists(p):
            bpy.data.texts.load(p)
    bpy.ops.wm.save_as_mainfile(filepath=os.path.join(cfg.ROOT, "EventHorizon.blend"), compress=True)
    print("SAVED EventHorizon.blend")
