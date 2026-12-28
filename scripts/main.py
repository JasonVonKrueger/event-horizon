"""EVENT HORIZON: Blender front end. Operators, input, frame loop and the start panel.

    blender EventHorizon.blend --python scripts/main.py            open and start
    blender EventHorizon.blend --python scripts/main.py -- --wait  open, wait for START

Input is read by one modal operator, so no Blender shortcut is ever changed: when the
simulation stops, Blender is exactly as it was.
"""
import math
import os
import sys
import time
import traceback

import bpy
import gpu

HERE = os.path.dirname(os.path.abspath(__file__)) if "__file__" in globals() else os.path.join(os.path.dirname(bpy.data.filepath), "scripts")
if HERE not in sys.path:
    sys.path.insert(0, HERE)

import configuration as cfg
import hud as hud_mod
import renderer as rn
import save_system
from camera import CameraRig, COCKPIT, CHASE, FREE
from optimization import AdaptiveResolution, FrameStats, memory_mb
from simulation import Simulation

VERSION = (1, 0, 0)
HELD = {"forward", "reverse", "left", "right", "up", "down", "roll_left", "roll_right", "boost", "brake", "look"}
SHADERS = ("terra", "rocky", "gas", "star", "hole", "sky", "sky_view", "nebula", "copy", "marks", "comet", "plume", "irr", "bloom", "post", "stars",
           "mesh", "mesh_shadow", "terra_ground", "rocky_ground", "ground", "ground_depth", "dust")
running = None              # the active Session, if any


class Session:
    """One run of the simulation inside a 3-D viewport."""

    def __init__(self, preset=None):
        self.settings = cfg.load_settings()
        if preset:
            self.settings["graphics_preset"] = preset
        self.keymap = {}
        for action, keys in cfg.load_controls().items():
            for k in keys:
                self.keymap.setdefault(k, []).append(action)
        self.sim = Simulation(self.settings)
        self.rig = CameraRig(self.settings["fov_deg"])
        self.hud = hud_mod.Hud(self.sim)
        self.hud.preset = self.settings["graphics_preset"]
        self.renderer = None                    # created with a GPU context in the first draw
        self.stats = FrameStats()
        self.adaptive = AdaptiveResolution(self.settings["target_fps"])
        self.last = None
        self.dt = 0.0
        self.loading = 0
        self.fade = 0.0
        self.capture = None                     # requested / finished screenshot
        self.error = None
        self.frames = 0
        self.quit = False
        self.mouse_last = None
        self.memory = (0, 0.0)
        self.blit = None

    # -- simulation ----------------------------------------------------------------
    @property
    def ready(self):
        return self.loading >= len(SHADERS)

    @property
    def modal_ui(self):
        """True while the pointer belongs to an interface rather than to the ship."""
        return bool(self.hud.paused or self.hud.map or self.hud.search is not None)

    def tick(self):
        now = time.perf_counter()
        self.dt = 0.0 if self.last is None else min(now - self.last, .1)
        self.last = now
        if not self.ready:
            return
        sim, rig, dt = self.sim, self.rig, self.dt
        held = sim.controls.held
        rig.looking = "look" in held
        free = rig.mode == FREE
        if self.hud.paused:
            dt = 0.0
        else:
            if free:                            # movement keys fly the camera, not the ship
                rig.fly_free(sim.controls.translation(), dt, "boost" in held)
                keep = set(held)
                held.clear()
                sim.update(dt)
                held |= keep
            else:
                sim.update(dt)
        rig.update(sim.ship, dt)
        goal = 1.0
        if sim.destroyed:
            goal = max(0.0, 1 - sim.destroyed[1] / 1.2)
        self.fade += (goal - self.fade) * (1 - math.exp(-(6 if goal < self.fade else 1.6) * self.dt))
        if self.frames % 60 == 0:
            self.memory = (memory_mb() or 0, now)
            self.hud.memory = self.memory[0]

    def camera(self):
        t, s = self.sim.elapsed, self.sim.shake
        shake = (0.0, 0.0)
        if s > .002:
            shake = (.0035 * s * (math.sin(t * 61) + .6 * math.sin(t * 97 + 1)), .0035 * s * (math.sin(t * 71 + 2) + .6 * math.sin(t * 113)))
        return rn.camera_dict(self.sim, self.rig, shake=shake, fade=max(0.0, min(1.0, self.fade)))

    # -- drawing ---------------------------------------------------------------------
    def draw(self, w, h):
        """Render a complete frame and place it in the current region."""
        if self.renderer is None:
            self.renderer = rn.Renderer(self.sim, self.settings["graphics_preset"])
        if not self.ready:
            self._draw_loading(w, h)
            self.renderer.shader(SHADERS[self.loading])
            self.loading += 1
            return
        R, hud = self.renderer, self.hud
        self.stats.tick()
        self.frames += 1
        hud.fps = (self.stats.fps, self.stats.worst_ms)
        R.resolution_scale = self.adaptive.update(self.stats.fps, len(self.stats.times)) if self.settings["adaptive_resolution"] else 1.0
        cam = self.camera()
        if self.rig.mode == COCKPIT:
            hud.draw_mfd(R)
        out = R.render(cam, w, h, dt=max(self.dt, 1e-3))
        with out.bind():
            gpu.state.viewport_set(0, 0, w, h)
            hud.draw(cam, w, h, R)
        self._present(out, w, h)
        if self.capture == "REQUEST":
            self._capture(cam)

    def _present(self, out, w, h):
        gpu.state.blend_set("NONE")
        gpu.state.depth_test_set("NONE")
        gpu.state.depth_mask_set(False)
        if self.blit is None:
            from gpu_extras.batch import batch_for_shader
            sh = gpu.shader.from_builtin("IMAGE")
            self.blit = (sh, batch_for_shader(sh, "TRI_STRIP", {"pos": [(0, 0), (1, 0), (0, 1), (1, 1)], "texCoord": [(0, 0), (1, 0), (0, 1), (1, 1)]}))
        sh, batch = self.blit
        with gpu.matrix.push_pop():
            gpu.matrix.scale((w, h))
            sh.bind()
            sh.uniform_sampler("image", out.texture_color)
            batch.draw(sh)

    def _draw_loading(self, w, h):
        p = self.hud.p
        t = self.renderer.target("final", w, h, "RGBA8")
        with t.bind():
            gpu.state.active_framebuffer_get().clear(color=(0, 0, 0, 1))
            gpu.state.viewport_set(0, 0, w, h)
            s = min(h / 1080, w / 1500)
            p.begin(w, h, s)
            p.text(w / 2, h / 2 + 24 * s, "EVENT HORIZON", 40, align="c")
            L = 300 * s
            p.line(w / 2 - L / 2, h / 2, w / 2 + L / 2, h / 2, hud_mod.WHITE, .2, 1)
            p.line(w / 2 - L / 2, h / 2, w / 2 - L / 2 + L * (self.loading + 1) / len(SHADERS), h / 2, hud_mod.CYAN, .9, 2)
            p.text(w / 2, h / 2 - 30 * s, "PREPARING SHADERS", 11, hud_mod.DIM, align="c")
            p.flush()
        self._present(t, w, h)

    def _capture(self, cam):
        """4K still of the current view, with the interface only if it is showing."""
        R = self.renderer
        keep, R.resolution_scale = R.resolution_scale, 1.0
        big = R.render(cam, 3840, 2160, dt=1e-3, out="photo")
        if self.hud.visible or self.modal_ui:
            with big.bind():
                gpu.state.viewport_set(0, 0, 3840, 2160)
                self.hud.draw(cam, 3840, 2160, R)
        self.capture = rn.read_pixels(big)
        R.targets.pop("photo")
        R.resolution_scale = keep
        self.stats.last = None

    def flush_capture(self):
        """Write a finished screenshot. Runs from the operator: data-blocks are locked while drawing."""
        if self.capture is None or isinstance(self.capture, str):
            return
        path = os.path.join(cfg.ROOT, "renders", "previews", time.strftime("capture_%Y%m%d_%H%M%S.png"))
        os.makedirs(os.path.dirname(path), exist_ok=True)
        rn.save_array(self.capture, path)
        self.capture = None
        self.last = None
        self.sim.notify("IMAGE SAVED: " + os.path.basename(path))

    # -- input ---------------------------------------------------------------------------
    def key(self, etype, press, char=""):
        """Handle a key or button. Shared by the operator and by the tests."""
        hud, sim = self.hud, self.sim
        if not press:
            for a in self.keymap.get(etype, ()):
                sim.controls.held.discard(a)
            return
        if hud.search is not None:
            self._search_key(etype, char)
            return
        if hud.show_help and etype in ("ESC", "F1"):
            hud.show_help = False
            return
        if hud.map and etype in ("ONE", "TWO", "RET", "NUMPAD_ENTER", "ESC"):
            if etype == "ESC":
                hud.toggle_map()
            elif etype in ("ONE", "TWO"):
                hud.map, hud.scroll = ("SYSTEM", "STARS")[etype == "TWO"], 0
            else:
                hud.toggle_map()
                sim.command("autopilot")
            return
        for a in self.keymap.get(etype, ()):
            self.action(a)

    def action(self, a):
        hud, sim, rig = self.hud, self.sim, self.rig
        if a in HELD:
            if not self.modal_ui:
                sim.controls.held.add(a)
        elif a == "pause":
            hud.paused = not hud.paused
            sim.controls.clear()
        elif a == "help":
            hud.show_help = not hud.show_help
        elif a == "save":
            self.save()
        elif a == "load":
            self.load()
        elif hud.paused:
            return
        elif a == "map":
            hud.toggle_map()
            sim.controls.clear()
        elif a == "search":
            hud.search = ""
            sim.controls.clear()
        elif a == "camera":
            rig.cycle()
            sim.controls.clear()
            sim.notify({COCKPIT: "COCKPIT CAMERA", CHASE: "CHASE CAMERA", FREE: "FREE CAMERA"}[rig.mode])
        elif a == "hud":
            hud.visible = not hud.visible
        elif a == "screenshot":
            self.capture = "REQUEST"
        elif a in ("zoom_in", "zoom_out"):
            rig.zoom(.88 if a == "zoom_in" else 1 / .88)
        else:
            sim.command(a)

    def _search_key(self, etype, char):
        hud, sim = self.hud, self.sim
        if etype == "ESC":
            hud.search = None
        elif etype == "BACK_SPACE":
            hud.search = hud.search[:-1]
        elif etype in ("RET", "NUMPAD_ENTER"):
            hits = sim.nav.search(hud.search)
            if hits:
                sim.nav.select(hits[0])
                sim.notify(f"TARGET: {hits[0].name.upper()}")
            hud.search = None
        elif char and char.isprintable() and len(hud.search) < 32:
            hud.search += char

    def click(self, x, y):
        act = self.hud.click(x, y)
        if act == "exit":
            self.quit = True
        elif act == "resume":
            self.hud.paused = False
        elif act == "save":
            self.save()
        elif act == "load":
            self.load()
        elif act == "help":
            self.hud.paused, self.hud.show_help = False, True
        elif act == "restart":
            self.sim.warp.reset()
            self.sim.autopilot.mode = self.sim.destroyed = None
            self.sim.time_index = 0
            self.sim.t = 0.0
            self.sim.new_game()
            self.hud.paused, self.fade = False, 0.0
            self.rig.__init__(self.settings["fov_deg"])
        elif act == "preset":
            names = list(cfg.PRESETS)
            self.set_preset(names[(names.index(self.settings["graphics_preset"]) + 1) % len(names)])
        elif act == "adaptive":
            self.settings["adaptive_resolution"] = not self.settings["adaptive_resolution"]
            cfg.save_json("settings.json", self.settings)
        elif act == "invert":
            self.settings["invert_y"] = not self.settings["invert_y"]
            cfg.save_json("settings.json", self.settings)

    def set_preset(self, name):
        self.settings["graphics_preset"] = self.hud.preset = name
        self.renderer.set_preset(name)
        self.adaptive.scale = 1.0
        self.stats.times.clear()
        cfg.save_json("settings.json", self.settings)

    def mouse(self, dx, dy, h):
        """Relative pointer motion in pixels."""
        k = self.settings["mouse_sensitivity"] / h
        if self.settings["invert_y"]:
            dy = -dy
        if self.rig.mode == FREE or self.sim.ship.craft == "rover" or "look" in self.sim.controls.held:    # the rover steers with keys
            self.rig.look(dx * k * 1.7, dy * k * 1.7)
        else:
            m = self.sim.controls.mouse
            m[0] = max(-1.0, min(1.0, m[0] + dx * k * 5.0))
            m[1] = max(-1.0, min(1.0, m[1] + dy * k * 5.0))

    def save(self):
        try:
            save_system.save(self.sim)
            self.sim.notify("POSITION SAVED")
        except RuntimeError:
            self.sim.notify("CANNOT SAVE DURING WARP", "caution")

    def load(self):
        if not save_system.exists():
            self.sim.notify("NO SAVED POSITION", "caution")
            return
        try:
            save_system.load(self.sim)
        except (ValueError, KeyError) as e:
            self.sim.notify(f"SAVE FILE UNREADABLE: {e}", "danger")
            return
        self.hud.paused = False
        self.fade = 0.0
        self.sim.notify("POSITION RESTORED")


# --- Blender operators -------------------------------------------------------------------
class EH_OT_run(bpy.types.Operator):
    """Fly the simulation in this viewport"""
    bl_idname = "event_horizon.run"
    bl_label = "Event Horizon Simulation"

    def invoke(self, context, event):
        global running
        if running or context.area is None or context.area.type != "VIEW_3D":
            return {"CANCELLED"}
        try:
            gone = cfg.missing_assets()
            if gone:
                raise FileNotFoundError(f"{len(gone)} asset file(s) missing, first: assets/{gone[0]}")
            self.s = Session(context.window_manager.eh_preset)
        except Exception as e:
            traceback.print_exc()
            context.window_manager.eh_error = f"Could not start: {e}"
            return {"CANCELLED"}
        running = self.s
        self.window, self.area, self.space = context.window, context.area, context.space_data
        self.region = next(r for r in self.area.regions if r.type == "WINDOW")
        sp = self.space
        self.saved = {k: getattr(sp, k) for k in ("show_gizmo", "show_region_ui", "show_region_toolbar", "show_region_tool_header", "show_region_header")}
        self.saved_overlay, self.saved_shading = sp.overlay.show_overlays, sp.shading.type
        self.saved_local = (sp.clip_start, sp.clip_end)
        for k, v in self.saved.items():
            if v:                                           # writing an unchanged value makes the tool header reappear
                setattr(sp, k, False)
        sp.overlay.show_overlays = False
        sp.shading.type = "WIREFRAME"                       # nothing of the scene is drawn behind the frame
        sp.clip_start, sp.clip_end = 1e5, 1.1e5
        self.timer = context.window_manager.event_timer_add(1 / 240, window=self.window)
        self.handle = bpy.types.SpaceView3D.draw_handler_add(self._draw, (), "WINDOW", "POST_PIXEL")
        self.cursor_hidden = False
        context.window_manager.modal_handler_add(self)
        return {"RUNNING_MODAL"}

    def _draw(self):
        c = bpy.context
        if self.s.error or c.area != self.area:
            return
        fb = gpu.state.active_framebuffer_get()
        vp = gpu.state.viewport_get()
        try:
            self.s.draw(c.region.width, c.region.height)
        except Exception:
            self.s.error = traceback.format_exc()
            print(self.s.error)
        finally:
            fb.bind()
            gpu.state.viewport_set(*vp)
            gpu.state.blend_set("NONE")

    def _cursor(self, hide):
        if hide != self.cursor_hidden:
            self.window.cursor_modal_set("NONE") if hide else self.window.cursor_modal_restore()
            self.cursor_hidden = hide
            self.s.mouse_last = None

    def modal(self, context, event):
        s = self.s
        try:
            alive = any(a == self.area for w in context.window_manager.windows for a in w.screen.areas)
        except ReferenceError:
            alive = False
        if s.error or s.quit or not alive:
            return self.finish(context, alive)
        r = self.region
        t = event.type
        x, y = event.mouse_x - r.x, event.mouse_y - r.y
        try:
            if t == "TIMER":
                s.tick()
                s.flush_capture()
                self._cursor(s.ready and not s.modal_ui)
                r.tag_redraw()
            elif t == "WINDOW_DEACTIVATE":
                s.sim.controls.clear()
                s.mouse_last = None
                self._cursor(False)
            elif t in ("MOUSEMOVE", "INBETWEEN_MOUSEMOVE"):
                self._move(event, s, r)
            elif t == "LEFTMOUSE":
                if event.value == "RELEASE" and s.modal_ui:     # on release, so nothing of the click reaches Blender after Exit
                    s.click(x, y)
            elif t in ("WHEELUPMOUSE", "WHEELDOWNMOUSE") and s.hud.map:
                s.hud.wheel(x, t == "WHEELUPMOUSE")
            elif event.value in ("PRESS", "RELEASE", "DOUBLE_CLICK") and not (event.is_repeat and s.hud.search is None):
                s.key(t, event.value != "RELEASE", event.unicode)
        except Exception:
            s.error = traceback.format_exc()
            print(s.error)
        return {"RUNNING_MODAL"}

    def _move(self, event, s, r):
        if s.modal_ui or not s.ready:
            s.mouse_last = None
            return
        p = (event.mouse_x, event.mouse_y)
        if s.mouse_last:
            dx, dy = p[0] - s.mouse_last[0], p[1] - s.mouse_last[1]
            if abs(dx) < r.width * .2 and abs(dy) < r.height * .2:      # larger jumps are the pointer being recentred
                s.mouse(dx, dy, r.height)
        s.mouse_last = p
        cx, cy = r.x + r.width // 2, r.y + r.height // 2
        if abs(p[0] - cx) > r.width * .25 or abs(p[1] - cy) > r.height * .25:
            self.window.cursor_warp(cx, cy)
            s.mouse_last = (cx, cy)

    def finish(self, context, alive=True):
        global running
        running = None
        context.window_manager.event_timer_remove(self.timer)
        bpy.types.SpaceView3D.draw_handler_remove(self.handle, "WINDOW")
        self._cursor(False)
        if alive:
            sp = self.space
            sp.overlay.show_overlays, sp.shading.type = self.saved_overlay, self.saved_shading
            sp.clip_start, sp.clip_end = self.saved_local
            for k, v in self.saved.items():
                if v:
                    setattr(sp, k, v)
            self.area.tag_redraw()
            if self.window.screen.show_fullscreen:
                with context.temp_override(window=self.window, area=self.area, region=self.region):
                    bpy.ops.screen.screen_full_area(use_hide_panels=True)
        # Shown in the panel. An operator report here would open a popup in a screen that has just
        # been replaced, which crashes Blender.
        context.window_manager.eh_error = self.s.error.splitlines()[-1] if self.s.error else ""
        self.s = None
        return {"FINISHED"}


class EH_OT_start(bpy.types.Operator):
    """Start Event Horizon. Esc opens the pause menu, which has Exit"""
    bl_idname = "event_horizon.start"
    bl_label = "Start Event Horizon"

    @classmethod
    def poll(cls, context):
        return running is None

    def execute(self, context):
        win = context.window or context.window_manager.windows[0]
        area = context.area if context.area and context.area.type == "VIEW_3D" else max(
            (a for a in win.screen.areas if a.type == "VIEW_3D"), key=lambda a: a.width * a.height, default=None)
        if area is None:
            self.report({"ERROR"}, "Open a 3D Viewport first")
            return {"CANCELLED"}
        if context.window_manager.eh_fill and not win.screen.show_fullscreen:
            with context.temp_override(window=win, area=area, region=area.regions[-1]):
                bpy.ops.screen.screen_full_area(use_hide_panels=True)
        bpy.app.timers.register(_launch, first_interval=.15)
        return {"FINISHED"}


def _launch():
    """Second half of START: the screen layout has settled, so the viewport can be captured."""
    for win in bpy.context.window_manager.windows:
        area = max((a for a in win.screen.areas if a.type == "VIEW_3D"), key=lambda a: a.width * a.height, default=None)
        if area:
            region = next(r for r in area.regions if r.type == "WINDOW")
            with bpy.context.temp_override(window=win, screen=win.screen, area=area, region=region, space_data=area.spaces.active):
                bpy.ops.event_horizon.run("INVOKE_DEFAULT")
            return None
    return None


class EH_PT_panel(bpy.types.Panel):
    bl_label = "Event Horizon"
    bl_idname = "EH_PT_panel"
    bl_space_type = "VIEW_3D"
    bl_region_type = "UI"
    bl_category = "Event Horizon"

    def draw(self, context):
        c, wm = self.layout.column(), context.window_manager
        big = c.column()
        big.scale_y = 1.8
        big.operator("event_horizon.start", icon="PLAY")
        c.separator()
        c.prop(wm, "eh_preset", text="Graphics")
        c.prop(wm, "eh_fill")
        c.separator()
        if wm.eh_error:
            c.label(text="Stopped after an error (see console):", icon="ERROR")
            c.label(text=wm.eh_error[:90])
        c.label(text="Esc: pause and exit")
        c.label(text="F1: controls")


def _header(self, context):
    self.layout.operator("event_horizon.start", text="Start Event Horizon", icon="PLAY")


CLASSES = (EH_OT_run, EH_OT_start, EH_PT_panel)


def unregister():
    for c in CLASSES:
        old = getattr(bpy.types, c.__name__, None)
        if old:
            bpy.utils.unregister_class(old)
    for f in list(getattr(bpy.types.VIEW3D_HT_header.draw, "_draw_funcs", [])):
        if f.__name__ == "_header" and "Start Event Horizon" in f.__code__.co_consts:
            bpy.types.VIEW3D_HT_header.remove(f)
    for p in ("eh_preset", "eh_fill", "eh_error"):
        if hasattr(bpy.types.WindowManager, p):
            delattr(bpy.types.WindowManager, p)


def register():
    unregister()
    for c in CLASSES:
        bpy.utils.register_class(c)
    W = bpy.types.WindowManager
    W.eh_preset = bpy.props.EnumProperty(name="Graphics", items=[(k, k.title(), "") for k in cfg.PRESETS], default=cfg.load_settings()["graphics_preset"])
    W.eh_fill = bpy.props.BoolProperty(name="Fill the window", default=True)
    W.eh_error = bpy.props.StringProperty(options={"SKIP_SAVE"})
    bpy.types.VIEW3D_HT_header.append(_header)


if __name__ == "__main__":
    register()
    if "--wait" not in sys.argv:
        bpy.app.timers.register(lambda: bpy.ops.event_horizon.start() and None, first_interval=.6)
