# =============================================================================
#  ROBOT PLANTER  -  procedural, photoreal 24 s Cycles animation with sound
# -----------------------------------------------------------------------------
#  One self-contained bpy script for Blender 5.3 (also runs on 5.2 LTS).
#  Everything (models, rig, animation, environment, lighting, cameras, sound,
#  render and the final MP4) is generated from code. No external assets.
#
#  Run headless (full quality):      blender -b -P robot.py
#  Fast test version:                blender -b -P robot.py -- --preview
#  From the UI: open in the Scripting tab and press "Run Script".
#
#  Optional command-line overrides (after "--"):
#     --preview            same as PREVIEW = True
#     --no-render          build, synthesize sound and save the .blend only
#     --no-video           render frames but skip the MP4 assembly
#     --frames A-B         render only frames A..B (e.g. --frames 100-140)
#     --samples N          override Cycles samples
#     --percent P          override resolution percentage
#     --outdir PATH        folder for the .blend (//render/ is created next to it)
#     --chunk I/N          render only chunk I (0-based) of N equal frame chunks
#                          (distributed rendering on several machines)
#     --no-sound           skip the sound synthesis (e.g. on render-only machines)
#     --assemble-only      build + sound, then assemble the MP4 from frames that
#                          already exist in //render/ (after a distributed render)
#
#  Output (relative to the saved .blend):
#     //render/frame_0001.png ... frame_0576.png
#     //render/audio/mix.wav, ambience.wav, robot.wav, music.wav  (48 kHz/24-bit)
#     //render/robot_planter.mp4   (H.264 + AAC 320 kbps)
# =============================================================================

PREVIEW = False            # True -> 64 samples, 50 % resolution, identical sound
RENDER_ANIMATION = True    # render the PNG sequence after building the scene
ASSEMBLE_VIDEO = True      # assemble the MP4 with the video sequencer afterwards
OVERWRITE_FRAMES = True    # False -> keep frames that already exist (resume)
RENDER_FROM_UI = True      # also render when run from the Scripting tab (UI blocks)

import bpy
import bmesh
import math
import os
import random
import sys
import time
import traceback
import wave

import numpy as np
from mathutils import Euler, Matrix, Quaternion, Vector, noise

# -----------------------------------------------------------------------------
#  Global constants
# -----------------------------------------------------------------------------
SEED = 7341                      # master seed: picture and sound repeat exactly
FPS = 24
DURATION = 24.0                  # seconds
FRAME_START = 1
FRAME_END = int(round(DURATION * FPS))     # 576 (frame 1 = 0.000 s)
RES_X, RES_Y = 1920, 1080
SAMPLES_FINAL, SAMPLES_PREVIEW = 256, 64
AUDIO_RATE = 48000
SHOT_TIMES = (0.0, 7.0, 20.0)    # camera cuts (seconds)

BLEND_NAME = "robot_planter.blend"
VIDEO_NAME = "robot_planter.mp4"

STATE = {}                       # results shared between build steps
STEP_RESULTS = []                # (name, ok, seconds)
_T0 = time.time()


def T2F(t):
    """Seconds -> (float) frame number. Frame 1 is t = 0."""
    return FRAME_START + t * FPS


def F2T(f):
    """Frame number -> seconds."""
    return (f - FRAME_START) / FPS


# -----------------------------------------------------------------------------
#  Logging and robust step execution
# -----------------------------------------------------------------------------
def log(msg, level="INFO"):
    # ASCII only, so it never fails on Windows consoles
    txt = f"[RobotPlanter {time.time() - _T0:8.1f}s] {level:5s} {msg}"
    try:
        print(txt, flush=True)
    except Exception:
        print(txt.encode("ascii", "replace").decode("ascii"), flush=True)


def run_step(name, fn, *args, **kwargs):
    """Run one build step; a failure is logged and never stops the others."""
    log(f">>> {name}")
    t = time.time()
    try:
        result = fn(*args, **kwargs)
        STEP_RESULTS.append((name, True, time.time() - t))
        log(f"<<< {name} finished in {time.time() - t:.1f}s")
        return result
    except Exception:
        STEP_RESULTS.append((name, False, time.time() - t))
        for line in traceback.format_exc().rstrip().splitlines():
            log(line, "ERROR")
        log(f"!!! {name} FAILED - continuing with the remaining steps", "ERROR")
        return None


def safe(fn, *args, what="", **kwargs):
    """Run a small sub-task; log and swallow errors (returns None on failure)."""
    try:
        return fn(*args, **kwargs)
    except Exception as exc:
        log(f"{what or getattr(fn, '__name__', 'sub-task')} failed: {exc}", "WARN")
        return None


# -----------------------------------------------------------------------------
#  Command line options (only the part after "--" is read)
# -----------------------------------------------------------------------------
def parse_cli():
    global PREVIEW, RENDER_ANIMATION, ASSEMBLE_VIDEO
    opts = {"frames": None, "samples": None, "percent": None, "outdir": None,
            "no_sound": False, "assemble_only": False}
    argv = sys.argv[sys.argv.index("--") + 1:] if "--" in sys.argv else []
    i = 0
    while i < len(argv):
        a = argv[i]
        nxt = argv[i + 1] if i + 1 < len(argv) else None
        if a == "--preview":
            PREVIEW = True
        elif a == "--no-render":
            RENDER_ANIMATION = False
        elif a == "--no-video":
            ASSEMBLE_VIDEO = False
        elif a == "--no-sound":
            opts["no_sound"] = True
        elif a == "--assemble-only":
            opts["assemble_only"] = True
        elif a == "--chunk" and nxt:
            ci, cn = (int(v) for v in nxt.split("/", 1))
            total = FRAME_END - FRAME_START + 1
            per = -(-total // max(1, cn))
            lo = FRAME_START + ci * per
            opts["frames"] = (lo, min(FRAME_END, lo + per - 1))
            i += 1
        elif a == "--frames" and nxt:
            if "-" in nxt:
                lo, hi = nxt.split("-", 1)
                opts["frames"] = (int(lo), int(hi))
            else:
                opts["frames"] = (int(nxt), int(nxt))
            i += 1
        elif a == "--samples" and nxt:
            opts["samples"] = int(nxt)
            i += 1
        elif a == "--percent" and nxt:
            opts["percent"] = int(nxt)
            i += 1
        elif a == "--outdir" and nxt:
            opts["outdir"] = nxt
            i += 1
        i += 1
    return opts


# -----------------------------------------------------------------------------
#  Version / feature detection (fallbacks are logged, never fatal)
# -----------------------------------------------------------------------------
FEATURES = {}


def _enum_ids(rna_struct, prop):
    try:
        return [e.identifier for e in rna_struct.bl_rna.properties[prop].enum_items]
    except Exception:
        return []


def check_version():
    v = bpy.app.version
    log(f"Blender {bpy.app.version_string}  (python {sys.version.split()[0]}, numpy {np.__version__})")
    if v < (5, 2, 0):
        log("This script targets Blender 5.2 LTS / 5.3. Older versions use different "
            "animation and sequencer APIs; continuing with fallbacks.", "WARN")
    FEATURES["layered_actions"] = hasattr(bpy.types, "ActionChannelbag")
    FEATURES["vse_strips"] = "strips" in bpy.types.SequenceEditor.bl_rna.properties
    FEATURES["media_type"] = "media_type" in bpy.types.ImageFormatSettings.bl_rna.properties
    sky_types = _enum_ids(bpy.types.ShaderNodeTexSky, "sky_type")
    FEATURES["sky_type"] = ("MULTIPLE_SCATTERING" if "MULTIPLE_SCATTERING" in sky_types else
                            "NISHITA" if "NISHITA" in sky_types else
                            (sky_types[0] if sky_types else None))
    FEATURES["background"] = bool(bpy.app.background)
    for k, val in FEATURES.items():
        log(f"feature {k:16s}: {val}")
    if FEATURES["sky_type"] != "MULTIPLE_SCATTERING":
        log(f"Sky 'MULTIPLE_SCATTERING' not available -> using {FEATURES['sky_type']}", "WARN")
    if not FEATURES["layered_actions"]:
        log("Layered actions missing: falling back to legacy Action.fcurves", "WARN")


# -----------------------------------------------------------------------------
#  Small math helpers and easing curves
# -----------------------------------------------------------------------------
def clamp(x, lo=0.0, hi=1.0):
    return lo if x < lo else hi if x > hi else x


def lerp(a, b, t):
    return a + (b - a) * t


def smoothstep(e0, e1, x):
    if e1 == e0:
        return 1.0 if x >= e1 else 0.0
    t = clamp((x - e0) / (e1 - e0))
    return t * t * (3.0 - 2.0 * t)


def smootherstep(t):
    t = clamp(t)
    return t * t * t * (t * (t * 6.0 - 15.0) + 10.0)


def servo_ease(t, zeta=0.62, settle=4.6):
    """Overshoot-and-settle step response of a 2nd-order servo, exactly 0 at
    t=0 and 1 at t=1 (zero start velocity, ~7 % overshoot, settles)."""
    t = clamp(t)
    wn = settle / zeta
    wd = wn * math.sqrt(1.0 - zeta * zeta)

    def resp(x):
        return 1.0 - math.exp(-zeta * wn * x) * (math.cos(wd * x) + zeta / math.sqrt(1 - zeta * zeta) * math.sin(wd * x))

    end = resp(1.0)
    return resp(t) + (1.0 - end) * smootherstep(t)


def rot2(vx, vy, ang):
    c, s = math.cos(ang), math.sin(ang)
    return vx * c - vy * s, vx * s + vy * c


def wrap_angle(a):
    return (a + math.pi) % (2 * math.pi) - math.pi


# -----------------------------------------------------------------------------
#  Animation helpers  (Blender 5.x layered actions:
#  action.layers -> strips -> channelbag(slot).fcurves)
# -----------------------------------------------------------------------------
EASE_MAP = {
    # name: (interpolation, easing, back)
    "servo": ("BACK", "EASE_OUT", 1.15),       # overshoot and settle
    "servo_soft": ("BACK", "EASE_OUT", 0.7),
    "smooth": ("SINE", "EASE_IN_OUT", None),
    "cubic": ("CUBIC", "EASE_IN_OUT", None),
    "quint": ("QUINT", "EASE_IN_OUT", None),
    "ease_in": ("CUBIC", "EASE_IN", None),     # accelerating (impacts)
    "ease_out": ("CUBIC", "EASE_OUT", None),
    "expo_out": ("EXPO", "EASE_OUT", None),
    "bezier": ("BEZIER", "AUTO", None),
    "const": ("CONSTANT", "AUTO", None),
}


def _legacy_fcurves(act):
    return getattr(act, "fcurves", None)


def ensure_channelbag(idb):
    """Return the channelbag of the ID's action slot, creating action, slot,
    layer, strip and channelbag when needed."""
    ad = idb.animation_data or idb.animation_data_create()
    act = ad.action
    if act is None:
        act = bpy.data.actions.new(f"{idb.name}_Action")
        ad.action = act
    if not FEATURES.get("layered_actions", True):
        return None
    slot = ad.action_slot
    if slot is None:
        for s in act.slots:
            if s.target_id_type in (idb.id_type, "UNSPECIFIED"):
                slot = s
                break
        if slot is None:
            slot = act.slots.new(id_type=idb.id_type, name=idb.name[:60])
        ad.action_slot = slot
    layer = act.layers[0] if len(act.layers) else act.layers.new("Layer")
    strip = layer.strips[0] if len(layer.strips) else layer.strips.new(type="KEYFRAME")
    return strip.channelbag(slot, ensure=True)


def all_fcurves(idb):
    """Every F-curve of an ID, reached through layers -> strips -> channelbag."""
    ad = getattr(idb, "animation_data", None)
    if ad is None or ad.action is None:
        return []
    act = ad.action
    if FEATURES.get("layered_actions", True) and hasattr(act, "layers"):
        out = []
        if ad.action_slot is None:
            return out
        for layer in act.layers:
            for strip in layer.strips:
                cb = strip.channelbag(ad.action_slot)
                if cb is not None:
                    out.extend(cb.fcurves)
        return out
    legacy = _legacy_fcurves(act)
    return list(legacy) if legacy else []


def find_fcurve(idb, data_path, index=0):
    for fc in all_fcurves(idb):
        if fc.data_path == data_path and fc.array_index == index:
            return fc
    return None


def get_or_new_fcurve(idb, data_path, index=0, group=""):
    cb = ensure_channelbag(idb)
    if cb is None:                                   # legacy fallback
        act = idb.animation_data.action
        fc = act.fcurves.find(data_path, index=index)
        return fc or act.fcurves.new(data_path, index=index, action_group=group)
    fc = cb.fcurves.find(data_path, index=index)
    if fc is None:
        fc = cb.fcurves.new(data_path, index=index, group_name=group)
    return fc


def bake_values(idb, data_path, index, frames, values, group="", interp="BEZIER"):
    """Write one key per sample (smooth BEZIER / AUTO_CLAMPED, never linear)."""
    fc = get_or_new_fcurve(idb, data_path, index, group)
    fc.keyframe_points.clear()
    n = len(frames)
    if n == 0:
        return fc
    co = np.empty(2 * n, dtype=np.float64)
    co[0::2] = np.asarray(frames, dtype=np.float64)
    co[1::2] = np.asarray(values, dtype=np.float64)
    fc.keyframe_points.add(n)
    fc.keyframe_points.foreach_set("co", co.tolist())
    for kp in fc.keyframe_points:
        kp.interpolation = interp
        kp.handle_left_type = "AUTO_CLAMPED"
        kp.handle_right_type = "AUTO_CLAMPED"
    fc.update()
    return fc


def key_poses(idb, data_path, index, keys, group=""):
    """Sparse key poses with easing.  keys = [(time_s, value, ease), ...]
    'ease' describes how the motion ARRIVES at that key; it is stored on the
    previous keyframe because Blender's interpolation acts on the segment
    that starts at a key.  Easing is set through the channelbag F-curve."""
    fc = get_or_new_fcurve(idb, data_path, index, group)
    fc.keyframe_points.clear()
    keys = sorted(keys, key=lambda k: k[0])
    fc.keyframe_points.add(len(keys))
    for kp, (t, val, _e) in zip(fc.keyframe_points, keys):
        kp.co = (T2F(t), val)
        kp.handle_left_type = "AUTO_CLAMPED"
        kp.handle_right_type = "AUTO_CLAMPED"
    for i, kp in enumerate(fc.keyframe_points):
        nxt_ease = keys[i + 1][2] if i + 1 < len(keys) else "bezier"
        interp, easing, back = EASE_MAP.get(nxt_ease, EASE_MAP["bezier"])
        kp.interpolation = interp
        kp.easing = easing
        if back is not None:
            kp.back = back
    fc.update()
    return fc


def eval_fcurve(idb, data_path, index, frame, default=0.0):
    fc = find_fcurve(idb, data_path, index)
    return fc.evaluate(frame) if fc else default


def add_noise_modifier(fc, scale, strength, phase, depth=1):
    """Handheld camera wobble: deterministic F-curve noise."""
    m = fc.modifiers.new("NOISE")
    m.scale = scale
    m.strength = strength
    m.phase = phase
    try:
        m.depth = depth
    except Exception:
        pass
    m.blend_type = "ADD"
    return m


# -----------------------------------------------------------------------------
#  Scene reset
# -----------------------------------------------------------------------------
def reset_scene():
    """Delete the default scene content and every data-block we may create."""
    scene = bpy.context.scene
    if bpy.context.object and bpy.context.object.mode != "OBJECT":
        safe(bpy.ops.object.mode_set, mode="OBJECT", what="leave edit mode")
    for sc in list(bpy.data.scenes):
        if sc != scene:
            bpy.data.scenes.remove(sc)
    scene.name = "RobotPlanter"
    collections = [bpy.data.objects, bpy.data.meshes, bpy.data.curves, bpy.data.armatures,
                   bpy.data.materials, bpy.data.lights, bpy.data.cameras, bpy.data.worlds,
                   bpy.data.node_groups, bpy.data.actions, bpy.data.images, bpy.data.textures,
                   bpy.data.collections, bpy.data.sounds, bpy.data.lattices, bpy.data.metaballs]
    for coll in collections:
        for block in list(coll):
            try:
                coll.remove(block)
            except Exception:
                pass
    if scene.sequence_editor is not None:
        scene.sequence_editor_clear()
    scene.timeline_markers.clear()
    for c in list(scene.collection.children):
        scene.collection.children.unlink(c)
    random.seed(SEED)
    np.random.seed(SEED)
    try:
        noise.seed_set(SEED)
    except Exception:
        pass
    scene.render.fps = FPS
    scene.render.fps_base = 1.0
    scene.frame_start = FRAME_START
    scene.frame_end = FRAME_END
    scene.frame_set(FRAME_START)
    scene.unit_settings.system = "METRIC"
    STATE["scene"] = scene
    log(f"scene reset: frames {FRAME_START}-{FRAME_END} at {FPS} fps")


def new_collection(name, parent=None, exclude=False):
    col = bpy.data.collections.new(name)
    (parent or bpy.context.scene.collection).children.link(col)
    if exclude:
        lc = find_layer_collection(bpy.context.view_layer.layer_collection, name)
        if lc:
            lc.exclude = True
    return col


def find_layer_collection(lc, name):
    if lc.collection.name == name:
        return lc
    for ch in lc.children:
        r = find_layer_collection(ch, name)
        if r:
            return r
    return None


def link(obj, col=None):
    (col or bpy.context.scene.collection).objects.link(obj)
    return obj


# -----------------------------------------------------------------------------
#  World layout: path, row, terrain height
# -----------------------------------------------------------------------------
NOISE_OFS = Vector((SEED * 0.137 % 97.0, SEED * 0.291 % 89.0, 13.7))
SUN_ELEVATION = math.radians(6.0)
SUN_HEADING = math.radians(145.0)       # horizontal direction towards the sun (from +X, CCW)
ROW_OFFSET = 0.26                       # sapling row: left of the walking line
ROW_SPACING = 2.5
N_PLANTED = 12
STRIP_U = (-0.62, 0.95)                 # freshly turned soil strip (lateral extent)
S_HOLE = 0.36                           # path position of the new (13th) sapling
S_STOP = S_HOLE - 0.36                  # body stops 0.36 m behind the hole


class PathLine:
    """Gently curving walking line, parametrised by arc length s (s=0 near x=0).
    The robot walks towards +s; heading = tangent; left normal = +u."""

    def __init__(self):
        xs = np.arange(-70.0, 40.0, 0.01)
        ys = 1.55 * np.sin(0.072 * xs + 0.55) + 0.35 * np.sin(0.17 * xs + 1.9)
        d = np.hypot(np.diff(xs), np.diff(ys))
        s = np.concatenate([[0.0], np.cumsum(d)])
        s0 = np.interp(0.0, xs, s)
        self.s = s - s0
        self.x = xs
        self.y = ys

    def point(self, s):
        return float(np.interp(s, self.s, self.x)), float(np.interp(s, self.s, self.y))

    def heading(self, s):
        e = 0.05
        x0, y0 = self.point(s - e)
        x1, y1 = self.point(s + e)
        return math.atan2(y1 - y0, x1 - x0)

    def offset(self, s, u):
        x, y = self.point(s)
        h = self.heading(s)
        return x - math.sin(h) * u, y + math.cos(h) * u

    def project(self, x, y):
        """(s, u) of a world point (coarse search then refine)."""
        d2 = (self.x - x) ** 2 + (self.y - y) ** 2
        i = int(np.argmin(d2))
        s = float(self.s[i])
        px, py = self.point(s)
        h = self.heading(s)
        u = -(x - px) * math.sin(h) + (y - py) * math.cos(h)
        return s, u


PATH = PathLine()


def row_point(s):
    return PATH.offset(s, ROW_OFFSET)


def sapling_s(i):
    """Path position of sapling i (1..13, 13 = the one planted in this film)."""
    return S_HOLE - ROW_SPACING * (13 - i)


def _n2(x, y, f, z=0.0):
    return noise.noise(Vector((x * f + NOISE_OFS.x, y * f + NOISE_OFS.y, z + NOISE_OFS.z)))


def terrain_h(x, y):
    """Rolling hillside (meters).  Rises gently to the robot's left (+u side),
    rolls along the row, and turns into distant hills beyond ~140 m."""
    h = 0.055 * y + 0.018 * x
    h += 0.85 * math.sin(0.043 * x + 0.4) * math.cos(0.031 * y - 0.2)
    h += 0.45 * _n2(x, y, 0.035) + 0.12 * _n2(x, y, 0.13, 3.1) + 0.025 * _n2(x, y, 0.6, 7.7)
    r = math.hypot(x + 8.0, y)
    if r > 110.0:
        ang = math.atan2(y, x + 8.0)
        ridge = 0.55 + 0.45 * _n2(math.cos(ang) * 3.0, math.sin(ang) * 3.0, 1.0, 21.0)
        ridge += 0.25 * _n2(x, y, 0.006, 5.0)
        rise = smoothstep(110.0, 700.0, r)
        # keep the hills below ~4.3 deg towards the sun (sun sits at 6 deg)
        dsun = abs(wrap_angle(ang - SUN_HEADING))
        max_elev = math.radians(4.3 if dsun < math.radians(55) else 8.0)
        hmax = (r - 60.0) * math.tan(max_elev)
        h += min(hmax, 95.0 * rise * clamp(ridge, 0.15, 1.2))
    return h


def strip_profile(u):
    """Raise of the turned soil above the terrain at lateral offset u (taper at edges)."""
    lo, hi = STRIP_U
    edge = min(u - lo, hi - u)
    return 0.035 * smoothstep(0.0, 0.18, edge)


def soil_h(x, y):
    """Surface height of the turned soil (before footprints / hole)."""
    s, u = PATH.project(x, y)
    base = terrain_h(x, y) + strip_profile(u)
    clods = 0.013 * _n2(x, y, 7.0, 1.3) + 0.008 * _n2(x, y, 19.0, 4.2) + 0.004 * _n2(x, y, 41.0, 2.2)
    furrow = 0.006 * math.sin(u * 2.0 * math.pi / 0.21)
    return base + (clods + furrow) * smoothstep(STRIP_U[0], STRIP_U[0] + 0.12, u) * \
        (1.0 - smoothstep(STRIP_U[1] - 0.12, STRIP_U[1], u))


def surface_h(x, y):
    """Ground height used for foot placement (soil if inside the strip)."""
    s, u = PATH.project(x, y)
    if STRIP_U[0] - 0.05 < u < STRIP_U[1] + 0.05:
        return soil_h(x, y)
    return terrain_h(x, y)


def soil_h_su(x, y, u):
    """Fast soil height when the lateral offset u is already known."""
    base = terrain_h(x, y) + strip_profile(u)
    clods = 0.013 * _n2(x, y, 7.0, 1.3) + 0.008 * _n2(x, y, 19.0, 4.2) + 0.004 * _n2(x, y, 41.0, 2.2)
    furrow = 0.006 * math.sin(u * 2.0 * math.pi / 0.21)
    w = smoothstep(STRIP_U[0], STRIP_U[0] + 0.12, u) * (1.0 - smoothstep(STRIP_U[1] - 0.12, STRIP_U[1], u))
    return base + (clods + furrow) * w


# =============================================================================
#  ROBOT DIMENSIONS  (body frame: +X forward, +Y left, +Z up, origin = body centre)
# =============================================================================
LEGS = ("FL", "FR", "RL", "RR")
BODY_H = 0.40                    # standing body-centre height above the ground
CROUCH = 0.035                   # lowered while planting
BODY_LEN, BODY_W, BODY_T = 0.62, 0.26, 0.17
HIP = {"FL": (0.24, 0.175, -0.02), "FR": (0.24, -0.175, -0.02),
       "RL": (-0.26, 0.175, -0.02), "RR": (-0.26, -0.175, -0.02)}
FOOT_NOM = {"FL": (0.25, 0.19), "FR": (0.25, -0.19), "RL": (-0.25, 0.19), "RR": (-0.25, -0.19)}
KNEE_DIR = {"FL": -1.0, "FR": -1.0, "RL": 1.0, "RR": 1.0}    # -1: knee points backwards
THIGH_L, SHIN_L = 0.22, 0.24
FOOT_R = 0.03                    # rubber pad radius (shin tail = pad centre)
FOOT_SINK = 0.009                # pads press this far into soft soil
ARM_BASE = (0.13, 0.0, 0.15)     # shoulder pivot (turret top) in body frame
UPPER_L, FORE_L = 0.31, 0.30
ARM_REST_WRIST = (0.36, 0.0)     # rest pose wrist offset (r, h) from the shoulder
SPADE_TIP = (0.015, -0.165)      # spade tip in tool frame (x, z)
GRIP_CENTER = 0.10               # finger grip centre along tool +X
NECK = (0.29, 0.0, 0.03)
RACK_SLOTS = [(-0.17, 0.065), (-0.17, -0.065), (-0.27, 0.065), (-0.27, -0.065)]
RACK_COLLAR_Z = 0.182            # root-collar height of rack saplings (body frame)
TAKEN_SLOT = 0                   # the sapling the arm takes (front-left)
GRIP_ABOVE_COLLAR = 0.06

# =============================================================================
#  TIMELINE (seconds) - one source of truth for picture and sound
# =============================================================================
TL = {
    "trot_end": 4.95, "stop": 4.85, "settle": 5.0,
    "scan": (5.0, 7.0), "crouch": (6.35, 7.0),
    "dig1": 7.75, "scoop1": 7.95, "dump1": 8.62,
    "dig2": 9.2, "scoop2": 9.45, "dump2": 10.02,
    "grab": 11.2, "lift": 11.35, "swing": (11.75, 12.75), "lower_end": 13.6,
    "release": 14.05, "retract": (14.25, 15.2),
    "fl_lift": 14.55, "push": (15.0, 15.4), "tamp1": 15.72, "tamp2": 16.1, "fl_down": 16.85,
    "green": 17.0, "sway": (17.0, 20.0), "stand": (19.35, 19.95),
    "walk": 20.35,
}


# =============================================================================
#  MOTION PLANNER  (pure python: body path, gait, footholds, foot curves)
# =============================================================================
class MotionPlan:
    DT = 1.0 / 240.0

    def __init__(self):
        self.t0, self.t1 = -6.0, DURATION + 0.7
        self.ts = np.arange(self.t0, self.t1 + 1e-9, self.DT)
        self._progress()
        self._schedule()
        self._footholds()
        self.custom = {}            # leg -> (t0, t1, function(t) -> Vector)

    # ---- forward progress, lateral side step and heading ---------------------
    def _progress(self):
        ts = self.ts
        V_TROT, V_WALK = 0.42, 0.30
        t_dec, t_stop, t_w0, t_wf = 3.35, TL["stop"], TL["walk"] - 0.05, TL["walk"] + 1.2
        v = np.zeros_like(ts)
        for i, t in enumerate(ts):
            if t < t_dec:
                v[i] = V_TROT
            elif t < t_stop:
                v[i] = V_TROT * (1.0 - smootherstep((t - t_dec) / (t_stop - t_dec)))
            elif t < t_w0:
                v[i] = 0.0
            else:
                v[i] = V_WALK * smootherstep((t - t_w0) / (t_wf - t_w0))
        s = np.cumsum(v) * self.DT
        i_stop = int(np.searchsorted(ts, t_stop))
        s = s - s[i_stop] + S_STOP
        self.v = v
        self.s = s
        self.acc = np.gradient(v, self.DT)
        # side-step away from the freshly planted sapling while walking on
        self.u = np.array([-0.12 * smootherstep((t - (TL["walk"] + 0.2)) / 2.6) for t in ts])

    def _interp(self, arr, t):
        return float(np.interp(t, self.ts, arr))

    def root_xy_yaw(self, t):
        s = self._interp(self.s, t)
        u = self._interp(self.u, t)
        x, y = PATH.offset(s, u)
        du = (self._interp(self.u, t + 0.05) - self._interp(self.u, t - 0.05))
        ds = max(1e-4, self._interp(self.s, t + 0.05) - self._interp(self.s, t - 0.05))
        yaw = PATH.heading(s) + math.atan2(du, ds) * smoothstep(0.0, 0.02, ds)
        return x, y, yaw

    def nominal_foot(self, leg, t):
        x, y, yaw = self.root_xy_yaw(t)
        fx, fy = FOOT_NOM[leg]
        dx, dy = rot2(fx, fy, yaw)
        wx, wy = x + dx, y + dy
        return Vector((wx, wy, surface_h(wx, wy) - FOOT_SINK + FOOT_R))

    # ---- swing schedule ------------------------------------------------------
    def _schedule(self):
        sw = {leg: [] for leg in LEGS}
        # trot: diagonal pairs (FL+RR) and (FR+RL), period 0.5 s, swing 0.2 s
        k = 0
        while True:
            start = self.t0 + 0.5 * k
            if start > 4.76:
                break
            for leg in ("FL", "RR"):
                sw[leg].append((start, start + 0.20, 0.062))
            if start + 0.25 <= 4.76:
                for leg in ("FR", "RL"):
                    sw[leg].append((start + 0.25, start + 0.45, 0.062))
            k += 1
        # walk: 4-beat RL, FL, RR, FR, period 1.0 s, swing 0.26 s
        t_w = TL["walk"] + 0.12
        offs = {"RL": 0.0, "FL": 0.25, "RR": 0.5, "FR": 0.75}
        c = 0
        while True:
            base = t_w + c * 1.0
            if base > self.t1:
                break
            for leg, o in offs.items():
                st = base + o
                if st + 0.26 < self.t1 + 1.0:
                    sw[leg].append((st, st + 0.26, 0.072))
            c += 1
        for leg in LEGS:
            sw[leg].sort()
        self.swings = sw

    def stance_weight(self, leg, t):
        """1 when the foot carries load, 0 in swing (smooth 60 ms transitions)."""
        w = 1.0
        for (a, b, _h) in self.swings[leg]:
            if a - 0.06 < t < b + 0.06:
                w = min(w, 1.0 - min(smoothstep(a - 0.06, a, t), 1.0 - smoothstep(b, b + 0.06, t)))
        for leg_c, (a, b, _f) in self.custom.items():
            if leg_c == leg and a - 0.08 < t < b + 0.08:
                w = min(w, 1.0 - min(smoothstep(a - 0.08, a, t), 1.0 - smoothstep(b, b + 0.08, t)))
        return w

    # ---- footholds ------------------------------------------------------------
    def _footholds(self):
        """Each stance gets a foothold at the nominal foot position of the root
        pose at mid-stance; the foot is then locked there (no sliding)."""
        self.stances = {leg: [] for leg in LEGS}
        for leg in LEGS:
            sw = self.swings[leg]
            # stance before the first swing
            first_lo = sw[0][0]
            self.stances[leg].append((-1e9, first_lo, self.nominal_foot(leg, first_lo - 0.15), first_lo - 0.3))
            for i, (lo, td, _h) in enumerate(sw):
                nxt_lo = sw[i + 1][0] if i + 1 < len(sw) else None
                if nxt_lo is None:                       # last stance: final pose
                    mid, end = self.t1, 1e9
                elif td < TL["stop"] + 0.5 and nxt_lo > TL["walk"]:
                    mid, end = TL["stop"] + 0.3, nxt_lo  # stance through the planting pause
                else:
                    mid, end = 0.5 * (td + nxt_lo), nxt_lo
                self.stances[leg].append((td, end, self.nominal_foot(leg, mid), td))

    def add_custom(self, leg, t0, t1, fn):
        """A scripted foot move (e.g. pushing soil and tamping)."""
        self.custom[leg] = (t0, t1, fn)

    def stance_at(self, leg, t):
        for (a, b, p, td) in self.stances[leg]:
            if a <= t <= b:
                return p
        return None

    def foot_pos(self, leg, t):
        if leg in self.custom:
            a, b, fn = self.custom[leg]
            if a <= t <= b:
                return fn(t)
        for (lo, td, hgt) in self.swings[leg]:
            if lo < t < td:
                p0 = self.stance_at(leg, lo - 1e-6)
                p1 = self.stance_at(leg, td + 1e-6)
                tau = (t - lo) / (td - lo)
                m = smootherstep(tau)
                p = p0.lerp(p1, m)
                sp = math.sin(math.pi * tau)
                bump = 0.6 * (sp ** 1.5) + 0.4 * sp
                p.z = lerp(p0.z, p1.z, m) + hgt * bump
                return p
        p = self.stance_at(leg, t)
        return p.copy() if p is not None else self.nominal_foot(leg, t)

    def touchdowns(self):
        """Planned touchdowns (leg, time, position) - used for footprints."""
        out = []
        for leg in LEGS:
            for (_a, _b, p, td) in self.stances[leg]:
                out.append((leg, td, p))
        if "FL" in self.custom:
            a, b, fn = self.custom["FL"]
            out.append(("FL", b, fn(b)))
        return out

    # ---- ground reference under the body -------------------------------------
    def ground_ref(self, t):
        """Smoothed ground plane under the root: height, pitch, roll."""
        x, y, yaw = self.root_xy_yaw(t)
        pts = {}
        for leg in LEGS:
            fx, fy = FOOT_NOM[leg]
            dx, dy = rot2(fx, fy, yaw)
            s, u = PATH.project(x + dx, y + dy)
            pts[leg] = terrain_h(x + dx, y + dy) + strip_profile(u) - FOOT_SINK
        z = sum(pts.values()) / 4.0
        front = 0.5 * (pts["FL"] + pts["FR"])
        rear = 0.5 * (pts["RL"] + pts["RR"])
        left = 0.5 * (pts["FL"] + pts["RL"])
        right = 0.5 * (pts["FR"] + pts["RR"])
        pitch = -math.atan2(front - rear, 0.5)          # about +Y: nose-up is negative
        roll = math.atan2(left - right, 0.38)           # about +X: left-up is positive
        return z, pitch, roll


# =============================================================================
#  MATERIALS  (Cycles, procedural only)
# =============================================================================
def sock(node, key, out=False):
    """Socket by index or by name (prefers enabled sockets: Mix/Math duplicates)."""
    socks = node.outputs if out else node.inputs
    if isinstance(key, int):
        return socks[key]
    for s in socks:
        if s.name == key and getattr(s, "enabled", True):
            return s
    for s in socks:
        if s.name == key:
            return s
    raise KeyError(f"{node.bl_idname} has no socket {key!r}")


class NB:
    """Tiny node-tree builder used for shader and geometry node trees."""

    def __init__(self, tree, clear=True):
        self.tree = tree
        if clear:
            tree.nodes.clear()

    def node(self, idname, inputs=None, **attrs):
        n = self.tree.nodes.new(idname)
        for k, v in attrs.items():
            setattr(n, k, v)
        for k, v in (inputs or {}).items():
            self.set(n, k, v)
        return n

    def link(self, a, b):
        self.tree.links.new(a, b)

    def set(self, node, key, value):
        s = sock(node, key)
        if isinstance(value, bpy.types.NodeSocket):
            self.link(value, s)
        else:
            if s.type == "RGBA" and hasattr(value, "__len__") and len(value) == 3:
                value = (value[0], value[1], value[2], 1.0)
            s.default_value = value

    # convenience ---------------------------------------------------------------
    def math(self, op, a, b=0.0, c=0.0, clamp_=False):
        n = self.node("ShaderNodeMath", operation=op, use_clamp=clamp_)
        for i, v in enumerate((a, b, c)):
            if isinstance(v, bpy.types.NodeSocket):
                self.link(v, n.inputs[i])
            else:
                n.inputs[i].default_value = v
        return n.outputs[0]

    def vmath(self, op, a, b=None, scale=None):
        n = self.node("ShaderNodeVectorMath", operation=op)
        for i, v in enumerate((a, b)):
            if v is None:
                continue
            if isinstance(v, bpy.types.NodeSocket):
                self.link(v, n.inputs[i])
            else:
                n.inputs[i].default_value = v
        if scale is not None:
            self.set(n, "Scale", scale)
        out = sock(n, "Value", True) if op in ("DOT_PRODUCT", "LENGTH", "DISTANCE") else sock(n, "Vector", True)
        return out

    def maprange(self, v, a, b, c=0.0, d=1.0, clamp_=True, interp="LINEAR"):
        n = self.node("ShaderNodeMapRange", clamp=clamp_, interpolation_type=interp)
        if isinstance(v, bpy.types.NodeSocket):
            self.link(v, n.inputs[0])
        else:
            n.inputs[0].default_value = v
        n.inputs[1].default_value, n.inputs[2].default_value = a, b
        n.inputs[3].default_value, n.inputs[4].default_value = c, d
        return n.outputs[0]

    def mix(self, fac, a, b, blend="MIX"):
        n = self.node("ShaderNodeMix", data_type="RGBA", blend_type=blend)
        self.set(n, 0, fac)
        n_a = [s for s in n.inputs if s.name == "A" and s.type == "RGBA"][0]
        n_b = [s for s in n.inputs if s.name == "B" and s.type == "RGBA"][0]
        for s, v in ((n_a, a), (n_b, b)):
            if isinstance(v, bpy.types.NodeSocket):
                self.link(v, s)
            else:
                s.default_value = (v[0], v[1], v[2], 1.0) if len(v) == 3 else v
        return [s for s in n.outputs if s.type == "RGBA"][0]

    def mixf(self, fac, a, b):
        n = self.node("ShaderNodeMix", data_type="FLOAT")
        self.set(n, 0, fac)
        fa = [s for s in n.inputs if s.name == "A" and s.type == "VALUE"][0]
        fb = [s for s in n.inputs if s.name == "B" and s.type == "VALUE"][0]
        for s, v in ((fa, a), (fb, b)):
            if isinstance(v, bpy.types.NodeSocket):
                self.link(v, s)
            else:
                s.default_value = v
        return [s for s in n.outputs if s.type == "VALUE"][0]

    def noise(self, vec=None, scale=5.0, detail=4.0, rough=0.55, dims="3D", w=None, distortion=0.0):
        n = self.node("ShaderNodeTexNoise", noise_dimensions=dims)
        if vec is not None:
            self.set(n, "Vector", vec)
        self.set(n, "Scale", scale)
        self.set(n, "Detail", detail)
        self.set(n, "Roughness", rough)
        self.set(n, "Distortion", distortion)
        if w is not None:
            self.set(n, "W", w)
        return n

    def voronoi(self, vec=None, scale=5.0, feature="F1", rand=1.0):
        n = self.node("ShaderNodeTexVoronoi", feature=feature)
        if vec is not None:
            self.set(n, "Vector", vec)
        self.set(n, "Scale", scale)
        self.set(n, "Randomness", rand)
        return n

    def ramp(self, fac, stops):
        n = self.node("ShaderNodeValToRGB")
        self.set(n, "Factor", fac)
        els = n.color_ramp.elements
        while len(els) > 1:
            els.remove(els[-1])
        els[0].position = stops[0][0]
        els[0].color = tuple(stops[0][1]) + ((1.0,) if len(stops[0][1]) == 3 else ())
        for pos, col in stops[1:]:
            e = els.new(pos)
            e.color = tuple(col) + ((1.0,) if len(col) == 3 else ())
        return sock(n, "Color", True)

    def bump(self, height, strength=0.2, distance=0.01, normal=None):
        n = self.node("ShaderNodeBump")
        self.set(n, "Height", height)
        self.set(n, "Strength", strength)
        self.set(n, "Distance", distance)
        if normal is not None:
            self.set(n, "Normal", normal)
        return sock(n, "Normal", True)

    def texcoord(self, which="Object"):
        n = self.node("ShaderNodeTexCoord")
        return sock(n, which, True)

    def attr(self, name, kind="GEOMETRY", out="Factor"):
        n = self.node("ShaderNodeAttribute", attribute_type=kind, attribute_name=name)
        return sock(n, out, True)

    def principled(self, **inputs):
        n = self.node("ShaderNodeBsdfPrincipled")
        for k, v in inputs.items():
            self.set(n, k.replace("_", " "), v)
        return n


def new_material(name):
    mat = bpy.data.materials.new(name)
    if mat.node_tree is None:
        mat.use_nodes = True
    nb = NB(mat.node_tree)
    out = nb.node("ShaderNodeOutputMaterial", target="ALL")
    return mat, nb, out


def edge_mask(nb, radius=0.006, lo=0.015, hi=0.10):
    """Cycles edge detector: difference between bevelled and true normal."""
    bev = nb.node("ShaderNodeBevel", samples=4)
    nb.set(bev, "Radius", radius)
    geo = nb.node("ShaderNodeNewGeometry")
    d = nb.vmath("DOT_PRODUCT", sock(bev, "Normal", True), sock(geo, "Normal", True))
    e = nb.math("SUBTRACT", 1.0, d)
    return nb.maprange(e, lo, hi, 0.0, 1.0)


def mat_paint(name, base, rough=0.48, wear=True, primer=(0.42, 0.43, 0.44), coat=0.08,
              rough_var=0.16, dirt_crevice=0.5):
    """Painted panel: subtle roughness variation, orange-peel, worn/chipped edges."""
    mat, nb, out = new_material(name)
    oc = nb.texcoord("Object")
    big = nb.noise(oc, scale=3.5, detail=3.0)
    fine = nb.noise(oc, scale=38.0, detail=6.0, rough=0.6)
    scratch_vec = nb.node("ShaderNodeMapping")
    nb.set(scratch_vec, "Vector", oc)
    nb.set(scratch_vec, "Scale", (1.0, 1.0, 22.0))
    scratches = nb.noise(sock(scratch_vec, "Vector", True), scale=55.0, detail=2.0, rough=0.4)
    scr = nb.maprange(sock(scratches, "Factor", True), 0.64, 0.70, 0.0, 1.0)
    rough_s = nb.math("ADD", rough - rough_var * 0.5,
                      nb.math("MULTIPLY", sock(big, "Factor", True), rough_var))
    rough_s = nb.math("ADD", rough_s, nb.math("MULTIPLY", scr, -0.12))
    col_var = nb.maprange(sock(big, "Factor", True), 0.3, 0.7, 0.9, 1.1)
    base_col = nb.mix(1.0, base, nb.node("ShaderNodeCombineColor", inputs={
        "Red": col_var, "Green": col_var, "Blue": col_var}).outputs[0], blend="MULTIPLY")
    bsdf = nb.principled(Roughness=rough_s, Coat_Weight=coat, Coat_Roughness=0.25)
    nb.set(bsdf, "Specular IOR Level", 0.5)
    if wear:
        em = edge_mask(nb)
        chip_n = nb.noise(oc, scale=24.0, detail=8.0, rough=0.7)
        chips = nb.math("MULTIPLY", em, nb.maprange(sock(chip_n, "Factor", True), 0.38, 0.62, 0.0, 1.6))
        worn = nb.maprange(chips, 0.45, 0.55, 0.0, 1.0)
        base_col = nb.mix(worn, base_col, primer)
        nb.set(bsdf, "Metallic", nb.math("MULTIPLY", worn, 0.85))
        rough_s = nb.mixf(worn, rough_s, 0.32)
        nb.set(bsdf, "Roughness", rough_s)
    # dirt settling in crevices
    ao = nb.node("ShaderNodeAmbientOcclusion", samples=4)
    nb.set(ao, "Distance", 0.03)
    crev = nb.math("POWER", sock(ao, "AO", True), 1.5)
    base_col = nb.mix(nb.math("MULTIPLY", nb.math("SUBTRACT", 1.0, crev), dirt_crevice),
                      base_col, (0.045, 0.033, 0.022))
    nb.set(bsdf, "Base Color", base_col)
    peel = nb.noise(oc, scale=420.0, detail=2.0)
    nb.set(bsdf, "Normal", nb.bump(sock(fine, "Factor", True), 0.04, 0.002,
                                   nb.bump(sock(peel, "Factor", True), 0.015, 0.001)))
    nb.link(bsdf.outputs[0], out.inputs["Surface"])
    return mat


def mat_metal(name, base, rough=0.28, aniso=0.0, axis="Y", brushed=True):
    mat, nb, out = new_material(name)
    oc = nb.texcoord("Object")
    bsdf = nb.principled(Base_Color=base, Metallic=1.0, Roughness=rough)
    if aniso > 0:
        tan = nb.node("ShaderNodeTangent", direction_type="RADIAL", axis=axis)
        nb.set(bsdf, "Anisotropic", aniso)
        nb.set(bsdf, "Tangent", sock(tan, "Tangent", True))
    if brushed:
        mp = nb.node("ShaderNodeMapping")
        nb.set(mp, "Vector", oc)
        sc = {"X": (400.0, 4.0, 4.0), "Y": (4.0, 400.0, 4.0), "Z": (4.0, 4.0, 400.0)}[axis]
        nb.set(mp, "Scale", sc)
        streak = nb.noise(sock(mp, "Vector", True), scale=2.0, detail=6.0, rough=0.6)
        r = nb.maprange(sock(streak, "Factor", True), 0.3, 0.7, rough - 0.07, rough + 0.09)
        nb.set(bsdf, "Roughness", r)
        nb.set(bsdf, "Normal", nb.bump(sock(streak, "Factor", True), 0.05, 0.0005))
    nb.link(bsdf.outputs[0], out.inputs["Surface"])
    return mat


def mat_rubber(name, base=(0.016, 0.016, 0.017), rough=0.62, sheen=0.25):
    mat, nb, out = new_material(name)
    oc = nb.texcoord("Object")
    n = nb.noise(oc, scale=180.0, detail=3.0)
    bsdf = nb.principled(Base_Color=base, Roughness=nb.maprange(sock(n, "Factor", True), 0.3, 0.7, rough - 0.08, rough + 0.08),
                         Sheen_Weight=sheen, Sheen_Roughness=0.6)
    nb.set(bsdf, "Normal", nb.bump(sock(n, "Factor", True), 0.08, 0.001))
    nb.link(bsdf.outputs[0], out.inputs["Surface"])
    return mat


def mat_dirty(name, clean_builder="paint"):
    """Lower legs and feet: dirt creeps up from the foot.  The amount is the
    animated object custom property ["dirt"] (0..1); ["foot_z"] is the local
    height of the foot centre, so the mask follows the part rigidly."""
    mat, nb, out = new_material(name)
    oc = nb.texcoord("Object")
    sep = nb.node("ShaderNodeSeparateXYZ")
    nb.set(sep, "Vector", oc)
    dirt = nb.attr("dirt", "OBJECT")
    foot_z = nb.attr("foot_z", "OBJECT")
    height = nb.math("SUBTRACT", sock(sep, "Z", True), foot_z)       # metres above the foot centre
    nz = nb.noise(oc, scale=30.0, detail=6.0, rough=0.65)
    nz2 = nb.noise(oc, scale=7.0, detail=2.0)
    line = nb.math("ADD", nb.math("MULTIPLY", dirt, 0.19), -0.035)
    jitter = nb.math("MULTIPLY", nb.math("SUBTRACT", sock(nz2, "Factor", True), 0.5), 0.07)
    edge = nb.math("SUBTRACT", nb.math("ADD", line, jitter), height)
    caked = nb.maprange(edge, -0.004, 0.02, 0.0, 1.0)
    spots_v = nb.voronoi(oc, scale=140.0, feature="F1")
    spots = nb.maprange(sock(spots_v, "Distance", True), 0.12, 0.25, 1.0, 0.0)
    splash_zone = nb.maprange(edge, -0.07, 0.0, 0.0, 1.0)
    splash = nb.math("MULTIPLY", nb.math("MULTIPLY", spots, splash_zone), nb.math("MULTIPLY", dirt, 1.3), clamp_=True)
    mask = nb.math("MAXIMUM", caked, splash)
    mask = nb.math("MULTIPLY", mask, nb.maprange(sock(nz, "Factor", True), 0.25, 0.5, 0.55, 1.0))
    if clean_builder == "rubber":
        clean = (0.016, 0.016, 0.017)
        clean_r = 0.62
    else:
        clean = (0.026, 0.028, 0.031)
        clean_r = 0.47
    wet = nb.noise(oc, scale=12.0, detail=3.0)
    dirt_col = nb.mix(sock(wet, "Factor", True), (0.105, 0.072, 0.043), (0.05, 0.034, 0.021))
    base = nb.mix(mask, clean, dirt_col)
    rough = nb.mixf(mask, clean_r, nb.maprange(sock(wet, "Factor", True), 0.3, 0.7, 0.95, 0.62))
    bsdf = nb.principled(Base_Color=base, Roughness=rough)
    nb.set(bsdf, "Specular IOR Level", 0.45)
    clod = nb.voronoi(oc, scale=260.0, feature="F1")
    h = nb.math("MULTIPLY", sock(clod, "Distance", True), mask)
    nb.set(bsdf, "Normal", nb.bump(h, 0.6, 0.002))
    nb.link(bsdf.outputs[0], out.inputs["Surface"])
    return mat


def mat_visor():
    mat, nb, out = new_material("RB_Visor")
    lw = nb.node("ShaderNodeLayerWeight")
    nb.set(lw, "Blend", 0.25)
    bsdf = nb.principled(Base_Color=(0.004, 0.005, 0.007), Roughness=0.035, Coat_Weight=1.0,
                         Coat_Roughness=0.02, Transmission_Weight=0.55, IOR=1.52)
    nb.set(bsdf, "Specular IOR Level", 0.6)
    nb.link(bsdf.outputs[0], out.inputs["Surface"])
    return mat


def mat_led():
    """Status LED: colour and power come from object properties
    ["led_green"] (0 cyan .. 1 green) and ["led_power"]."""
    mat, nb, out = new_material("RB_LED")
    g = nb.attr("led_green", "OBJECT")
    pw = nb.attr("led_power", "OBJECT")
    col = nb.mix(g, (0.0, 0.78, 1.0), (0.12, 1.0, 0.22))
    em = nb.node("ShaderNodeEmission")
    nb.set(em, "Color", col)
    nb.set(em, "Strength", nb.math("MULTIPLY", pw, 30.0))
    glass = nb.principled(Base_Color=(0.6, 0.9, 1.0), Roughness=0.08, Transmission_Weight=0.8, Coat_Weight=1.0)
    add = nb.node("ShaderNodeAddShader")
    nb.link(em.outputs[0], add.inputs[0])
    nb.link(glass.outputs[0], add.inputs[1])
    nb.link(add.outputs[0], out.inputs["Surface"])
    return mat


def mat_emissive(name, color, strength):
    mat, nb, out = new_material(name)
    em = nb.node("ShaderNodeEmission", inputs={"Color": color, "Strength": strength})
    nb.link(em.outputs[0], out.inputs["Surface"])
    return mat


def mat_leaf(name="SP_Leaf", base=(0.055, 0.15, 0.018), trans=(0.20, 0.42, 0.04), mixv=0.4):
    """Thin leaves: Principled + Translucent so they glow when back-lit."""
    mat, nb, out = new_material(name)
    oc = nb.texcoord("Object")
    rnd = nb.node("ShaderNodeObjectInfo")
    vein_n = nb.noise(oc, scale=95.0, detail=3.0)
    var = nb.noise(oc, scale=6.0, detail=2.0)
    v = nb.math("ADD", nb.math("MULTIPLY", sock(rnd, "Random", True), 0.35), sock(var, "Factor", True))
    col = nb.mix(nb.maprange(v, 0.4, 1.2, 0.0, 1.0), base, (0.12, 0.19, 0.03))
    tcol = nb.mix(nb.maprange(v, 0.4, 1.2, 0.0, 1.0), trans, (0.36, 0.48, 0.06))
    bsdf = nb.principled(Base_Color=col, Roughness=0.38, Sheen_Weight=0.15)
    nb.set(bsdf, "Specular IOR Level", 0.55)
    nb.set(bsdf, "Normal", nb.bump(sock(vein_n, "Factor", True), 0.15, 0.0008))
    tr = nb.node("ShaderNodeBsdfTranslucent")
    nb.set(tr, "Color", tcol)
    mx = nb.node("ShaderNodeMixShader")
    nb.set(mx, 0, mixv)
    nb.link(bsdf.outputs[0], mx.inputs[1])
    nb.link(tr.outputs[0], mx.inputs[2])
    nb.link(mx.outputs[0], out.inputs["Surface"])
    return mat


def mat_simple(name, base, rough=0.6, metallic=0.0, bump_scale=0.0, bump_str=0.0, var=0.0, sheen=0.0,
               var_scale=8.0):
    mat, nb, out = new_material(name)
    oc = nb.texcoord("Object")
    bsdf = nb.principled(Roughness=rough, Metallic=metallic, Sheen_Weight=sheen)
    if var > 0:
        n = nb.noise(oc, scale=var_scale, detail=3.0)
        f = nb.maprange(sock(n, "Factor", True), 0.3, 0.7, 1.0 - var, 1.0 + var)
        col = nb.mix(1.0, base, nb.node("ShaderNodeCombineColor", inputs={"Red": f, "Green": f, "Blue": f}).outputs[0],
                     blend="MULTIPLY")
        nb.set(bsdf, "Base Color", col)
    else:
        nb.set(bsdf, "Base Color", base)
    if bump_scale > 0:
        bn = nb.noise(oc, scale=bump_scale, detail=5.0, rough=0.6)
        nb.set(bsdf, "Normal", nb.bump(sock(bn, "Factor", True), bump_str, 0.003))
    nb.link(bsdf.outputs[0], out.inputs["Surface"])
    return mat


def mat_burlap():
    mat, nb, out = new_material("SP_Burlap")
    oc = nb.texcoord("Object")
    w1 = nb.node("ShaderNodeTexWave", wave_type="BANDS", bands_direction="X")
    w2 = nb.node("ShaderNodeTexWave", wave_type="BANDS", bands_direction="Z")
    for w in (w1, w2):
        nb.set(w, "Vector", oc)
        nb.set(w, "Scale", 210.0)
        nb.set(w, "Distortion", 3.0)
        nb.set(w, "Detail", 3.0)
    weave = nb.math("MAXIMUM", sock(w1, "Factor", True), sock(w2, "Factor", True))
    fib = nb.noise(oc, scale=300.0, detail=8.0, rough=0.7)
    stain = nb.noise(oc, scale=14.0, detail=3.0)
    col = nb.mix(sock(stain, "Factor", True), (0.33, 0.23, 0.12), (0.17, 0.11, 0.06))
    col = nb.mix(nb.maprange(weave, 0.2, 0.9, 0.35, 0.0), col, (0.07, 0.045, 0.025))
    bsdf = nb.principled(Base_Color=col, Roughness=0.9, Sheen_Weight=0.5, Sheen_Roughness=0.4)
    h = nb.math("ADD", weave, nb.math("MULTIPLY", sock(fib, "Factor", True), 0.4))
    nb.set(bsdf, "Normal", nb.bump(h, 0.55, 0.0015))
    nb.link(bsdf.outputs[0], out.inputs["Surface"])
    return mat


def mat_wood():
    mat, nb, out = new_material("SP_Stake")
    oc = nb.texcoord("Object")
    mp = nb.node("ShaderNodeMapping")
    nb.set(mp, "Vector", oc)
    nb.set(mp, "Scale", (30.0, 30.0, 1.5))
    grain = nb.noise(sock(mp, "Vector", True), scale=3.0, detail=8.0, rough=0.6, distortion=1.5)
    col = nb.ramp(sock(grain, "Factor", True), [(0.3, (0.32, 0.21, 0.11)), (0.55, (0.50, 0.35, 0.19)),
                                                  (0.75, (0.40, 0.27, 0.14))])
    bsdf = nb.principled(Base_Color=col, Roughness=0.78)
    nb.set(bsdf, "Normal", nb.bump(sock(grain, "Factor", True), 0.25, 0.002))
    nb.link(bsdf.outputs[0], out.inputs["Surface"])
    return mat


def mat_soil(name="EN_Soil", clump=False):
    """Freshly turned soil: wet and dry patches, fresh-dug and footprint
    attributes written by the soil geometry nodes ("fresh", "print")."""
    mat, nb, out = new_material(name)
    oc = nb.texcoord("Object")
    pos_src = oc
    if not clump:
        geo = nb.node("ShaderNodeNewGeometry")
        pos_src = sock(geo, "Position", True)
    wet_n = nb.noise(pos_src, scale=1.3, detail=5.0, rough=0.65, distortion=0.4)
    wet = nb.maprange(sock(wet_n, "Factor", True), 0.50, 0.57, 0.0, 1.0)
    if clump:
        wet = nb.maprange(sock(wet_n, "Factor", True), 0.2, 0.8, 0.6, 1.0)
    else:
        fresh = nb.attr("fresh")
        printm = nb.attr("print")
        wet = nb.math("MAXIMUM", wet, nb.math("MULTIPLY", fresh, 0.85))
        wet = nb.math("MAXIMUM", wet, nb.math("MULTIPLY", printm, 0.35))
    crumbs = nb.voronoi(pos_src, scale=95.0, feature="F1", rand=1.0)
    crumb2 = nb.voronoi(pos_src, scale=260.0, feature="SMOOTH_F1")
    var = nb.noise(pos_src, scale=7.0, detail=5.0)
    dry_col = nb.mix(sock(var, "Factor", True), (0.052, 0.031, 0.016), (0.078, 0.048, 0.026))
    wet_col = nb.mix(sock(var, "Factor", True), (0.020, 0.012, 0.007), (0.030, 0.019, 0.011))
    col = nb.mix(wet, dry_col, wet_col)
    grit = nb.node("ShaderNodeTexWhiteNoise", noise_dimensions="3D")
    nb.set(grit, "Vector", nb.vmath("SCALE", pos_src, scale=900.0))
    sparkle = nb.maprange(sock(grit, "Value", True), 0.985, 1.0, 0.0, 1.0)
    col = nb.mix(nb.math("MULTIPLY", sparkle, 0.6), col, (0.25, 0.22, 0.18))
    rough = nb.mixf(wet, 0.97, 0.52)
    rough = nb.math("SUBTRACT", rough, nb.math("MULTIPLY", sparkle, 0.35))
    bsdf = nb.principled(Base_Color=col, Roughness=rough, Coat_Weight=nb.math("MULTIPLY", wet, 0.06),
                         Coat_Roughness=0.5)
    nb.set(bsdf, "Specular IOR Level", 0.35)
    h = nb.math("ADD", nb.math("MULTIPLY", sock(crumbs, "Distance", True), 1.0),
                nb.math("MULTIPLY", sock(crumb2, "Distance", True), 0.5))
    if not clump:
        h = nb.math("MULTIPLY", h, nb.math("SUBTRACT", 1.0, nb.math("MULTIPLY", printm, 0.6)))
    nb.set(bsdf, "Normal", nb.bump(h, 0.75, 0.006))
    nb.link(bsdf.outputs[0], out.inputs["Surface"])
    return mat


def mat_grass(name, dry=False):
    """Grass blades: colour varies per instance ("gvar" from geometry nodes),
    darker at the base, translucent so back-light glows through."""
    mat, nb, out = new_material(name)
    oc = nb.texcoord("Object")
    sep = nb.node("ShaderNodeSeparateXYZ")
    nb.set(sep, "Vector", oc)
    hgt = nb.maprange(sock(sep, "Z", True), 0.0, 0.35, 0.0, 1.0)
    gvar = nb.attr("gvar", "INSTANCER")
    if dry:
        tip = nb.mix(gvar, (0.36, 0.27, 0.12), (0.28, 0.20, 0.09))
        root = (0.12, 0.09, 0.04)
        tcol = (0.45, 0.33, 0.12)
    else:
        tip = nb.ramp(gvar, [(0.0, (0.035, 0.11, 0.012)), (0.45, (0.06, 0.15, 0.018)),
                             (0.8, (0.11, 0.17, 0.025)), (1.0, (0.18, 0.18, 0.04))])
        root = (0.02, 0.05, 0.01)
        tcol = nb.mix(gvar, (0.16, 0.36, 0.03), (0.32, 0.40, 0.06))
    col = nb.mix(nb.math("POWER", hgt, 0.6), root, tip)
    n = nb.noise(oc, scale=60.0, detail=2.0)
    bsdf = nb.principled(Base_Color=col, Roughness=nb.maprange(sock(n, "Factor", True), 0.3, 0.7, 0.32, 0.5))
    nb.set(bsdf, "Specular IOR Level", 0.6)
    tr = nb.node("ShaderNodeBsdfTranslucent")
    nb.set(tr, "Color", tcol)
    mx = nb.node("ShaderNodeMixShader")
    nb.set(mx, 0, 0.32 if not dry else 0.22)
    nb.link(bsdf.outputs[0], mx.inputs[1])
    nb.link(tr.outputs[0], mx.inputs[2])
    nb.link(mx.outputs[0], out.inputs["Surface"])
    return mat


def mat_dew():
    mat, nb, out = new_material("EN_Dew")
    bsdf = nb.principled(Base_Color=(1.0, 1.0, 1.0), Roughness=0.0, Transmission_Weight=1.0, IOR=1.333)
    nb.link(bsdf.outputs[0], out.inputs["Surface"])
    return mat


def mat_terrain():
    """Ground beneath the grass and the far meadow / forest patches."""
    mat, nb, out = new_material("EN_Terrain")
    geo = nb.node("ShaderNodeNewGeometry")
    p = sock(geo, "Position", True)
    n1 = nb.noise(p, scale=0.05, detail=4.0)
    n2 = nb.noise(p, scale=0.6, detail=6.0)
    n3 = nb.noise(p, scale=0.004, detail=3.0)
    meadow = nb.mix(sock(n2, "Factor", True), (0.035, 0.07, 0.012), (0.07, 0.09, 0.02))
    meadow = nb.mix(nb.maprange(sock(n1, "Factor", True), 0.55, 0.7, 0.0, 1.0), meadow, (0.11, 0.10, 0.035))
    forest = nb.mix(sock(n2, "Factor", True), (0.012, 0.03, 0.008), (0.025, 0.045, 0.012))
    fm = nb.maprange(sock(n3, "Factor", True), 0.5, 0.58, 0.0, 1.0)
    cam = nb.node("ShaderNodeCameraData")
    far = nb.maprange(sock(cam, "View Distance", True), 60.0, 160.0, 0.0, 1.0)
    col = nb.mix(nb.math("MULTIPLY", fm, far), meadow, forest)
    earth = nb.mix(sock(n2, "Factor", True), (0.05, 0.035, 0.02), (0.03, 0.04, 0.012))
    near = nb.maprange(sock(cam, "View Distance", True), 4.0, 20.0, 0.45, 0.0)
    col = nb.mix(near, col, earth)
    bsdf = nb.principled(Base_Color=col, Roughness=0.85)
    nb.set(bsdf, "Normal", nb.bump(sock(n2, "Factor", True), 0.3, 0.05))
    nb.link(bsdf.outputs[0], out.inputs["Surface"])
    return mat


def mat_volume(density, name="EN_Atmosphere", anisotropy=0.7, color=(1.0, 0.93, 0.84)):
    mat, nb, out = new_material(name)
    vol = nb.node("ShaderNodeVolumePrincipled")
    nb.set(vol, "Color", color)
    nb.set(vol, "Density", density)
    nb.set(vol, "Anisotropy", anisotropy)
    nb.link(vol.outputs[0], out.inputs["Volume"])
    return mat


def mat_dust():
    mat, nb, out = new_material("EN_Dust")
    tr = nb.node("ShaderNodeBsdfTranslucent", inputs={"Color": (1.0, 0.93, 0.8)})
    df = nb.principled(Base_Color=(0.8, 0.75, 0.65), Roughness=0.9)
    mx = nb.node("ShaderNodeMixShader")
    nb.set(mx, 0, 0.6)
    nb.link(df.outputs[0], mx.inputs[1])
    nb.link(tr.outputs[0], mx.inputs[2])
    nb.link(mx.outputs[0], out.inputs["Surface"])
    return mat


def build_materials():
    """Create every material once; parts look them up in STATE['mat']."""
    M = {}
    M["graphite"] = mat_paint("RB_Graphite", (0.026, 0.028, 0.031), rough=0.5, primer=(0.20, 0.21, 0.22))
    M["orange"] = mat_paint("RB_Orange", (0.86, 0.16, 0.004), rough=0.42, primer=(0.50, 0.50, 0.50), coat=0.12)
    M["alu"] = mat_metal("RB_AluY", (0.80, 0.81, 0.83), rough=0.24, aniso=0.75, axis="Y")
    M["alu_x"] = mat_metal("RB_AluX", (0.80, 0.81, 0.83), rough=0.24, aniso=0.75, axis="X")
    M["alu_z"] = mat_metal("RB_AluZ", (0.80, 0.81, 0.83), rough=0.24, aniso=0.75, axis="Z")
    M["darkmetal"] = mat_metal("RB_DarkMetal", (0.05, 0.052, 0.056), rough=0.36, brushed=False)
    M["bolt"] = mat_metal("RB_Bolt", (0.55, 0.55, 0.56), rough=0.3, brushed=False)
    M["rubber"] = mat_rubber("RB_Rubber")
    M["cable"] = mat_rubber("RB_Cable", base=(0.012, 0.012, 0.013), rough=0.42, sheen=0.1)
    M["seam"] = mat_simple("RB_Seam", (0.004, 0.004, 0.005), rough=0.85)
    M["visor"] = mat_visor()
    M["led"] = mat_led()
    M["lens"] = mat_emissive("RB_SensorGlow", (0.1, 0.55, 0.8), 1.2)
    M["legdirt"] = mat_dirty("RB_LegDirt", "paint")
    M["footdirt"] = mat_dirty("RB_FootDirt", "rubber")
    M["spade"] = mat_metal("RB_Spade", (0.62, 0.62, 0.62), rough=0.33, brushed=False)
    M["leaf"] = mat_leaf()
    M["bark"] = mat_simple("SP_Bark", (0.075, 0.06, 0.03), rough=0.6, var=0.25, var_scale=30.0,
                           bump_scale=200.0, bump_str=0.2)
    M["burlap"] = mat_burlap()
    M["twine"] = mat_simple("SP_Twine", (0.40, 0.31, 0.17), rough=0.85, bump_scale=600.0, bump_str=0.4, sheen=0.3)
    M["stake"] = mat_wood()
    M["tie"] = mat_simple("SP_Tie", (0.03, 0.12, 0.03), rough=0.4)
    M["soil"] = mat_soil()
    M["clump"] = mat_soil("EN_SoilClump", clump=True)
    M["soil_dry"] = mat_simple("EN_SoilDry", (0.062, 0.039, 0.021), rough=0.95, var=0.25, var_scale=60.0,
                               bump_scale=300.0, bump_str=0.5)
    M["terrain"] = mat_terrain()
    M["grass"] = mat_grass("EN_Grass")
    M["grass_dry"] = mat_grass("EN_GrassDry", dry=True)
    M["dew"] = mat_dew()
    M["pebble"] = mat_simple("EN_Pebble", (0.30, 0.26, 0.21), rough=0.62, var=0.4, var_scale=40.0,
                             bump_scale=90.0, bump_str=0.35)
    M["twig"] = mat_simple("EN_Twig", (0.16, 0.11, 0.07), rough=0.8, var=0.3, var_scale=50.0,
                           bump_scale=300.0, bump_str=0.4)
    M["treeleaf"] = mat_leaf("EN_TreeLeaf", base=(0.025, 0.06, 0.012), trans=(0.10, 0.22, 0.02), mixv=0.3)
    M["treebark"] = mat_simple("EN_TreeBark", (0.05, 0.04, 0.03), rough=0.9, bump_scale=20.0, bump_str=0.5)
    M["bird"] = mat_simple("EN_Bird", (0.035, 0.03, 0.028), rough=0.55, sheen=0.4)
    M["dust"] = mat_dust()
    M["volume"] = mat_volume(0.0017, anisotropy=0.75, color=(1.0, 0.86, 0.68))
    M["mist"] = mat_volume(0.00028, "EN_DistantMist", anisotropy=0.55, color=(1.0, 0.88, 0.76))
    STATE["mat"] = M
    log(f"{len(M)} materials created")
    return M


# =============================================================================
#  MESH TOOLKIT  (bmesh primitives, bevelled, merged per rigid part)
# =============================================================================
def rot_y_to(direction):
    """Rotation that maps local -Z onto `direction` (rotation about Y only
    when the direction lies in the XZ plane, general otherwise)."""
    d = Vector(direction).normalized()
    return Vector((0, 0, -1)).rotation_difference(d).to_matrix().to_4x4()


class Geo:
    """Accumulates primitives (each with its own material) into one mesh."""

    def __init__(self, name):
        self.name = name
        self.bm = bmesh.new()
        self.mats = []

    def _mi(self, mat):
        if mat not in self.mats:
            self.mats.append(mat)
        return self.mats.index(mat)

    def add_bm(self, tmp, mat, M=None, smooth=True, sharp_angle=None):
        if M is not None:
            bmesh.ops.transform(tmp, matrix=M, verts=tmp.verts)
        idx = self._mi(mat)
        tmp.verts.index_update()
        vm = [self.bm.verts.new(v.co) for v in tmp.verts]
        sharp_edges = set()
        if sharp_angle is not None:
            for e in tmp.edges:
                if len(e.link_faces) == 2 and e.calc_face_angle(0.0) > sharp_angle:
                    sharp_edges.add((e.verts[0].index, e.verts[1].index))
        for f in tmp.faces:
            try:
                nf = self.bm.faces.new([vm[v.index] for v in f.verts])
            except ValueError:
                continue
            nf.material_index = idx
            nf.smooth = smooth
        if sharp_edges:
            self.bm.edges.ensure_lookup_table()
            for a, b in sharp_edges:
                e = self.bm.edges.get((vm[a], vm[b]))
                if e:
                    e.smooth = False
        tmp.free()

    # ---- primitives ------------------------------------------------------------
    def box(self, center, size, mat, radius=0.0, segs=3, M=None):
        tmp = bmesh.new()
        bmesh.ops.create_cube(tmp, size=1.0)
        for v in tmp.verts:
            v.co = Vector((v.co.x * size[0], v.co.y * size[1], v.co.z * size[2]))
        r = min(radius, 0.49 * min(size))
        if r > 1e-5:
            bmesh.ops.bevel(tmp, geom=list(tmp.edges), offset=r, offset_type="OFFSET", segments=segs,
                            profile=0.5, affect="EDGES", clamp_overlap=True)
        T = Matrix.Translation(center)
        self.add_bm(tmp, mat, (M @ T) if M is not None else T, sharp_angle=math.radians(50))

    def frustum(self, z0, z1, size0, size1, mat, radius=0.0, segs=3, M=None, xoff=(0.0, 0.0)):
        """Tapered box along Z from z0 (size0 = (sx, sy)) to z1 (size1)."""
        tmp = bmesh.new()
        bmesh.ops.create_cube(tmp, size=1.0)
        for v in tmp.verts:
            top = v.co.z > 0
            sx, sy = size1 if top else size0
            v.co = Vector((v.co.x * sx + (xoff[1] if top else xoff[0]), v.co.y * sy, z1 if top else z0))
        r = min(radius, 0.45 * min(size0[0], size0[1], size1[0], size1[1], abs(z1 - z0)))
        if r > 1e-5:
            bmesh.ops.bevel(tmp, geom=list(tmp.edges), offset=r, offset_type="OFFSET", segments=segs,
                            profile=0.5, affect="EDGES", clamp_overlap=True)
        self.add_bm(tmp, mat, M, sharp_angle=math.radians(50))

    def cylinder(self, center, radius, depth, mat, axis="Z", segs=32, bevel=0.0, radius2=None, M=None):
        tmp = bmesh.new()
        bmesh.ops.create_cone(tmp, cap_ends=True, cap_tris=False, segments=segs, radius1=radius,
                              radius2=radius if radius2 is None else radius2, depth=depth)
        if bevel > 0:
            edges = [e for e in tmp.edges if len(e.link_faces) == 2 and e.calc_face_angle(0) > 0.8]
            bmesh.ops.bevel(tmp, geom=edges, offset=bevel, offset_type="OFFSET", segments=2,
                            profile=0.5, affect="EDGES", clamp_overlap=True)
        R = {"Z": Matrix.Identity(4), "X": Matrix.Rotation(math.pi / 2, 4, "Y"),
             "Y": Matrix.Rotation(math.pi / 2, 4, "X")}[axis]
        T = Matrix.Translation(center) @ R
        self.add_bm(tmp, mat, (M @ T) if M is not None else T, sharp_angle=math.radians(50))

    def lathe(self, profile, mat, center=(0, 0, 0), axis="Z", segs=40, M=None, cap=True):
        """Revolve [(radius, z), ...] around the local Z axis."""
        tmp = bmesh.new()
        rings = []
        for (r, z) in profile:
            ring = []
            for i in range(segs):
                a = 2 * math.pi * i / segs
                ring.append(tmp.verts.new((r * math.cos(a), r * math.sin(a), z)))
            rings.append(ring)
        for k in range(len(rings) - 1):
            for i in range(segs):
                j = (i + 1) % segs
                tmp.faces.new((rings[k][i], rings[k][j], rings[k + 1][j], rings[k + 1][i]))
        if cap:                                      # close open ends (r > 0 only)
            for ring, flip in ((rings[0], True), (rings[-1], False)):
                if ring[0].co.xy.length > 1e-6:
                    try:
                        tmp.faces.new(list(reversed(ring)) if flip else ring)
                    except ValueError:
                        pass
        bmesh.ops.recalc_face_normals(tmp, faces=tmp.faces)
        R = {"Z": Matrix.Identity(4), "X": Matrix.Rotation(math.pi / 2, 4, "Y"),
             "Y": Matrix.Rotation(-math.pi / 2, 4, "X")}[axis]
        T = Matrix.Translation(center) @ R
        self.add_bm(tmp, mat, (M @ T) if M is not None else T, sharp_angle=math.radians(40))

    def sphere(self, center, radius, mat, scale=(1, 1, 1), segs=24, rings=12, M=None):
        tmp = bmesh.new()
        bmesh.ops.create_uvsphere(tmp, u_segments=segs, v_segments=rings, radius=radius)
        for v in tmp.verts:
            v.co = Vector((v.co.x * scale[0], v.co.y * scale[1], v.co.z * scale[2]))
        T = Matrix.Translation(center)
        self.add_bm(tmp, mat, (M @ T) if M is not None else T)

    def torus(self, center, R, r, mat, axis="Z", segs=32, rsegs=10, M=None):
        tmp = bmesh.new()
        rings = []
        for i in range(segs):
            a = 2 * math.pi * i / segs
            ring = []
            for j in range(rsegs):
                b = 2 * math.pi * j / rsegs
                rr = R + r * math.cos(b)
                ring.append(tmp.verts.new((rr * math.cos(a), rr * math.sin(a), r * math.sin(b))))
            rings.append(ring)
        for i in range(segs):
            for j in range(rsegs):
                a, b = rings[i], rings[(i + 1) % segs]
                tmp.faces.new((a[j], b[j], b[(j + 1) % rsegs], a[(j + 1) % rsegs]))
        Rm = {"Z": Matrix.Identity(4), "X": Matrix.Rotation(math.pi / 2, 4, "Y"),
              "Y": Matrix.Rotation(math.pi / 2, 4, "X")}[axis]
        T = Matrix.Translation(center) @ Rm
        self.add_bm(tmp, mat, (M @ T) if M is not None else T)

    def tube(self, points, radius, mat, segs=10, caps=True, radii=None):
        """Sweep a circle along a polyline (parallel-transport frames)."""
        pts = [Vector(p) for p in points]
        if len(pts) < 2:
            return
        tmp = bmesh.new()
        tangents = []
        for i in range(len(pts)):
            a = pts[max(0, i - 1)]
            b = pts[min(len(pts) - 1, i + 1)]
            tangents.append((b - a).normalized())
        ref = Vector((0, 0, 1)) if abs(tangents[0].z) < 0.9 else Vector((1, 0, 0))
        nrm = tangents[0].cross(ref).normalized()
        rings = []
        for i, p in enumerate(pts):
            t = tangents[i]
            if i > 0:
                q = tangents[i - 1].rotation_difference(t)
                nrm = (q @ nrm).normalized()
            bin_ = t.cross(nrm).normalized()
            rr = radii[i] if radii else radius
            ring = [tmp.verts.new(p + (nrm * math.cos(2 * math.pi * k / segs) +
                                       bin_ * math.sin(2 * math.pi * k / segs)) * rr) for k in range(segs)]
            rings.append(ring)
        for i in range(len(rings) - 1):
            for k in range(segs):
                k2 = (k + 1) % segs
                tmp.faces.new((rings[i][k], rings[i][k2], rings[i + 1][k2], rings[i + 1][k]))
        if caps:
            try:
                tmp.faces.new(list(reversed(rings[0])))
                tmp.faces.new(rings[-1])
            except ValueError:
                pass
        bmesh.ops.recalc_face_normals(tmp, faces=tmp.faces)
        self.add_bm(tmp, mat)

    def bolt(self, center, normal, mat, r=0.0045, h=0.003):
        """Hex bolt head with a small washer, facing `normal`."""
        n = Vector(normal).normalized()
        R = Vector((0, 0, 1)).rotation_difference(n).to_matrix().to_4x4()
        M = Matrix.Translation(center) @ R
        self.cylinder((0, 0, 0.0006), r * 1.35, 0.0012, mat, segs=16, M=M)
        self.cylinder((0, 0, 0.0012 + h * 0.5), r, h, mat, segs=6, bevel=0.0006, M=M)

    def to_object(self, origin=(0, 0, 0), col=None, bevel=0.0012, weighted=True):
        me = bpy.data.meshes.new(self.name)
        bmesh.ops.remove_doubles(self.bm, verts=self.bm.verts, dist=1e-6)
        bmesh.ops.translate(self.bm, vec=-Vector(origin), verts=self.bm.verts)
        self.bm.to_mesh(me)
        self.bm.free()
        for m in self.mats:
            me.materials.append(m)
        ob = bpy.data.objects.new(self.name, me)
        ob.location = Vector(origin)
        link(ob, col)
        if bevel > 0:
            bv = ob.modifiers.new("Bevel", "BEVEL")
            bv.width = bevel
            bv.segments = 2
            bv.limit_method = "ANGLE"
            bv.angle_limit = math.radians(40)
            bv.use_clamp_overlap = True
            bv.miter_outer = "MITER_ARC"
        if weighted:
            wn = ob.modifiers.new("WeightedNormal", "WEIGHTED_NORMAL")
            wn.keep_sharp = True
            wn.weight = 50
        return ob


def spade_blade(geo, mat, M):
    """Slightly cupped spade blade (solid, 3 mm), tip pointing down (-Z)."""
    tmp = bmesh.new()
    nz, ny = 9, 8
    layers = []
    for layer in range(2):
        grid = []
        for i in range(nz + 1):
            fz = i / nz
            z = lerp(-0.088, -0.168, fz)
            half = 0.034 * math.sqrt(max(0.0, 1.0 - fz ** 3.2)) + 0.002
            row = []
            for j in range(ny + 1):
                y = lerp(-half, half, j / ny)
                x = 0.012 * (y / 0.034) ** 2 + 0.010 + layer * 0.003
                row.append(tmp.verts.new((x, y, z)))
            grid.append(row)
        layers.append(grid)
    a, b = layers
    for i in range(nz):
        for j in range(ny):
            tmp.faces.new((a[i][j], a[i + 1][j], a[i + 1][j + 1], a[i][j + 1]))
            tmp.faces.new((b[i][j], b[i][j + 1], b[i + 1][j + 1], b[i + 1][j]))
    for i in range(nz):                                   # side walls
        tmp.faces.new((a[i][0], b[i][0], b[i + 1][0], a[i + 1][0]))
        tmp.faces.new((a[i][ny], a[i + 1][ny], b[i + 1][ny], b[i][ny]))
    for j in range(ny):                                   # top and tip walls
        tmp.faces.new((a[0][j], a[0][j + 1], b[0][j + 1], b[0][j]))
        tmp.faces.new((a[nz][j], b[nz][j], b[nz][j + 1], a[nz][j + 1]))
    bmesh.ops.recalc_face_normals(tmp, faces=tmp.faces)
    geo.add_bm(tmp, mat, M, sharp_angle=math.radians(60))


# =============================================================================
#  ROBOT MODEL  (built at the rest pose, world coordinates; robot faces +X)
# =============================================================================
def BW(x, y, z):
    """Body-frame point -> world position at the rest pose."""
    return Vector((x, y, BODY_H + z))


def leg_rest_points(leg):
    """Hip pivot P, knee K, foot centre F of a leg in the rest pose."""
    hx, hy, hz = HIP[leg]
    P = BW(hx, hy, hz)
    fx = FOOT_NOM[leg][0]
    F = Vector((fx, hy, FOOT_R - FOOT_SINK))
    d = (F - P).length
    a = (THIGH_L ** 2 - SHIN_L ** 2 + d * d) / (2 * d)
    h = math.sqrt(max(0.0, THIGH_L ** 2 - a * a))
    u = (F - P).normalized()
    perp = Vector((-u.z, 0.0, u.x))                 # in the XZ plane
    if perp.x * KNEE_DIR[leg] < 0:
        perp = -perp
    K = P + u * a + perp * h
    return P, K, F


def arm_rest_points():
    S = BW(*ARM_BASE)
    r, h = ARM_REST_WRIST
    W = S + Vector((r, 0.0, h))
    d = (W - S).length
    a = (UPPER_L ** 2 - FORE_L ** 2 + d * d) / (2 * d)
    hh = math.sqrt(max(0.0, UPPER_L ** 2 - a * a))
    u = (W - S).normalized()
    perp = Vector((-u.z, 0.0, u.x))
    if perp.z < 0:
        perp = -perp
    E = S + u * a + perp * hh
    return S, E, W


def build_robot():
    M = STATE["mat"]
    col = new_collection("Robot")
    STATE["robot_col"] = col
    parts = {}          # object -> bone name
    G, O, A, R = M["graphite"], M["orange"], M["alu"], M["rubber"]
    DM, BO, SEAM = M["darkmetal"], M["bolt"], M["seam"]

    # ---------------- body -----------------------------------------------------
    g = Geo("RB_Body")
    g.box(BW(-0.02, 0, 0), (0.60, 0.236, 0.15), SEAM, radius=0.04, segs=4)
    g.box(BW(0.145, 0, 0.069), (0.25, 0.246, 0.026), G, radius=0.012, segs=3)          # front top
    g.box(BW(-0.145, 0, 0.069), (0.31, 0.246, 0.026), G, radius=0.012, segs=3)         # rear top
    g.box(BW(-0.02, 0, -0.073), (0.52, 0.2, 0.02), G, radius=0.008)                    # belly
    for sy in (1, -1):
        y = sy * 0.122
        g.box(BW(0.185, y, -0.002), (0.17, 0.014, 0.11), G, radius=0.006)
        g.box(BW(-0.023, y, -0.002), (0.235, 0.016, 0.105), O, radius=0.007)           # orange accent
        g.box(BW(-0.228, y, -0.002), (0.165, 0.014, 0.11), G, radius=0.006)
        for bx in (-0.13, 0.085):
            for bz in (-0.04, 0.036):
                g.bolt(BW(bx, sy * 0.1305, bz), (0, sy, 0), BO)
        # hip abduction stators (fixed to the body)
        for hx in (HIP["FL"][0], HIP["RL"][0]):
            g.cylinder(BW(hx, sy * 0.137, -0.02), 0.042, 0.03, DM, axis="Y", bevel=0.003)
    g.box(BW(0.29, 0, -0.005), (0.06, 0.22, 0.13), G, radius=0.026, segs=4)            # front cap
    g.box(BW(-0.335, 0, 0.0), (0.05, 0.22, 0.12), G, radius=0.02, segs=4)              # rear cap
    g.box(BW(-0.365, 0, -0.03), (0.022, 0.232, 0.04), R, radius=0.009)                  # rear bumper
    g.tube([BW(-0.345, 0.07, 0.04), BW(-0.39, 0.07, 0.065), BW(-0.40, 0.0, 0.07),
            BW(-0.39, -0.07, 0.065), BW(-0.345, -0.07, 0.04)], 0.008, M["alu_x"], segs=12)
    for i in range(5):                                                                 # vent slats
        g.box(BW(0.10 + i * 0.03, 0, 0.0835), (0.012, 0.12, 0.004), DM, radius=0.0015)
    for bx in (0.04, 0.25, -0.03, -0.28):
        for by in (0.1, -0.1):
            g.bolt(BW(bx, by, 0.0825), (0, 0, 1), BO)
    for by in (0.085, -0.085):
        for bz in (0.04, -0.045):
            g.bolt(BW(0.3195, by, bz), (1, 0, 0), BO)
    g.cylinder(BW(ARM_BASE[0], 0, 0.088), 0.062, 0.012, DM, bevel=0.002)                # arm mount
    for i in range(8):
        a = 2 * math.pi * i / 8
        g.bolt(BW(ARM_BASE[0] + 0.052 * math.cos(a), 0.052 * math.sin(a), 0.094), (0, 0, 1), BO, r=0.0035)
    # sapling rack
    g.box(BW(-0.22, 0, 0.088), (0.24, 0.21, 0.01), DM, radius=0.003)
    for (sx, sy) in RACK_SLOTS:
        g.lathe([(0.0, 0.093), (0.047, 0.093), (0.05, 0.096), (0.05, 0.145), (0.046, 0.147),
                 (0.044, 0.14), (0.044, 0.10), (0.0, 0.10)], M["alu_z"], center=BW(sx, sy, 0.0), segs=36)
    for sy in (0.105, -0.105):
        g.tube([BW(-0.335, sy, 0.09), BW(-0.335, sy, 0.25)], 0.008, M["alu_z"], segs=12)
    g.tube([BW(-0.335, 0.105, 0.25), BW(-0.335, -0.105, 0.25)], 0.008, M["alu_x"], segs=12)
    g.tube([BW(-0.335, 0.105, 0.17), BW(-0.335, -0.105, 0.17)], 0.006, M["alu_x"], segs=12)
    body = g.to_object(origin=BW(0, 0, 0), col=col)
    parts[body] = "body"

    # ---------------- neck and head --------------------------------------------
    nx, ny_, nz = NECK
    g = Geo("RB_Neck")
    g.cylinder(BW(nx + 0.012, 0, nz), 0.034, 0.03, M["alu_x"], axis="X", bevel=0.002)
    g.cylinder(BW(nx - 0.004, 0, nz), 0.04, 0.008, DM, axis="X", bevel=0.0015)
    neck = g.to_object(origin=BW(nx, 0, nz), col=col)
    parts[neck] = "head_yaw"

    g = Geo("RB_Head")
    hc = BW(0.39, 0, 0.05)
    g.box(hc, (0.15, 0.15, 0.10), G, radius=0.03, segs=4)
    g.box(BW(0.385, 0, 0.1005), (0.10, 0.085, 0.012), O, radius=0.005)
    g.box(BW(0.458, 0, 0.048), (0.018, 0.138, 0.066), SEAM, radius=0.012)
    for sy in (1, -1):
        g.cylinder(BW(0.39, sy * 0.077, 0.05), 0.028, 0.014, DM, axis="Y", bevel=0.002)
        g.torus(BW(0.39, sy * 0.0855, 0.05), 0.022, 0.0025, M["alu"], axis="Y")
        g.cylinder(BW(0.453, sy * 0.034, 0.05), 0.0115, 0.01, M["lens"], axis="X", segs=24)
        g.bolt(BW(0.33, sy * 0.0752, 0.085), (0, sy, 0), BO, r=0.0035)
    g.cylinder(BW(0.453, 0, 0.034), 0.006, 0.01, M["lens"], axis="X", segs=16)
    g.sphere(BW(0.4545, 0.0, 0.0905), 0.0145, DM, segs=20, rings=10)                   # LED bezel
    head = g.to_object(origin=BW(nx, 0, nz), col=col)
    parts[head] = "head_pitch"
    g = Geo("RB_Visor")
    g.box(BW(0.466, 0, 0.048), (0.016, 0.128, 0.056), M["visor"], radius=0.0075, segs=4)
    visor = g.to_object(origin=BW(nx, 0, nz), col=col, bevel=0.0)
    parts[visor] = "head_pitch"
    g = Geo("RB_StatusLED")
    # status LED on the front-top edge above the visor: visible from the front and from below
    g.sphere(BW(0.4625, 0.0, 0.0925), 0.0105, M["led"], scale=(1, 1, 0.85), segs=20, rings=10)
    led = g.to_object(origin=BW(nx, 0, nz), col=col, bevel=0.0)
    led["led_green"] = 0.0
    led["led_power"] = 1.0
    parts[led] = "head_pitch"
    STATE["led"] = led

    # ---------------- legs -------------------------------------------------------
    for leg in LEGS:
        P, K, F = leg_rest_points(leg)
        side = 1.0 if HIP[leg][1] > 0 else -1.0
        out_y = Vector((0, side, 0))
        # hip pitch actuator (rides on the abduction joint)
        g = Geo(f"RB_Hip_{leg}")
        g.cylinder(P + out_y * 0.0, 0.05, 0.07, A, axis="Y", bevel=0.003, segs=40)
        g.lathe([(0.0, 0.0), (0.04, 0.0), (0.046, 0.004), (0.046, 0.009), (0.0, 0.009)], DM,
                center=P + out_y * 0.035, axis="Y", segs=40) if side > 0 else \
            g.lathe([(0.0, 0.0), (0.04, 0.0), (0.046, -0.004), (0.046, -0.009), (0.0, -0.009)], DM,
                    center=P - out_y * 0.035, axis="Y", segs=40)
        g.torus(P + out_y * 0.0, 0.0505, 0.003, O, axis="Y", segs=40)
        for i in range(6):
            a = 2 * math.pi * i / 6 + 0.3
            c = P + out_y * 0.0442 + Vector((0.03 * math.cos(a), 0, 0.03 * math.sin(a)))
            g.bolt(c, out_y, BO, r=0.0033)
        g.cylinder(P - out_y * 0.047, 0.036, 0.022, M["alu_x"], axis="Y", bevel=0.002)
        hip = g.to_object(origin=P, col=col)
        parts[hip] = f"hip_{leg}"

        # thigh: canonical segment along -Z, rotated onto P->K
        Rm = Matrix.Translation(P) @ rot_y_to(K - P)
        g = Geo(f"RB_Thigh_{leg}")
        g.frustum(-0.02, -(THIGH_L - 0.01), (0.088, 0.058), (0.064, 0.05), G, radius=0.012, segs=3, M=Rm)
        g.box(Vector((0, side * 0.031, -0.11)), (0.05, 0.008, 0.12), O, radius=0.003, M=Rm)
        for bz in (-0.065, -0.155):
            g.bolt(Rm @ Vector((0, side * 0.0352, bz)), (0, side, 0), BO, r=0.0032)
        g.cylinder(Vector((0, 0, -THIGH_L)), 0.037, 0.066, A, axis="Y", bevel=0.0025, M=Rm)
        for s2 in (1, -1):
            g.cylinder(Vector((0, s2 * 0.035, -THIGH_L)), 0.025, 0.006, DM, axis="Y", bevel=0.001, M=Rm)
        g.box(Vector((-0.04 * KNEE_DIR[leg], 0, -0.12)), (0.012, 0.03, 0.05), DM, radius=0.004, M=Rm)
        thigh = g.to_object(origin=P, col=col)
        parts[thigh] = f"thigh_{leg}"

        # shin (dirt material, dirt rises from the foot)
        Rm = Matrix.Translation(K) @ rot_y_to(F - K)
        g = Geo(f"RB_Shin_{leg}")
        g.frustum(-0.025, -(SHIN_L - 0.035), (0.054, 0.046), (0.036, 0.032), M["legdirt"], radius=0.011,
                  segs=3, M=Rm)
        g.cylinder(Vector((0, 0, -(SHIN_L - 0.03))), 0.021, 0.026, DM, axis="Z", bevel=0.002, M=Rm)
        g.box(Vector((0, side * 0.024, -0.09)), (0.022, 0.006, 0.07), M["legdirt"], radius=0.002, M=Rm)
        shin = g.to_object(origin=K, col=col)
        shin["dirt"] = 0.3
        shin["foot_z"] = (F - K).z
        parts[shin] = f"shin_{leg}"

        g = Geo(f"RB_Foot_{leg}")
        g.sphere(F, FOOT_R, M["footdirt"], scale=(1.0, 1.0, 0.9), segs=28, rings=14)
        g.torus(F + Vector((0, 0, 0.012)), 0.024, 0.006, M["footdirt"], axis="Z", segs=28, rsegs=8)
        foot = g.to_object(origin=F, col=col, bevel=0.0)
        foot["dirt"] = 0.3
        foot["foot_z"] = 0.0
        parts[foot] = f"foot_{leg}"
        STATE.setdefault("dirt_objects", {})[leg] = (shin, foot)

    # ---------------- arm ---------------------------------------------------------
    S, E, W = arm_rest_points()
    g = Geo("RB_Turret")
    g.cylinder(S + Vector((0, 0, -0.0425)), 0.046, 0.045, M["alu_z"], bevel=0.003, segs=40)
    g.torus(S + Vector((0, 0, -0.064)), 0.046, 0.003, O, segs=40)
    for sy in (1, -1):
        g.box(S + Vector((0, sy * 0.04, -0.01)), (0.06, 0.012, 0.06), G, radius=0.006)
    g.cylinder(S, 0.032, 0.065, A, axis="Y", bevel=0.002)
    turret = g.to_object(origin=S, col=col)
    parts[turret] = "arm_base"

    Rm = Matrix.Translation(S) @ rot_y_to(E - S)
    g = Geo("RB_UpperArm")
    g.frustum(-0.02, -(UPPER_L - 0.02), (0.05, 0.052), (0.042, 0.046), G, radius=0.01, M=Rm)
    for sy in (1, -1):
        g.box(Vector((0, sy * 0.027, -0.15)), (0.03, 0.006, 0.16), O, radius=0.002, M=Rm)
    g.cylinder(Vector((0, 0, -UPPER_L)), 0.03, 0.056, A, axis="Y", bevel=0.002, M=Rm)
    upper = g.to_object(origin=S, col=col)
    parts[upper] = "arm_upper"

    Rm = Matrix.Translation(E) @ rot_y_to(W - E)
    g = Geo("RB_Forearm")
    g.frustum(-0.02, -(FORE_L - 0.02), (0.042, 0.044), (0.034, 0.038), G, radius=0.009, M=Rm)
    g.cylinder(Vector((0, 0, -FORE_L)), 0.026, 0.05, A, axis="Y", bevel=0.002, M=Rm)
    g.box(Vector((0.018, 0, -0.16)), (0.006, 0.02, 0.1), O, radius=0.002, M=Rm)
    fore = g.to_object(origin=E, col=col)
    parts[fore] = "arm_fore"

    # tool head: wrist flange, palm, finger rails, spade (tool frame = world at rest)
    Tm = Matrix.Translation(W)
    g = Geo("RB_Tool")
    g.cylinder(Vector((0.012, 0, 0)), 0.027, 0.012, DM, axis="X", bevel=0.0015, M=Tm)
    g.box(Vector((0.04, 0, 0.0)), (0.036, 0.078, 0.05), G, radius=0.008, M=Tm)
    for sz in (0.017, -0.017):
        g.box(Vector((0.064, 0, sz)), (0.012, 0.085, 0.008), DM, radius=0.002, M=Tm)
    g.box(Vector((0.017, 0, -0.055)), (0.016, 0.024, 0.075), DM, radius=0.004, M=Tm)   # spade shank
    g.bolt(Tm @ Vector((0.0255, 0.0, -0.035)), (1, 0, 0), BO, r=0.003)
    g.bolt(Tm @ Vector((0.0255, 0.0, -0.07)), (1, 0, 0), BO, r=0.003)
    spade_blade(g, M["spade"], Tm)
    tool = g.to_object(origin=W, col=col)
    parts[tool] = "arm_tool"

    for fname, sy in (("finger_L", 1.0), ("finger_R", -1.0)):
        g = Geo(f"RB_{fname}")
        y0 = sy * (0.035 + 0.004)
        g.box(W + Vector((0.095, y0, 0)), (0.066, 0.008, 0.032), G, radius=0.003)
        g.box(W + Vector((0.104, y0 - sy * 0.0055, 0)), (0.046, 0.003, 0.024), R, radius=0.001)
        g.box(W + Vector((0.064, y0, 0)), (0.014, 0.012, 0.044), DM, radius=0.002)
        fo = g.to_object(origin=W + Vector((0.064, y0, 0)), col=col)
        parts[fo] = fname

    # soil carried on the spade (scale animated)
    g = Geo("RB_SpadeSoil")
    tmp = bmesh.new()
    bmesh.ops.create_icosphere(tmp, subdivisions=3, radius=0.03)
    rng = random.Random(SEED + 5)
    for v in tmp.verts:
        n = noise.noise(v.co * 60.0 + NOISE_OFS)
        v.co *= 1.0 + 0.25 * n + 0.08 * rng.random()
        v.co.x *= 0.75
        v.co.z *= 0.8
    g.add_bm(tmp, M["clump"], Matrix.Translation(W + Vector((0.034, 0, -0.135))))
    soil = g.to_object(origin=W + Vector((0.03, 0, -0.135)), col=col, bevel=0.0, weighted=False)
    soil.scale = (0.0, 0.0, 0.0)
    parts[soil] = "arm_tool"
    STATE["spade_soil"] = soil

    STATE["robot_parts"] = parts
    log(f"robot model: {len(parts)} rigid parts, "
        f"{sum(len(o.data.vertices) for o in parts)} vertices (before modifiers)")
    return parts


# =============================================================================
#  RIG  (armature with IK legs and IK arm)
# =============================================================================
BONE_Y = Vector((0.0, 1.0, 0.0))


def parent_to_bone(obj, rig, bone_name):
    """Parent an object to a bone keeping its rest-pose world transform."""
    bone = rig.data.bones[bone_name]
    Mb = rig.matrix_world @ bone.matrix_local @ Matrix.Translation((0.0, bone.length, 0.0))
    # unparented objects: world == basis (matrix_world may not be evaluated yet)
    mw = obj.matrix_basis.copy() if obj.parent is None else obj.matrix_world.copy()
    obj.parent = rig
    obj.parent_type = "BONE"
    obj.parent_bone = bone_name
    obj.matrix_parent_inverse = Mb.inverted()
    obj.matrix_basis = mw


def _calibrate_pole(rig, ik, joint_bone, expected):
    """Find the IK pole angle that puts the knee/elbow where the rest pose has
    it (robust against bone-roll conventions)."""
    dg = bpy.context.evaluated_depsgraph_get()

    def err(ang):
        ik.pole_angle = math.radians(ang)
        bpy.context.view_layer.update()
        ev = rig.evaluated_get(dg)
        return (ev.matrix_world @ ev.pose.bones[joint_bone].head - expected).length

    best = min(range(-180, 180, 15), key=err)
    best = min([best + d * 0.5 for d in range(-30, 31)], key=err)
    e = err(best)
    return best, e


def build_rig():
    col = STATE["robot_col"]
    arm = bpy.data.armatures.new("RobotRig")
    rig = bpy.data.objects.new("RobotRig", arm)
    link(rig, col)
    arm.display_type = "STICK"
    rig.show_in_front = True
    vl = bpy.context.view_layer
    for o in list(vl.objects):
        o.select_set(False)
    vl.objects.active = rig
    rig.select_set(True)
    bpy.ops.object.mode_set(mode="EDIT")
    eb = arm.edit_bones

    def mk(name, head, tail, parent=None, connect=False):
        b = eb.new(name)
        b.head = Vector(head)
        b.tail = Vector(tail)
        b.roll = 0.0
        b.use_deform = False
        if parent:
            b.parent = eb[parent]
            b.use_connect = connect
        return b

    mk("root", (0, 0, 0), (0, 0.3, 0))
    mk("body", BW(0, 0, 0), BW(0, 0, 0) + BONE_Y * 0.2, "root")
    nk = BW(*NECK)
    mk("head_yaw", nk, nk + BONE_Y * 0.06, "body")
    mk("head_pitch", nk, nk + BONE_Y * 0.05, "head_yaw")
    rest = {}
    for leg in LEGS:
        P, K, F = leg_rest_points(leg)
        rest[leg] = (P, K, F)
        mk(f"hip_{leg}", P, P + BONE_Y * 0.05, "body")
        mk(f"thigh_{leg}", P, K, f"hip_{leg}")
        mk(f"shin_{leg}", K, F, f"thigh_{leg}", connect=True)
        mk(f"foot_{leg}", F, F + BONE_Y * 0.04, f"shin_{leg}", connect=True)
        mk(f"foot_ik_{leg}", F, F + BONE_Y * 0.05)                 # world space target
        pole = K + (K - (P + F) * 0.5).normalized() * 0.35
        mk(f"pole_{leg}", pole, pole + BONE_Y * 0.03, f"hip_{leg}")
    S, E, W = arm_rest_points()
    mk("arm_base", S, S + BONE_Y * 0.05, "body")
    mk("arm_upper", S, E, "arm_base")
    mk("arm_fore", E, W, "arm_upper", connect=True)
    mk("arm_tool", W, W + BONE_Y * 0.05, "arm_fore", connect=True)
    mk("arm_ik", W, W + BONE_Y * 0.05, "arm_base")
    pole = S + Vector((0.12, 0.0, 0.6))
    mk("arm_pole", pole, pole + BONE_Y * 0.03, "arm_base")
    for fname, sy in (("finger_L", 1.0), ("finger_R", -1.0)):
        fb = W + Vector((0.064, sy * 0.039, 0.0))
        mk(fname, fb, fb + BONE_Y * 0.03, "arm_tool")
    bpy.ops.object.mode_set(mode="OBJECT")

    pb = rig.pose.bones
    for name in ("root", "body", "head_yaw", "head_pitch", "arm_base", "arm_ik"):
        pb[name].rotation_mode = "XYZ"
    for leg in LEGS:
        pb[f"foot_ik_{leg}"].rotation_mode = "XYZ"
        lt = pb[f"hip_{leg}"].constraints.new("LOCKED_TRACK")
        lt.name = "Abduction"
        lt.target, lt.subtarget = rig, f"foot_ik_{leg}"
        lt.track_axis, lt.lock_axis = "TRACK_NEGATIVE_Z", "LOCK_X"
        ik = pb[f"shin_{leg}"].constraints.new("IK")
        ik.name = "LegIK"
        ik.target, ik.subtarget = rig, f"foot_ik_{leg}"
        ik.pole_target, ik.pole_subtarget = rig, f"pole_{leg}"
        ik.chain_count = 2
        ik.use_stretch = False
        ik.iterations = 500
        cr = pb[f"foot_{leg}"].constraints.new("COPY_ROTATION")
        cr.name = "FootLevel"
        cr.target, cr.subtarget = rig, f"foot_ik_{leg}"
    ik = pb["arm_fore"].constraints.new("IK")
    ik.name = "ArmIK"
    ik.target, ik.subtarget = rig, "arm_ik"
    ik.pole_target, ik.pole_subtarget = rig, "arm_pole"
    ik.chain_count = 2
    ik.use_stretch = False
    ik.iterations = 500
    cr = pb["arm_tool"].constraints.new("COPY_ROTATION")
    cr.name = "ToolOrient"
    cr.target, cr.subtarget = rig, "arm_ik"

    # calibrate pole angles against the rest pose
    for leg in LEGS:
        ang, e = _calibrate_pole(rig, pb[f"shin_{leg}"].constraints["LegIK"], f"shin_{leg}", rest[leg][1])
        log(f"IK pole {leg}: {ang:+.1f} deg (knee error {e * 1000:.2f} mm)")
    ang, e = _calibrate_pole(rig, pb["arm_fore"].constraints["ArmIK"], "arm_fore", E)
    log(f"IK pole arm: {ang:+.1f} deg (elbow error {e * 1000:.2f} mm)")

    for obj, bone in STATE["robot_parts"].items():
        parent_to_bone(obj, rig, bone)
    STATE["rig"] = rig
    vl.update()
    return rig


def build_cables():
    """Cables are NURBS curves whose control points are hooked to empties.
    Empties sit on bones; the 'jiggle' empties get spring-simulated offsets."""
    rig = STATE["rig"]
    col = STATE["robot_col"]
    mat = STATE["mat"]["cable"]
    specs = []
    for leg in LEGS:
        P, K, F = leg_rest_points(leg)
        side = 1.0 if HIP[leg][1] > 0 else -1.0
        hx = HIP[leg][0]
        back = -1.0 if hx > 0 else 1.0
        tk = (K - P)
        sk = (F - K)
        specs.append((f"Cable_{leg}", [
            ("body", BW(hx + back * 0.075, side * 0.131, 0.04), False),
            ("body", BW(hx + back * 0.055, side * 0.168, 0.05), True),
            (f"thigh_{leg}", P + tk * 0.38 + Vector((back * 0.034, side * 0.03, 0)), False),
            (f"thigh_{leg}", P + tk * 0.82 + Vector((back * 0.04, side * 0.036, 0)), True),
            (f"shin_{leg}", K + sk * 0.22 + Vector((0, side * 0.03, 0)), False),
        ]))
    S, E, W = arm_rest_points()
    ue = (E - S)
    fw = (W - E)
    specs.append(("Cable_ArmA", [
        ("body", BW(0.07, 0.045, 0.087), False),
        ("body", BW(0.06, 0.07, 0.13), True),
        ("arm_base", S + Vector((-0.035, 0.05, -0.01)), False),
        ("arm_upper", S + ue * 0.45 + Vector((0, 0.03, 0)), True),
        ("arm_upper", S + ue * 0.75 + Vector((0, 0.03, 0)), False),
    ]))
    specs.append(("Cable_ArmB", [
        ("arm_upper", S + ue * 0.8 + Vector((0, -0.03, 0)), False),
        ("arm_upper", E + Vector((0.03, -0.035, 0.05)), True),
        ("arm_fore", E + fw * 0.3 + Vector((0, -0.026, 0)), False),
        ("arm_fore", E + fw * 0.6 + Vector((0, -0.024, 0)), False),
    ]))
    specs.append(("Cable_Head", [
        ("body", BW(0.24, -0.06, 0.084), False),
        ("body", BW(0.29, -0.075, 0.11), True),
        ("head_yaw", BW(NECK[0] + 0.02, -0.05, NECK[2] + 0.02), False),
        ("head_pitch", BW(0.335, -0.07, 0.085), False),
    ]))
    jiggles = []
    for name, pts in specs:
        cu = bpy.data.curves.new(name, "CURVE")
        cu.dimensions = "3D"
        cu.bevel_depth = 0.0052
        cu.bevel_resolution = 3
        cu.resolution_u = 14
        cu.use_fill_caps = True
        sp = cu.splines.new("NURBS")
        sp.points.add(len(pts) - 1)
        for i, (_b, p, _j) in enumerate(pts):
            sp.points[i].co = (p.x, p.y, p.z, 1.0)
        sp.order_u = 3
        sp.use_endpoint_u = True
        sp.use_smooth = True
        cu.materials.append(mat)
        ob = bpy.data.objects.new(name, cu)
        link(ob, col)
        for i, (bone, p, jig) in enumerate(pts):
            em = bpy.data.objects.new(f"{name}_hook{i}", None)
            em.empty_display_size = 0.01
            em.location = p
            link(em, col)
            parent_to_bone(em, rig, bone)
            hk = ob.modifiers.new(f"Hook{i}", "HOOK")
            hk.object = em
            hk.vertex_indices_set([i])
            hk.matrix_inverse = Matrix.Translation(-p)
            hk.center = p
            if jig:
                jiggles.append((em, bone, p.copy()))
    STATE["cable_jiggles"] = jiggles
    log(f"{len(specs)} cables with {len(jiggles)} jiggle points")


# =============================================================================
#  SAPLING GENERATOR  (stem, branches, translucent leaves, burlap root ball)
# =============================================================================
def _leaf_bm(bm, base, direction, up, length, width, droop, leaf_layer):
    """Add one leaf (petiole + folded blade) to bm."""
    d = Vector(direction).normalized()
    side = d.cross(Vector(up)).normalized()
    if side.length < 1e-4:
        side = Vector((1, 0, 0))
    nrm = side.cross(d).normalized()
    pet = 0.012
    rows = 7
    verts = []
    start = Vector(base) + d * pet
    for i in range(rows + 1):
        t = i / rows
        w = width * 0.5 * (math.sin(math.pi * min(1.0, t * 1.05)) ** 0.75) if i < rows else 0.0
        bend = -droop * t * t * length
        c = start + d * (t * length) + nrm * bend
        fold = 0.18 * w
        verts.append((bm.verts.new(c - side * w + nrm * fold), bm.verts.new(c),
                      bm.verts.new(c + side * w + nrm * fold)))
    for i in range(rows):
        a, b = verts[i], verts[i + 1]
        if i < rows - 1:
            bm.faces.new((a[0], b[0], b[1], a[1]))
            bm.faces.new((a[1], b[1], b[2], a[2]))
        else:
            bm.faces.new((a[0], b[1], a[1]))
            bm.faces.new((a[1], b[1], a[2]))
    for tri in verts:
        for v in tri:
            v[leaf_layer] = 1.0
    return verts


def make_sapling(name, seed, height=0.4, rootball=True, col=None):
    """Return a sapling object; origin = root collar (soil line)."""
    M = STATE["mat"]
    rng = random.Random(seed)
    g = Geo(name)
    # stem: gently curved tube
    n = 14
    pts, radii = [], []
    lean = Vector((rng.uniform(-1, 1), rng.uniform(-1, 1), 0)) * 0.025
    for i in range(n + 1):
        t = i / n
        off = lean * t * t + Vector((0.008 * math.sin(t * 5.0 + seed), 0.008 * math.cos(t * 4.0 + seed), 0)) * t
        pts.append(Vector((0, 0, -0.02 + t * height)) + off)
        radii.append(lerp(0.0062, 0.0022, t ** 0.8))
    g.tube(pts, 0.006, M["bark"], segs=10, radii=radii)
    bmleaf = bmesh.new()
    leaf_layer = bmleaf.verts.layers.float.new("leaf")
    # branches
    nb_ = rng.randint(3, 5)
    tips = []
    for b in range(nb_):
        t0 = lerp(0.32, 0.8, b / max(1, nb_ - 1)) + rng.uniform(-0.04, 0.04)
        a = rng.uniform(0, 2 * math.pi) + b * 2.4
        L = height * rng.uniform(0.18, 0.32) * (1.15 - t0 * 0.5)
        p0 = _poly_at(pts, t0)
        d = Vector((math.cos(a), math.sin(a), rng.uniform(0.7, 1.25))).normalized()
        bp = [p0, p0 + d * L * 0.5 + Vector((0, 0, 0.01)), p0 + d * L + Vector((0, 0, 0.018))]
        g.tube(bp, 0.003, M["bark"], segs=7, radii=[0.0032, 0.0024, 0.0014])
        tips.append((bp, d))
    tips.append(([pts[-3], pts[-2], pts[-1]], (pts[-1] - pts[-2]).normalized()))
    # leaves along branches and the leader
    for bp, d in tips:
        nl = rng.randint(4, 7)
        for k in range(nl):
            t = (k + 1) / (nl + 0.5)
            base = _poly_at(bp, t)
            a = rng.uniform(0, 2 * math.pi)
            outward = Vector((math.cos(a), math.sin(a), rng.uniform(0.1, 0.9))).normalized()
            dirv = (outward * 0.75 + Vector(d) * 0.4).normalized()
            L = rng.uniform(0.042, 0.068) * (0.75 + 0.5 * t)
            _leaf_bm(bmleaf, base, dirv, (0, 0, 1), L, L * rng.uniform(0.48, 0.6), rng.uniform(0.15, 0.45),
                     leaf_layer)
    if rootball:
        tmp = bmesh.new()
        bmesh.ops.create_uvsphere(tmp, u_segments=28, v_segments=16, radius=1.0)
        for v in tmp.verts:
            nz = noise.noise(v.co * 3.0 + Vector((seed, 0, 0)))
            r = 0.056 * (1.0 + 0.06 * nz)
            v.co = Vector((v.co.x * r, v.co.y * r, v.co.z * 0.046 * (1 + 0.05 * nz) - 0.046))
            if v.co.z > -0.012:                       # gather the cloth at the collar
                k = smoothstep(-0.012, 0.0, v.co.z)
                v.co.x *= 1.0 - 0.72 * k
                v.co.y *= 1.0 - 0.72 * k
        g.add_bm(tmp, M["burlap"])
        g.torus((0, 0, -0.028), 0.0565, 0.0022, M["twine"], segs=40, rsegs=6)
        g.torus((0, 0, -0.06), 0.051, 0.0022, M["twine"], segs=40, rsegs=6)
        g.torus((0, 0, -0.004), 0.017, 0.0024, M["twine"], segs=24, rsegs=6)
    ob = g.to_object(origin=(0, 0, 0), col=col, bevel=0.0, weighted=False)
    # merge leaves as a second step (keeps the "leaf" attribute)
    me_leaf = bpy.data.meshes.new(name + "_leaves")
    bmleaf.to_mesh(me_leaf)
    bmleaf.free()
    _join_mesh(ob, me_leaf, M["leaf"])
    ob["height"] = height
    return ob


def _poly_at(pts, t):
    t = clamp(t) * (len(pts) - 1)
    i = min(int(t), len(pts) - 2)
    return pts[i].lerp(pts[i + 1], t - i)


def _join_mesh(ob, me_add, mat):
    """Append mesh `me_add` (with float attribute 'leaf') into ob's mesh."""
    me = ob.data
    bm = bmesh.new()
    bm.from_mesh(me)
    if bm.verts.layers.float.get("leaf") is None:
        bm.verts.layers.float.new("leaf")
    if mat not in list(me.materials):
        me.materials.append(mat)
    mi = list(me.materials).index(mat)
    n_before = len(bm.faces)
    bm.from_mesh(me_add)
    bm.faces.ensure_lookup_table()
    for f in bm.faces[n_before:]:
        f.material_index = mi
        f.smooth = True
    bm.to_mesh(me)
    bm.free()
    bpy.data.meshes.remove(me_add)


def sapling_sway_group():
    """Geometry nodes: wind sway (strength), bend wobble (vector) and leaf
    flutter. Displacement grows with height so the collar never moves."""
    if "SaplingSway" in bpy.data.node_groups:
        return bpy.data.node_groups["SaplingSway"]
    ng = bpy.data.node_groups.new("SaplingSway", "GeometryNodeTree")
    it = ng.interface
    it.new_socket("Geometry", in_out="INPUT", socket_type="NodeSocketGeometry")
    s_str = it.new_socket("Wind", in_out="INPUT", socket_type="NodeSocketFloat")
    s_str.default_value = 0.3
    it.new_socket("Bend", in_out="INPUT", socket_type="NodeSocketVector")
    s_h = it.new_socket("Height", in_out="INPUT", socket_type="NodeSocketFloat")
    s_h.default_value = 0.4
    it.new_socket("Geometry", in_out="OUTPUT", socket_type="NodeSocketGeometry")
    nb = NB(ng)
    gi = nb.node("NodeGroupInput")
    go = nb.node("NodeGroupOutput")
    pos = nb.node("GeometryNodeInputPosition")
    sep = nb.node("ShaderNodeSeparateXYZ")
    nb.link(pos.outputs[0], sep.inputs[0])
    hf = nb.math("DIVIDE", sock(sep, "Z", True), gi.outputs["Height"])
    hf = nb.math("MAXIMUM", hf, 0.0)
    w = nb.math("POWER", hf, 2.0)
    tnode = nb.node("GeometryNodeInputSceneTime")
    selfo = nb.node("GeometryNodeSelfObject")
    oinfo = nb.node("GeometryNodeObjectInfo", transform_space="ORIGINAL")
    nb.link(selfo.outputs[0], oinfo.inputs["Object"])
    v = nb.vmath("ADD", nb.vmath("SCALE", pos.outputs[0], scale=0.8), sock(oinfo, "Location", True))
    sway_t = nb.math("MULTIPLY", sock(tnode, "Seconds", True), 0.55)
    n1 = nb.noise(v, scale=1.2, detail=1.0, dims="4D", w=sway_t)
    c1 = nb.vmath("SUBTRACT", sock(n1, "Color", True), (0.5, 0.5, 0.5))
    amp = nb.math("MULTIPLY", gi.outputs["Wind"], 0.11)
    sway = nb.vmath("SCALE", c1, scale=amp)
    sway = nb.vmath("MULTIPLY", sway, (1.0, 1.0, 0.25))
    total = nb.vmath("SCALE", nb.vmath("ADD", sway, gi.outputs["Bend"]), scale=w)
    lf = nb.node("GeometryNodeInputNamedAttribute", data_type="FLOAT")
    nb.set(lf, "Name", "leaf")
    flut_t = nb.math("MULTIPLY", sock(tnode, "Seconds", True), 5.0)
    n2 = nb.noise(nb.vmath("SCALE", pos.outputs[0], scale=30.0), scale=1.0, detail=0.0, dims="4D", w=flut_t)
    c2 = nb.vmath("SUBTRACT", sock(n2, "Color", True), (0.5, 0.5, 0.5))
    famp = nb.math("MULTIPLY", nb.math("MULTIPLY", gi.outputs["Wind"], 0.012), sock(lf, "Attribute", True))
    total = nb.vmath("ADD", total, nb.vmath("SCALE", c2, scale=famp))
    sp = nb.node("GeometryNodeSetPosition")
    nb.link(gi.outputs["Geometry"], sp.inputs["Geometry"])
    nb.link(total, sp.inputs["Offset"])
    nb.link(sp.outputs[0], go.inputs[0])
    return ng


def socket_id(ng, name):
    for item in ng.interface.items_tree:
        if getattr(item, "item_type", "SOCKET") == "SOCKET" and item.in_out == "INPUT" and item.name == name:
            return item.identifier
    raise KeyError(name)


def gn_path(mod, name):
    """Data path (relative to the object) of a geometry-nodes modifier input.
    Blender 5.2+: modifiers["X"].properties.inputs.Socket_N.value"""
    ident = socket_id(mod.node_group, name)
    if hasattr(mod, "properties"):
        return f'modifiers["{mod.name}"].properties.inputs.{ident}.value'
    return f'modifiers["{mod.name}"]["{ident}"]'           # legacy ID-property inputs


def gn_set(mod, name, value):
    ident = socket_id(mod.node_group, name)
    if hasattr(mod, "properties"):
        getattr(mod.properties.inputs, ident).value = value
    else:
        mod[ident] = value


def add_sway(ob, height):
    ng = sapling_sway_group()
    mod = ob.modifiers.new("Sway", "NODES")
    mod.node_group = ng
    gn_set(mod, "Height", float(height))
    gn_set(mod, "Wind", 0.3)
    STATE.setdefault("sway_mods", []).append((ob, mod))
    return mod


def build_rack_saplings():
    """Four saplings with burlap root balls standing in the rack."""
    rig = STATE["rig"]
    col = new_collection("RackSaplings")
    out = []
    for i, (sx, sy) in enumerate(RACK_SLOTS):
        h = 0.34 + 0.03 * ((i * 7) % 3)
        ob = make_sapling(f"RackSapling_{i}", SEED + 100 + i, height=h, rootball=True, col=col)
        ob.location = BW(sx, sy, RACK_COLLAR_Z)
        ob.rotation_euler = (0, 0, i * 1.3)
        ob["rest_loc"] = tuple(BW(sx, sy, RACK_COLLAR_Z))
        ob["rest_rot"] = (0.0, 0.0, i * 1.3)
        add_sway(ob, h)
        if i != TAKEN_SLOT:
            parent_to_bone(ob, rig, "body")
        out.append(ob)
    STATE["rack_saplings"] = out
    STATE["taken_sapling"] = out[TAKEN_SLOT]
    return out


# =============================================================================
#  ANIMATION
# =============================================================================
BAKE_FRAMES = list(range(FRAME_START - 2, FRAME_END + 3))     # margin for motion blur


def body_matrix_nominal(plan, t, crouch=1.0):
    """Root pose plus the nominal body height (no dynamics) - used to aim the arm."""
    x, y, yaw = plan.root_xy_yaw(t)
    z, pitch, roll = plan.ground_ref(t)
    R = Euler((roll * 0.7, pitch * 0.8, yaw), "XYZ").to_matrix().to_4x4()
    return Matrix.Translation((x, y, z)) @ R @ Matrix.Translation((0, 0, BODY_H - CROUCH * crouch))


def site_points(plan):
    """World positions of the planting hole, the soil pile and the tamp spots."""
    t_ref = TL["stop"] + 1.0
    x, y, yaw = plan.root_xy_yaw(t_ref)
    hx, hy = row_point(S_HOLE)
    hb = rot2(hx - x, hy - y, -yaw)
    pile_b = (hb[0] - 0.10, hb[1] + 0.09)
    t1_b = (hb[0] - 0.05, hb[1] - 0.045)
    t2_b = (hb[0] + 0.02, hb[1] - 0.065)

    def w(p):
        dx, dy = rot2(p[0], p[1], yaw)
        return Vector((x + dx, y + dy, soil_h(x + dx, y + dy)))
    pts = {"hole": w(hb), "pile": w(pile_b), "tamp1": w(t1_b), "tamp2": w(t2_b), "yaw": yaw,
           "hole_b": hb, "pile_b": pile_b}
    STATE["site"] = pts
    log(f"planting hole at ({pts['hole'].x:.2f}, {pts['hole'].y:.2f}), body-frame {hb[0]:.3f},{hb[1]:.3f}")
    return pts


def soil_key_lists():
    """Key poses of the soil deformation inputs (shared by GN and crumbs)."""
    return {
        "Hole Depth": [(0.0, 0.0, "const"), (TL["dig1"] - 0.03, 0.0, "const"), (TL["scoop1"] + 0.03, 0.05, "cubic"),
                       (TL["dig2"] - 0.03, 0.05, "const"), (TL["scoop2"] + 0.03, 0.10, "cubic"),
                       (TL["push"][0], 0.10, "const"), (TL["push"][1], 0.012, "smooth"),
                       (TL["tamp1"], 0.0, "smooth")],
        "Pile Height": [(0.0, 0.0, "const"), (TL["dump1"] - 0.02, 0.0, "const"), (TL["dump1"] + 0.2, 0.03, "ease_out"),
                        (TL["dump2"] - 0.02, 0.03, "const"), (TL["dump2"] + 0.2, 0.055, "ease_out"),
                        (TL["push"][0], 0.055, "const"), (TL["push"][1] + 0.02, 0.009, "smooth")],
        "Mound Height": [(0.0, 0.0, "const"), (TL["push"][0] + 0.05, 0.0, "const"), (TL["push"][1] + 0.05, 0.028, "smooth"),
                         (TL["tamp1"], 0.028, "const"), (TL["tamp1"] + 0.04, 0.021, "ease_out"),
                         (TL["tamp2"], 0.021, "const"), (TL["tamp2"] + 0.04, 0.016, "ease_out")],
        "Hole Cleared": [(0.0, 0.0, "const"), (TL["dig1"] - 0.05, 0.0, "const"), (TL["dig1"] - 0.04, 1.0, "const")],
    }


def eval_key_list(keys, t):
    """Python evaluation of a key list (same easing families as Blender)."""
    if t <= keys[0][0]:
        return keys[0][1]
    for (t0, v0, _e0), (t1, v1, e1) in zip(keys, keys[1:]):
        if t0 <= t <= t1:
            if e1 == "const":
                return v0 if t < t1 else v1
            x = (t - t0) / max(1e-6, t1 - t0)
            if e1 == "ease_out":
                f = 1 - (1 - x) ** 3
            elif e1 == "ease_in":
                f = x ** 3
            elif e1 in ("servo", "servo_soft"):
                f = servo_ease(x)
            else:
                f = smoothstep(0.0, 1.0, x)
            return lerp(v0, v1, f)
    return keys[-1][1]


def dyn_ground(x, y, t):
    """Approximate soil surface including hole, pile and mound at time t."""
    site = STATE.get("site")
    h = surface_h(x, y)
    if not site:
        return h
    K = soil_key_lists()
    rh = math.hypot(x - site["hole"].x, y - site["hole"].y)
    rp = math.hypot(x - site["pile"].x, y - site["pile"].y)
    h -= eval_key_list(K["Hole Depth"], t) * max(0.0, 1 - (rh / 0.11) ** 2) ** 2
    h += eval_key_list(K["Pile Height"], t) * max(0.0, 1 - (rp / 0.12) ** 2) ** 2
    h += eval_key_list(K["Mound Height"], t) * max(0.0, 1 - (rh / 0.16) ** 2) ** 2
    return h


def body_matrix_sim(plan, st, t):
    """Root pose combined with the simulated body offsets at time t."""
    x, y, yaw = plan.root_xy_yaw(t)
    z, pitch, roll = plan.ground_ref(t)
    o = {k: float(np.interp(t, plan.ts, st[k])) for k in st}
    return (Matrix.Translation((x, y, z)) @ Euler((roll * 0.7, pitch * 0.8, yaw), "XYZ").to_matrix().to_4x4() @
            Matrix.Translation((o["dx"], o["dy"], o["dz"])) @
            Euler((o["roll"], o["pitch"], 0.0), "XYZ").to_matrix().to_4x4())


def arm_keyframes(plan, site, body_at=None):
    """Key poses of the 4-axis arm: (time, yaw deg, r, h, tool pitch deg, grip 0..1, ease).
    r/h: wrist position from the shoulder in the yaw plane (body frame).
    body_at(t) gives the body matrix used to express world targets."""
    Bm = body_matrix_nominal(plan, TL["stop"] + 2.0)
    S = Vector(ARM_BASE)
    cur_t = [TL["stop"] + 2.0]

    def to_shoulder(pw):
        Binv = (body_at(cur_t[0]) if body_at else Bm).inverted()
        pb = Binv @ pw
        d = pb - S
        return math.degrees(math.atan2(d.y, d.x)), math.hypot(d.x, d.y), d.z

    def wrist_for_tip(pw, pitch_deg, tip_lift):
        yaw, r, h = to_shoulder(pw + Vector((0, 0, tip_lift)))
        p = math.radians(pitch_deg)
        dr = SPADE_TIP[0] * math.cos(p) + SPADE_TIP[1] * math.sin(p)
        dh = -SPADE_TIP[0] * math.sin(p) + SPADE_TIP[1] * math.cos(p)
        return yaw, r - dr, h - dh

    def wrist_for_grip(pw, lift):
        yaw, r, h = to_shoulder(pw + Vector((0, 0, lift)))
        return yaw, r, h + GRIP_CENTER                   # pitch 90: grip centre 0.10 below wrist

    hole, pile = site["hole"], site["pile"]
    # rack grip point in world at the planting pose
    sx, sy = RACK_SLOTS[TAKEN_SLOT]
    rack_local = Vector((sx, sy, RACK_COLLAR_Z + GRIP_ABOVE_COLLAR))
    collar_hole_z = hole.z - 0.012
    grip_hole = Vector((hole.x, hole.y, collar_hole_z + GRIP_ABOVE_COLLAR))
    stow = (0.0, 0.03, 0.14, 90.0, 0.3)          # Z-fold: upper arm over the head, fingers down
    K = []

    def add(t, pose, ease="servo"):
        pole = 0.0 if pose is stow else 1.0
        K.append((t,) + tuple(pose) + (ease, pole))

    def at(t):
        cur_t[0] = t
        return t

    def tip(pw, pitch, lift, grip=0.25):
        y_, r_, h_ = wrist_for_tip(pw, pitch, lift)
        return (y_, r_, h_, pitch, grip)

    def grip(pw, lift, g):
        y_, r_, h_ = wrist_for_grip(pw, lift)
        return (y_, r_, h_, 90.0, g)

    def grip_body(p_local, lift, g):
        d = p_local + Vector((0, 0, lift)) - S        # rack points move with the body
        return (math.degrees(math.atan2(d.y, d.x)), math.hypot(d.x, d.y), d.z + GRIP_CENTER, 90.0, g)

    add(0.0, stow, "bezier")
    add(6.55, stow, "smooth")
    K.append((6.85, 25.0, 0.30, 0.16, 40.0, 0.3, "servo", 0.7))      # unfold
    add(at(7.15), tip(hole, 0.0, 0.07))
    add(at(7.45), tip(hole, 0.0, 0.005), "cubic")
    add(at(TL["dig1"]), tip(hole, -8.0, -0.055), "ease_in")
    add(at(TL["scoop1"]), tip(hole, 32.0, -0.03))
    add(at(8.2), tip(hole, 30.0, 0.12))
    add(at(8.45), tip(pile, 30.0, 0.10))
    add(at(TL["dump1"]), tip(pile, -45.0, 0.10))
    add(at(8.8), tip(pile, -20.0, 0.11), "smooth")
    add(at(8.95), tip(hole, 0.0, 0.06))
    add(at(TL["dig2"]), tip(hole, -8.0, -0.09), "ease_in")
    add(at(TL["scoop2"]), tip(hole, 32.0, -0.05))
    add(at(9.7), tip(hole, 30.0, 0.12))
    add(at(9.9), tip(pile, 30.0, 0.10))
    add(at(TL["dump2"]), tip(pile, -45.0, 0.10))
    add(at(10.2), tip(pile, -10.0, 0.18), "smooth")
    add(at(10.75), grip_body(rack_local, 0.17, 1.0))
    add(at(11.0), grip_body(rack_local, 0.0, 1.0))
    add(at(TL["grab"]), grip_body(rack_local, 0.0, 0.0))
    add(at(TL["lift"]), grip_body(rack_local, 0.0, 0.0), "smooth")
    add(at(TL["swing"][0]), grip_body(rack_local, 0.26, 0.0))
    at(TL["swing"][1])
    over_hole = Vector((hole.x, hole.y, hole.z + 0.12 + 0.092 + GRIP_ABOVE_COLLAR))
    y_, r_, h_ = wrist_for_grip(over_hole, 0.0)
    K.append((TL["swing"][1], y_, r_, h_, 90.0, 0.0, "servo_soft", 1.0))
    add(at(TL["lower_end"]), grip(grip_hole, 0.0, 0.0), "cubic")
    add(at(TL["release"] - 0.1), grip(grip_hole, 0.0, 0.0), "smooth")
    add(at(TL["release"] + 0.1), grip(grip_hole, 0.0, 1.0))
    add(at(TL["retract"][0]), grip(grip_hole, 0.0, 1.0), "smooth")
    add(at(14.55), grip(grip_hole, 0.2, 0.8))
    K.append((14.9, 20.0, 0.30, 0.18, 45.0, 0.5, "servo", 0.6))      # fold
    add(TL["retract"][1], stow)
    add(DURATION + 1.0, stow, "smooth")
    # reach check
    for k in K:
        d = math.hypot(k[2], k[3])
        if d > 0.96 * (UPPER_L + FORE_L) or d < 0.11:
            log(f"arm key at {k[0]:.2f}s reach {d:.3f} m outside the comfortable range", "WARN")
    return K


def head_keyframes():
    return [(0.0, 0.0, 3.0, "bezier"), (1.6, 6.0, 2.0, "smooth"), (3.2, -5.0, 4.0, "smooth"), (4.6, 0.0, 2.0, "smooth"),
            (5.0, 0.0, 0.0, "smooth"), (5.3, 32.0, -4.0, "servo"), (5.8, 32.0, -4.0, "smooth"),
            (6.1, -28.0, 2.0, "servo"), (6.5, -28.0, 2.0, "smooth"), (6.85, 18.0, 14.0, "servo"),
            (7.6, 20.0, 17.0, "servo"), (8.45, 30.0, 12.0, "servo"), (8.95, 20.0, 17.0, "servo"),
            (9.9, 30.0, 12.0, "servo"), (10.5, 55.0, 4.0, "servo"), (11.4, 55.0, 2.0, "smooth"),
            (12.2, 40.0, 8.0, "smooth"), (12.9, 20.0, 17.0, "servo"), (14.3, 16.0, 18.0, "smooth"),
            (15.7, 12.0, 20.0, "smooth"), (16.4, 14.0, 18.0, "smooth"), (17.0, 10.0, 4.0, "servo"),
            (17.3, 8.0, 9.0, "servo"), (17.6, 8.0, 3.0, "servo"), (18.6, 14.0, 9.0, "smooth"),
            (19.6, 0.0, 2.0, "servo"), (20.3, 0.0, 1.0, "smooth"), (22.0, -4.0, 2.0, "smooth"),
            (DURATION + 1.0, 3.0, 1.0, "smooth")]


def led_keyframes():
    power = [(0.0, 1.0, "bezier"), (4.95, 1.0, "smooth")]
    t = 5.2
    for _ in range(4):
        power.append((t, 2.6, "smooth"))
        if t + 0.25 < 6.9:
            power.append((t + 0.25, 0.35, "smooth"))
        t += 0.5
    power += [(6.95, 1.0, "smooth"), (TL["green"] - 0.04, 1.0, "smooth"), (TL["green"] + 0.06, 3.0, "expo_out"),
              (TL["green"] + 0.6, 1.6, "smooth"), (DURATION + 1.0, 1.6, "smooth")]
    green = [(0.0, 0.0, "bezier"), (TL["green"] - 0.02, 0.0, "const"), (TL["green"] + 0.08, 1.0, "ease_out"),
             (DURATION + 1.0, 1.0, "smooth")]
    return power, green


def fl_custom_move(plan, site):
    """Front-left foot: push the soil pile back into the hole, then tamp twice."""
    F0 = plan.stance_at("FL", TL["fl_lift"])
    hole, pile = site["hole"], site["pile"]
    away = (pile - hole)
    away.z = 0
    away.normalize()
    P_back = pile + away * 0.06
    P_back.z = surface_h(P_back.x, P_back.y)
    near_hole = hole + away * 0.075
    near_hole.z = surface_h(near_hole.x, near_hole.y)
    T1, T2 = site["tamp1"], site["tamp2"]
    zf = FOOT_R - 0.004
    W = [
        (TL["fl_lift"], F0, "cubic"),
        (14.85, P_back + Vector((0, 0, 0.09 + zf)), "servo"),
        (TL["push"][0], P_back + Vector((0, 0, 0.012 + zf)), "cubic"),
        (TL["push"][1], near_hole + Vector((0, 0, 0.016 + zf)), "smooth"),
        (15.55, T1 + Vector((0, 0, 0.10 + zf)), "servo"),
        (TL["tamp1"], T1 + Vector((0, 0, 0.017 + zf)), "ease_in"),
        (15.86, T1 + Vector((0, 0, 0.075 + zf)), "ease_out"),
        (TL["tamp2"], T2 + Vector((0, 0, 0.013 + zf)), "ease_in"),
        (16.25, T2 + Vector((0, 0, 0.06 + zf)), "ease_out"),
        (16.6, F0 + Vector((0, 0, 0.05)), "servo"),
        (TL["fl_down"], F0, "cubic"),
    ]

    def fn(t):
        for (t0, p0, _e), (t1, p1, e1) in zip(W, W[1:]):
            if t0 <= t <= t1:
                x = (t - t0) / (t1 - t0)
                if e1 == "servo":
                    f = servo_ease(x)
                elif e1 == "ease_in":
                    f = x ** 2.6
                elif e1 == "ease_out":
                    f = 1 - (1 - x) ** 2.6
                elif e1 == "cubic":
                    f = smootherstep(x)
                else:
                    f = smoothstep(0, 1, x)
                p = p0.lerp(p1, f)
                if e1 == "servo" and abs(p1.z - p0.z) < 0.05:       # arc over horizontal moves
                    p.z += 0.03 * math.sin(math.pi * x)
                return p
        return (W[0][1] if t < W[0][0] else W[-1][1]).copy()
    plan.add_custom("FL", TL["fl_lift"], TL["fl_down"], fn)
    STATE["tamp_points"] = (T1, T2)


def simulate_body(plan, rig):
    """Body dynamics on top of the root path: bob, weight shift towards the
    support polygon (with anticipation, so the body rebalances before any leg
    lifts), lean on (de)acceleration, arm counter-balance and impact jolts."""
    dt = plan.DT
    ts = plan.ts
    impulses = [(TL["dig1"] - 0.03, -0.05, 0.08, 0.0), (TL["scoop1"], 0.03, -0.05, 0.0),
                (TL["dig2"] - 0.03, -0.06, 0.09, 0.0), (TL["scoop2"], 0.03, -0.05, 0.0),
                (11.6, -0.02, 0.0, 0.03), (TL["lower_end"], -0.015, 0.02, 0.0),
                (15.2, 0.0, 0.03, -0.04), (TL["tamp1"], -0.07, 0.06, 0.08), (TL["tamp2"], -0.07, 0.06, 0.08)]
    imp_idx = {int(round((t - plan.t0) / dt)): (a, b, c) for (t, a, b, c) in impulses}

    def crouch(t):
        return smoothstep(*TL["crouch"], t) * (1.0 - smoothstep(*TL["stand"], t))

    def arm_wrist_b(t):
        f = T2F(t)
        yaw = eval_fcurve(rig, 'pose.bones["arm_base"].rotation_euler', 2, f)
        lx = eval_fcurve(rig, 'pose.bones["arm_ik"].location', 0, f)
        r = ARM_REST_WRIST[0] + lx
        return ARM_BASE[0] + r * math.cos(yaw), r * math.sin(yaw)

    neutral = [FOOT_NOM[leg] for leg in LEGS]
    cx0 = sum(p[0] for p in neutral) / 4.0
    cy0 = sum(p[1] for p in neutral) / 4.0
    n = len(ts)
    st = {k: np.zeros(n) for k in ("dz", "dx", "dy", "pitch", "roll")}
    x = {"dz": BODY_H, "dx": 0.0, "dy": 0.0, "pitch": 0.0, "roll": 0.0}
    v = {k: 0.0 for k in x}
    params = {"dz": (2 * math.pi * 3.2, 0.55), "dx": (2 * math.pi * 2.0, 0.75), "dy": (2 * math.pi * 2.0, 0.75),
              "pitch": (2 * math.pi * 2.6, 0.5), "roll": (2 * math.pi * 2.6, 0.5)}
    trot_ref = plan.t0 + 0.35
    for i, t in enumerate(ts):
        speed = plan.v[i]
        trot = smoothstep(0.0, 0.1, speed) if t < 6.0 else 0.0
        walk = smoothstep(0.0, 0.05, speed) if t > 19.0 else 0.0
        bob = -0.0075 * trot * (0.5 + 0.5 * math.cos(2 * math.pi * (t - trot_ref) / 0.25)) \
              - 0.004 * walk * (0.5 + 0.5 * math.cos(2 * math.pi * (t - TL["walk"]) / 0.25))
        happy = 0.012 * math.sin(math.pi * clamp((t - TL["green"]) / 0.5)) if TL["green"] < t < TL["green"] + 0.5 else 0.0
        tgt_dz = BODY_H - CROUCH * crouch(t) + bob + happy
        # support polygon with 0.2 s look-ahead (rebalance before a leg lifts)
        wsum, sx_, sy_ = 0.0, 0.0, 0.0
        for leg in LEGS:
            w_ = min(plan.stance_weight(leg, t), plan.stance_weight(leg, t + 0.2))
            wsum += w_
            sx_ += w_ * FOOT_NOM[leg][0]
            sy_ += w_ * FOOT_NOM[leg][1]
        if wsum > 0.5:
            sx_, sy_ = sx_ / wsum, sy_ / wsum
        else:
            sx_, sy_ = cx0, cy0
        k_shift = 0.25 if trot > 0.5 else 0.7
        wx, wy = arm_wrist_b(t)
        tgt_dx = k_shift * (sx_ - cx0) - 0.025 * (wx - (ARM_BASE[0] + 0.03))
        tgt_dy = k_shift * (sy_ - cy0) - 0.025 * wy
        tgt_pitch = -0.05 * plan.acc[i] + 0.045 * crouch(t) + 0.006 * trot * math.sin(2 * math.pi * (t - trot_ref) / 0.5)
        tgt_roll = 0.009 * trot * math.sin(2 * math.pi * (t - trot_ref) / 0.5 + 1.2) - 0.25 * (tgt_dy) \
            + 0.01 * walk * math.sin(2 * math.pi * (t - TL["walk"]) / 1.0)
        tg = {"dz": tgt_dz, "dx": tgt_dx, "dy": tgt_dy, "pitch": tgt_pitch, "roll": tgt_roll}
        if i in imp_idx:
            a, b, c = imp_idx[i]
            v["dz"] += a
            v["pitch"] += b
            v["roll"] += c
        for k in x:
            wn, z = params[k]
            acc = wn * wn * (tg[k] - x[k]) - 2 * z * wn * v[k]
            v[k] += acc * dt
            x[k] += v[k] * dt
            st[k][i] = x[k]
        if i == 0:
            for k in x:
                x[k] = tg[k]
                st[k][i] = tg[k]
    return st


def key_arm(rig, AK):
    """Write the arm key poses: base yaw, IK target (r, h), tool pitch, fingers."""
    pb = 'pose.bones["{}"].{}'
    chans = [("arm_base", "rotation_euler", 2, lambda k: math.radians(k[1])),
             ("arm_ik", "location", 0, lambda k: k[2] - ARM_REST_WRIST[0]),
             ("arm_ik", "location", 1, lambda k: 0.0),
             ("arm_ik", "location", 2, lambda k: k[3] - ARM_REST_WRIST[1]),
             ("arm_ik", "rotation_euler", 1, lambda k: math.radians(k[4])),
             ("finger_L", "location", 1, lambda k: -(1.0 - k[5]) * 0.029),
             ("finger_R", "location", 1, lambda k: (1.0 - k[5]) * 0.029),
             # IK pole: forward/low when stowed (elbow over the head), high when working
             ("arm_pole", "location", 0, lambda k: lerp(0.78, 0.0, k[7])),
             ("arm_pole", "location", 2, lambda k: lerp(-0.62, 0.0, k[7]))]
    for bone, prop, idx, fn in chans:
        key_poses(rig, pb.format(bone, prop), idx, [(k[0], fn(k), k[6]) for k in AK], group=bone)


def animate_robot():
    rig = STATE["rig"]
    plan = MotionPlan()
    STATE["plan"] = plan
    site = site_points(plan)
    fl_custom_move(plan, site)

    # ---- arm (sparse servo key poses), refined against the simulated body ------
    pb = 'pose.bones["{}"].{}'
    AK = arm_keyframes(plan, site)
    key_arm(rig, AK)
    for _it in range(2):
        st = simulate_body(plan, rig)
        AK = arm_keyframes(plan, site, body_at=lambda t, st=st: body_matrix_sim(plan, st, t))
        key_arm(rig, AK)
    STATE["arm_keys"] = AK

    # ---- head ------------------------------------------------------------------
    HK = head_keyframes()
    key_poses(rig, pb.format("head_yaw", "rotation_euler"), 2, [(t, math.radians(y), e) for t, y, p, e in HK],
              group="head")
    key_poses(rig, pb.format("head_pitch", "rotation_euler"), 1, [(t, math.radians(p), e) for t, y, p, e in HK],
              group="head")

    # ---- body dynamics and root path (baked per frame, smooth Bezier) -----------
    st = simulate_body(plan, rig)
    frames = BAKE_FRAMES
    times = [F2T(f) for f in frames]
    root = {k: [] for k in ("x", "y", "z", "rx", "ry", "rz")}
    prev_yaw = None
    for t in times:
        x, y, yaw = plan.root_xy_yaw(t)
        z, pitch, roll = plan.ground_ref(t)
        if prev_yaw is not None:
            yaw = prev_yaw + wrap_angle(yaw - prev_yaw)
        prev_yaw = yaw
        for k, val in zip(("x", "y", "z", "rx", "ry", "rz"), (x, y, z, roll * 0.7, pitch * 0.8, yaw)):
            root[k].append(val)
    for i, k in enumerate(("x", "y", "z")):
        bake_values(rig, pb.format("root", "location"), i, frames, root[k], group="root")
    for i, k in enumerate(("rx", "ry", "rz")):
        bake_values(rig, pb.format("root", "rotation_euler"), i, frames, root[k], group="root")
    body_tr = {k: np.interp(times, plan.ts, st[k]) for k in st}
    bake_values(rig, pb.format("body", "location"), 0, frames, body_tr["dx"], group="body")
    bake_values(rig, pb.format("body", "location"), 1, frames, body_tr["dy"], group="body")
    bake_values(rig, pb.format("body", "location"), 2, frames, body_tr["dz"] - BODY_H, group="body")
    bake_values(rig, pb.format("body", "rotation_euler"), 0, frames, body_tr["roll"], group="body")
    bake_values(rig, pb.format("body", "rotation_euler"), 1, frames, body_tr["pitch"], group="body")

    # ---- feet (world-space IK targets, locked during stance) -------------------
    reach_max = 0.0
    for leg in LEGS:
        F_rest = rig.data.bones[f"foot_ik_{leg}"].head_local
        xs, ys, zs = [], [], []
        for t in times:
            p = plan.foot_pos(leg, t)
            xs.append(p.x - F_rest.x)
            ys.append(p.y - F_rest.y)
            zs.append(p.z - F_rest.z)
        for i, arr in enumerate((xs, ys, zs)):
            bake_values(rig, pb.format(f"foot_ik_{leg}", "location"), i, frames, arr, group=f"foot_{leg}")
        # reach diagnostics: hip pivot vs. foot target
        for j in range(0, len(times), 4):
            t = times[j]
            Bm = Matrix.Translation((root["x"][j], root["y"][j], root["z"][j])) @ \
                Euler((root["rx"][j], root["ry"][j], root["rz"][j]), "XYZ").to_matrix().to_4x4() @ \
                Matrix.Translation((body_tr["dx"][j], body_tr["dy"][j], body_tr["dz"][j])) @ \
                Euler((body_tr["roll"][j], body_tr["pitch"][j], 0.0), "XYZ").to_matrix().to_4x4()
            hip = Bm @ Vector(HIP[leg])
            foot = Vector((xs[j] + F_rest.x, ys[j] + F_rest.y, zs[j] + F_rest.z))
            reach_max = max(reach_max, (foot - hip).length / (THIGH_L + SHIN_L))
    log(f"leg reach: max {reach_max * 100:.1f} % of full extension")
    if reach_max > 0.995:
        log("a foot target exceeds the leg length - the IK will straighten the leg", "WARN")

    # ---- LED, spade soil, dirt, wind --------------------------------------------
    led = STATE["led"]
    power, green = led_keyframes()
    key_poses(led, '["led_power"]', 0, power, group="LED")
    key_poses(led, '["led_green"]', 0, green, group="LED")
    soil = STATE["spade_soil"]
    sk = [(0.0, 0.0, "const"), (TL["scoop1"] - 0.03, 0.0, "const"), (TL["scoop1"] + 0.06, 1.0, "ease_out"),
          (TL["dump1"], 1.0, "const"), (TL["dump1"] + 0.09, 0.0, "ease_in"),
          (TL["scoop2"] - 0.03, 0.0, "const"), (TL["scoop2"] + 0.06, 1.0, "ease_out"),
          (TL["dump2"], 1.0, "const"), (TL["dump2"] + 0.09, 0.0, "ease_in"), (DURATION + 1.0, 0.0, "const")]
    for i in range(3):
        key_poses(soil, "scale", i, sk, group="soil")
    tds = plan.touchdowns()
    for leg in LEGS:
        steps = sorted(td for (lg, td, _p) in tds if lg == leg and 0.0 <= td <= DURATION)
        lvl = 0.32 if leg.startswith("F") else 0.26
        keys = [(0.0, lvl, "bezier")]
        for td in steps:
            lvl = min(1.0, lvl + 0.011)
            keys.append((td, lvl, "ease_out"))
        if leg == "FL":
            keys = [k for k in keys if k[0] < TL["push"][0]] + \
                   [(TL["push"][0], keys[-1][1] if keys else lvl, "const")]
            base = keys[-1][1]
            keys += [(TL["push"][1], min(1.0, base + 0.14), "ease_out"), (TL["tamp1"] + 0.05, min(1.0, base + 0.2), "ease_out"),
                     (TL["tamp2"] + 0.05, min(1.0, base + 0.25), "ease_out")]
            for td in steps:
                if td > TL["tamp2"] + 0.1:
                    keys.append((td, min(1.0, keys[-1][1] + 0.011), "ease_out"))
        keys.append((DURATION + 1.0, keys[-1][1], "smooth"))
        for ob in STATE["dirt_objects"][leg]:
            key_poses(ob, '["dirt"]', 0, keys, group="dirt")

    wind = bpy.data.objects.new("WindControl", None)
    link(wind)
    wind["strength"] = 0.3
    wk = [(0.0, 0.28, "bezier"), (2.5, 0.36, "smooth"), (5.0, 0.27, "smooth"), (8.0, 0.33, "smooth"),
          (11.0, 0.26, "smooth"), (14.0, 0.30, "smooth"), (16.7, 0.32, "smooth"), (17.6, 0.85, "smooth"),
          (18.2, 1.0, "smooth"), (18.9, 0.78, "smooth"), (19.5, 0.95, "smooth"), (20.5, 0.5, "smooth"),
          (22.5, 0.38, "smooth"), (DURATION + 1.0, 0.42, "smooth")]
    key_poses(wind, '["strength"]', 0, wk, group="wind")
    STATE["wind"] = wind
    log(f"robot animation: {len(tds)} planned footfalls, {len(AK)} arm key poses")


def connect_wind():
    """Every sapling sway modifier follows WindControl["strength"] (driver)."""
    n = 0
    for ob, mod in STATE.get("sway_mods", []):
        path = gn_path(mod, "Wind")
        ad = ob.animation_data
        if ad and any(d.data_path == path for d in ad.drivers):
            continue
        drive_from_wind(ob, path, 1.0)
        n += 1
    log(f"wind drivers: {n} saplings follow WindControl")


def drive_from_wind(idb, data_path, scale, index=-1):
    """Driver (no python expression) that reads WindControl["strength"]."""
    wind = STATE.get("wind")
    if wind is None:
        return None
    fc = idb.driver_add(data_path) if index < 0 else idb.driver_add(data_path, index)
    drv = fc.driver
    drv.type = "SCRIPTED" if scale != 1.0 else "AVERAGE"
    var = drv.variables.new()
    var.name = "w"
    var.type = "SINGLE_PROP"
    var.targets[0].id_type = "OBJECT"
    var.targets[0].id = wind
    var.targets[0].data_path = '["strength"]'
    if scale != 1.0:
        drv.expression = f"w*{scale:.4f}"
    return fc


# =============================================================================
#  ENVIRONMENT
# =============================================================================
def path_su_fast(xs, ys):
    """Vectorised (s, u) for many points (the path is a gentle graph y(x))."""
    yp = np.interp(xs, PATH.x, PATH.y)
    sp = np.interp(xs, PATH.x, PATH.s)
    dydx = np.gradient(PATH.y, PATH.x)
    ang = np.arctan(np.interp(xs, PATH.x, dydx))
    u = (ys - yp) * np.cos(ang)
    s = sp + (ys - yp) * np.sin(ang)
    return s, u


def axis_coords(c, fine_half, step, growth, far):
    pos = [0.0]
    x = 0.0
    while x < fine_half:
        x += step
        pos.append(x)
    d = step
    while x < far:
        d *= growth
        x += d
        pos.append(x)
    arr = np.array(pos)
    return np.concatenate([c - arr[:0:-1], c + arr])


def build_terrain():
    """Rolling hillside + distant hills on one non-uniform grid (fine near the
    action, coarse in the distance). Vertex attributes drive the grass."""
    t0 = time.time()
    cx, cy = -12.0, 2.0
    xs = axis_coords(cx, 32.0, 0.35, 1.06, 1700.0)
    ys = axis_coords(cy, 22.0, 0.35, 1.06, 1700.0)
    nx, ny = len(xs), len(ys)
    X, Y = np.meshgrid(xs, ys)
    Xf, Yf = X.ravel(), Y.ravel()
    S, U = path_su_fast(Xf, Yf)
    s_lo, s_hi = sapling_s(1) - 2.0, S_STOP + 7.0
    lo, hi = STRIP_U
    Z = np.empty(Xf.shape)
    for i in range(len(Xf)):
        Z[i] = terrain_h(float(Xf[i]), float(Yf[i]))
    inside_s = (S > s_lo + 0.05) & (S < s_hi - 0.05)
    edge = np.minimum(U - lo, hi - U)
    lower = np.where(inside_s, 0.05 * np.clip(edge / 0.12, 0.0, 1.0), 0.0)
    lower = np.where(edge > 0, lower, 0.0)
    Z = Z - lower
    verts = np.column_stack([Xf, Yf, Z]).astype(np.float32)
    ii, jj = np.meshgrid(np.arange(nx - 1), np.arange(ny - 1))
    a = (jj * nx + ii).ravel()
    faces = np.column_stack([a, a + 1, a + 1 + nx, a + nx])
    me = bpy.data.meshes.new("Terrain")
    me.vertices.add(len(verts))
    me.vertices.foreach_set("co", verts.ravel())
    me.loops.add(faces.size)
    me.loops.foreach_set("vertex_index", faces.ravel().astype(np.int32))
    me.polygons.add(len(faces))
    me.polygons.foreach_set("loop_start", (np.arange(len(faces)) * 4).astype(np.int32))
    me.polygons.foreach_set("loop_total", np.full(len(faces), 4, dtype=np.int32))
    me.update(calc_edges=True)
    me.polygons.foreach_set("use_smooth", np.ones(len(faces), dtype=bool))
    # grass attributes ------------------------------------------------------------
    s_c = np.clip(S, s_lo, s_hi)
    d_row = np.hypot(np.abs(U - 0.15), (S - s_c))
    stop_x, stop_y = PATH.point(S_STOP)
    d_act = np.hypot(Xf - stop_x, Yf - stop_y)
    dens = 1.0 / (1.0 + (np.maximum(0.0, d_row - 1.2) / 4.5) ** 2) + 0.03
    dens *= 1.0 + 0.35 * np.exp(-(d_act / 7.0) ** 2)
    rr = np.hypot(Xf - cx, Yf - cy)
    dens *= np.clip((95.0 - rr) / 25.0, 0.0, 1.0)
    clump = np.array([noise.noise(Vector((float(x) * 0.35, float(y) * 0.35, 5.0))) for x, y in zip(Xf, Yf)])
    dens *= np.clip(0.75 + 0.6 * clump, 0.25, 1.4)
    height = 0.75 + 0.35 * clump + 0.55 * np.clip((d_row - 6.0) / 40.0, 0.0, 1.0)
    height *= np.where((U > lo - 0.6) & (U < hi + 0.6) & inside_s, 0.7, 1.0)
    for name, arr in (("grass_density", dens), ("grass_height", height), ("strip_u", U),
                      ("strip_s", S)):
        at = me.attributes.new(name, "FLOAT", "POINT")
        at.data.foreach_set("value", arr.astype(np.float32))
    me.materials.append(STATE["mat"]["terrain"])
    ob = bpy.data.objects.new("Terrain", me)
    col = new_collection("Environment")
    STATE["env_col"] = col
    link(ob, col)
    STATE["terrain"] = ob
    # rough instance count estimate (for the memory budget log)
    area = np.abs(np.gradient(xs))[None, :] * np.abs(np.gradient(ys))[:, None]
    STATE["grass_estimate"] = float(np.sum(dens.reshape(ny, nx) * area) * GRASS_DENSITY)
    log(f"terrain: {nx}x{ny} grid ({len(verts)} verts) in {time.time() - t0:.1f}s; "
        f"~{STATE['grass_estimate'] / 1e3:.0f}k grass clumps planned")
    return ob


GRASS_DENSITY = 420.0       # clumps per m^2 at density 1.0 (instanced)


def build_soil_mesh(name, s0, s1, step_s, step_u):
    lo, hi = STRIP_U
    us = np.arange(lo - 0.12, hi + 0.12 + 1e-9, step_u)
    ss = np.arange(s0, s1 + 1e-9, step_s)
    verts = []
    for s in ss:
        px, py = PATH.point(float(s))
        h = PATH.heading(float(s))
        nxv, nyv = -math.sin(h), math.cos(h)
        for u in us:
            x, y = px + nxv * u, py + nyv * u
            if lo <= u <= hi:
                z = soil_h_su(x, y, float(u))
            else:
                beyond = (lo - u) if u < lo else (u - hi)
                z = terrain_h(x, y) - 0.012 * smoothstep(0.0, 0.1, beyond)
            verts.append((x, y, z))
    nu = len(us)
    faces = []
    for i in range(len(ss) - 1):
        for j in range(nu - 1):
            a = i * nu + j
            faces.append((a, a + nu, a + nu + 1, a + 1))
    me = bpy.data.meshes.new(name)
    me.from_pydata(verts, [], faces)
    me.polygons.foreach_set("use_smooth", np.ones(len(faces), dtype=bool))
    me.materials.append(STATE["mat"]["soil"])
    ob = bpy.data.objects.new(name, me)
    link(ob, STATE["env_col"])
    return ob


def make_rock_bm(rng, radius, squash=0.6, subdiv=2):
    tmp = bmesh.new()
    bmesh.ops.create_icosphere(tmp, subdivisions=subdiv, radius=radius)
    o = Vector((rng.random() * 50, rng.random() * 50, rng.random() * 50))
    for v in tmp.verts:
        n1 = noise.noise(v.co / radius * 0.9 + o)
        v.co *= 1.0 + 0.32 * n1
        v.co.z *= squash
    return tmp


def build_debris_protos():
    """Pebbles, twigs and soil clods used as instances on the soil."""
    M = STATE["mat"]
    col = bpy.data.collections.new("DebrisProtos")
    bpy.context.scene.collection.children.link(col)
    rng = random.Random(SEED + 11)
    for i in range(7):
        g = Geo(f"Pebble_{i}")
        g.add_bm(make_rock_bm(rng, rng.uniform(0.006, 0.014), rng.uniform(0.45, 0.8)), M["pebble"])
        ob = g.to_object(col=col, bevel=0.0, weighted=False)
        ob.data.polygons.foreach_set("use_smooth", np.ones(len(ob.data.polygons), dtype=bool))
    for i in range(4):
        g = Geo(f"Clod_{i}")
        g.add_bm(make_rock_bm(rng, rng.uniform(0.008, 0.016), 0.55, subdiv=2), M["soil_dry"])
        g.to_object(col=col, bevel=0.0, weighted=False)
    for i in range(3):
        g = Geo(f"Twig_{i}")
        L = rng.uniform(0.05, 0.13)
        pts = [Vector((lerp(-L / 2, L / 2, k / 6), 0.004 * math.sin(k * 1.3 + i), 0.0025)) for k in range(7)]
        g.tube(pts, 0.0022, M["twig"], segs=6, radii=[0.0026 - 0.0002 * k for k in range(7)])
        if i == 1:
            g.tube([pts[3], pts[3] + Vector((0.02, 0.018, 0.002))], 0.0012, M["twig"], segs=5)
        g.to_object(col=col, bevel=0.0, weighted=False)
    lc = find_layer_collection(bpy.context.view_layer.layer_collection, col.name)
    if lc:
        lc.exclude = True
    STATE["debris_col"] = col
    return col


def build_footprint_points():
    """Point cloud of planned footfalls; 'birth' = frame of touchdown."""
    plan = STATE["plan"]
    pts, births = [], []
    lo, hi = STRIP_U
    for leg, td, p in plan.touchdowns():
        if td > DURATION + 0.5:
            continue
        s, u = PATH.project(p.x, p.y)
        if lo < u < hi:
            pts.append((p.x, p.y, 0.0))
            births.append(T2F(td))
    me = bpy.data.meshes.new("FootprintPoints")
    me.from_pydata(pts, [], [])
    at = me.attributes.new("birth", "FLOAT", "POINT")
    at.data.foreach_set("value", np.array(births, dtype=np.float32))
    ob = bpy.data.objects.new("FootprintPoints", me)
    link(ob, STATE["env_col"])
    ob.hide_render = True
    ob.hide_viewport = True
    STATE["footprints"] = ob
    log(f"{len(pts)} footprints ({sum(1 for b in births if b <= 1)} older ones already in the soil at frame 1)")
    return ob


def _bowl(nb, dist, radius):
    """(1 - (d/R)^2)^2, clamped to 0 outside."""
    q = nb.math("DIVIDE", dist, radius)
    q = nb.math("SUBTRACT", 1.0, nb.math("MULTIPLY", q, q))
    q = nb.math("MAXIMUM", q, 0.0)
    return nb.math("MULTIPLY", q, q)


def soil_node_group(deform=True):
    """Soil geometry nodes: footprints (appear at touchdown), dug hole, soil
    pile and tamped mound (animated inputs), plus scattered pebbles, clods and
    twigs that ride on the deformed surface."""
    name = "SoilDeform" if deform else "SoilDebris"
    ng = bpy.data.node_groups.new(name, "GeometryNodeTree")
    it = ng.interface
    it.new_socket("Geometry", in_out="INPUT", socket_type="NodeSocketGeometry")
    for nm in ("Hole Depth", "Pile Height", "Mound Height", "Hole Cleared"):
        it.new_socket(nm, in_out="INPUT", socket_type="NodeSocketFloat")
    it.new_socket("Hole Center", in_out="INPUT", socket_type="NodeSocketVector")
    it.new_socket("Pile Center", in_out="INPUT", socket_type="NodeSocketVector")
    it.new_socket("Debris Density", in_out="INPUT", socket_type="NodeSocketFloat").default_value = 1.0
    it.new_socket("Geometry", in_out="OUTPUT", socket_type="NodeSocketGeometry")
    nb = NB(ng)
    gi = nb.node("NodeGroupInput")
    go = nb.node("NodeGroupOutput")
    pos = nb.node("GeometryNodeInputPosition").outputs[0]
    zero = nb.node("FunctionNodeInputVector")
    zero.vector = (0.0, 0.0, 0.0)
    dz = None
    if deform:
        fp_info = nb.node("GeometryNodeObjectInfo", transform_space="ORIGINAL")
        fp_info.inputs["Object"].default_value = STATE["footprints"]
        frame = sock(nb.node("GeometryNodeInputSceneTime"), "Frame", True)
        birth = nb.node("GeometryNodeInputNamedAttribute", data_type="FLOAT")
        nb.set(birth, "Name", "birth")
        unborn = nb.math("GREATER_THAN", sock(birth, "Attribute", True), nb.math("ADD", frame, 0.0))
        dele = nb.node("GeometryNodeDeleteGeometry", domain="POINT")
        nb.link(sock(fp_info, "Geometry", True), dele.inputs["Geometry"])
        nb.link(unborn, dele.inputs["Selection"])
        prox = nb.node("GeometryNodeProximity", target_element="POINTS")
        nb.link(dele.outputs[0], prox.inputs[0])
        flat = nb.vmath("MULTIPLY", pos, (1.0, 1.0, 0.0))
        nb.link(flat, sock(prox, "Sample Position"))
        dist = sock(prox, "Distance", True)
        valid = sock(prox, "Is Valid", True)
        inner = nb.maprange(dist, 0.022, 0.040, 1.0, 0.0, interp="SMOOTHSTEP")
        rim = nb.math("MULTIPLY", nb.maprange(dist, 0.03, 0.045, 0.0, 1.0, interp="SMOOTHSTEP"),
                      nb.maprange(dist, 0.045, 0.068, 1.0, 0.0, interp="SMOOTHSTEP"))
        pr = nb.math("ADD", nb.math("MULTIPLY", inner, -0.010), nb.math("MULTIPLY", rim, 0.0022))
        hole_c = nb.vmath("MULTIPLY", gi.outputs["Hole Center"], (1.0, 1.0, 0.0))
        rh = nb.vmath("DISTANCE", flat, hole_c)
        pile_c = nb.vmath("MULTIPLY", gi.outputs["Pile Center"], (1.0, 1.0, 0.0))
        rp = nb.vmath("DISTANCE", flat, pile_c)
        keep = nb.math("SUBTRACT", 1.0, nb.math("MULTIPLY", gi.outputs["Hole Cleared"],
                                                nb.maprange(rh, 0.10, 0.17, 1.0, 0.0)))
        pr = nb.math("MULTIPLY", nb.math("MULTIPLY", pr, keep), valid)
        lumpy = nb.noise(nb.vmath("SCALE", pos, scale=1.0), scale=28.0, detail=3.0)
        lump = nb.maprange(sock(lumpy, "Factor", True), 0.25, 0.75, 0.65, 1.35)
        hole = nb.math("MULTIPLY", _bowl(nb, rh, 0.11), gi.outputs["Hole Depth"])
        pile = nb.math("MULTIPLY", nb.math("MULTIPLY", _bowl(nb, rp, 0.12), gi.outputs["Pile Height"]), lump)
        mound = nb.math("MULTIPLY", nb.math("MULTIPLY", _bowl(nb, rh, 0.16), gi.outputs["Mound Height"]),
                        nb.maprange(sock(lumpy, "Factor", True), 0.25, 0.75, 0.85, 1.15))
        dz = nb.math("ADD", nb.math("SUBTRACT", pr, hole), nb.math("ADD", pile, mound))
        offset = nb.node("ShaderNodeCombineXYZ")
        nb.link(dz, offset.inputs["Z"])
        offset = offset.outputs[0]
        fresh_h = nb.math("MULTIPLY", gi.outputs["Hole Cleared"], nb.maprange(rh, 0.12, 0.2, 1.0, 0.0))
        fresh_p = nb.math("MULTIPLY", nb.math("GREATER_THAN", gi.outputs["Pile Height"], 0.001),
                          nb.maprange(rp, 0.1, 0.16, 1.0, 0.0))
        fresh = nb.math("MAXIMUM", fresh_h, fresh_p)
        setp = nb.node("GeometryNodeSetPosition")
        nb.link(gi.outputs["Geometry"], setp.inputs["Geometry"])
        nb.link(offset, setp.inputs["Offset"])
        st1 = nb.node("GeometryNodeStoreNamedAttribute", data_type="FLOAT", domain="POINT")
        nb.link(setp.outputs[0], st1.inputs["Geometry"])
        nb.set(st1, "Name", "print")
        nb.link(nb.math("MULTIPLY", nb.math("MULTIPLY", inner, keep), valid), sock(st1, "Value"))
        st2 = nb.node("GeometryNodeStoreNamedAttribute", data_type="FLOAT", domain="POINT")
        nb.link(st1.outputs[0], st2.inputs["Geometry"])
        nb.set(st2, "Name", "fresh")
        nb.link(fresh, sock(st2, "Value"))
        surface = st2.outputs[0]
    else:
        surface = gi.outputs["Geometry"]
        offset = zero.outputs[0]
        st0 = nb.node("GeometryNodeStoreNamedAttribute", data_type="FLOAT", domain="POINT")
        nb.link(surface, st0.inputs["Geometry"])
        nb.set(st0, "Name", "fresh")
        nb.set(st0, "Value", 0.0)
        surface = st0.outputs[0]
    # ---- debris: distributed on the UNdeformed soil, then offset by the same field
    coll = nb.node("GeometryNodeCollectionInfo", transform_space="ORIGINAL")
    coll.inputs["Collection"].default_value = STATE["debris_col"]
    nb.set(coll, "Separate Children", True)
    nb.set(coll, "Reset Children", True)
    dist_n = nb.node("GeometryNodeDistributePointsOnFaces", distribute_method="RANDOM")
    nb.link(gi.outputs["Geometry"], dist_n.inputs["Mesh"])
    nb.link(nb.math("MULTIPLY", gi.outputs["Debris Density"], 48.0), sock(dist_n, "Density"))
    nb.set(dist_n, "Seed", SEED % 1000)
    pts = dist_n.outputs["Points"]
    if deform:
        sp2 = nb.node("GeometryNodeSetPosition")
        nb.link(pts, sp2.inputs["Geometry"])
        nb.link(offset, sp2.inputs["Offset"])
        dl = nb.node("GeometryNodeDeleteGeometry", domain="POINT")
        nb.link(sp2.outputs[0], dl.inputs["Geometry"])
        nb.link(nb.math("MULTIPLY", gi.outputs["Hole Cleared"], nb.math("LESS_THAN", rh, 0.15)), dl.inputs["Selection"])
        pts = dl.outputs[0]
    idx = rand_value(nb, "INT", 0, 13, SEED % 97)
    rot = rand_value(nb, "FLOAT_VECTOR", (-0.4, -0.4, 0.0), (0.4, 0.4, 6.283), SEED % 89)
    scl = rand_value(nb, "FLOAT", 0.55, 1.35, SEED % 83)
    e2r = nb.node("FunctionNodeEulerToRotation")
    nb.link(rot, e2r.inputs[0])
    inst = nb.node("GeometryNodeInstanceOnPoints")
    nb.link(pts, inst.inputs["Points"])
    nb.link(coll.outputs[0], inst.inputs["Instance"])
    nb.set(inst, "Pick Instance", True)
    nb.link(idx, inst.inputs["Instance Index"])
    nb.link(e2r.outputs[0], inst.inputs["Rotation"])
    nb.link(scl, inst.inputs["Scale"])
    join = nb.node("GeometryNodeJoinGeometry")
    nb.link(inst.outputs[0], join.inputs[0])
    nb.link(surface, join.inputs[0])
    nb.link(join.outputs[0], go.inputs[0])
    return ng


def rand_value(nb, dtype, mn, mx, seed, id_socket=None):
    """Random Value node (sockets are created per data type in Blender 5.x)."""
    n = nb.node("FunctionNodeRandomValue", data_type=dtype)
    nb.set(n, "Min", mn)
    nb.set(n, "Max", mx)
    nb.set(n, "Seed", int(seed))
    if id_socket is not None:
        nb.link(id_socket, sock(n, "ID"))
    return sock(n, "Value", True)


def build_soil():
    site = STATE["site"]
    s1 = sapling_s(1) - 2.0
    near0, near1 = S_STOP - 5.3, S_STOP + 2.6
    near = build_soil_mesh("SoilNear", near0, near1, 0.012, 0.012)
    far_a = build_soil_mesh("SoilFarA", s1, near0 + 0.02, 0.03, 0.03)
    far_b = build_soil_mesh("SoilFarB", near1 - 0.02, S_STOP + 7.0, 0.03, 0.03)
    build_footprint_points()
    build_debris_protos()
    ng = soil_node_group(True)
    mod = near.modifiers.new("Soil", "NODES")
    mod.node_group = ng
    gn_set(mod, "Hole Center", site["hole"])
    gn_set(mod, "Pile Center", site["pile"])
    gn_set(mod, "Debris Density", 1.0)
    for nm, keys in soil_key_lists().items():
        key_poses(near, gn_path(mod, nm), 0, keys, group="soil")
    ng2 = soil_node_group(False)
    for ob in (far_a, far_b):
        m2 = ob.modifiers.new("Soil", "NODES")
        m2.node_group = ng2
        gn_set(m2, "Debris Density", 1.0)
    STATE["soil_near"] = near
    log(f"soil: near {len(near.data.vertices)} verts (footprints/hole), far "
        f"{len(far_a.data.vertices) + len(far_b.data.vertices)} verts")


def _blade(bm, mi_list, base, direction, h, w, lean, curl, rng, segs=5):
    """One grass blade: V-folded tapering strip bending away from `direction`."""
    d = Vector((direction[0], direction[1], 0.0)).normalized()
    side = Vector((-d.y, d.x, 0.0))
    rows = []
    for k in range(segs + 1):
        t = k / segs
        bend = lean * (t ** 1.7)
        c = Vector(base) + d * (bend * h) + Vector((0, 0, h * t * (1.0 - 0.35 * lean * t)))
        c += side * (curl * h * t * t)
        width = w * (1.0 - t ** 1.5) + 0.0002
        nrm = (d * (-1.0) + Vector((0, 0, lean))).normalized()
        fold = nrm * (0.25 * width)
        rows.append((bm.verts.new(c - side * width + fold), bm.verts.new(c),
                     bm.verts.new(c + side * width + fold)))
    for k in range(segs):
        a, b = rows[k], rows[k + 1]
        mi_list.append(bm.faces.new((a[0], b[0], b[1], a[1])))
        mi_list.append(bm.faces.new((a[1], b[1], b[2], a[2])))
    return rows


def build_grass_protos():
    """12 clump variants (green, mixed, dry, seed heads) with dew drops."""
    M = STATE["mat"]
    col = bpy.data.collections.new("GrassProtos")
    bpy.context.scene.collection.children.link(col)
    rng = random.Random(SEED + 21)
    for v in range(12):
        bm = bmesh.new()
        green_f, dry_f = [], []
        drops = []
        n = rng.randint(13, 22)
        dry_variant = v >= 9
        for b in range(n):
            dry = (dry_variant and rng.random() < 0.65) or rng.random() < 0.07
            a = rng.uniform(0, 2 * math.pi)
            r0 = rng.uniform(0.0, 0.04)
            base = (r0 * math.cos(a), r0 * math.sin(a), -0.01)
            h = rng.uniform(0.11, 0.33) * (0.85 if dry else 1.0)
            w = rng.uniform(0.0026, 0.0045)
            lean = rng.uniform(0.08, 0.55) if not dry else rng.uniform(0.3, 0.8)
            rows = _blade(bm, dry_f if dry else green_f, base, (math.cos(a), math.sin(a)), h, w, lean,
                          rng.uniform(-0.12, 0.12), rng)
            if v < 8 and not dry and rng.random() < 0.45:
                for _d in range(rng.randint(1, 2)):
                    k = rng.randint(2, 4)
                    p = rows[k][1].co.copy()
                    drops.append((p + Vector((0, 0, 0.0012)), rng.uniform(0.0008, 0.0016)))
        if v in (10, 11, 5):
            for _s in range(2):
                a = rng.uniform(0, 2 * math.pi)
                h = rng.uniform(0.38, 0.52)
                base = (0.01 * math.cos(a), 0.01 * math.sin(a), -0.01)
                rows = _blade(bm, dry_f, base, (math.cos(a), math.sin(a)), h, 0.0011, 0.18, 0.0, rng, segs=6)
                tip = rows[-1][1].co
                head = bmesh.ops.create_uvsphere(bm, u_segments=8, v_segments=6, radius=0.005,
                                                 matrix=Matrix.Translation(tip - Vector((0, 0, 0.012))) @
                                                 Matrix.Diagonal((1.0, 1.0, 3.2, 1.0)))
                for f in {f for vv in head["verts"] for f in vv.link_faces}:
                    dry_f.append(f)
        for f in green_f:
            f.material_index = 0
            f.smooth = True
        for f in dry_f:
            f.material_index = 1
            f.smooth = True
        for (p, r) in drops:
            res = bmesh.ops.create_icosphere(bm, subdivisions=1, radius=r, matrix=Matrix.Translation(p))
            for f in {f for vv in res["verts"] for f in vv.link_faces}:
                f.material_index = 2
                f.smooth = True
        me = bpy.data.meshes.new(f"GrassClump_{v}")
        bm.to_mesh(me)
        bm.free()
        for m in (M["grass"], M["grass_dry"], M["dew"]):
            me.materials.append(m)
        ob = bpy.data.objects.new(f"GrassClump_{v}", me)
        col.objects.link(ob)
    lc = find_layer_collection(bpy.context.view_layer.layer_collection, col.name)
    if lc:
        lc.exclude = True
    STATE["grass_col"] = col
    return col


def grass_node_group():
    ng = bpy.data.node_groups.new("GrassScatter", "GeometryNodeTree")
    it = ng.interface
    it.new_socket("Geometry", in_out="INPUT", socket_type="NodeSocketGeometry")
    it.new_socket("Density", in_out="INPUT", socket_type="NodeSocketFloat").default_value = GRASS_DENSITY
    it.new_socket("Wind", in_out="INPUT", socket_type="NodeSocketFloat").default_value = 0.3
    it.new_socket("Geometry", in_out="OUTPUT", socket_type="NodeSocketGeometry")
    nb = NB(ng)
    gi = nb.node("NodeGroupInput")
    go = nb.node("NodeGroupOutput")
    dens = nb.node("GeometryNodeInputNamedAttribute", data_type="FLOAT")
    nb.set(dens, "Name", "grass_density")
    dist = nb.node("GeometryNodeDistributePointsOnFaces", distribute_method="RANDOM")
    nb.link(gi.outputs["Geometry"], dist.inputs["Mesh"])
    nb.link(nb.math("MULTIPLY", sock(dens, "Attribute", True), gi.outputs["Density"]), sock(dist, "Density"))
    nb.set(dist, "Seed", SEED % 991)
    su = nb.node("GeometryNodeInputNamedAttribute", data_type="FLOAT")
    nb.set(su, "Name", "strip_u")
    ss = nb.node("GeometryNodeInputNamedAttribute", data_type="FLOAT")
    nb.set(ss, "Name", "strip_s")
    lo, hi = STRIP_U
    s_lo, s_hi = sapling_s(1) - 2.0, S_STOP + 7.0
    u_in = nb.math("MULTIPLY", nb.math("GREATER_THAN", sock(su, "Attribute", True), lo - 0.03),
                   nb.math("LESS_THAN", sock(su, "Attribute", True), hi + 0.03))
    s_in = nb.math("MULTIPLY", nb.math("GREATER_THAN", sock(ss, "Attribute", True), s_lo),
                   nb.math("LESS_THAN", sock(ss, "Attribute", True), s_hi))
    dele = nb.node("GeometryNodeDeleteGeometry", domain="POINT")
    nb.link(dist.outputs["Points"], dele.inputs["Geometry"])
    nb.link(nb.math("MULTIPLY", u_in, s_in), dele.inputs["Selection"])
    hgt = nb.node("GeometryNodeInputNamedAttribute", data_type="FLOAT")
    nb.set(hgt, "Name", "grass_height")
    coll = nb.node("GeometryNodeCollectionInfo", transform_space="ORIGINAL")
    coll.inputs["Collection"].default_value = STATE["grass_col"]
    nb.set(coll, "Separate Children", True)
    nb.set(coll, "Reset Children", True)
    r = rand_value(nb, "FLOAT", 0.0, 1.0, SEED % 71)
    idx = nb.node("ShaderNodeMath", operation="FLOOR")
    nb.link(nb.math("MULTIPLY", nb.math("POWER", r, 1.25), 11.99), idx.inputs[0])
    rot = rand_value(nb, "FLOAT_VECTOR", (-0.14, -0.14, 0.0), (0.14, 0.14, 6.283), SEED % 73)
    e2r = nb.node("FunctionNodeEulerToRotation")
    nb.link(rot, e2r.inputs[0])
    scl = nb.math("MULTIPLY", rand_value(nb, "FLOAT", 0.7, 1.25, SEED % 79), sock(hgt, "Attribute", True))
    inst = nb.node("GeometryNodeInstanceOnPoints")
    nb.link(dele.outputs[0], inst.inputs["Points"])
    nb.link(coll.outputs[0], inst.inputs["Instance"])
    nb.set(inst, "Pick Instance", True)
    f2i = nb.node("FunctionNodeFloatToInt", rounding_mode="FLOOR")
    nb.link(idx.outputs[0], f2i.inputs[0])
    nb.link(f2i.outputs[0], inst.inputs["Instance Index"])
    nb.link(e2r.outputs[0], inst.inputs["Rotation"])
    nb.link(scl, inst.inputs["Scale"])
    store = nb.node("GeometryNodeStoreNamedAttribute", data_type="FLOAT", domain="INSTANCE")
    nb.link(inst.outputs[0], store.inputs["Geometry"])
    nb.set(store, "Name", "gvar")
    nb.link(rand_value(nb, "FLOAT", 0.0, 1.0, SEED % 67), sock(store, "Value"))
    # wind: low-frequency 4D noise tilts each clump around its root
    pos = nb.node("GeometryNodeInputPosition").outputs[0]
    tsec = sock(nb.node("GeometryNodeInputSceneTime"), "Seconds", True)
    wn = nb.noise(nb.vmath("SCALE", pos, scale=0.22), scale=1.0, detail=2.0, dims="4D",
                  w=nb.math("MULTIPLY", tsec, 0.5))
    c = nb.vmath("SUBTRACT", sock(wn, "Color", True), (0.5, 0.5, 0.5))
    amp = nb.math("ADD", nb.math("MULTIPLY", gi.outputs["Wind"], 0.5), 0.04)
    ang = nb.vmath("MULTIPLY", nb.vmath("SCALE", c, scale=amp), (1.0, 1.0, 0.0))
    ang = nb.vmath("ADD", ang, nb.vmath("SCALE", (0.6, -0.35, 0.0), scale=nb.math("MULTIPLY", gi.outputs["Wind"], 0.12)))
    e2r2 = nb.node("FunctionNodeEulerToRotation")
    nb.link(ang, e2r2.inputs[0])
    roti = nb.node("GeometryNodeRotateInstances")
    nb.link(store.outputs[0], roti.inputs["Instances"])
    nb.link(e2r2.outputs[0], roti.inputs["Rotation"])
    nb.set(roti, "Local Space", False)
    nb.link(nb.node("GeometryNodeInputPosition").outputs[0], roti.inputs["Pivot Point"])
    join = nb.node("GeometryNodeJoinGeometry")
    nb.link(roti.outputs[0], join.inputs[0])
    nb.link(gi.outputs["Geometry"], join.inputs[0])
    nb.link(join.outputs[0], go.inputs[0])
    return ng


def build_grass():
    build_grass_protos()
    ng = grass_node_group()
    terr = STATE["terrain"]
    mod = terr.modifiers.new("Grass", "NODES")
    mod.node_group = ng
    gn_set(mod, "Density", GRASS_DENSITY)
    drive_from_wind(terr, gn_path(mod, "Wind"), 1.0)
    STATE["grass_mod"] = mod
    est = STATE.get("grass_estimate", 0.0)
    protos = STATE["grass_col"].all_objects
    verts = sum(len(o.data.vertices) for o in protos)
    log(f"grass: {len(protos)} instanced clump prototypes ({verts} verts total), ~{est / 1e3:.0f}k instances "
        f"(~{est * 160 / 1e6:.0f} MB of instance data; geometry stored once)")


def build_planted_row():
    """Twelve already planted saplings with soil mounds, stakes and ties."""
    M = STATE["mat"]
    col = new_collection("PlantedRow")
    rng = random.Random(SEED + 31)
    out = []
    for i in range(1, N_PLANTED + 1):
        s = sapling_s(i)
        x, y = row_point(s)
        z = soil_h(x, y)
        h = rng.uniform(0.55, 0.75)
        sap = make_sapling(f"Sapling_{i:02d}", SEED + 200 + i, height=h, rootball=False, col=col)
        sap.location = (x, y, z + 0.018)
        sap.rotation_euler = (0, 0, rng.uniform(0, 6.28))
        add_sway(sap, h)
        # mound
        g = Geo(f"Mound_{i:02d}")
        tmp = bmesh.new()
        bmesh.ops.create_circle(tmp, cap_ends=True, segments=40, radius=0.19)
        bmesh.ops.subdivide_edges(tmp, edges=list(tmp.edges), cuts=3, use_grid_fill=True)
        bmesh.ops.triangulate(tmp, faces=list(tmp.faces))
        bmesh.ops.subdivide_edges(tmp, edges=list(tmp.edges), cuts=2, use_grid_fill=False)
        for v in tmp.verts:
            r = v.co.length / 0.19
            bowl = max(0.0, 1 - r * r) ** 1.5
            v.co.z = 0.032 * bowl + 0.004 * noise.noise(v.co * 70 + Vector((i, 0, 0))) * bowl - 0.006 * r
        g.add_bm(tmp, M["clump"], Matrix.Translation((x, y, z)))
        g.to_object(col=col, bevel=0.0, weighted=False)
        # stake (pointed post) and a rubber tie
        hd = PATH.heading(s)
        sx_, sy_ = x - math.sin(hd) * 0.08, y + math.cos(hd) * 0.08
        g = Geo(f"Stake_{i:02d}")
        g.box(Vector((0, 0, 0.32)), (0.025, 0.025, 0.94), M["stake"], radius=0.002)
        g.frustum(-0.15, -0.21, (0.025, 0.025), (0.004, 0.004), M["stake"])
        stake = g.to_object(origin=(0, 0, 0), col=col, bevel=0.0006)
        stake.location = (sx_, sy_, soil_h(sx_, sy_))
        stake.rotation_euler = (rng.uniform(-0.035, 0.035), rng.uniform(-0.035, 0.035), hd)
        g = Geo(f"Tie_{i:02d}")
        g.torus(Vector((0, 0, 0)), 0.045, 0.0028, M["tie"], segs=28, rsegs=6)
        tie = g.to_object(col=col, bevel=0.0, weighted=False)
        tie.location = ((x + sx_) / 2, (y + sy_) / 2, z + 0.13)
        tie.rotation_euler = (0, 0, hd + math.pi / 2)
        tie.scale = (1.0, 0.38, 1.0)
        out.append(sap)
    STATE["planted"] = out
    log(f"planted row: {len(out)} saplings")


def foliage_clump_bm(rng, radius):
    """Irregular leafy clump: an icosphere pushed in and out by two octaves of
    noise so the silhouette breaks up like foliage seen from a distance."""
    tmp = bmesh.new()
    bmesh.ops.create_icosphere(tmp, subdivisions=2, radius=radius)
    o = Vector((rng.random() * 80, rng.random() * 80, rng.random() * 80))
    for v in tmp.verts:
        p = v.co / radius
        d = 0.42 * noise.noise(p * 1.7 + o) + 0.22 * noise.noise(p * 4.3 + o * 1.3)
        v.co *= 1.0 + d
        v.co.z *= 0.8
    return tmp


def build_trees():
    """Distant trees whose canopies break the low sun into light shafts."""
    M = STATE["mat"]
    col = new_collection("DistantTrees")
    rng = random.Random(SEED + 41)
    protos = []
    for k in range(6):
        g = Geo(f"TreeProto_{k}")
        H = rng.uniform(11.0, 16.0)
        trunk_h = H * rng.uniform(0.18, 0.26)
        g.tube([Vector((0, 0, -0.5)), Vector((0.15, 0.05, trunk_h)), Vector((0.05, -0.1, H * 0.8))], 0.35,
               M["treebark"], segs=10, radii=[0.38, 0.24, 0.1])
        crown_c = Vector((0, 0, trunk_h + (H - trunk_h) * 0.5))
        crown_r = Vector((rng.uniform(3.4, 4.8), rng.uniform(3.4, 4.8), (H - trunk_h) * 0.5))
        for b in range(rng.randint(150, 190)):
            while True:                          # leafy clumps biased to the crown surface
                q = Vector((rng.uniform(-1, 1), rng.uniform(-1, 1), rng.uniform(-1, 1)))
                if 0.45 <= q.length <= 1.0:
                    break
            c = crown_c + Vector((q.x * crown_r.x, q.y * crown_r.y, q.z * crown_r.z))
            rad = rng.uniform(0.32, 0.72)
            tmp = foliage_clump_bm(rng, rad)
            g.add_bm(tmp, M["treeleaf"], Matrix.Translation(c))
        for b in range(4):
            a = rng.uniform(0, 2 * math.pi)
            p0 = Vector((0, 0, trunk_h * rng.uniform(0.8, 1.0)))
            p1 = p0 + Vector((math.cos(a) * crown_r.x * 0.7, math.sin(a) * crown_r.y * 0.7, crown_r.z * 0.6))
            g.tube([p0, p0.lerp(p1, 0.5) + Vector((0, 0, 0.3)), p1], 0.1, M["treebark"], segs=6,
                   radii=[0.12, 0.08, 0.04])
        protos.append(g.to_object(col=col, bevel=0.0, weighted=False))
    for p in protos:
        p.hide_render = True
        p.hide_viewport = True
    cxy = Vector((-5.0, 2.0))
    placements = []
    for _ in range(22):                                 # tree line right of the sun
        placements.append((math.radians(rng.uniform(150, 186)), rng.uniform(75, 150)))
    for _ in range(12):                                 # copse left of the sun
        placements.append((math.radians(rng.uniform(86, 114)), rng.uniform(70, 130)))
    for _ in range(12):
        placements.append((math.radians(rng.uniform(195, 285)), rng.uniform(80, 170)))
    for j, (a, d) in enumerate(placements):
        x, y = cxy.x + d * math.cos(a), cxy.y + d * math.sin(a)
        ob = bpy.data.objects.new(f"Tree_{j:02d}", protos[j % len(protos)].data)
        ob.location = (x, y, terrain_h(x, y) - 0.2)
        ob.rotation_euler = (0, 0, rng.uniform(0, 6.28))
        sc = rng.uniform(0.85, 1.35)
        ob.scale = (sc, sc, sc * rng.uniform(0.9, 1.15))
        link(ob, col)
    log(f"{len(placements)} distant trees ({len(protos)} shared meshes)")


def build_dust():
    """Floating dust motes drifting through the sun (instanced, animated)."""
    col = STATE["env_col"]
    sx, sy = PATH.point(S_STOP)
    gz = terrain_h(sx, sy)
    me = bpy.data.meshes.new("DustField")
    me.from_pydata([(0, 0, 0)], [], [])
    ob = bpy.data.objects.new("DustField", me)
    link(ob, col)
    ng = bpy.data.node_groups.new("DustMotes", "GeometryNodeTree")
    it = ng.interface
    it.new_socket("Geometry", in_out="INPUT", socket_type="NodeSocketGeometry")
    it.new_socket("Geometry", in_out="OUTPUT", socket_type="NodeSocketGeometry")
    nb = NB(ng)
    go = nb.node("NodeGroupOutput")
    nb.node("NodeGroupInput")
    lo = Vector((sx - 8.0, sy - 5.5, gz - 0.2))
    hi = Vector((sx + 5.0, sy + 5.5, gz + 2.8))
    count = 9000
    pts = nb.node("GeometryNodePoints")
    nb.set(pts, "Count", count)
    nb.link(rand_value(nb, "FLOAT_VECTOR", tuple(lo), tuple(hi), SEED % 61), sock(pts, "Position"))
    pos = nb.node("GeometryNodeInputPosition").outputs[0]
    tsec = sock(nb.node("GeometryNodeInputSceneTime"), "Seconds", True)
    n = nb.noise(nb.vmath("SCALE", pos, scale=0.5), scale=1.0, detail=1.0, dims="4D",
                 w=nb.math("MULTIPLY", tsec, 0.06))
    wob = nb.vmath("SCALE", nb.vmath("SUBTRACT", sock(n, "Color", True), (0.5, 0.5, 0.5)), scale=0.7)
    drift = nb.vmath("SCALE", (0.045, -0.03, 0.012), scale=tsec)
    newp = nb.vmath("ADD", nb.vmath("ADD", pos, wob), drift)
    wrap = nb.node("ShaderNodeVectorMath", operation="WRAP")
    nb.link(newp, wrap.inputs[0])
    wrap.inputs[1].default_value = tuple(hi)
    wrap.inputs[2].default_value = tuple(lo)
    sp = nb.node("GeometryNodeSetPosition")
    nb.link(pts.outputs[0], sp.inputs["Geometry"])
    nb.link(sock(wrap, "Vector", True), sp.inputs["Position"])
    ico = nb.node("GeometryNodeMeshIcoSphere")
    nb.set(ico, "Radius", 0.00075)
    nb.set(ico, "Subdivisions", 1)
    sm = nb.node("GeometryNodeSetMaterial")
    nb.link(sock(ico, "Mesh", True), sm.inputs["Geometry"])
    sm.inputs["Material"].default_value = STATE["mat"]["dust"]
    inst = nb.node("GeometryNodeInstanceOnPoints")
    nb.link(sp.outputs[0], inst.inputs["Points"])
    nb.link(sm.outputs[0], inst.inputs["Instance"])
    nb.link(rand_value(nb, "FLOAT", 0.6, 2.0, SEED % 59), inst.inputs["Scale"])
    nb.link(inst.outputs[0], go.inputs[0])
    mod = ob.modifiers.new("Dust", "NODES")
    mod.node_group = ng
    STATE["dust"] = ob
    log(f"dust: {count} instanced motes")


# =============================================================================
#  SCENE SAMPLING  (reads the evaluated animation frame by frame)
# =============================================================================
HEAVY_MODIFIER_OBJECTS = ("Terrain", "SoilNear", "SoilFarA", "SoilFarB", "DustField")


def sample_scene(frames, bones=(), objects=()):
    """frame_set() through `frames`; return evaluated world matrices of rig
    bones and objects. Heavy geometry nodes are muted meanwhile."""
    scene = bpy.context.scene
    rig = STATE.get("rig")
    muted = []
    for name in HEAVY_MODIFIER_OBJECTS:
        ob = bpy.data.objects.get(name)
        if ob:
            for m in ob.modifiers:
                if m.type == "NODES" and m.show_viewport:
                    m.show_viewport = False
                    muted.append(m)
    out = {"bones": {b: [] for b in bones}, "objects": {o.name: [] for o in objects}, "frames": list(frames)}
    try:
        for f in frames:
            scene.frame_set(int(f))
            dg = bpy.context.evaluated_depsgraph_get()
            if rig is not None and bones:
                ev = rig.evaluated_get(dg)
                mw = ev.matrix_world
                for b in bones:
                    out["bones"][b].append(mw @ ev.pose.bones[b].matrix)
            for o in objects:
                out["objects"][o.name].append(o.evaluated_get(dg).matrix_world.copy())
    finally:
        for m in muted:
            m.show_viewport = True
        scene.frame_set(FRAME_START)
    return out


def finite_accel(positions, dt):
    p = np.array([tuple(v) for v in positions])
    a = np.zeros_like(p)
    a[1:-1] = (p[2:] - 2 * p[1:-1] + p[:-2]) / (dt * dt)
    a[0], a[-1] = a[1], a[-2]
    return p, a


def spring_response(accel, dt, freq, zeta, gain, sub=10, limit=None):
    """Damped 3D spring driven by -acceleration (lagging secondary motion)."""
    w = 2 * math.pi * freq
    x = np.zeros(3)
    v = np.zeros(3)
    out = np.zeros_like(accel)
    h = dt / sub
    for i in range(len(accel)):
        a_drive = -accel[i] * gain
        for _ in range(sub):
            acc = -w * w * x - 2 * zeta * w * v + a_drive
            v += acc * h
            x += v * h
        if limit is not None:
            n = np.linalg.norm(x)
            if n > limit:
                x *= limit / n
        out[i] = x
    return out


def bake_quat_track(ob, frames, mats, group="carry"):
    ob.rotation_mode = "QUATERNION"
    locs = [m.to_translation() for m in mats]
    quats = []
    prev = None
    for m in mats:
        q = m.to_quaternion()
        if prev is not None and prev.dot(q) < 0:
            q.negate()
        quats.append(q)
        prev = q
    for i in range(3):
        bake_values(ob, "location", i, frames, [l[i] for l in locs], group=group)
    for i in range(4):
        bake_values(ob, "rotation_quaternion", i, frames, [q[i] for q in quats], group=group)


def animate_secondary():
    """Sapling carry + wobble, rack sapling flex, cable jiggle, soil crumbs."""
    rig = STATE["rig"]
    frames = BAKE_FRAMES
    dt = 1.0 / FPS
    jig = STATE.get("cable_jiggles", [])
    bone_names = sorted({"body", "arm_tool"} | {b for (_e, b, _p) in jig})
    S = sample_scene(frames, bones=bone_names)
    STATE["samples1"] = S
    body_M = S["bones"]["body"]
    tool_M = S["bones"]["arm_tool"]
    body_rest = rig.data.bones["body"].matrix_local

    # ---- the sapling that gets planted ------------------------------------------
    sap = STATE["taken_sapling"]
    rest = sap.matrix_basis.copy()
    slot_local = body_rest.inverted() @ rest
    i_g = frames.index(int(round(T2F(TL["grab"]))))
    i_r = frames.index(int(round(T2F(TL["release"]))))
    grip_off = tool_M[i_g].inverted() @ (body_M[i_g] @ slot_local)
    grip_pts = [tool_M[i] @ Vector((GRIP_CENTER, 0, 0)) for i in range(len(frames))]
    _p, acc = finite_accel(grip_pts, dt)
    acc[:i_g] = 0.0
    tilt = spring_response(acc, dt, 3.4, 0.12, 9.0, limit=0.14)
    mats = []
    for i, f in enumerate(frames):
        if i < i_g:
            Mw = body_M[i] @ slot_local
        elif i < i_r:
            g = grip_pts[i]
            phi = Vector((tilt[i][0], tilt[i][1], 0.0))
            ang = phi.length
            Rt = Matrix.Identity(4)
            if ang > 1e-6:
                axis = Vector((-phi.y, phi.x, 0.0)).normalized()
                Rt = Matrix.Rotation(ang, 4, axis)
            Mw = Matrix.Translation(g) @ Rt @ Matrix.Translation(-g) @ tool_M[i] @ grip_off
        else:
            Mw = mats[i_r - 1].copy()
        mats.append(Mw)
    # settle upright in the hole: blend any residual tilt out before release
    hole = STATE["site"]["hole"]
    final = mats[i_r - 1]
    loc = final.to_translation()
    yaw_only = Euler((0, 0, final.to_euler().z)).to_matrix().to_4x4()
    upright = Matrix.Translation((hole.x, hole.y, loc.z)) @ yaw_only
    i_s = frames.index(int(round(T2F(TL["lower_end"]))))
    for i in range(i_s, len(frames)):
        k = smoothstep(i_s, i_r - 2, i) if i < i_r else 1.0
        q = mats[i].to_quaternion().slerp(upright.to_quaternion(), k)
        tr = mats[i].to_translation().lerp(upright.to_translation(), k)
        mats[i] = Matrix.Translation(tr) @ q.to_matrix().to_4x4()
    for i in range(i_r, len(frames)):
        mats[i] = mats[i_r - 1].copy()
    bake_quat_track(sap, frames, mats)
    STATE["planted_matrix"] = mats[-1]

    # ---- leaf/stem flex from accelerations (rack saplings, carried sapling) ------
    for ob in STATE["rack_saplings"]:
        mod = ob.modifiers.get("Sway")
        if mod is None:
            continue
        if ob == sap:
            pts = [m.to_translation() for m in mats]
            rots = [m.to_3x3() for m in mats]
        else:
            sl = body_rest.inverted() @ Matrix.Translation(Vector(ob.get("rest_loc", (0, 0, 0))))
            pts = [(body_M[i] @ sl).to_translation() for i in range(len(frames))]
            rots = [body_M[i].to_3x3() @ Euler(ob.get("rest_rot", (0, 0, 0))).to_matrix() for i in range(len(frames))]
        _p, a = finite_accel(pts, dt)
        a[:, 2] *= 0.3
        # damped spring (2.3 Hz): steady deflection = a / w^2, scaled for a slim stem
        bend = spring_response(a, dt, 2.3, 0.16, 0.35, limit=0.045)
        if ob == sap:
            bend[i_r + 30:] *= 0.0
        loc = [rots[i].transposed() @ Vector(bend[i]) for i in range(len(frames))]
        path = gn_path(mod, "Bend")
        for c in range(3):
            bake_values(ob, path, c, frames, [v[c] for v in loc], group="flex")

    # ---- cable jiggle ----------------------------------------------------------------
    for (em, bone, rest_p) in jig:
        brest_inv = rig.data.bones[bone].matrix_local.inverted()
        Ms = S["bones"][bone]
        deltas = [M @ brest_inv for M in Ms]
        pts = [D @ rest_p for D in deltas]
        _p, a = finite_accel(pts, dt)
        off = spring_response(a, dt, 3.2, 0.2, 0.45, limit=0.05)          # metres
        n = np.linalg.norm(off, axis=1, keepdims=True)
        off = np.where(n > 0.009, off * (0.009 / np.maximum(n, 1e-9)), off)
        keys = [rest_p + deltas[i].to_3x3().transposed() @ Vector(off[i]) for i in range(len(frames))]
        for c in range(3):
            bake_values(em, "location", c, frames, [k[c] for k in keys], group="jiggle")

    build_crumbs(tool_M, frames)
    log("secondary motion baked (sapling carry/wobble, flex, cable jiggle, crumbs)")


def build_crumbs(tool_M, frames):
    """Ballistic soil crumbs for dumping, placing, pushing and tamping."""
    M = STATE["mat"]
    plan = STATE["plan"]
    site = STATE["site"]
    col = new_collection("SoilCrumbs")
    rng = random.Random(SEED + 51)
    protos = []
    for k in range(4):
        g = Geo(f"CrumbProto_{k}")
        g.add_bm(make_rock_bm(rng, rng.uniform(0.003, 0.006), 0.7, subdiv=1), M["clump"])
        protos.append(g.to_object(col=col, bevel=0.0, weighted=False))
    for p in protos:
        p.hide_render = True
        p.hide_viewport = True

    def spade_tip(t):
        f = T2F(t)
        i = min(len(frames) - 1, max(0, int(round(f)) - frames[0]))
        return tool_M[i] @ Vector((SPADE_TIP[0] + 0.02, 0.0, SPADE_TIP[1] + 0.03))

    def spade_vel(t):
        return (spade_tip(t + 1 / FPS) - spade_tip(t - 1 / FPS)) * (FPS / 2.0)

    bursts = []

    def burst(t, count, origin_fn, vel_fn):
        bursts.append((t, count, origin_fn, vel_fn))

    def around(c, r):
        return lambda: c + Vector((rng.uniform(-r, r), rng.uniform(-r, r), rng.uniform(0, r)))

    for (t, n) in ((TL["dump1"] + 0.03, 26), (TL["dump2"] + 0.03, 26), (8.15, 7), (9.62, 7)):
        tip = spade_tip(t)
        v0 = spade_vel(t)
        burst(t, n, around(tip, 0.02),
              lambda v0=v0: v0 * 0.6 + Vector((rng.uniform(-0.25, 0.25), rng.uniform(-0.25, 0.25), rng.uniform(-0.1, 0.25))))
    hole = site["hole"]
    burst(TL["lower_end"] - 0.02, 9, around(hole + Vector((0, 0, 0.01)), 0.07),
          lambda: Vector((rng.uniform(-0.3, 0.3), rng.uniform(-0.3, 0.3), rng.uniform(0.15, 0.45))))
    push_foot = plan.foot_pos("FL", 15.25)
    push_dir = (hole - push_foot)
    push_dir.z = 0
    push_dir.normalize()
    burst(15.25, 24, around(push_foot - Vector((0, 0, FOOT_R - 0.008)), 0.03),
          lambda: push_dir * rng.uniform(0.25, 0.6) + Vector((rng.uniform(-0.25, 0.25), rng.uniform(-0.25, 0.25),
                                                              rng.uniform(0.15, 0.55))))
    for key, n in (("tamp1", 22), ("tamp2", 20)):
        t = TL[key]
        c = plan.foot_pos("FL", t)
        c.z -= FOOT_R - 0.006

        def org(c=c):
            a = rng.uniform(0, 2 * math.pi)
            return c + Vector((math.cos(a), math.sin(a), 0.0)) * rng.uniform(0.03, 0.045)

        def vel(c=c):
            a = rng.uniform(0, 2 * math.pi)
            sp = rng.uniform(0.35, 0.9)
            return Vector((math.cos(a) * sp, math.sin(a) * sp, rng.uniform(0.5, 1.2)))
        burst(t + 0.01, n, org, vel)

    impacts = []
    hdt = 1.0 / 240.0
    count = 0
    for (t0, n, ofn, vfn) in bursts:
        for _ in range(n):
            p = ofn()
            v = vfn()
            r = rng.uniform(0.6, 1.3)
            proto = protos[rng.randint(0, len(protos) - 1)]
            ob = bpy.data.objects.new(f"Crumb_{count:03d}", proto.data)
            link(ob, col)
            count += 1
            spin = Vector((rng.uniform(-25, 25), rng.uniform(-25, 25), rng.uniform(-25, 25)))
            rot = Vector((rng.uniform(0, 6.3), rng.uniform(0, 6.3), rng.uniform(0, 6.3)))
            t = t0
            samples = []
            rest = False
            bounces = 0
            f_next = math.ceil(T2F(t0))
            gz = dyn_ground(p.x, p.y, t)
            while t < t0 + 2.5 and F2T(f_next) <= DURATION + 0.2:
                if not rest:
                    v.z -= 9.81 * hdt
                    p += v * hdt
                    rot += spin * hdt
                    if abs(p.z - gz) < 0.08:
                        gz = dyn_ground(p.x, p.y, t)
                    rad = 0.004 * r
                    if p.z < gz + rad and v.z < 0:
                        if bounces == 0:
                            impacts.append((t, abs(v.z), p.copy()))
                        bounces += 1
                        p.z = gz + rad
                        v.z = -v.z * 0.22
                        v.x *= 0.45
                        v.y *= 0.45
                        spin *= 0.4
                        if v.length < 0.08 or bounces > 3:
                            rest = True
                t += hdt
                while F2T(f_next) <= t:
                    samples.append((f_next, p.copy(), rot.copy()))
                    f_next += 1
                if rest and len(samples) > 2 and samples[-1][0] > T2F(t0) + 3:
                    break
            if not samples:
                continue
            fs = [s[0] for s in samples]
            for c in range(3):
                bake_values(ob, "location", c, fs, [s[1][c] for s in samples], group="crumb")
                bake_values(ob, "rotation_euler", c, fs, [s[2][c] for s in samples], group="crumb")
            sk = [(F2T(FRAME_START - 2), 0.0, "const"), (F2T(fs[0]) - 0.01, 0.0, "const"),
                  (F2T(fs[0]), r, "const"), (DURATION + 1.0, r, "const")]
            for c in range(3):
                key_poses(ob, "scale", c, sk, group="crumb")
    STATE["crumb_impacts"] = sorted(impacts, key=lambda x: x[0])
    log(f"{count} soil crumbs, {len(impacts)} ground impacts")


# =============================================================================
#  LIGHTING  (golden hour: multiple-scattering sky, matched sun, rim, volume)
# =============================================================================
SKY_STRENGTH = 0.18
SUN_STRENGTH = 10.0
EXPOSURE = 0.25


def sun_vector():
    el, hd = SUN_ELEVATION, SUN_HEADING
    return Vector((math.cos(el) * math.cos(hd), math.cos(el) * math.sin(hd), math.sin(el)))


def build_lighting():
    scene = bpy.context.scene
    world = bpy.data.worlds.new("GoldenHour")
    scene.world = world
    if world.node_tree is None:
        world.use_nodes = True
    nb = NB(world.node_tree)
    out = nb.node("ShaderNodeOutputWorld")
    d = sun_vector()
    rot = math.atan2(d.x, d.y)              # Blender sky: 0 -> +Y, 90 deg -> +X

    def sky(disc):
        n = nb.node("ShaderNodeTexSky")
        stype = FEATURES.get("sky_type") or "MULTIPLE_SCATTERING"
        try:
            n.sky_type = stype
        except Exception:
            log(f"sky type {stype} rejected, keeping {n.sky_type}", "WARN")
        for prop, val in (("sun_disc", disc), ("sun_size", math.radians(0.545)), ("sun_intensity", 1.0),
                          ("sun_elevation", SUN_ELEVATION), ("sun_rotation", rot), ("altitude", 120.0),
                          ("air_density", 1.0), ("aerosol_density", 1.2), ("ozone_density", 1.0)):
            if hasattr(n, prop):
                try:
                    setattr(n, prop, val)
                except Exception:
                    pass
        return n
    sky_cam = sky(True)
    sky_light = sky(False)
    lp = nb.node("ShaderNodeLightPath")
    mixc = nb.mix(sock(lp, "Is Camera Ray", True), sock(sky_light, "Color", True), sock(sky_cam, "Color", True))
    bg = nb.node("ShaderNodeBackground")
    nb.link(mixc, bg.inputs["Color"])
    nb.set(bg, "Strength", SKY_STRENGTH)
    nb.link(bg.outputs[0], out.inputs["Surface"])
    STATE["sky_nodes"] = (sky_cam, sky_light)

    col = new_collection("Lighting")
    sun = bpy.data.lights.new("Sun", "SUN")
    sun.energy = SUN_STRENGTH
    sun.angle = math.radians(0.9)
    sun.color = (1.0, 0.56, 0.28)
    so = bpy.data.objects.new("Sun", sun)
    so.rotation_mode = "QUATERNION"
    so.rotation_quaternion = (-d).to_track_quat("-Z", "Y")
    link(so, col)

    rim = bpy.data.lights.new("RimLight", "AREA")
    rim.shape = "RECTANGLE"
    rim.size, rim.size_y = 1.4, 0.6
    rim.energy = 70.0
    rim.color = (1.0, 0.70, 0.42)
    ro = bpy.data.objects.new("RimLight", rim)
    link(ro, col)
    ro.visible_camera = False
    rig = STATE.get("rig")
    if rig is not None:
        ro.location = (-1.55, 0.95, 0.9)
        ro.parent = rig
        ro.parent_type = "BONE"
        ro.parent_bone = "root"
        bone = rig.data.bones["root"]
        ro.matrix_parent_inverse = (bone.matrix_local @ Matrix.Translation((0, bone.length, 0))).inverted()
        tt = ro.constraints.new("TRACK_TO")
        tt.target = rig
        tt.subtarget = "body"
        tt.track_axis = "TRACK_NEGATIVE_Z"
        tt.up_axis = "UP_Y"
    else:
        ro.location = (-1.5, 2.0, 1.4)

    # two homogeneous volumes: low-density god-ray air around the action and a
    # thinner, very large mist that fades the distant hills
    for name, mat, loc, scl in (("GodRayAir", STATE["mat"]["volume"], (-12.0, 2.0, 25.0), (320.0, 320.0, 60.0)),
                                ("DistantMist", STATE["mat"]["mist"], (-12.0, 2.0, 140.0), (3300.0, 3300.0, 300.0))):
        me = bpy.data.meshes.new(name)
        bm = bmesh.new()
        bmesh.ops.create_cube(bm, size=1.0)
        bm.to_mesh(me)
        bm.free()
        me.materials.append(mat)
        vo = bpy.data.objects.new(name, me)
        vo.location = loc
        vo.scale = scl
        vo.display_type = "BOUNDS"
        # haze is seen by camera (and shadow) rays only: bounce light ignores the
        # thin air, which looks the same and renders about 20 % faster
        vo.visible_diffuse = vo.visible_glossy = vo.visible_transmission = False
        link(vo, col)
    log(f"lighting: sun {math.degrees(SUN_ELEVATION):.0f} deg elevation, heading {math.degrees(SUN_HEADING):.0f} deg; "
        f"sky '{sky_cam.sky_type}'")


# =============================================================================
#  CAMERAS  (three shots switched by timeline markers, handheld noise)
# =============================================================================
def look_at_matrix(pos, target, roll=0.0):
    q = (target - pos).to_track_quat("-Z", "Y")
    if roll:
        q = q @ Quaternion((0, 0, 1), roll)
    return Matrix.Translation(pos) @ q.to_matrix().to_4x4()


def damp_track(values, dt, tau):
    """Critically-damped follow (camera operator lag)."""
    out = []
    x = Vector(values[0])
    v = Vector((0, 0, 0))
    w = 2.0 / max(1e-4, tau)
    for p in values:
        acc = (Vector(p) - x) * (w * w) - v * (2 * w)
        v += acc * dt
        x += v * dt
        out.append(x.copy())
    return out


def make_camera(name, lens, fstop, focus_obj, col):
    cam = bpy.data.cameras.new(name)
    cam.lens = lens
    cam.sensor_fit = "HORIZONTAL"
    cam.sensor_width = 36.0
    cam.clip_start = 0.02
    cam.clip_end = 5000.0
    cam.dof.use_dof = True
    cam.dof.aperture_fstop = fstop
    cam.dof.aperture_blades = 7
    cam.dof.focus_object = focus_obj
    ob = bpy.data.objects.new(name, cam)
    link(ob, col)
    return ob


def bake_camera(ob, frames, mats, noise_amt, seed):
    ob.rotation_mode = "XYZ"
    locs = [m.to_translation() for m in mats]
    eul = []
    prev = None
    for m in mats:
        e = m.to_euler("XYZ", prev) if prev is not None else m.to_euler("XYZ")
        eul.append(e)
        prev = e
    fcs = []
    for i in range(3):
        fcs.append(bake_values(ob, "location", i, frames, [l[i] for l in locs], group="camera"))
    for i in range(3):
        fcs.append(bake_values(ob, "rotation_euler", i, frames, [e[i] for e in eul], group="camera"))
    pos_amt, rot_amt = noise_amt
    for i, fc in enumerate(fcs):
        if i < 3:
            add_noise_modifier(fc, scale=22.0 + 3 * i, strength=pos_amt, phase=seed * 3.1 + i * 17.0, depth=1)
        else:
            add_noise_modifier(fc, scale=16.0 + 4 * i, strength=rot_amt, phase=seed * 5.3 + i * 11.0, depth=2)


def build_cameras():
    scene = bpy.context.scene
    plan = STATE["plan"]
    site = STATE["site"]
    col = new_collection("Cameras")
    frames = BAKE_FRAMES
    times = [F2T(f) for f in frames]
    dt = 1.0 / FPS
    S = STATE.get("samples1")
    rig = STATE.get("rig")

    def body_pos(i, t):
        if S is not None:
            return S["bones"]["body"][i].to_translation()
        x, y, _ = plan.root_xy_yaw(t)
        return Vector((x, y, plan.ground_ref(t)[0] + BODY_H))

    def tool_pos(i):
        if S is not None:
            return S["bones"]["arm_tool"][i] @ Vector((0.06, 0, -0.02))
        return site["hole"] + Vector((0, 0, 0.3))

    # ---- shot 1: low ground-level tracking, 35 mm --------------------------------
    f1 = bpy.data.objects.new("Cam1_Focus", None)
    link(f1, col)
    if rig is not None:
        f1.location = BW(0.1, 0.0, 0.0)
        parent_to_bone(f1, rig, "body")
    cam1 = make_camera("Cam1_Tracking", 35.0, 4.0, f1, col)
    ideal, tgt = [], []
    for i, t in enumerate(times):
        x, y, yaw = plan.root_xy_yaw(min(t, TL["stop"]))
        push = 0.35 * smoothstep(5.0, 7.0, t)
        fx, fy = rot2(2.15 - push, -0.92 + push * 0.3, yaw)
        cx, cy = x + fx, y + fy
        ideal.append(Vector((cx, cy, terrain_h(cx, cy) + 0.30)))
        tgt.append(body_pos(i, t) + Vector((0.0, 0.0, -0.06)))
    pos1 = damp_track(ideal, dt, 0.45)
    tgt1 = damp_track(tgt, dt, 0.18)
    bake_camera(cam1, frames, [look_at_matrix(p, q, roll=math.radians(-1.2)) for p, q in zip(pos1, tgt1)],
                (0.004, 0.0035), 1)

    # ---- shot 2: planting close-up, 50 mm f/2 -------------------------------------
    hole = site["hole"]
    yaw = site["yaw"]
    f2 = bpy.data.objects.new("Cam2_Focus", None)
    link(f2, col)
    cam2 = make_camera("Cam2_Closeup", 50.0, 2.0, f2, col)
    led_world = []
    for i, t in enumerate(times):
        led_world.append(body_pos(i, t) + Vector((0.46 * math.cos(yaw), 0.46 * math.sin(yaw), 0.09)))
    aim, focus, cpos = [], [], []
    for i, t in enumerate(times):
        dx, dy = rot2(1.55 + 0.10 * smoothstep(7.0, 20.0, t), -0.70, yaw)
        base = Vector((hole.x + dx, hole.y + dy, 0.0))
        base.z = terrain_h(base.x, base.y) + 0.31 - 0.02 * smoothstep(7.0, 12.0, t)
        cpos.append(base)
        grip = tool_pos(i)
        w_grip = smoothstep(10.2, 10.8, t) * (1 - smoothstep(13.2, 13.8, t))
        w_head = smoothstep(16.3, 16.9, t) * (1 - smoothstep(18.0, 18.6, t))
        a = hole.lerp(led_world[i], 0.50 + 0.12 * w_head) + Vector((0, 0, 0.0))
        a = a.lerp(grip, 0.45 * w_grip)
        aim.append(a)
        fp = hole + Vector((0, 0, 0.05))
        fp = fp.lerp(grip, w_grip)
        fp = fp.lerp(led_world[i], w_head)
        w_leaves = smoothstep(18.2, 18.6, t)
        fp = fp.lerp(hole + Vector((0, 0, 0.25)), w_leaves)
        focus.append(fp)
    aim = damp_track(aim, dt, 0.35)
    focus = damp_track(focus, dt, 0.2)
    cpos = damp_track(cpos, dt, 0.5)
    bake_camera(cam2, frames, [look_at_matrix(p, q, roll=math.radians(0.8)) for p, q in zip(cpos, aim)],
                (0.003, 0.0025), 2)
    for c in range(3):
        bake_values(f2, "location", c, frames, [p[c] for p in focus], group="focus")

    # ---- shot 3: slow crane pull-back revealing the row ---------------------------
    f3 = bpy.data.objects.new("Cam3_Focus", None)
    link(f3, col)
    cam3 = make_camera("Cam3_Crane", 30.0, 8.0, f3, col)
    x0, y0, yaw0 = plan.root_xy_yaw(TL["walk"])
    row_mid = Vector(row_point(sapling_s(9)) + (0.0,))
    row_mid.z = terrain_h(row_mid.x, row_mid.y) + 0.3
    p3, a3, fo3 = [], [], []
    for i, t in enumerate(times):
        k = smootherstep((t - 19.8) / 4.4)
        sx_, sy_ = rot2(lerp(1.6, 6.8, k), lerp(-1.1, -3.4, k), yaw0)
        cx, cy = x0 + sx_, y0 + sy_
        p3.append(Vector((cx, cy, terrain_h(cx, cy) + lerp(0.7, 2.9, k ** 1.1))))
        bp = body_pos(i, t)
        a3.append(bp.lerp(row_mid, 0.55 * smoothstep(0.05, 1.0, k)))
        fo3.append(bp)
    bake_camera(cam3, frames, [look_at_matrix(p, q) for p, q in zip(p3, a3)], (0.002, 0.0012), 3)
    for c in range(3):
        bake_values(f3, "location", c, frames, [p[c] for p in fo3], group="focus")

    # ---- markers switch the active camera ----------------------------------------
    scene.timeline_markers.clear()
    for name, t, cam in (("Shot1_Tracking", SHOT_TIMES[0], cam1), ("Shot2_Closeup", SHOT_TIMES[1], cam2),
                         ("Shot3_Crane", SHOT_TIMES[2], cam3)):
        m = scene.timeline_markers.new(name, frame=int(round(T2F(t))))
        m.camera = cam
    scene.camera = cam1
    STATE["cameras"] = (cam1, cam2, cam3)
    log("cameras: 35 mm tracking | 50 mm f/2 close-up | 30 mm crane; markers at frames "
        + ", ".join(str(int(round(T2F(t)))) for t in SHOT_TIMES))


def active_camera_at(frame):
    scene = bpy.context.scene
    cam = scene.camera
    best = -1e9
    for m in scene.timeline_markers:
        if m.camera is not None and m.frame <= frame and m.frame > best:
            best = m.frame
            cam = m.camera
    return cam


# =============================================================================
#  BIRDS  (flapping silhouettes crossing the light beams in the background)
# =============================================================================
def make_bird(name, col):
    M = STATE["mat"]
    g = Geo(name)
    g.sphere(Vector((0, 0, 0)), 0.05, M["bird"], scale=(1.9, 0.75, 0.7), segs=16, rings=8)
    g.sphere(Vector((0.1, 0, 0.012)), 0.026, M["bird"], segs=12, rings=6)
    g.frustum(-0.0, -0.06, (0.06, 0.012), (0.10, 0.004), M["bird"], M=Matrix.Translation((-0.09, 0, 0)) @
              Matrix.Rotation(math.pi / 2, 4, "Y"))
    body = g.to_object(col=col, bevel=0.0, weighted=False)
    wings = []
    for sy in (1.0, -1.0):
        w = Geo(f"{name}_Wing{'L' if sy > 0 else 'R'}")
        bm = bmesh.new()
        prof = [(0.0, 0.05, -0.03), (0.1, 0.055, -0.04), (0.2, 0.04, -0.05), (0.28, 0.0, -0.05)]
        vs = []
        for (s, ch, back) in prof:
            vs.append((bm.verts.new((0.02 + ch * 0.4, sy * s, 0.0)), bm.verts.new((0.02 + back - ch * 0.2, sy * s, 0.0))))
        for k in range(len(vs) - 1):
            a, b = vs[k], vs[k + 1]
            bm.faces.new((a[0], a[1], b[1], b[0]))
        w.add_bm(bm, M["bird"])
        wo = w.to_object(col=col, bevel=0.0, weighted=False)
        sol = wo.modifiers.new("Thickness", "SOLIDIFY")
        sol.thickness = 0.004
        wo.parent = body
        wings.append((wo, sy))
    return body, wings


def build_birds():
    """Two birds: one crosses shot 1, one crosses the crane shot."""
    cams = STATE.get("cameras")
    if not cams:
        return
    col = new_collection("Birds")
    frames = BAKE_FRAMES
    times = [F2T(f) for f in frames]
    plan = [(cams[0], 0.4, 7.4, 30.0, 1), (cams[2], 19.6, 24.2, 38.0, -1)]
    for b, (cam, t0, t1, dist, dirn) in enumerate(plan):
        body, wings = make_bird(f"Bird_{b}", col)
        # build a path in front of the camera at the shot midpoint
        fc = [find_fcurve(cam, "location", i) for i in range(3)]
        fr = [find_fcurve(cam, "rotation_euler", i) for i in range(3)]
        tm = (t0 + t1) / 2
        cpos = Vector([c.evaluate(T2F(tm)) for c in fc])
        crot = Euler([c.evaluate(T2F(tm)) for c in fr], "XYZ").to_matrix()
        fwd = crot @ Vector((0, 0, -1))
        right = crot @ Vector((1, 0, 0))
        fwd.z = 0.0
        fwd.normalize()
        right.z = 0.0
        right.normalize()
        center = cpos + fwd * dist
        center.z = terrain_h(center.x, center.y) + (7.5 if b == 0 else 9.0)
        locs, rots, wing_ang = [], [], []
        for t in times:
            k = clamp((t - t0) / (t1 - t0))
            lateral = (k - 0.5) * dist * 1.5 * dirn
            p = center + right * lateral + Vector((0, 0, 1.2 * math.sin(k * 3.0) + 0.4 * math.sin(k * 9.0)))
            p += fwd * (4.0 * math.sin(k * 2.2))
            locs.append(p)
            flap = (k < 0.4) or (0.62 < k < 0.85)
            wing_ang.append(math.radians(38) * math.sin(2 * math.pi * 4.6 * t) if flap else math.radians(6) +
                            math.radians(3) * math.sin(2 * math.pi * 0.8 * t))
        for i in range(len(locs)):
            a = locs[max(0, i - 1)]
            c = locs[min(len(locs) - 1, i + 1)]
            d = c - a
            yaw = math.atan2(d.y, d.x) if d.length > 1e-6 else 0.0
            pitch = -math.atan2(d.z, max(1e-6, math.hypot(d.x, d.y))) * 0.6
            rots.append((0.0, pitch, yaw))
        for i in range(1, len(rots)):                       # unwrap the heading
            r = rots[i]
            rots[i] = (r[0], r[1], rots[i - 1][2] + wrap_angle(r[2] - rots[i - 1][2]))
        for c in range(3):
            bake_values(body, "location", c, frames, [l[c] for l in locs], group="bird")
            bake_values(body, "rotation_euler", c, frames, [r[c] for r in rots], group="bird")
        for wo, sy in wings:
            bake_values(wo, "rotation_euler", 0, frames, [sy * a for a in wing_ang], group="flap")
    log("2 birds animated across the background light beams")


# =============================================================================
#  SOUND  (everything synthesised with numpy; 48 kHz / 24-bit stereo WAV)
# =============================================================================
SR = AUDIO_RATE
NS = int(round(DURATION * SR))


def _t_axis():
    return np.arange(NS) / SR


def frame_curve_to_audio(values, frames):
    """Per-frame values -> per-sample array (frame f sits at time F2T(f))."""
    ft = np.array([F2T(f) for f in frames])
    return np.interp(_t_axis(), ft, np.asarray(values, dtype=np.float64))


def spectral_shape(x, fn):
    """Filter a signal (1D or Nx2) by multiplying its spectrum with fn(freqs)."""
    n = x.shape[0]
    nfft = 1 << int(math.ceil(math.log2(max(16, n))))
    X = np.fft.rfft(x, n=nfft, axis=0)
    f = np.fft.rfftfreq(nfft, 1.0 / SR)
    H = fn(f)
    if X.ndim == 2:
        H = H[:, None]
    return np.fft.irfft(X * H, n=nfft, axis=0)[:n]


def bandpass(lo, hi, order=2):
    def fn(f):
        f = np.maximum(f, 1e-3)
        h = np.ones_like(f)
        if lo:
            h /= np.sqrt(1.0 + (lo / f) ** (2 * order))
        if hi:
            h /= np.sqrt(1.0 + (f / hi) ** (2 * order))
        return h
    return fn


def pink(rng, n, ch=1):
    w = rng.standard_normal((n, ch)) if ch > 1 else rng.standard_normal(n)
    return spectral_shape(w, lambda f: 1.0 / np.sqrt(np.maximum(f, 20.0) / 20.0))


def fade_edges(sig, fin=0.003, fout=0.004):
    """Short raised-cosine fades so no sound starts or stops with a click."""
    n = sig.shape[0]
    a = min(n // 2, max(1, int(fin * SR)))
    b = min(n // 2, max(1, int(fout * SR)))
    w = np.ones(n)
    w[:a] = 0.5 - 0.5 * np.cos(np.linspace(0, math.pi, a))
    w[n - b:] = 0.5 + 0.5 * np.cos(np.linspace(0, math.pi, b))
    return sig * (w[:, None] if sig.ndim == 2 else w)


def exp_env(n, tau, attack=0.002):
    t = np.arange(n) / SR
    env = np.exp(-t / tau)
    a = max(1, int(attack * SR))
    env[:a] *= np.linspace(0, 1, a)
    return env


class Spatializer:
    """Gains of a world-space source relative to the ACTIVE camera, per frame:
    constant-power pan, distance attenuation, reverb send (far = wetter)."""

    def __init__(self, frames, cam_mats):
        self.frames = frames
        self.inv = [m.inverted() for m in cam_mats]

    def gains(self, i, p):
        q = self.inv[i] @ Vector(p)
        d = max(0.05, q.length)
        az = math.atan2(q.x, -q.z)
        pan = max(-1.0, min(1.0, math.sin(az) * 0.9))
        gl = math.cos((pan + 1) * math.pi / 4)
        gr = math.sin((pan + 1) * math.pi / 4)
        ref = 1.2
        gd = (ref / max(d, ref)) ** 0.9
        send = 0.16 + 0.55 * (1.0 - gd)
        return gl * gd, gr * gd, send, d

    def index(self, t):
        f = int(round(T2F(t)))
        return max(0, min(len(self.frames) - 1, f - self.frames[0]))


class Mixer:
    def __init__(self, stems=("ambience", "robot", "music")):
        self.dry = {k: np.zeros((NS, 2)) for k in stems}
        self.send = {k: np.zeros((NS, 2)) for k in stems}

    def add(self, stem, sig, t0, gl=1.0, gr=1.0, send=0.15):
        """Mix a (faded) mono or stereo signal starting at time t0."""
        sig = fade_edges(np.asarray(sig, dtype=np.float64))
        if sig.ndim == 1:
            sig = np.stack([sig * gl, sig * gr], axis=1)
        else:
            sig = sig * np.array([gl, gr])
        i0 = int(round(t0 * SR))
        j0 = max(0, -i0)
        i0 = max(0, i0)
        n = min(sig.shape[0] - j0, NS - i0)
        if n <= 0:
            return
        self.dry[stem][i0:i0 + n] += sig[j0:j0 + n]
        self.send[stem][i0:i0 + n] += sig[j0:j0 + n] * send

    def add_spatial(self, stem, sig, t0, pos, sp, gain=1.0, dist_lp=True):
        i = sp.index(t0)
        gl, gr, send, d = sp.gains(i, pos)
        if dist_lp and d > 4.0 and sig.ndim == 1 and len(sig) > 64:
            fc = max(2500.0, 16000.0 / (1.0 + (d - 4.0) / 6.0))
            sig = spectral_shape(sig, bandpass(None, fc, 1))
        self.add(stem, sig * gain, t0, gl, gr, send)


# ---- analysis: read the animation --------------------------------------------
JOINTS = []     # (name, parent_bone, child_bone, base_hz, hz_per_rad_s, level)


def _joint_table():
    J = []
    for leg in LEGS:
        J.append((f"abd_{leg}", "body", f"hip_{leg}", 210.0, 180.0, 0.5))
        J.append((f"hip_{leg}", f"hip_{leg}", f"thigh_{leg}", 170.0, 150.0, 0.8))
        J.append((f"knee_{leg}", f"thigh_{leg}", f"shin_{leg}", 230.0, 160.0, 0.75))
    J += [("arm_yaw", "body", "arm_base", 260.0, 210.0, 0.9), ("shoulder", "arm_base", "arm_upper", 220.0, 190.0, 1.0),
          ("elbow", "arm_upper", "arm_fore", 300.0, 220.0, 0.9), ("wrist", "arm_fore", "arm_tool", 420.0, 260.0, 0.7),
          ("head_yaw", "body", "head_yaw", 520.0, 300.0, 0.55), ("head_pitch", "head_yaw", "head_pitch", 600.0, 300.0, 0.5)]
    return J


def analyze_animation():
    """Sample the evaluated scene: joint speeds, joint positions, foot heights
    (from the IK F-curves), camera matrices of the active camera per frame."""
    rig = STATE["rig"]
    frames = BAKE_FRAMES
    joints = _joint_table()
    bones = sorted({j[1] for j in joints} | {j[2] for j in joints} | {"finger_L", "arm_tool"})
    cams = STATE.get("cameras") or ()
    S = sample_scene(frames, bones=bones, objects=cams)
    act = [active_camera_at(f) for f in frames]
    cam_mats = []
    for i, f in enumerate(frames):
        c = act[i]
        cam_mats.append(S["objects"][c.name][i] if c is not None and c.name in S["objects"] else Matrix.Identity(4))
    A = {"frames": frames, "joints": {}, "cam": cam_mats, "bones": S["bones"]}
    for (name, pa, ch, f0, k, lvl) in joints:
        rel = [S["bones"][pa][i].inverted() @ S["bones"][ch][i] for i in range(len(frames))]
        speed = [0.0]
        for i in range(1, len(frames)):
            q0 = rel[i - 1].to_quaternion()
            q1 = rel[i].to_quaternion()
            speed.append(q0.rotation_difference(q1).angle * FPS)
        speed = np.array(speed)
        speed = np.convolve(speed, [0.25, 0.5, 0.25], mode="same")
        pos = [S["bones"][ch][i].to_translation() for i in range(len(frames))]
        A["joints"][name] = (speed, pos, f0, k, lvl)
    # gripper fingers (linear)
    fin = [(S["bones"]["arm_tool"][i].inverted() @ S["bones"]["finger_L"][i]).to_translation().y for i in range(len(frames))]
    A["finger_speed"] = np.abs(np.gradient(np.array(fin))) * FPS
    A["finger_pos"] = [S["bones"]["arm_tool"][i].to_translation() for i in range(len(frames))]
    A["footsteps"], A["tamps"] = detect_footfalls(rig)
    # LED turning green and wind strength, read from their F-curves
    led = STATE.get("led")
    A["green_t"] = None
    if led is not None:
        prev = 0.0
        for f10 in range(FRAME_START * 10, FRAME_END * 10):
            f = f10 / 10.0
            g = eval_fcurve(led, '["led_green"]', 0, f)
            if prev < 0.5 <= g:
                A["green_t"] = F2T(f)
                break
            prev = g
    wind = STATE.get("wind")
    A["wind"] = np.array([eval_fcurve(wind, '["strength"]', 0, f, 0.3) if wind else 0.3 for f in frames])
    STATE["analysis"] = A
    log(f"analysis: {len(A['footsteps'])} footsteps at frames "
        f"{', '.join(str(int(round(T2F(t)))) for (t, _l, _v, _p) in A['footsteps'][:12])}"
        f"{' ...' if len(A['footsteps']) > 12 else ''}; tamps at "
        f"{', '.join(f'{t:.2f}s' for (t, _v, _p) in A['tamps'])}; green LED at {A['green_t']}")
    return A


def detect_footfalls(rig):
    """Touchdowns read from the foot IK F-curves (sub-frame accuracy)."""
    steps, tamps = [], []
    sub = 8
    for leg in LEGS:
        rest = rig.data.bones[f"foot_ik_{leg}"].head_local
        path = f'pose.bones["foot_ik_{leg}"].location'
        fcs = [find_fcurve(rig, path, i) for i in range(3)]
        if not all(fcs):
            continue
        prev_h = None
        prev_z = None
        hist = []
        for k in range(FRAME_START * sub, FRAME_END * sub + 1):
            f = k / sub
            x, y, z = (rest[i] + fcs[i].evaluate(f) for i in range(3))
            ground = surface_h(x, y) - FOOT_SINK + FOOT_R
            h = z - ground
            vz = 0.0 if prev_z is None else (z - prev_z) * FPS * sub
            hist.append((f, z, vz))
            if prev_h is not None and prev_h > 0.0015 >= h and vz < -0.02:
                t = F2T(f)
                v_imp = max(abs(v) for (_f, _z, v) in hist[-sub:])
                steps.append((t, leg, v_imp, Vector((x, y, z - FOOT_R))))
            prev_h, prev_z = h, z
        if leg == "FL":
            # tamps: sharp local minima of the scripted foot move
            zs = [(f, z, vz) for (f, z, vz) in hist if 15.45 <= F2T(f) <= 16.4]
            for j in range(1, len(zs) - 1):
                if zs[j][2] <= 0 <= zs[j + 1][2] and zs[j - 1][2] < -0.25:
                    f = zs[j][0]
                    x, y = (rest[i] + fcs[i].evaluate(f) for i in range(2))
                    tamps.append((F2T(f), abs(zs[j - 1][2]), Vector((x, y, zs[j][1] - FOOT_R))))
    steps.sort(key=lambda s: s[0])
    return steps, tamps


# ---- synthesis building blocks -------------------------------------------------
def sum_sigs(*sigs):
    """Add mono signals of different lengths (zero padded)."""
    n = max(len(x) for x in sigs)
    out = np.zeros(n)
    for x in sigs:
        out[:len(x)] += x
    return out


def syn_thump(rng, f0=70.0, f1=42.0, dur=0.16, tau=0.05, knock=0.35):
    """Low thump (falling sine) + mid 'knock', softly saturated to tame the crest."""
    n = int(dur * SR)
    t = np.arange(n) / SR
    f = f1 + (f0 - f1) * np.exp(-t / 0.03)
    ph = 2 * math.pi * np.cumsum(f) / SR
    body = np.sin(ph) * exp_env(n, tau, 0.001)
    fk = 165.0 * rng.uniform(0.9, 1.1)
    kn = (np.sin(2 * math.pi * fk * t) + 0.5 * np.sin(2 * math.pi * fk * 2.3 * t)) * exp_env(n, 0.02, 0.0005)
    x = 0.75 * body + knock * 1.6 * kn
    return np.tanh(1.6 * x) / 1.6


def syn_grit(rng, dur=0.08, lo=1500.0, hi=7500.0, grains=30, tau=0.03):
    n = int(dur * SR)
    out = np.zeros(n)
    for _ in range(grains):
        i = int(min(n - 1, rng.exponential(tau) * SR))
        g = rng.uniform(0.2, 1.0) * math.exp(-i / SR / tau)
        L = rng.integers(20, 90)
        click = rng.standard_normal(L) * np.hanning(L) * g
        out[i:i + L] += click[:max(0, min(L, n - i))]
    out = spectral_shape(out, bandpass(lo, hi, 2))
    pk = np.abs(out).max() + 1e-9
    return np.tanh(2.0 * out / pk) * pk / 2.0          # soft-saturate: fewer spiky peaks


def syn_noise_burst(rng, dur, lo, hi, tau=None, attack=0.004, rough=0.0):
    n = int(dur * SR)
    x = spectral_shape(rng.standard_normal(n), bandpass(lo, hi, 2))
    env = exp_env(n, tau, attack) if tau else np.hanning(n)
    if rough > 0:
        am = spectral_shape(rng.standard_normal(n), bandpass(15.0, 90.0, 1))
        am = 1.0 + rough * am / (np.abs(am).max() + 1e-9)
        env = env * np.clip(am, 0.0, None)
    return x * env


def syn_bell(freq, dur=1.6, tau=0.5):
    n = int(dur * SR)
    t = np.arange(n) / SR
    partials = [(1.0, 1.0, 1.0), (2.0, 0.22, 0.55), (3.0, 0.06, 0.35), (4.2, 0.025, 0.25)]
    out = np.zeros(n)
    for ratio, amp, tr in partials:
        out += amp * np.sin(2 * math.pi * freq * ratio * t) * np.exp(-t / (tau * tr))
    a = int(0.004 * SR)
    out[:a] *= np.linspace(0, 1, a)
    return out


# ---- layers ----------------------------------------------------------------------
def layer_ambience(mx, A):
    rng = np.random.default_rng(SEED + 1001)
    t = _t_axis()
    wind = frame_curve_to_audio(A["wind"], A["frames"])
    gust = 0.62 + 0.16 * np.sin(2 * math.pi * 0.07 * t + 1.3) + 0.12 * np.sin(2 * math.pi * 0.17 * t + 0.4)
    lfo = spectral_shape(rng.standard_normal(NS), bandpass(None, 0.6, 1))
    gust += 0.22 * lfo / (np.abs(lfo).max() + 1e-9)
    amp = np.clip(gust, 0.15, None) * (0.55 + 0.45 * wind)
    base = pink(rng, NS, 2)
    dark = spectral_shape(base, bandpass(40.0, 700.0, 2))
    bright = spectral_shape(base, bandpass(250.0, 2600.0, 2))
    bmix = np.clip((wind - 0.3) / 0.7, 0.0, 1.0)[:, None]
    w = dark / (np.abs(dark).max() + 1e-9) * (1 - 0.35 * bmix) + bright / (np.abs(bright).max() + 1e-9) * 0.45 * bmix
    mx.add("ambience", w * amp[:, None] * 0.16, 0.0, send=0.05)
    # leaf rustle grows with the breeze (strongest while the leaves sway)
    rust = spectral_shape(rng.standard_normal((NS, 2)), bandpass(1800.0, 9000.0, 2))
    flutter = np.abs(spectral_shape(rng.standard_normal(NS), bandpass(4.0, 40.0, 1)))
    flutter /= flutter.max() + 1e-9
    rust *= (flutter * (0.15 + wind ** 1.6))[:, None]
    mx.add("ambience", rust / (np.abs(rust).max() + 1e-9) * 0.045, 0.0, send=0.08)
    # distant birdsong with natural pitch glides
    species = [(2600.0, 4200.0, 0.06, 0.16), (3400.0, 5600.0, 0.03, 0.08), (1900.0, 3000.0, 0.10, 0.28)]
    for si, (flo, fhi, dmin, dmax) in enumerate(species):
        tt = rng.uniform(0.3, 2.5)
        pan = rng.uniform(-0.8, 0.8)
        while tt < DURATION - 0.5:
            notes = rng.integers(3, 9)
            for _ in range(notes):
                d = rng.uniform(dmin, dmax)
                n = int(d * SR)
                tn = np.arange(n) / SR
                f_a = rng.uniform(flo, fhi)
                f_b = f_a * rng.choice([rng.uniform(0.55, 0.8), rng.uniform(1.2, 1.6), 1.0])
                shape = rng.choice([1.0, 2.0, 0.5])
                f = f_a + (f_b - f_a) * (tn / d) ** shape
                f *= 1.0 + 0.02 * np.sin(2 * math.pi * rng.uniform(25, 45) * tn)
                ph = 2 * math.pi * np.cumsum(f) / SR
                note = (np.sin(ph) + 0.12 * np.sin(2 * ph)) * np.sin(math.pi * tn / d) ** 1.5
                g = rng.uniform(0.010, 0.022) * (0.7 if si == 2 else 1.0)
                gl = math.cos((pan + 1) * math.pi / 4)
                gr = math.sin((pan + 1) * math.pi / 4)
                mx.add("ambience", spectral_shape(note, bandpass(1200.0, 7000.0, 1)) * g, tt, gl, gr, send=0.35)
                tt += d + rng.uniform(0.03, 0.12)
            tt += rng.uniform(1.6, 5.0)
            pan = float(np.clip(pan + rng.uniform(-0.3, 0.3), -0.9, 0.9))
    # quiet insects: cricket pulse trains + faint meadow buzz
    for ci, (fc, pan) in enumerate(((4450.0, -0.6), (4780.0, 0.5), (4100.0, 0.1))):
        tt = rng.uniform(0.0, 0.6)
        while tt < DURATION - 0.3:
            pulses = rng.integers(3, 6)
            n = int(0.012 * SR)
            tn = np.arange(n) / SR
            for p in range(pulses):
                tone = np.sin(2 * math.pi * fc * tn) * np.sin(math.pi * tn / 0.012) ** 2
                gl = math.cos((pan + 1) * math.pi / 4)
                gr = math.sin((pan + 1) * math.pi / 4)
                mx.add("ambience", tone * 0.0045 * (0.6 + 0.4 * ci % 2), tt + p * 0.028, gl, gr, send=0.2)
            tt += rng.uniform(0.45, 0.9)
    buzz = spectral_shape(rng.standard_normal((NS, 2)), bandpass(6500.0, 9500.0, 3))
    mx.add("ambience", buzz / (np.abs(buzz).max() + 1e-9) * 0.004, 0.0, send=0.1)


def layer_servos(mx, A, sp):
    """Servo whine whose pitch and level follow each joint's angular speed."""
    frames = A["frames"]
    rng = np.random.default_rng(SEED + 2002)
    for name, (speed, pos, f0, k, lvl) in A["joints"].items():
        if np.max(speed) < 0.05:
            continue
        w = frame_curve_to_audio(speed, frames)
        freq = f0 + k * w
        ph = 2 * math.pi * np.cumsum(freq) / SR
        sig = np.zeros(NS)
        for h, a in ((1, 1.0), (2, 0.45), (3, 0.3), (4, 0.18), (6, 0.08)):
            sig += a * np.sin(h * ph + h * 0.7)
        sig += 0.35 * np.sin(2.07 * ph + 1.1)
        hiss = spectral_shape(rng.standard_normal(NS), bandpass(2500.0, 9000.0, 2)) * 0.25
        amp = np.clip(w / 1.6, 0.0, 1.0) ** 1.3 * (0.6 + 0.4 * np.clip(w / 4.0, 0.0, 1.0))
        sig = (sig / 2.4 + hiss) * amp * 0.010 * lvl
        gl_f, gr_f, se_f = [], [], []
        for i in range(len(frames)):
            gl, gr, se, _d = sp.gains(i, pos[i])
            gl_f.append(gl)
            gr_f.append(gr)
            se_f.append(se)
        gl = frame_curve_to_audio(gl_f, frames)
        gr = frame_curve_to_audio(gr_f, frames)
        se = frame_curve_to_audio(se_f, frames)
        st = np.stack([sig * gl, sig * gr], axis=1)
        mx.dry["robot"] += st
        mx.send["robot"] += st * se[:, None]
    # gripper: small motor + click when the fingers stop
    fs = frame_curve_to_audio(A["finger_speed"], frames)
    ph = 2 * math.pi * np.cumsum(900.0 + 9000.0 * fs) / SR
    g = np.sin(ph) * np.clip(fs / 0.05, 0, 1) * 0.006
    mx.add("robot", g, 0.0, 0.7, 0.7, send=0.2)
    for tclick in (TL["grab"], TL["release"] + 0.1):
        i = sp.index(tclick)
        click = syn_grit(rng, 0.02, 2000.0, 9000.0, grains=4, tau=0.004) * 0.05
        mx.add_spatial("robot", click, tclick, A["finger_pos"][i], sp)


def layer_footsteps(mx, A, sp):
    rng = np.random.default_rng(SEED + 3003)
    for (t, leg, v, p) in A["footsteps"]:
        if t < 0 or t > DURATION:
            continue
        s = clamp(v / 0.6, 0.35, 1.5)
        thump = syn_thump(rng, 95 * rng.uniform(0.92, 1.08), 58, 0.18, 0.045, 0.4) * 0.22 * s
        grit = syn_grit(rng, 0.09, 1400.0, 7000.0, grains=int(22 + 18 * s), tau=0.028) * 0.35 * s
        squish = syn_noise_burst(rng, 0.07, 180.0, 900.0, tau=0.025) * 0.06 * s
        sig = sum_sigs(thump, grit, squish)
        mx.add_spatial("robot", sig * rng.uniform(0.85, 1.1), t - 0.004, p, sp)


def layer_planting(mx, A, sp):
    rng = np.random.default_rng(SEED + 4004)
    site = STATE.get("site", {})
    hole = site.get("hole", Vector((0, 0, 0)))
    pile = site.get("pile", hole)
    tool = [m @ Vector((SPADE_TIP[0], 0, SPADE_TIP[1])) for m in A["bones"]["arm_tool"]]

    def tool_at(t):
        return tool[sp.index(t)]
    # spade entering the soil: scrape + faint metallic ring, then crumbling scoop
    for (t_in, t_dig, t_scoop) in ((7.45, TL["dig1"], TL["scoop1"]), (8.95, TL["dig2"], TL["scoop2"])):
        d = max(0.15, t_dig - t_in + 0.08)
        scrape = syn_noise_burst(rng, d, 700.0, 5200.0, tau=None, rough=1.2) * 0.12
        n = len(scrape)
        tn = np.arange(n) / SR
        ring = sum(a * np.sin(2 * math.pi * f * tn) for f, a in ((1830.0, 1.0), (2710.0, 0.6), (4120.0, 0.35)))
        ring = ring * np.exp(-tn / 0.09) * 0.018
        mx.add_spatial("robot", sum_sigs(scrape, ring), t_in + 0.02, tool_at(t_in + 0.1), sp)
        crumble = sum_sigs(syn_grit(rng, 0.32, 250.0, 4000.0, grains=70, tau=0.12) * 0.32,
                           syn_noise_burst(rng, 0.3, 150.0, 1200.0, tau=0.1, rough=0.8) * 0.05)
        mx.add_spatial("robot", crumble, t_scoop - 0.05, hole, sp)
    for t_dump in (TL["dump1"], TL["dump2"]):
        pour = sum_sigs(syn_grit(rng, 0.45, 200.0, 3500.0, grains=90, tau=0.16) * 0.3,
                        syn_noise_burst(rng, 0.4, 120.0, 900.0, tau=0.15, rough=1.0) * 0.07)
        mx.add_spatial("robot", pour, t_dump + 0.01, pile, sp)
    # root ball reaches the bottom of the hole: soft thud + burlap rustle
    thud = sum_sigs(syn_thump(rng, 62.0, 40.0, 0.25, 0.07, 0.15) * 0.24,
                    syn_noise_burst(rng, 0.12, 900.0, 4200.0, tau=0.04) * 0.025)
    mx.add_spatial("robot", thud, TL["lower_end"], hole, sp)
    # foot pushes the soil back
    push = sum_sigs(syn_noise_burst(rng, TL["push"][1] - TL["push"][0] + 0.1, 300.0, 3200.0, tau=None,
                                    rough=1.4) * 0.11,
                    syn_grit(rng, 0.45, 300.0, 4000.0, grains=80, tau=0.2) * 0.22)
    mx.add_spatial("robot", push, TL["push"][0], pile.lerp(hole, 0.5), sp)
    # two tamping thuds (times read from the animation)
    tamps = A.get("tamps") or [(TL["tamp1"], 0.6, hole), (TL["tamp2"], 0.6, hole)]
    for (t, v, p) in tamps:
        s = clamp(v / 0.6, 0.6, 1.4)
        sig = sum_sigs(syn_thump(rng, 58.0, 36.0, 0.3, 0.085, 0.45) * 0.38 * s,
                       syn_grit(rng, 0.1, 600.0, 5000.0, grains=40, tau=0.03) * 0.3 * s)
        mx.add_spatial("robot", sig, t - 0.003, p, sp)
    # scattered crumbs (impacts from the crumb simulation)
    for (t, v, p) in STATE.get("crumb_impacts", []):
        if 0 <= t <= DURATION:
            tick = syn_grit(rng, 0.012, 2500.0, 9500.0, grains=3, tau=0.003) * min(0.06, 0.03 * v)
            mx.add_spatial("robot", tick, t, p, sp)


def layer_chime(mx, A, sp):
    """Soft, clean two-note chime when the LED turns green."""
    t0 = A.get("green_t") or TL["green"]
    i = sp.index(t0)
    head = A["bones"]["head_pitch"][i].to_translation() if "head_pitch" in A["bones"] else Vector((0, 0, 0))
    gl, gr, se, _d = sp.gains(i, head)
    norm = math.hypot(gl, gr) + 1e-9
    gl, gr = 0.55 + 0.45 * gl / norm, 0.55 + 0.45 * gr / norm     # keep the chime clear
    n1 = syn_bell(880.0, 1.6, 0.55)
    n2 = syn_bell(1318.5, 1.8, 0.6)
    mx.add("robot", n1 * 0.055, t0, gl, gr, send=0.3)
    mx.add("robot", n2 * 0.05, t0 + 0.17, gl, gr, send=0.3)


def layer_music(mx):
    """Warm, hopeful ambient pad of slow chords; swells in the final pull-back."""
    rng = np.random.default_rng(SEED + 5005)
    t = _t_axis()

    def hz(m):
        return 440.0 * 2 ** ((m - 69) / 12.0)
    chords = [(0.0, [50, 57, 61, 64, 66]),          # Dmaj9
              (5.5, [47, 54, 57, 62, 64]),          # Bm7(add11)
              (10.5, [43, 50, 54, 59, 62]),         # Gmaj7
              (15.0, [45, 52, 57, 59, 64]),         # Asus2
              (18.5, [45, 52, 57, 61, 64]),         # A
              (20.5, [50, 57, 62, 66, 69, 76])]     # D add9 (swell)
    out = np.zeros((NS, 2))
    for ci, (t0, notes) in enumerate(chords):
        t1 = chords[ci + 1][0] if ci + 1 < len(chords) else DURATION + 0.5
        env = np.clip((t - t0 + 0.4) / 2.2, 0, 1) * np.clip((t1 + 1.6 - t) / 2.2, 0, 1)
        env = np.sin(env * math.pi / 2) ** 2
        idx = np.nonzero(env > 1e-4)[0]
        if len(idx) == 0:
            continue
        tt = t[idx]
        for ni, m in enumerate(notes):
            f = hz(m)
            pan = ((ni / max(1, len(notes) - 1)) - 0.5) * 0.7
            for side, det in ((0, -1), (1, 1)):
                sig = np.zeros(len(idx))
                for v in (-4.0, 0.0, 4.0):
                    fd = f * 2 ** ((v + det * 2.5) / 1200.0)
                    vib = 1.0 + 0.0015 * np.sin(2 * math.pi * (0.2 + 0.05 * ni) * tt + v)
                    ph = 2 * math.pi * fd * tt * vib + rng.uniform(0, 6.28)
                    for h in range(1, 9):
                        if fd * h > 9000:
                            break
                        bright = 0.55 + 0.45 * math.sin(math.pi * min(1.0, ci / 5.0))
                        sig += np.sin(h * ph) / (h ** (1.9 - 0.3 * bright))
                g = (0.5 - pan) if side == 0 else (0.5 + pan)
                out[idx, side] += sig * env[idx] * g / (3.0 * len(notes))
    # final swell plus an airy octave shimmer
    swell = 1.0 + 1.9 * smoothstep_arr(t, 19.6, 23.2)
    shimmer = np.zeros(NS)
    for m in (74, 78, 81):
        shimmer += np.sin(2 * math.pi * hz(m) * t + rng.uniform(0, 6.28)) * (0.5 + 0.5 * np.sin(2 * math.pi * 0.31 * t + m))
    shimmer *= smoothstep_arr(t, 20.0, 22.5) * 0.06
    out = out * swell[:, None] + np.stack([shimmer, np.roll(shimmer, 900)], axis=1)
    out *= 0.11
    mx.add("music", out, 0.0, send=0.3)


def smoothstep_arr(t, a, b):
    x = np.clip((t - a) / (b - a), 0.0, 1.0)
    return x * x * (3 - 2 * x)


# ---- mixing, reverb, loudness ----------------------------------------------------
def outdoor_ir(rng):
    """Light outdoor reverb: ground reflection, sparse tree/hill echoes and a
    short, high-damped diffuse tail."""
    n = int(1.3 * SR)
    ir = np.zeros((n, 2))
    ir[int(0.004 * SR), :] = 0.5
    for _ in range(26):
        d = rng.uniform(0.02, 0.32)
        i = int(d * SR)
        ir[i, rng.integers(0, 2)] += rng.uniform(0.05, 0.25) * math.exp(-d / 0.18)
    tail = rng.standard_normal((n, 2))
    tt = np.arange(n) / SR
    lowt = spectral_shape(tail, bandpass(None, 1500.0, 1)) * np.exp(-6.9 * tt / 0.95)[:, None]
    hight = spectral_shape(tail, bandpass(1500.0, None, 1)) * np.exp(-6.9 * tt / 0.45)[:, None]
    ir += (lowt + hight) * 0.06 * np.clip(tt / 0.03, 0, 1)[:, None]
    ir /= math.sqrt(np.sum(ir ** 2) / 2.0)
    return ir


def convolve_fft(x, ir):
    n = x.shape[0] + ir.shape[0] - 1
    nfft = 1 << int(math.ceil(math.log2(n)))
    out = np.zeros((x.shape[0], 2))
    for c in range(2):
        y = np.fft.irfft(np.fft.rfft(x[:, c], nfft) * np.fft.rfft(ir[:, c], nfft), nfft)
        out[:, c] = y[:x.shape[0]]
    return out


def k_weight(x):
    """ITU-R BS.1770 K-weighting (48 kHz biquads) applied in the frequency domain."""
    b1, a1 = [1.53512485958697, -2.69169618940638, 1.19839281085285], [1.0, -1.69065929318241, 0.73248077421585]
    b2, a2 = [1.0, -2.0, 1.0], [1.0, -1.99004745483398, 0.99007225036621]

    def H(f):
        z = np.exp(-1j * 2 * math.pi * f / SR)
        h1 = (b1[0] + b1[1] * z + b1[2] * z * z) / (a1[0] + a1[1] * z + a1[2] * z * z)
        h2 = (b2[0] + b2[1] * z + b2[2] * z * z) / (a2[0] + a2[1] * z + a2[2] * z * z)
        return h1 * h2
    n = x.shape[0]
    nfft = 1 << int(math.ceil(math.log2(n + SR)))
    X = np.fft.rfft(x, n=nfft, axis=0)
    f = np.fft.rfftfreq(nfft, 1.0 / SR)
    return np.fft.irfft(X * H(f)[:, None], n=nfft, axis=0)[:n]


def integrated_lufs(x):
    y = k_weight(x)
    blk, hop = int(0.4 * SR), int(0.1 * SR)
    ms = []
    for i in range(0, y.shape[0] - blk + 1, hop):
        seg = y[i:i + blk]
        ms.append(np.sum(np.mean(seg * seg, axis=0)))
    ms = np.array(ms)
    lk = -0.691 + 10 * np.log10(np.maximum(ms, 1e-12))
    g1 = ms[lk > -70.0]
    if len(g1) == 0:
        return -70.0
    rel = -0.691 + 10 * math.log10(np.mean(g1)) - 10.0
    g2 = ms[(lk > -70.0) & (lk > rel)]
    return -0.691 + 10 * math.log10(np.mean(g2)) if len(g2) else -70.0


def true_peak(x, over=4):
    n = x.shape[0]
    X = np.fft.rfft(x, axis=0)
    y = np.fft.irfft(X, n=n * over, axis=0) * over
    return float(np.max(np.abs(y)))


def limiter(x, ceiling, look=0.0015, release=0.12):
    """Look-ahead peak limiter (block-based, smooth gain, no clipping)."""
    blk = 32
    nb = int(math.ceil(x.shape[0] / blk))
    pad = np.zeros((nb * blk, 2))
    pad[:x.shape[0]] = x
    peaks = np.abs(pad).reshape(nb, blk, 2).max(axis=(1, 2)) * 1.12
    la = max(1, int(look * SR / blk))
    env = peaks.copy()
    for k in range(1, la + 1):
        env[:-k] = np.maximum(env[:-k], peaks[k:])
        env[k:] = np.maximum(env[k:], peaks[:-k])
    target = np.minimum(1.0, ceiling / np.maximum(env, 1e-9))
    g = np.empty(nb)
    cur = 1.0
    rel = math.exp(-blk / (release * SR))
    for i in range(nb):
        cur = target[i] if target[i] < cur else target[i] + (cur - target[i]) * rel
        g[i] = cur
    gs = np.interp(np.arange(nb * blk), np.arange(nb) * blk + blk / 2, g)[:x.shape[0]]
    return x * gs[:, None], float(g.min())


def write_wav24(path, x):
    x = np.clip(np.nan_to_num(x), -1.0, 1.0 - 1.0 / 8388608.0)
    ints = np.round(x * 8388607.0).astype("<i4")
    raw = ints.reshape(-1).view(np.uint8).reshape(-1, 4)[:, :3].tobytes()
    with wave.open(path, "wb") as w:
        w.setnchannels(2)
        w.setsampwidth(3)
        w.setframerate(SR)
        w.writeframes(raw)


def build_sound():
    """Analyse the animation, synthesise every layer, mix relative to the
    active camera, add reverb, master to -14 LUFS / -1 dBTP, write WAVs."""
    t_start = time.time()
    A = analyze_animation()
    sp = Spatializer(A["frames"], A["cam"])
    mx = Mixer()
    # each layer is synthesised alone, measured and trimmed to its target
    # loudness (BS.1770, gated), then summed into its stem
    layers = (("ambience", "ambience", layer_ambience, (A,), -27.5),
              ("servos", "robot", layer_servos, (A, sp), -31.0),
              ("footsteps", "robot", layer_footsteps, (A, sp), -25.0),
              ("planting", "robot", layer_planting, (A, sp), -23.5),
              ("chime", "robot", layer_chime, (A, sp), -24.0),
              ("music", "music", layer_music, (), -30.0))
    for name, stem, fn, args, target_l in layers:
        tl = time.time()
        try:
            m = Mixer((stem,))
            fn(m, *args)
            L = integrated_lufs(m.dry[stem])
            trim = 10 ** (clamp(target_l - L, -24.0, 24.0) / 20.0) if L > -69.0 else 1.0
            mx.dry[stem] += m.dry[stem] * trim
            mx.send[stem] += m.send[stem] * trim
            log(f"sound layer {name:10s} {L:6.1f} LUFS -> trim {20 * math.log10(trim):+5.1f} dB "
                f"({time.time() - tl:4.1f}s)")
            del m
        except Exception:
            log(f"sound layer '{name}' failed (the rest of the mix continues):", "WARN")
            for line in traceback.format_exc().rstrip().splitlines():
                log(line, "WARN")
    # duck the ambience slightly under the key planting moments
    t = _t_axis()
    duck = np.ones(NS)
    for (a, b) in ((12.6, 14.4), (15.55, 16.35), (16.9, 17.9)):
        duck -= 0.29 * smoothstep_arr(t, a - 0.25, a) * (1 - smoothstep_arr(t, b, b + 0.35))
    mx.dry["ambience"] *= duck[:, None]
    mx.send["ambience"] *= duck[:, None]
    # outdoor reverb per stem (linear, so stems still sum to the mix)
    ir = outdoor_ir(np.random.default_rng(SEED + 6006))
    stems = {}
    for k in mx.dry:
        stems[k] = mx.dry[k] + convolve_fft(mx.send[k], ir) * 0.22
    # gentle fades at the very start and end of the film
    edge = np.clip(t / 0.012, 0, 1) * np.clip((DURATION - t) / 0.35, 0, 1)
    for k in stems:
        stems[k] *= edge[:, None]
    mix = stems["ambience"] + stems["robot"] + stems["music"]
    # mastering: loudness normalise, true-peak limit, iterate
    target, ceiling = -14.0, 10 ** (-1.25 / 20.0)
    gain = 1.0
    cur = mix.copy()
    min_gr = 1.0
    for it in range(6):
        L = integrated_lufs(cur)
        gain *= 10 ** ((target - L) / 20.0)
        cur, gr = limiter(mix * gain, ceiling)
        min_gr = min(min_gr, gr)
        L2 = integrated_lufs(cur)
        tp = true_peak(cur)
        log(f"master pass {it + 1}: {L2:.2f} LUFS, true peak {20 * math.log10(tp + 1e-12):.2f} dBTP")
        if abs(L2 - target) < 0.25 and tp <= 10 ** (-1.0 / 20.0):
            break
    tp = true_peak(cur)
    if tp > 10 ** (-1.0 / 20.0):
        cur *= 10 ** (-1.05 / 20.0) / tp
    L = integrated_lufs(cur)
    peak = float(np.max(np.abs(cur)))
    adir = bpy.path.abspath("//render/audio/") if bpy.data.filepath else \
        os.path.join(STATE.get("outdir", os.getcwd()), "render", "audio")
    os.makedirs(adir, exist_ok=True)
    write_wav24(os.path.join(adir, "mix.wav"), cur)
    for k, fname in (("ambience", "ambience.wav"), ("robot", "robot.wav"), ("music", "music.wav")):
        s = stems[k] * gain
        pk = float(np.max(np.abs(s)))
        if pk > 10 ** (-1.0 / 20.0):
            s *= 10 ** (-1.05 / 20.0) / pk
            log(f"stem {k} scaled to stay below -1 dBFS")
        write_wav24(os.path.join(adir, fname), s)
    STATE["mix_path"] = os.path.join(adir, "mix.wav")
    log(f"sound: mix {L:.2f} LUFS, sample peak {20 * math.log10(peak + 1e-12):.2f} dBFS, "
        f"true peak {20 * math.log10(true_peak(cur) + 1e-12):.2f} dBTP, limiter max "
        f"{-20 * math.log10(min_gr + 1e-12):.1f} dB GR; wrote mix + 3 stems to {adir} "
        f"in {time.time() - t_start:.0f}s")
    # sound strip in the main scene for playback in the UI (not used for rendering)
    scene = bpy.context.scene
    se = scene.sequence_editor_create()
    strips = vse_strips(se)
    for st in list(strips):
        if st.type == "SOUND":
            strips.remove(st)
    rel = bpy.path.relpath(STATE["mix_path"]) if bpy.data.filepath else STATE["mix_path"]
    strips.new_sound(name="SoundMix", filepath=rel, channel=1, frame_start=FRAME_START)
    scene.render.use_sequencer = False


# =============================================================================
#  RENDER SETTINGS, GPU DETECTION, SAVE, RENDER, VIDEO ASSEMBLY
# =============================================================================
def setup_gpu(scene):
    """Pick the best GPU backend (OptiX > CUDA > HIP > Metal > oneAPI) or CPU."""
    try:
        prefs = bpy.context.preferences.addons["cycles"].preferences
    except Exception:
        log("Cycles preferences unavailable -> CPU", "WARN")
        scene.cycles.device = "CPU"
        return "CPU"
    for backend in ("OPTIX", "CUDA", "HIP", "METAL", "ONEAPI"):
        try:
            prefs.compute_device_type = backend
        except Exception:
            continue
        try:
            prefs.refresh_devices()
        except Exception:
            try:
                prefs.get_devices()
            except Exception:
                pass
        devs = [d for d in prefs.devices if d.type == backend]
        if devs:
            for d in prefs.devices:
                d.use = d.type == backend
            scene.cycles.device = "GPU"
            log(f"GPU rendering with {backend}: " + ", ".join(d.name for d in devs))
            return backend
    try:
        prefs.compute_device_type = "NONE"
    except Exception:
        pass
    scene.cycles.device = "CPU"
    log("no supported GPU found -> rendering on the CPU", "WARN")
    return "CPU"


def limit_motion_blur():
    """Motion blur stays on for the robot, saplings, crumbs, birds and every
    camera move. Static or very slow geometry (terrain with its swaying grass,
    soil, dust, trees, stakes) skips per-object motion data: the sway is far
    too slow to blur within a 1/48 s shutter, and it saves ~40 % render time."""
    slow = ("Terrain", "SoilNear", "SoilFarA", "SoilFarB", "DustField", "FootprintPoints")
    n = 0
    for ob in bpy.data.objects:
        if ob.name in slow or ob.name.startswith(("Tree_", "Mound_", "Stake_", "Tie_")):
            cyc = getattr(ob, "cycles", None)
            if cyc is not None and hasattr(cyc, "use_motion_blur"):
                cyc.use_motion_blur = False
                n += 1
    log(f"motion blur: off for {n} static/slow objects, on for the robot, saplings, crumbs, birds and cameras")


def setup_render(opts):
    scene = bpy.context.scene
    r = scene.render
    r.engine = "CYCLES"
    backend = setup_gpu(scene)
    STATE["backend"] = backend
    c = scene.cycles
    c.samples = opts.get("samples") or (SAMPLES_PREVIEW if PREVIEW else SAMPLES_FINAL)
    c.use_adaptive_sampling = True
    # 256 samples max; pixels stop once below the noise threshold and OIDN
    # removes the rest (tested: no visible difference to 0.012, ~2x faster)
    c.adaptive_threshold = 0.05 if not PREVIEW else 0.08
    c.adaptive_min_samples = 32 if not PREVIEW else 16
    c.use_denoising = True
    for prop, val in (("denoiser", "OPENIMAGEDENOISE"), ("denoising_input_passes", "RGB_ALBEDO_NORMAL"),
                      ("denoising_prefilter", "ACCURATE"), ("denoising_quality", "HIGH"),
                      ("denoising_use_gpu", backend != "CPU")):
        try:
            setattr(c, prop, val)
        except Exception as exc:
            log(f"cycles.{prop} not set: {exc}", "WARN")
    c.seed = 0
    c.use_animated_seed = False
    c.max_bounces = 6
    c.diffuse_bounces = 2
    c.glossy_bounces = 2
    c.transmission_bounces = 4
    c.transparent_max_bounces = 8
    c.volume_bounces = 0
    c.sample_clamp_direct = 0.0
    c.sample_clamp_indirect = 6.0
    c.caustics_reflective = False
    c.caustics_refractive = False
    c.blur_glossy = 1.0
    r.resolution_x, r.resolution_y = RES_X, RES_Y
    r.resolution_percentage = opts.get("percent") or (50 if PREVIEW else 100)
    r.fps, r.fps_base = FPS, 1.0
    r.use_motion_blur = True
    r.motion_blur_shutter = 0.5
    limit_motion_blur()
    r.film_transparent = False
    r.use_persistent_data = True
    r.use_sequencer = False
    r.use_compositing = False
    ims = r.image_settings
    if FEATURES.get("media_type"):
        ims.media_type = "IMAGE"
    ims.file_format = "PNG"
    ims.color_mode = "RGB"
    ims.color_depth = "8"
    ims.compression = 15
    r.filepath = "//render/frame_"
    r.use_file_extension = True
    r.use_overwrite = OVERWRITE_FRAMES
    r.use_placeholder = not OVERWRITE_FRAMES
    vs = scene.view_settings
    try:
        vs.view_transform = "AgX"
    except Exception:
        log("AgX view transform missing -> Filmic", "WARN")
        safe(setattr, vs, "view_transform", "Filmic")
    for look in ("AgX - Medium High Contrast", "Medium High Contrast", "AgX - High Contrast"):
        try:
            vs.look = look
            break
        except Exception:
            continue
    vs.exposure = EXPOSURE
    vs.gamma = 1.0
    scene.frame_start, scene.frame_end = FRAME_START, FRAME_END
    log(f"render: Cycles {c.samples} spp (adaptive, OIDN), {r.resolution_x}x{r.resolution_y} @ "
        f"{r.resolution_percentage}%, motion blur, look '{vs.look}', device {backend}")


def output_dir(opts):
    if opts.get("outdir"):
        return os.path.abspath(os.path.expanduser(opts["outdir"]))
    if bpy.data.filepath:
        return os.path.dirname(bpy.data.filepath)
    cands = []
    try:
        cands.append(os.path.dirname(os.path.abspath(__file__)))
    except NameError:
        pass
    cands.append(os.getcwd())
    cands.append(os.path.join(os.path.expanduser("~"), "robot_planter"))
    for d in cands:
        try:
            if d and os.path.isdir(d) and os.access(d, os.W_OK):
                return d
            if d and not os.path.exists(d):
                os.makedirs(d, exist_ok=True)
                return d
        except Exception:
            continue
    import tempfile
    return tempfile.gettempdir()


def save_blend(opts):
    d = STATE.get("outdir") or output_dir(opts)
    STATE["outdir"] = d
    path = bpy.data.filepath if (bpy.data.filepath and not opts.get("outdir")) else os.path.join(d, BLEND_NAME)
    os.makedirs(os.path.join(os.path.dirname(path), "render", "audio"), exist_ok=True)
    bpy.ops.wm.save_as_mainfile(filepath=path, check_existing=False)
    log(f"saved {path}")
    return path


_RENDER_T = {}


def _on_render_write(scene, *_args):
    n = _RENDER_T.setdefault("n", 0) + 1
    _RENDER_T["n"] = n
    total = _RENDER_T.get("total", 1)
    el = time.time() - _RENDER_T.get("t0", time.time())
    eta = el / n * (total - n)
    log(f"frame {scene.frame_current} written ({n}/{total}), {el / n:.1f}s/frame, ETA {eta / 60:.1f} min")


def render_frames(opts):
    scene = bpy.context.scene
    if not bpy.app.background and not RENDER_FROM_UI:
        log("running inside the UI with RENDER_FROM_UI = False: skipping the render")
        return
    fs, fe = FRAME_START, FRAME_END
    if opts.get("frames"):
        fs, fe = opts["frames"]
    old = (scene.frame_start, scene.frame_end)
    scene.frame_start, scene.frame_end = fs, fe
    _RENDER_T.update({"n": 0, "total": fe - fs + 1, "t0": time.time()})
    handlers = bpy.app.handlers.render_write
    handlers.append(_on_render_write)
    log(f"rendering frames {fs}-{fe} to {bpy.path.abspath(scene.render.filepath)}####.png")
    try:
        bpy.ops.render.render(animation=True, scene=scene.name)
    finally:
        if _on_render_write in handlers:
            handlers.remove(_on_render_write)
        scene.frame_start, scene.frame_end = old


def vse_strips(se):
    """Blender 5.x: SequenceEditor.strips (fallback: the pre-4.4 'sequences')."""
    if hasattr(se, "strips"):
        return se.strips
    log("SequenceEditor.strips missing - using the legacy 'sequences' API", "WARN")
    return se.sequences


def assemble_video(opts):
    """PNG sequence + sound mix -> H.264 MP4 (AAC 320 kbps) via the sequencer."""
    import re
    rdir = bpy.path.abspath("//render/")
    if not os.path.isdir(rdir):
        log("no render folder - nothing to assemble", "WARN")
        return
    files = sorted(f for f in os.listdir(rdir) if re.fullmatch(r"frame_\d{4}\.png", f))
    if not files:
        log("no rendered frames found - skipping the video", "WARN")
        return
    nums = [int(f[6:10]) for f in files]
    run = [files[0]]
    for a, b, fn in zip(nums, nums[1:], files[1:]):
        if b != a + 1:
            log(f"frame sequence has a gap after {a}; the video stops there", "WARN")
            break
        run.append(fn)
    first_num = nums[0]
    asm = bpy.data.scenes.get("VideoAssembly") or bpy.data.scenes.new("VideoAssembly")
    asm.render.fps, asm.render.fps_base = FPS, 1.0
    img = bpy.data.images.load(os.path.join(rdir, run[0]), check_existing=True)
    asm.render.resolution_x, asm.render.resolution_y = img.size[0], img.size[1]
    asm.render.resolution_percentage = 100
    bpy.data.images.remove(img)
    asm.frame_start = 1
    asm.frame_end = len(run)
    se = asm.sequence_editor_create()
    strips = vse_strips(se)
    for st in list(strips):
        strips.remove(st)
    strip = strips.new_image(name="Frames", filepath=os.path.join(rdir, run[0]), channel=1, frame_start=1,
                             fit_method="FIT")
    for fn in run[1:]:
        strip.elements.append(fn)
    wav = os.path.join(rdir, "audio", "mix.wav")
    if os.path.isfile(wav):
        snd = strips.new_sound(name="SoundMix", filepath=wav, channel=2, frame_start=1)
        offset = (first_num - FRAME_START)
        if offset > 0:                           # partial renders keep picture and sound in sync
            if hasattr(snd, "content_start"):    # Blender 5.x strip timing API
                snd.content_start = 1 - offset
                snd.left_handle = 1
            else:
                snd.frame_start = 1 - offset
                snd.frame_offset_start = offset
        log("sound mix attached to the video")
    else:
        log("mix.wav missing - the video will be silent", "WARN")
    rs = asm.render
    if FEATURES.get("media_type"):
        rs.image_settings.media_type = "VIDEO"
    rs.image_settings.file_format = "FFMPEG"
    ff = rs.ffmpeg
    ff.format = "MPEG4"
    ff.codec = "H264"
    ff.constant_rate_factor = "PERC_LOSSLESS"
    ff.ffmpeg_preset = "BEST"
    ff.gopsize = FPS
    ff.use_max_b_frames = True
    ff.max_b_frames = 2
    ff.audio_codec = "AAC"
    ff.audio_bitrate = 320
    ff.audio_channels = "STEREO"
    ff.audio_mixrate = AUDIO_RATE
    rs.filepath = os.path.join(rdir, VIDEO_NAME)
    rs.use_file_extension = False
    rs.use_sequencer = True
    asm.view_settings.view_transform = "Standard"
    safe(setattr, asm.view_settings, "look", "None", what="assembly look")
    log(f"encoding {len(run)} frames -> {rs.filepath}")
    bpy.ops.render.render(animation=True, scene=asm.name)
    log(f"video written: {rs.filepath}")


# =============================================================================
#  MAIN
# =============================================================================
def main():
    opts = parse_cli()
    log("=" * 70)
    log(f"ROBOT PLANTER build  (PREVIEW={PREVIEW}, render={RENDER_ANIMATION}, video={ASSEMBLE_VIDEO})")
    if run_step("Reset scene", reset_scene) is None and "scene" not in STATE:
        log("scene reset failed - continuing anyway", "WARN")
    check_version()
    STATE["outdir"] = output_dir(opts)
    run_step("Materials", build_materials)
    run_step("Robot model", build_robot)
    run_step("Rig (IK legs, IK arm)", build_rig)
    run_step("Cables", build_cables)
    run_step("Rack saplings", build_rack_saplings)
    run_step("Robot animation", animate_robot)
    run_step("Terrain", build_terrain)
    run_step("Soil, footprints, hole", build_soil)
    run_step("Grass", build_grass)
    run_step("Planted row", build_planted_row)
    run_step("Distant trees", build_trees)
    run_step("Dust motes", build_dust)
    run_step("Wind drivers", connect_wind)
    run_step("Secondary motion", animate_secondary)
    run_step("Lighting", build_lighting)
    run_step("Cameras", build_cameras)
    run_step("Birds", build_birds)
    run_step("Render settings", setup_render, opts)
    run_step("Save .blend", save_blend, opts)
    if opts.get("no_sound"):
        log("--no-sound: skipping the sound synthesis")
    else:
        run_step("Sound", build_sound)
        run_step("Save .blend (with sound)", save_blend, opts)
    if opts.get("assemble_only"):
        run_step("Assemble MP4", assemble_video, opts)
    elif RENDER_ANIMATION:
        if opts.get("frames") and opts["frames"][0] > opts["frames"][1]:
            log(f"empty frame range {opts['frames']} - nothing to render")
        else:
            run_step("Render PNG sequence", render_frames, opts)
            if ASSEMBLE_VIDEO:
                run_step("Assemble MP4", assemble_video, opts)
    log("=" * 70)
    ok = sum(1 for _n, s, _t in STEP_RESULTS if s)
    for name, s, t in STEP_RESULTS:
        log(f"{'OK  ' if s else 'FAIL'} {name:32s} {t:7.1f}s")
    log(f"{ok}/{len(STEP_RESULTS)} steps succeeded, total {time.time() - _T0:.0f}s")


if __name__ == "__main__":
    main()
