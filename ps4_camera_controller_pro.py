bl_info = {
    "name": "PS4 Camera Controller PRO (Hybrid Cinematic Keyframe)",
    "author": "Apollo",
    "version": (1, 0, 0),
    "blender": (4, 5, 0),
    "location": "View3D > Sidebar > Camera Controller",
    "description": "UDP + PS4 DualShock local input, target-lock 6DOF, and keyframe-based cinematic motion presets with combos.",
    "category": "3D View"
}

# Imports
import bpy
import socket
import json
import threading
import time
import math
import random
from mathutils import Vector, Quaternion, Matrix
import gpu
from gpu_extras.batch import batch_for_shader
import blf
from functools import partial
from bpy.props import (StringProperty, IntProperty, FloatProperty, BoolProperty,
                       CollectionProperty, PointerProperty, EnumProperty)

# view3d utils for eyedropper raycast
from bpy_extras import view3d_utils

# -------------------------
# Optional local controller lib (PS4 mapping)
# -------------------------
try:
    from inputs import devices, get_gamepad  # type: ignore
    CONTROLLER_LIB_AVAILABLE = True
except Exception:
    CONTROLLER_LIB_AVAILABLE = False
    print("[PS4 Controller] 'inputs' module not found — local controller mode disabled. Install into Blender Python to enable.")

# -------------------------
# Globals (persistent)
# -------------------------
globals().setdefault("ps_controller_thread", None)
globals().setdefault("ps_controller_timer_handle", None)
globals().setdefault("ps_controller_hud_handler", None)
globals().setdefault("ps_controller_running", False)
globals().setdefault("ps_controller_data", {
    # analog sticks: -1..1
    "lx": 0.0, "ly": 0.0, "rx": 0.0, "ry": 0.0,
    # triggers: 0..1
    "lt": 0.0, "rt": 0.0,
    # buttons booleans
    "lclick": False, "rclick": False, "triangle": False,
    "l1": False, "r1": False, "up": False, "down": False, "left": False, "right": False,
    "x": False, "circle": False, "square": False
})
# edge states
for name in ("ps_last_l1","ps_last_up","ps_last_down","ps_last_triangle","ps_last_r1","ps_last_x"):
    globals().setdefault(name, False)

# slider/editors states
globals().setdefault("ps_r1_nav_active", False)
globals().setdefault("ps_slider_selected", -1)
globals().setdefault("ps_slider_adjust_mode", False)

# local detector and motion manager placeholders
globals().setdefault("ps_local_detector", None)
globals().setdefault("ps_motion_manager", None)

# shader placeholders
shader_points = None
shader_lines = None

# -------------------------
# Easing helpers
# -------------------------
def ease_linear(t): return t
def ease_in_out_cubic(t):
    if t < 0.5:
        return 4*t*t*t
    else:
        p = (2*t - 2)
        return 0.5 * p*p*p + 1
def ease_in_quad(t): return t*t
def shakify_proc(t, mag=0.01):
    # returns small offset factor to add jitter; we will apply jitter externally
    return t

EASINGS = {
    "linear": ease_linear,
    "smooth": ease_in_out_cubic,
    "ease": ease_in_quad,
    "shakify": shakify_proc
}

# -------------------------
# Axis parsing helper
# -------------------------
def axis_str_to_vec(s):
    if s is None:
        return Vector((0,1,0))
    ax = s[0].upper()
    sign = 1.0 if s[1] == "+" else -1.0
    if ax == "X": return Vector((sign,0,0))
    if ax == "Y": return Vector((0,sign,0))
    return Vector((0,0,sign))

def safe_normalize(v):
    if v.length == 0:
        return v
    return v.normalized()

# -------------------------
# UDP Receiver (unchanged)
# -------------------------
def udp_receiver(ip, port):
    global ps_controller_data, ps_controller_running
    sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    try:
        sock.bind((ip, port))
    except Exception as e:
        print(f"[PS4 Controller] Failed to bind {ip}:{port} -> {e}")
        return
    sock.settimeout(1.0)
    print(f"[PS4 Controller] Listening on {ip}:{port}")
    while ps_controller_running:
        try:
            data, _ = sock.recvfrom(4096)
            try:
                j = json.loads(data.decode("utf-8"))
                for k in ("lx","ly","rx","ry","lt","rt","lclick","rclick","triangle","l1","r1","up","down","left","right","x","circle","square"):
                    if k in j:
                        ps_controller_data[k] = j[k]
            except Exception as exc:
                # ignore malformed
                print("[PS4 Controller] JSON error:", exc)
        except socket.timeout:
            continue
        except Exception as e:
            print("[PS4 Controller] Socket error:", e)
            break
    try:
        sock.close()
    except:
        pass
    print("[PS4 Controller] UDP receiver stopped.")

# -------------------------
# Auto key helper (Bakes keyframes at current frame)
# -------------------------
def bake_keyframe(obj, data_path, value):
    scene = bpy.context.scene
    f = scene.frame_current
    try:
        # set the property, then insert keyframe
        # support dotted data paths for camera data (like "data.lens")
        # handle setting values robustly
        parts = data_path.split(".")
        target = obj
        for p in parts[:-1]:
            target = getattr(target, p)
        setattr(target, parts[-1], value)
        # insert
        obj.keyframe_insert(data_path=data_path, frame=f)
    except Exception as e:
        # silent if not keyable/exists
        pass

def bake_location_rotation_lens(cam_obj):
    scene = bpy.context.scene
    f = scene.frame_current
    try:
        cam_obj.keyframe_insert(data_path="location", frame=f)
    except Exception:
        pass
    try:
        cam_obj.keyframe_insert(data_path="rotation_euler", frame=f)
    except Exception:
        pass
    try:
        cam_obj.data.keyframe_insert(data_path="lens", frame=f)
    except Exception:
        pass
    try:
        if getattr(cam_obj.data, "dof", None):
            cam_obj.data.dof.keyframe_insert(data_path="focus_distance", frame=f)
    except Exception:
        pass

# -------------------------
# Local PS4 Detector (maps PS4 button names to ps_controller_data)
# -------------------------
class PS4LocalDetector:
    """
    Background thread that reads get_gamepad() events via `inputs` and writes into ps_controller_data.
    Tailored to PS4 DualShock/DualSense common codes.
    """
    def __init__(self):
        self.thread = None
        self.running = False
        self.controller_found = False
        self.controller_name = None
        self.deadzone = 0.10

    def start(self):
        if not CONTROLLER_LIB_AVAILABLE or self.running:
            return
        self.running = True
        self.thread = threading.Thread(target=self._loop, daemon=True)
        self.thread.start()
        print("[PS4 Controller] Local PS4 detector started.")

    def _loop(self):
        global ps_controller_data
        while self.running:
            try:
                if devices.gamepads:
                    if not self.controller_found:
                        try:
                            self.controller_name = devices.gamepads[0].name
                        except Exception:
                            self.controller_name = "PS4 Controller"
                        self.controller_found = True
                        print("[PS4 Controller] Local controller found:", self.controller_name)
                    try:
                        events = get_gamepad()
                        for ev in events:
                            code = getattr(ev, "code", "")
                            val = getattr(ev, "state", 0)
                            n = 0.0
                            # normalize common ranges
                            try:
                                if isinstance(val, int):
                                    if -32768 <= val <= 32767:
                                        n = float(val) / 32767.0
                                    else:
                                        n = (float(val) - 128.0) / 128.0
                                else:
                                    n = float(val)
                            except Exception:
                                n = 0.0
                            if abs(n) < self.deadzone and 'ABS' in code:
                                n = 0.0

                            # AXIS mapping (PS4 typical)
                            if code == "ABS_X":          # left stick X
                                ps_controller_data["lx"] = n
                            elif code == "ABS_Y":       # left stick Y (invert so up positive)
                                ps_controller_data["ly"] = -n
                            elif code == "ABS_RX":      # right stick X
                                ps_controller_data["rx"] = n
                            elif code == "ABS_RY":      # right stick Y
                                ps_controller_data["ry"] = -n
                            elif code == "ABS_Z":       # L2 analog frequently here (0..255)
                                if isinstance(val, int) and 0 <= val <= 255:
                                    ps_controller_data["lt"] = val / 255.0
                                else:
                                    ps_controller_data["lt"] = max(0.0, (n + 1.0) * 0.5)
                            elif code == "ABS_RZ":     # R2 analog
                                if isinstance(val, int) and 0 <= val <= 255:
                                    ps_controller_data["rt"] = val / 255.0
                                else:
                                    ps_controller_data["rt"] = max(0.0, (n + 1.0) * 0.5)
                            elif code == "ABS_HAT0X":
                                # dpad left/right: -1 left, +1 right
                                try: hv = int(val)
                                except: hv = 0
                                ps_controller_data["left"] = (hv == -1)
                                ps_controller_data["right"] = (hv == 1)
                            elif code == "ABS_HAT0Y":
                                try: vv = int(val)
                                except: vv = 0
                                ps_controller_data["up"] = (vv == -1)
                                ps_controller_data["down"] = (vv == 1)

                            # Buttons (PS4 common)
                            # L1 / R1
                            if code in ("BTN_TL", "BTN_TL2", "BTN_LEFT"):
                                ps_controller_data["l1"] = bool(val)
                            if code in ("BTN_TR", "BTN_TR2", "BTN_RIGHT"):
                                ps_controller_data["r1"] = bool(val)
                            # Cross = BTN_SOUTH
                            if code in ("BTN_SOUTH", "BTN_A"):
                                ps_controller_data["x"] = bool(val)
                            # Triangle = BTN_NORTH
                            if code in ("BTN_NORTH", "BTN_Y"):
                                ps_controller_data["triangle"] = bool(val)
                            if code in ("BTN_EAST",):  # circle
                                ps_controller_data["circle"] = bool(val)
                            if code in ("BTN_WEST",):  # square
                                ps_controller_data["square"] = bool(val)
                            # stick clicks
                            if code in ("BTN_THUMBL",):
                                ps_controller_data["lclick"] = bool(val)
                            if code in ("BTN_THUMBR",):
                                ps_controller_data["rclick"] = bool(val)

                    except Exception:
                        time.sleep(0.01)
                else:
                    # no gamepads present
                    if self.controller_found:
                        print("[PS4 Controller] Local controller disconnected.")
                        self.controller_found = False
                        self.controller_name = None
                    time.sleep(0.5)
            except Exception as e:
                print("[PS4 Controller] Local detector error:", e)
                time.sleep(1.0)

    def stop(self):
        self.running = False
        print("[PS4 Controller] Local PS4 detector stopped.")

# instantiate detector
if globals().get("ps_local_detector", None) is None:
    globals()["ps_local_detector"] = PS4LocalDetector()

# -------------------------
# Cinematic preset baking (keyframe-based)
# -------------------------
def bake_orbit_keyframes(cam_obj, target_obj, duration_seconds=4.0, radius=None, yaw_degrees=360.0, pitch_degrees=10.0, easing="smooth", loop=False):
    """
    Bake orbit motion as keyframes for cam_obj around target_obj.
    """
    scene = bpy.context.scene
    fps = scene.render.fps
    frames = max(2, int(round(duration_seconds * fps)))
    start_frame = scene.frame_current
    easing_fn = EASINGS.get(easing, ease_linear)
    if radius is None:
        radius = (cam_obj.location - target_obj.location).length
    yaw_r = math.radians(yaw_degrees)
    pitch_r = math.radians(pitch_degrees)
    for i in range(frames+1):
        t = i / frames
        te = easing_fn(t)
        yaw = yaw_r * te
        pitch = pitch_r * te
        cx, cy, cz = target_obj.location
        x = cx + radius * math.cos(yaw) * math.cos(pitch)
        y = cy + radius * math.sin(yaw) * math.cos(pitch)
        z = cz + radius * math.sin(pitch)
        cam_obj.location = Vector((x,y,z))
        # look at target
        _look_at(cam_obj, target_obj.location)
        scene.frame_set(start_frame + i)
        bake_location_rotation_lens(cam_obj)
    scene.frame_set(start_frame)

def bake_dolly_keyframes(cam_obj, target_obj, duration_seconds=2.0, dist_delta=-3.0, easing="ease"):
    scene = bpy.context.scene
    fps = scene.render.fps
    frames = max(2, int(round(duration_seconds * fps)))
    start_frame = scene.frame_current
    easing_fn = EASINGS.get(easing, ease_linear)
    for i in range(frames+1):
        t = i / frames
        te = easing_fn(t)
        # move along forward vector toward target
        if target_obj:
            dirv = (target_obj.location - cam_obj.location).normalized()
            cam_obj.location = cam_obj.location + dirv * (dist_delta * te / frames)  # incremental
        else:
            cam_obj.location += cam_obj.matrix_world.to_quaternion() @ Vector((0,0, dist_delta * te / frames))
        scene.frame_set(start_frame + i)
        bake_location_rotation_lens(cam_obj)
    scene.frame_set(start_frame)

def bake_roll_keyframes(cam_obj, target_obj, duration_seconds=2.5, roll_deg=90.0, easing="smooth"):
    scene = bpy.context.scene
    fps = scene.render.fps
    frames = max(2, int(round(duration_seconds * fps)))
    start_frame = scene.frame_current
    easing_fn = EASINGS.get(easing, ease_linear)
    base_q = cam_obj.matrix_world.to_quaternion()
    for i in range(frames+1):
        t = i / frames
        te = easing_fn(t)
        roll_r = math.radians(roll_deg) * te
        # rotate around view forward axis
        forward = (target_obj.location - cam_obj.location).normalized() if target_obj else Vector((0,1,0))
        rot_q = Quaternion(forward, roll_r)
        cam_obj.rotation_euler = (rot_q @ base_q).to_euler()
        scene.frame_set(start_frame + i)
        bake_location_rotation_lens(cam_obj)
    scene.frame_set(start_frame)

def bake_lockfocus_keyframes(cam_obj, target_obj, duration_seconds=1.0, easing="linear"):
    scene = bpy.context.scene
    fps = scene.render.fps
    frames = max(1, int(round(duration_seconds * fps)))
    start_frame = scene.frame_current
    easing_fn = EASINGS.get(easing, ease_linear)
    if not target_obj:
        return
    camdata = getattr(cam_obj, "data", None)
    if not camdata or not getattr(camdata, "dof", None):
        return
    cur = camdata.dof.focus_distance
    desired = (target_obj.location - cam_obj.location).length
    for i in range(frames+1):
        t = i / frames
        te = easing_fn(t)
        v = cur * (1-te) + desired * te
        camdata.dof.focus_distance = v
        scene.frame_set(start_frame + i)
        try:
            camdata.dof.keyframe_insert(data_path="focus_distance", frame=start_frame + i)
        except Exception:
            pass
    scene.frame_set(start_frame)

def bake_arcglide_keyframes(cam_obj, target_obj, duration_seconds=3.5, yaw_delta_deg=45.0, pitch_delta_deg=5.0, dolly=-3.0, easing="smooth"):
    scene = bpy.context.scene
    fps = scene.render.fps
    frames = max(2, int(round(duration_seconds * fps)))
    start_frame = scene.frame_current
    easing_fn = EASINGS.get(easing, ease_linear)
    if not target_obj:
        return
    vec = cam_obj.location - target_obj.location
    r = vec.length
    theta0 = math.atan2(vec.y, vec.x)
    phi0 = math.asin(vec.z / r)
    yaw_delta = math.radians(yaw_delta_deg)
    pitch_delta = math.radians(pitch_delta_deg)
    for i in range(frames+1):
        t = i / frames
        te = easing_fn(t)
        theta = theta0 + yaw_delta * te
        phi = phi0 + pitch_delta * te
        x = target_obj.location.x + r * math.cos(theta) * math.cos(phi)
        y = target_obj.location.y + r * math.sin(theta) * math.cos(phi)
        z = target_obj.location.z + r * math.sin(phi)
        cam_obj.location = Vector((x,y,z)) + cam_obj.matrix_world.to_quaternion() @ Vector((0,0, dolly * te))
        _look_at(cam_obj, target_obj.location)
        scene.frame_set(start_frame + i)
        bake_location_rotation_lens(cam_obj)
    scene.frame_set(start_frame)

# look_at helper using stable math
def _look_at(cam_obj, target_pos):
    loc = cam_obj.location
    direction = (target_pos - loc).normalized()
    up = Vector((0,0,1))
    if abs(direction.dot(up)) > 0.999:
        up = Vector((0,1,0))
    right = direction.cross(up).normalized()
    up2 = right.cross(direction).normalized()
    # construct rotation matrix where -Z is forward
    rot = Matrix((
        (right.x, up2.x, -direction.x),
        (right.y, up2.y, -direction.y),
        (right.z, up2.z, -direction.z),
    ))
    try:
        cam_obj.rotation_euler = rot.to_euler()
    except Exception:
        pass

# -------------------------
# Combo data structure (for UI and persistence)
# -------------------------
class PSControllerComboItem(bpy.types.PropertyGroup):
    name: StringProperty(name="Combo Name", default="Combo")
    buttons: StringProperty(name="Buttons", default="L1+R1+X")  # human string e.g. "L1+R1+X"
    preset: EnumProperty(name="Preset", items=[
        ("ORBIT","Orbit","Orbit around target"),
        ("DOLLY","Dolly","Dolly in/out"),
        ("ROLL","Roll","Roll sweep"),
        ("LOCKFOCUS","LockFocus","Auto focus on target"),
        ("ARC","ArcGlide","Arc glide preset")
    ], default="ORBIT")
    duration: FloatProperty(name="Duration", default=3.0, min=0.1, max=60.0)
    easing: EnumProperty(name="Easing", items=[("smooth","Smooth","smooth"),("ease","Ease","ease"),("linear","Linear","linear"),("shakify","Shakify","shake")], default="smooth")
    loop: BoolProperty(name="Loop", default=False)

# -------------------------
# Combo detection helper
# -------------------------
def parse_combo_string(s):
    # returns set of normalized button names
    parts = [p.strip().upper() for p in s.split("+") if p.strip()]
    return set(parts)

def is_combo_pressed(combo_set):
    # check ps_controller_data for each required button name
    # mapping from logical names to ps_controller_data keys
    map_keys = {
        "L1":"l1", "R1":"r1", "X":"x", "TRIANGLE":"triangle",
        "UP":"up","DOWN":"down","LEFT":"left","RIGHT":"right","CIRCLE":"circle","SQUARE":"square"
    }
    for btn in combo_set:
        key = map_keys.get(btn, None)
        if key is None:
            # accept direct keys
            key = btn.lower()
        val = ps_controller_data.get(key, False)
        if not val:
            return False
    return True

# -------------------------
# Controller update timer (handles controls + combo triggering)
# -------------------------
def controller_update():
    """
    Called by bpy.app.timers. Returns next interval in seconds.
    Inserts keyframes aligned to scene.render.fps when controls are used.
    """
    global ps_controller_data
    # edge states
    global ps_last_l1, ps_last_up, ps_last_down, ps_last_triangle, ps_last_r1, ps_last_x
    # slider states
    global ps_r1_nav_active, ps_slider_selected, ps_slider_adjust_mode

    scene = bpy.context.scene
    props = scene.ps_controller_props
    cams = scene.ps_controller_cameras

    fps = max(1, getattr(scene.render, "fps", 24))
    interval = 1.0 / fps

    if len(cams) == 0:
        return interval

    idx = max(0, min(scene.ps_active_camera_index, len(cams)-1))
    cam_item = cams[idx]
    cam_obj = cam_item.camera if cam_item.camera is not None else scene.camera
    if cam_obj is None:
        return interval

    # read inputs
    lx_raw = float(ps_controller_data.get("lx", 0.0))
    ly_raw = float(ps_controller_data.get("ly", 0.0))
    rx_raw = float(ps_controller_data.get("rx", 0.0))
    ry_raw = float(ps_controller_data.get("ry", 0.0))
    lt = float(ps_controller_data.get("lt", 0.0))
    rt = float(ps_controller_data.get("rt", 0.0))
    lclick = bool(ps_controller_data.get("lclick", False))
    rclick = bool(ps_controller_data.get("rclick", False))
    triangle = bool(ps_controller_data.get("triangle", False))
    l1 = bool(ps_controller_data.get("l1", False))
    r1 = bool(ps_controller_data.get("r1", False))
    up = bool(ps_controller_data.get("up", False))
    down = bool(ps_controller_data.get("down", False))
    left_btn = bool(ps_controller_data.get("left", False))
    right_btn = bool(ps_controller_data.get("right", False))
    x_btn = bool(ps_controller_data.get("x", False))

    # inversion
    lx = -lx_raw if props.invert_lx else lx_raw
    rx = -rx_raw if props.invert_rx else rx_raw
    ly = ly_raw
    ry = ry_raw

    # camera cycling (hold L1 + up/down; release to select)
    now = time.time()
    debounce = 0.12
    if l1:
        if not ps_last_l1:
            scene._ps_last_switch_time = now
        if up and (not ps_last_up or now - getattr(scene, "_ps_last_switch_time", 0.0) > debounce):
            scene.ps_active_camera_index = max(0, scene.ps_active_camera_index - 1)
            scene._ps_last_switch_time = now
        if down and (not ps_last_down or now - getattr(scene, "_ps_last_switch_time", 0.0) > debounce):
            scene.ps_active_camera_index = min(len(cams)-1, scene.ps_active_camera_index + 1)
            scene._ps_last_switch_time = now
    else:
        if ps_last_l1:
            selected = cams[scene.ps_active_camera_index].camera
            if selected is not None:
                scene.camera = selected

    ps_last_l1 = l1
    ps_last_up = up
    ps_last_down = down

    # triangle toggles camera view (NumPad 0)
    if triangle and not ps_last_triangle:
        target_cam = cams[scene.ps_active_camera_index].camera
        if target_cam is not None:
            if scene.camera == target_cam:
                prev = getattr(scene, "_ps_prev_camera", None)
                if prev and prev != target_cam:
                    scene.camera = prev
            else:
                scene._ps_prev_camera = scene.camera
                scene.camera = target_cam
    ps_last_triangle = triangle

    # R1 slider navigation/adjust
    if r1:
        if not ps_r1_nav_active and not ps_slider_adjust_mode:
            ps_r1_nav_active = True
            if ps_slider_selected < 0:
                ps_slider_selected = 0
        if ps_r1_nav_active:
            if up and (not ps_last_up or now - getattr(scene, "_ps_last_switch_time", 0.0) > debounce):
                ps_slider_selected = max(0, ps_slider_selected - 1)
                scene._ps_last_switch_time = now
            if down and (not ps_last_down or now - getattr(scene, "_ps_last_switch_time", 0.0) > debounce):
                ps_slider_selected = min(len(_SLIDER_KEYS)-1, ps_slider_selected + 1)
                scene._ps_last_switch_time = now
    else:
        if ps_r1_nav_active and not ps_slider_adjust_mode:
            # release => enter adjust mode and keyframe changes as they happen
            ps_slider_adjust_mode = True
            ps_r1_nav_active = False
        else:
            ps_r1_nav_active = False

    # Adjust mode: left/right or left stick control slider value and keyframe them
    if ps_slider_adjust_mode and ps_slider_selected >= 0:
        key, label = _SLIDER_KEYS[ps_slider_selected]
        change_base = 0.02
        analog_lr = 0.0
        if left_btn:
            analog_lr = -1.0
        elif right_btn:
            analog_lr = 1.0
        else:
            if abs(lx) > 0.12:
                analog_lr = lx
        amt = analog_lr * change_base * max(1.0, props.move_speed) * (1.0 / max(1, fps))
        try:
            cur = getattr(props, key)
            clamps = {
                "move_speed": (0.001,10.0),
                "rotation_speed": (0.0001,1.0),
                "zoom_speed": (0.01,50.0),
                "dof_speed": (0.001,10.0),
                "aperture_speed": (0.001,10.0),
                "accel_multiplier": (0.01,10.0)
            }
            lo, hi = clamps.get(key, (-1e9,1e9))
            new = max(lo, min(hi, cur + amt))
            setattr(props, key, new)
            # Bake a keyframe for this property on the camera props container (scene.ps_controller_props)
            # For UI-driven sliders we don't necessarily key camera directly, but user wants realtime scene reflect,
            # so we will also not auto-key props; keep consistent with previous behavior (auto key handled elsewhere)
        except Exception:
            pass

    # Exit adjust mode on X press (edge)
    if x_btn and not ps_last_x and ps_slider_adjust_mode:
        ps_slider_adjust_mode = False
        ps_slider_selected = -1

    # pressing R1 while in adjust mode restarts nav
    if r1 and ps_slider_adjust_mode:
        ps_slider_adjust_mode = False
        ps_r1_nav_active = True
        if ps_slider_selected < 0:
            ps_slider_selected = 0

    ps_last_r1 = r1
    ps_last_x = x_btn

    # -------------------------
    # Movement & Rotation application (live, but we will bake when combos/motions are triggered)
    # -------------------------
    # for user-driven keyframing: when the user moves sticks, we immediately apply transforms to the camera
    # and also insert keyframes at the current frame so motion is recorded
    axes = scene.ps_controller_axes
    fwd_vec = axis_str_to_vec(axes.forward_axis)
    up_vec = axis_str_to_vec(axes.up_axis)
    if abs(fwd_vec.dot(up_vec)) > 0.999:
        fwd_vec = Vector((0,1,0)); up_vec = Vector((0,0,1))

    quat = cam_obj.matrix_world.to_quaternion()
    forward_world = safe_normalize(quat @ fwd_vec)
    up_world = safe_normalize(quat @ up_vec)
    right_world = safe_normalize(forward_world.cross(up_world))
    up_world = safe_normalize(right_world.cross(forward_world))

    accel = 1.0 + rt * props.accel_multiplier

    # movement
    move_world = (right_world * lx + forward_world * ly) * props.move_speed * accel
    if lclick:
        move_world += up_world * props.move_speed * accel
    if rclick:
        move_world -= up_world * props.move_speed * accel

    cam_obj.location = cam_obj.location + move_world

    # rotations: L1 hold -> roll mode (right stick X -> roll). Otherwise yaw/pitch from right stick.
    if l1:
        # roll
        roll_ang = rx * props.rotation_speed * accel
        rot_q = Quaternion(forward_world, roll_ang)
        cam_obj.rotation_euler = (rot_q @ cam_obj.matrix_world.to_quaternion()).to_euler()
    else:
        if not props.lock_yaw:
            ang_yaw = -rx * props.rotation_speed * accel
            rot_q = Quaternion(up_world, ang_yaw)
            cam_obj.rotation_euler = (rot_q @ cam_obj.matrix_world.to_quaternion()).to_euler()
        if not props.lock_pitch:
            ang_pitch = ry * props.rotation_speed * accel
            rot_q = Quaternion(right_world, ang_pitch)
            cam_obj.rotation_euler = (rot_q @ cam_obj.matrix_world.to_quaternion()).to_euler()

    # lens
    try:
        camdata = cam_obj.data
        lens_delta = (rt - lt) * props.zoom_speed * (1.0 / max(1, fps))
        camdata.lens = max(1.0, min(500.0, camdata.lens + lens_delta))
    except Exception:
        pass

    # DOF realtime
    try:
        if camdata and getattr(camdata, "dof", None):
            if rt > 0.0 and triangle:
                camdata.dof.focus_distance += ly * props.dof_speed
                camdata.dof.focus_distance = max(0.01, min(1000.0, camdata.dof.focus_distance))
    except Exception:
        pass

    # Because user requested keyframe-based capture, when the user is actively manipulating (sticks non-zero, triggers changed, or r1 adjust mode)
    # we will insert keyframes at current frame for camera transforms and lens/dof. This provides recorded animation.
    # To avoid spamming identical keyframes every timer tick, we will insert only when delta above threshold.
    # Simple approach: insert every tick (frame aligned) since controller_update interval matches fps,
    # and scene.frame_current remains constant unless animation playback/advance is used. Instead we will step scene.frame_current forward by 1
    # each tick when recording? User requested keyframes matching output fps — they want frames aligned. We'll adopt: each controller_update call will
    # insert keyframes at the current frame and then advance scene.frame_current by 1 to produce a frame-by-frame recording while controller is active.
    # However this changes user's current frame during normal usage; safer approach: only bake on combos/preset triggers OR when user toggles "recording".
    # We'll implement a lightweight auto-record: if user holds any primary control (sticks magnitude > deadzone or triggers > 0.01),
    # and "auto_record" property is on, we will write a keyframe at current frame and advance frame by 1 to match FPS. Otherwise do not auto-advance.

    # Check auto_record prop
    if getattr(scene.ps_controller_props, "auto_record", False):
        active_input = (abs(lx) > 0.02 or abs(ly) > 0.02 or abs(rx) > 0.02 or abs(ry) > 0.02 or abs(rt - lt) > 0.001 or ps_slider_adjust_mode)
        if active_input:
            # insert keyframes for location/rotation/lens/dof at current frame
            bake_location_rotation_lens(cam_obj)
            # advance frame by 1 to record next frame aligned with FPS
            try:
                scene.frame_set(scene.frame_current + 1)
            except Exception:
                pass

    # Motion Manager & Combos: detect combos and bake preset keyframes
    mm = globals().get("ps_motion_manager")
    # combo detection: iterate combos in scene property list
    combos = getattr(scene, "ps_controller_combos", None)
    if combos:
        for item in combos:
            combo_set = parse_combo_string(item.buttons)
            # simple edge detection: only trigger when newly pressed
            last_flag = getattr(item, "_last_pressed", False)
            pressed = is_combo_pressed(combo_set)
            if pressed and not last_flag:
                # trigger assigned preset: bake appropriate keyframes
                preset = item.preset
                duration = max(0.1, item.duration)
                easing = item.easing
                target = getattr(scene, "ps_controller_target", None)
                # ensure cam_obj is the active scene.camera if we want to bake on active camera
                # We'll bake on the cam_obj currently controlled (the camera selected in the list)
                print(f"[PS4 Controller] Combo triggered: {item.name} -> {preset}")
                # Bake based on preset
                if preset == "ORBIT":
                    if target:
                        bake_orbit_keyframes(cam_obj, target, duration_seconds=duration, radius=None, yaw_degrees=360.0, pitch_degrees=10.0, easing=easing)
                    else:
                        bake_orbit_keyframes(cam_obj, cam_obj, duration_seconds=duration, radius=5.0, yaw_degrees=360.0, pitch_degrees=10.0, easing=easing)
                elif preset == "DOLLY":
                    bake_dolly_keyframes(cam_obj, getattr(scene, "ps_controller_target", None), duration_seconds=duration, dist_delta=-3.0, easing=easing)
                elif preset == "ROLL":
                    bake_roll_keyframes(cam_obj, getattr(scene, "ps_controller_target", None), duration_seconds=duration, roll_deg=90.0, easing=easing)
                elif preset == "LOCKFOCUS":
                    bake_lockfocus_keyframes(cam_obj, getattr(scene, "ps_controller_target", None), duration_seconds=duration, easing=easing)
                elif preset == "ARC":
                    bake_arcglide_keyframes(cam_obj, getattr(scene, "ps_controller_target", None), duration_seconds=duration, yaw_delta_deg=45.0, pitch_delta_deg=5.0, dolly=-3.0, easing=easing)
            # update last pressed flag
            item._last_pressed = pressed

    return interval

# -------------------------
# HUD drawing
# -------------------------
def draw_hud_callback():
    global shader_points, shader_lines
    if shader_points is None:
        shader_points = gpu.shader.from_builtin('POINT_UNIFORM_COLOR')
    if shader_lines is None:
        shader_lines = gpu.shader.from_builtin('POLYLINE_UNIFORM_COLOR')

    scene = bpy.context.scene
    props = scene.ps_controller_props
    cams = scene.ps_controller_cameras
    idx = max(0, min(scene.ps_active_camera_index, len(cams)-1)) if cams else -1
    cam_name = cams[idx].camera.name if (idx >= 0 and cams[idx].camera) else (scene.camera.name if scene.camera else "None")

    lx = ps_controller_data.get("lx", 0.0)
    ly = ps_controller_data.get("ly", 0.0)
    rx = ps_controller_data.get("rx", 0.0)
    ry = ps_controller_data.get("ry", 0.0)
    lt = ps_controller_data.get("lt", 0.0)
    rt = ps_controller_data.get("rt", 0.0)

    coords = [(60 + lx*40, 120 + ly*40), (160 + rx*40, 120 + ry*40)]
    batch = batch_for_shader(shader_points, 'POINTS', {"pos": coords})
    shader_points.bind()
    try:
        shader_points.uniform_float("color", (0.0, 1.0, 0.2, 1.0))
    except Exception:
        pass
    batch.draw(shader_points)

    coords_lt = [(40, 80), (40 + lt*100, 80)]
    coords_rt = [(140, 80), (140 + rt*100, 80)]
    batch_lt = batch_for_shader(shader_lines, 'LINES', {"pos": coords_lt})
    batch_rt = batch_for_shader(shader_lines, 'LINES', {"pos": coords_rt})
    shader_lines.bind()
    try:
        shader_lines.uniform_float("color", (1.0, 0.6, 0.0, 1.0))
    except Exception:
        pass
    batch_lt.draw(shader_lines)
    try:
        shader_lines.uniform_float("color", (1.0, 0.0, 0.0, 1.0))
    except Exception:
        pass
    batch_rt.draw(shader_lines)

    font_id = 0
    blf.position(font_id, 10, 220, 0)
    blf.size(font_id, 14, 72)
    blf.draw(font_id, f"Cam: {cam_name}  Move:{props.move_speed:.2f} Rot:{props.rotation_speed:.3f}")

    blf.position(font_id, 10, 200, 0)
    local = (globals().get("ps_local_detector") is not None and getattr(globals().get("ps_local_detector"), "controller_found", False))
    udp_status = "On" if globals().get("ps_controller_thread", None) else "Off"
    blf.draw(font_id, f"Local PS4: {'Connected' if local else 'Not Found'}    UDP: {udp_status}")

    # show slider UI if active
    if globals().get("ps_r1_nav_active", False) or globals().get("ps_slider_adjust_mode", False):
        base_x = 10
        base_y = 160
        for i, (k, label) in enumerate(_SLIDER_KEYS):
            y = base_y - i*14
            if i == globals().get("ps_slider_selected", -1):
                blf.position(font_id, base_x, y, 0)
                blf.draw(font_id, f"> {label}: {getattr(props, k):.3f}")
            else:
                blf.position(font_id, base_x + 10, y, 0)
                blf.draw(font_id, f"  {label}: {getattr(props, k):.3f}")

    # list combos if any
    combos = getattr(scene, "ps_controller_combos", None)
    if combos:
        blf.position(font_id, 10, 80, 0)
        blf.draw(font_id, "Combos:")
        for i, item in enumerate(combos):
            blf.position(font_id, 10, 66 - i*14, 0)
            blf.draw(font_id, f"{item.name}: {item.buttons} -> {item.preset}")

# -------------------------
# UI: slider definitions & classes
# -------------------------
_SLIDER_KEYS = [
    ("move_speed", "Move Speed"),
    ("rotation_speed", "Rotation Speed"),
    ("zoom_speed", "Zoom Speed"),
    ("dof_speed", "DOF Speed"),
    ("aperture_speed", "Aperture Speed"),
    ("accel_multiplier", "Accel Multiplier")
]

# -------------------------
# Operators and Panel
# -------------------------
class PSControllerCameraItem(bpy.types.PropertyGroup):
    camera: PointerProperty(name="Camera", type=bpy.types.Object)
    name: StringProperty(name="Name", default="Camera")

class PSControllerAxes(bpy.types.PropertyGroup):
    forward_axis: EnumProperty(
        name="Forward Axis",
        items=[
            ("X+","X+","Forward +X"),("X-","X-","Forward -X"),
            ("Y+","Y+","Forward +Y"),("Y-","Y-","Forward -Y"),
            ("Z+","Z+","Forward +Z"),("Z-","Z-","Forward -Z")
        ],
        default="Y+"
    )
    up_axis: EnumProperty(
        name="Up Axis",
        items=[
            ("X+","X+","Up +X"),("X-","X-","Up -X"),
            ("Y+","Y+","Up +Y"),("Y-","Y-","Up -Y"),
            ("Z+","Z+","Up +Z"),("Z-","Z-","Up -Z")
        ],
        default="Z+"
    )

class PSControllerProps(bpy.types.PropertyGroup):
    udp_ip: StringProperty(name="UDP IP", default="127.0.0.1")
    udp_port: IntProperty(name="UDP Port", default=5052, min=1, max=65535)
    move_speed: FloatProperty(name="Move Speed", default=0.1, min=0.001, max=10.0)
    rotation_speed: FloatProperty(name="Rotation Speed", default=0.02, min=0.0001, max=1.0)
    zoom_speed: FloatProperty(name="Zoom Speed", default=0.5, min=0.01, max=50.0)
    dof_speed: FloatProperty(name="DOF Speed", default=0.2, min=0.001, max=10.0)
    aperture_speed: FloatProperty(name="Aperture Speed", default=0.1, min=0.001, max=10.0)
    accel_multiplier: FloatProperty(name="Accel Multiplier", default=1.0, min=0.01, max=10.0)
    lock_yaw: BoolProperty(name="Lock Yaw", default=False)
    lock_pitch: BoolProperty(name="Lock Pitch", default=False)
    lock_roll: BoolProperty(name="Lock Roll", default=False)
    show_hud: BoolProperty(name="Show HUD", default=True)
    auto_start: BoolProperty(name="Auto Start on Enable", default=True)

    invert_lx: BoolProperty(name="Invert Left Stick X", default=False)
    invert_rx: BoolProperty(name="Invert Right Stick X", default=False)

    # auto_record: if enabled, every controlling tick writes keyframe and advances frame (user requested fps-aligned recording)
    auto_record: BoolProperty(name="Auto Record (advance frame while controlling)", default=False)

class PS_CONTROLLER_OT_add_camera(bpy.types.Operator):
    bl_idname = "ps_controller.add_camera"
    bl_label = "Add Camera"
    def execute(self, context):
        item = context.scene.ps_controller_cameras.add()
        item.camera = None
        context.scene.ps_active_camera_index = len(context.scene.ps_controller_cameras) - 1
        return {'FINISHED'}

class PS_CONTROLLER_OT_remove_camera(bpy.types.Operator):
    bl_idname = "ps_controller.remove_camera"
    bl_label = "Remove Camera"
    def execute(self, context):
        idx = context.scene.ps_active_camera_index
        cams = context.scene.ps_controller_cameras
        if 0 <= idx < len(cams):
            cams.remove(idx)
            context.scene.ps_active_camera_index = max(0, min(len(cams)-1, idx-1))
        return {'FINISHED'}

# eyedropper target picker
class PS_CONTROLLER_OT_pick_target(bpy.types.Operator):
    bl_idname = "ps_controller.pick_target"
    bl_label = "Pick Target Object"
    bl_description = "Click an object in the 3D View to set as camera lock target"
    def invoke(self, context, event):
        wm = context.window_manager
        wm.modal_handler_add(self)
        self.report({'INFO'}, "Click an object in 3D View to select as target (ESC to cancel).")
        return {'RUNNING_MODAL'}
    def modal(self, context, event):
        if event.type == 'LEFTMOUSE' and event.value == 'PRESS':
            region = context.region
            rv3d = context.space_data.region_3d
            coord = (event.mouse_region_x, event.mouse_region_y)
            view_vector = view3d_utils.region_2d_to_vector_3d(region, rv3d, coord)
            ray_origin = view3d_utils.region_2d_to_origin_3d(region, rv3d, coord)
            res, loc, norm, idx, obj, mat = context.scene.ray_cast(context.view_layer, ray_origin, view_vector)
            if res and obj:
                context.scene.ps_controller_target = obj
                self.report({'INFO'}, f"Target set: {obj.name}")
                return {'FINISHED'}
            else:
                self.report({'WARNING'}, "No object under cursor.")
                return {'RUNNING_MODAL'}
        if event.type in {'ESC', 'RIGHTMOUSE'}:
            return {'CANCELLED'}
        return {'RUNNING_MODAL'}

class PS_CONTROLLER_OT_clear_target(bpy.types.Operator):
    bl_idname = "ps_controller.clear_target"
    bl_label = "Clear Target"
    def execute(self, context):
        context.scene.ps_controller_target = None
        return {'FINISHED'}

# Combo editor operators
class PS_CONTROLLER_OT_combo_add(bpy.types.Operator):
    bl_idname = "ps_controller.combo_add"
    bl_label = "Add Combo"
    def execute(self, context):
        col = context.scene.ps_controller_combos
        item = col.add()
        item.name = f"Combo {len(col)}"
        item.buttons = "L1+R1+X"
        item.preset = "ORBIT"
        item.duration = 3.0
        item.easing = "smooth"
        return {'FINISHED'}

class PS_CONTROLLER_OT_combo_remove(bpy.types.Operator):
    bl_idname = "ps_controller.combo_remove"
    bl_label = "Remove Combo"
    index: IntProperty()
    def execute(self, context):
        col = context.scene.ps_controller_combos
        idx = max(0, min(self.index, len(col)-1))
        col.remove(idx)
        return {'FINISHED'}

class PS_CONTROLLER_PT_panel(bpy.types.Panel):
    bl_label = "Camera Controller"
    bl_idname = "PS_CONTROLLER_PT_panel"
    bl_space_type = "VIEW_3D"
    bl_region_type = "UI"
    bl_category = "Camera Controller"

    def draw(self, context):
        layout = self.layout
        scene = context.scene
        props = scene.ps_controller_props
        axes = scene.ps_controller_axes

        row = layout.row()
        row.prop(props, "udp_ip")
        row.prop(props, "udp_port")

        layout.separator()
        layout.label(text="Speeds:")
        layout.prop(props, "move_speed")
        layout.prop(props, "rotation_speed")
        layout.prop(props, "zoom_speed")
        layout.prop(props, "dof_speed")
        layout.prop(props, "aperture_speed")
        layout.prop(props, "accel_multiplier")

        layout.separator()
        layout.label(text="Axis Mapping (Forward / Up):")
        layout.prop(axes, "forward_axis")
        layout.prop(axes, "up_axis")

        layout.separator()
        layout.label(text="Controller (PS4 only):")
        layout.prop(props, "invert_lx")
        layout.prop(props, "invert_rx")
        layout.prop(props, "auto_record")

        layout.separator()
        layout.label(text="Target Lock:")
        row = layout.row(align=True)
        row.operator("ps_controller.pick_target", text="Pick Target")
        row.operator("ps_controller.clear_target", text="Clear")
        tgt = getattr(scene, "ps_controller_target", None)
        if tgt:
            layout.label(text=f"Target: {tgt.name}")
        else:
            layout.label(text="Target: (none)")

        layout.separator()
        layout.label(text="Cameras:")
        row = layout.row(align=True)
        row.operator("ps_controller.add_camera", text="Add")
        row.operator("ps_controller.remove_camera", text="Remove")
        box = layout.box()
        for i, it in enumerate(scene.ps_controller_cameras):
            row = box.row(align=True)
            row.prop(it, "camera", text=f"{i}")
            if i == scene.ps_active_camera_index:
                row.label(text="◀ Active", icon='RADIOBUT_ON')
        layout.prop(scene, "ps_active_camera_index", text="Active Index")

        layout.separator()
        layout.prop(props, "show_hud", text="Enable HUD")
        layout.prop(props, "auto_start", text="Auto Start")
        row = layout.row()
        row.operator("ps_controller.start_stop", text=("Stop" if globals().get("ps_controller_running", False) else "Start"))

        layout.separator()
        layout.label(text="Cinematic Presets (quick):")
        row = layout.row(align=True)
        row.operator("ps_controller.start_orbit", text="Orbit")
        row.operator("ps_controller.start_dolly", text="Dolly")
        row = layout.row(align=True)
        row.operator("ps_controller.start_roll", text="Roll")
        row.operator("ps_controller.start_lockfocus", text="LockFocus")

        layout.separator()
        layout.label(text="Custom Combos (PS4 keys, e.g. L1+R1+X):")
        row = layout.row(align=True)
        row.operator("ps_controller.combo_add", text="Add Combo")
        col = layout.column()
        combos = scene.ps_controller_combos
        for i, item in enumerate(combos):
            box = col.box()
            row = box.row(align=True)
            row.prop(item, "name", text="")
            op = row.operator("ps_controller.combo_remove", text="", icon='X')
            op.index = i
            box.prop(item, "buttons")
            box.prop(item, "preset")
            box.prop(item, "duration")
            box.prop(item, "easing")
            box.prop(item, "loop")

# quick preset operators
class PS_CONTROLLER_OT_start_orbit(bpy.types.Operator):
    bl_idname = "ps_controller.start_orbit"
    bl_label = "Start Orbit"
    def execute(self, context):
        scene = context.scene
        cam = scene.camera
        target = getattr(scene, "ps_controller_target", None)
        if cam is None or target is None:
            self.report({'WARNING'}, "Need active camera and target")
            return {'CANCELLED'}
        bake_orbit_keyframes(cam, target, duration_seconds=4.0, easing="smooth")
        return {'FINISHED'}

class PS_CONTROLLER_OT_start_dolly(bpy.types.Operator):
    bl_idname = "ps_controller.start_dolly"
    bl_label = "Start Dolly"
    def execute(self, context):
        scene = context.scene
        cam = scene.camera
        target = getattr(scene, "ps_controller_target", None)
        if cam is None or target is None:
            self.report({'WARNING'}, "Need active camera and target")
            return {'CANCELLED'}
        bake_dolly_keyframes(cam, target, duration_seconds=2.5, easing="ease")
        return {'FINISHED'}

class PS_CONTROLLER_OT_start_roll(bpy.types.Operator):
    bl_idname = "ps_controller.start_roll"
    bl_label = "Start RollSweep"
    def execute(self, context):
        scene = context.scene
        cam = scene.camera
        bake_roll_keyframes(cam, getattr(scene, "ps_controller_target", None), duration_seconds=3.0, roll_deg=90.0, easing="smooth")
        return {'FINISHED'}

class PS_CONTROLLER_OT_start_lockfocus(bpy.types.Operator):
    bl_idname = "ps_controller.start_lockfocus"
    bl_label = "Start Lock Focus"
    def execute(self, context):
        scene = context.scene
        cam = scene.camera
        bake_lockfocus_keyframes(cam, getattr(scene, "ps_controller_target", None), duration_seconds=1.0, easing="linear")
        return {'FINISHED'}

# Start/stop operator
class PS_CONTROLLER_OT_start_stop(bpy.types.Operator):
    bl_idname = "ps_controller.start_stop"
    bl_label = "Start / Stop Controller"
    def execute(self, context):
        if globals().get("ps_controller_running", False):
            stop_controller()
        else:
            start_controller(context)
        return {'FINISHED'}

# -------------------------
# Register / Unregister
# -------------------------
classes = (
    PSControllerCameraItem,
    PSControllerAxes,
    PSControllerProps,
    PSControllerComboItem,
    PS_CONTROLLER_OT_add_camera,
    PS_CONTROLLER_OT_remove_camera,
    PS_CONTROLLER_OT_pick_target,
    PS_CONTROLLER_OT_clear_target,
    PS_CONTROLLER_OT_combo_add,
    PS_CONTROLLER_OT_combo_remove,
    PS_CONTROLLER_OT_start_orbit,
    PS_CONTROLLER_OT_start_dolly,
    PS_CONTROLLER_OT_start_roll,
    PS_CONTROLLER_OT_start_lockfocus,
    PS_CONTROLLER_OT_start_stop,
    PS_CONTROLLER_PT_panel,
)

def start_controller(context=None):
    global ps_controller_running, ps_controller_thread, ps_controller_timer_handle, ps_controller_hud_handler
    scene = bpy.context.scene
    props = scene.ps_controller_props
    if ps_controller_running:
        return
    # start UDP thread
    ps_controller_running = True
    ps_controller_thread = threading.Thread(target=udp_receiver, args=(props.udp_ip, props.udp_port), daemon=True)
    ps_controller_thread.start()
    # start local PS4 detector if available
    try:
        if CONTROLLER_LIB_AVAILABLE and globals().get("ps_local_detector"):
            globals().get("ps_local_detector").start()
    except Exception as e:
        print("[PS4 Controller] Failed to start local detector:", e)
    # HUD
    if props.show_hud and ps_controller_hud_handler is None:
        ps_controller_hud_handler = bpy.types.SpaceView3D.draw_handler_add(draw_hud_callback, (), 'WINDOW', 'POST_PIXEL')
    # timer
    try:
        ps_controller_timer_handle = bpy.app.timers.register(controller_update)
    except Exception:
        ps_controller_timer_handle = controller_update
    print("[PS4 Controller] started.")

def stop_controller():
    global ps_controller_running, ps_controller_thread, ps_controller_timer_handle, ps_controller_hud_handler
    ps_controller_running = False
    try:
        if ps_controller_timer_handle is not None:
            bpy.app.timers.unregister(controller_update)
    except Exception:
        pass
    ps_controller_timer_handle = None
    try:
        if ps_controller_hud_handler is not None:
            bpy.types.SpaceView3D.draw_handler_remove(ps_controller_hud_handler, 'WINDOW')
    except Exception:
        pass
    ps_controller_hud_handler = None
    # stop detector
    try:
        if globals().get("ps_local_detector"):
            globals().get("ps_local_detector").stop()
    except Exception:
        pass
    # threads will exit gracefully
    ps_controller_thread = None
    print("[PS4 Controller] stopped.")

def register():
    for c in classes:
        bpy.utils.register_class(c)
    bpy.types.Scene.ps_controller_cameras = CollectionProperty(type=PSControllerCameraItem)
    bpy.types.Scene.ps_controller_axes = PointerProperty(type=PSControllerAxes)
    bpy.types.Scene.ps_controller_props = PointerProperty(type=PSControllerProps)
    bpy.types.Scene.ps_active_camera_index = IntProperty(default=0)
    bpy.types.Scene.ps_controller_target = PointerProperty(name="Target", type=bpy.types.Object)
    bpy.types.Scene.ps_controller_combos = CollectionProperty(type=PSControllerComboItem)

    # delayed auto start to avoid restricted context error
    def _delayed_start():
        try:
            scene = bpy.context.scene
            if scene and hasattr(scene, "ps_controller_props"):
                if scene.ps_controller_props.auto_start:
                    start_controller(None)
        except Exception as e:
            print("[PS4 Controller] Delayed start failed:", e)
        return None
    bpy.app.timers.register(_delayed_start, first_interval=1.0)

def unregister():
    stop_controller()
    for c in reversed(classes):
        try:
            bpy.utils.unregister_class(c)
        except Exception:
            pass
    try:
        del bpy.types.Scene.ps_controller_cameras
        del bpy.types.Scene.ps_controller_axes
        del bpy.types.Scene.ps_controller_props
        del bpy.types.Scene.ps_active_camera_index
        del bpy.types.Scene.ps_controller_target
        del bpy.types.Scene.ps_controller_combos
    except Exception:
        pass

if __name__ == "__main__":
    register()
