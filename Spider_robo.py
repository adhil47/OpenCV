"""
Spider Robot — Machine Vision Control Server
============================================
Backend: Python + MediaPipe + OpenCV + FastAPI + WebSocket
Run:  pip install fastapi uvicorn opencv-python mediapipe websockets
      python spider_robot_server.py
"""

import cv2
import mediapipe as mp
import asyncio
import json
import math
import time
import threading
from fastapi import FastAPI, WebSocket, WebSocketDisconnect
from fastapi.middleware.cors import CORSMiddleware
import uvicorn

# ─── APP SETUP ────────────────────────────────────────────────────────────────
app = FastAPI(title="Spider Robot Vision Server")
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

# ─── MEDIAPIPE SETUP ──────────────────────────────────────────────────────────
mp_pose     = mp.solutions.pose
mp_hands    = mp.solutions.hands
mp_drawing  = mp.solutions.drawing_utils
mp_draw_styles = mp.solutions.drawing_styles

pose  = mp_pose.Pose(min_detection_confidence=0.6, min_tracking_confidence=0.6)
hands = mp_hands.Hands(max_num_hands=2,
                       min_detection_confidence=0.6,
                       min_tracking_confidence=0.6)

# ─── ROBOT COMMAND STATE ──────────────────────────────────────────────────────
class RobotCommand:
    def __init__(self):
        self.body_height   : float = 0.0     # -1.0 to 1.0
        self.body_tilt     : float = 0.0     # left/right lean
        self.body_roll     : float = 0.0     # forward/back tilt
        self.walk_speed    : float = 0.0     # 0.0 to 1.0
        self.turn_direction: float = 0.0     # -1 left, +1 right
        self.gesture       : str   = "idle"
        self.hand_open_l   : bool  = False
        self.hand_open_r   : bool  = False
        self.landmarks     : dict  = {}
        self.fps           : float = 0.0

    def to_dict(self):
        return {
            "body_height"    : round(self.body_height,   3),
            "body_tilt"      : round(self.body_tilt,     3),
            "body_roll"      : round(self.body_roll,     3),
            "walk_speed"     : round(self.walk_speed,    3),
            "turn_direction" : round(self.turn_direction,3),
            "gesture"        : self.gesture,
            "hand_open_l"    : self.hand_open_l,
            "hand_open_r"    : self.hand_open_r,
            "backflip"       : getattr(self, 'backflip', False),
            "circular"       : getattr(self, 'circular', False),
            "landmarks"      : self.landmarks,
            "fps"            : round(self.fps, 1),
        }

cmd   = RobotCommand()
lock  = threading.Lock()

# ─── GEOMETRY HELPERS ─────────────────────────────────────────────────────────
def lm(results, idx):
    """Return (x, y, z) for a pose landmark index, or None."""
    if not results.pose_landmarks:
        return None
    p = results.pose_landmarks.landmark[idx]
    return (p.x, p.y, p.z)

def angle_between(a, b, c):
    """Angle at point b formed by a→b→c (degrees)."""
    ab = (a[0]-b[0], a[1]-b[1])
    cb = (c[0]-b[0], c[1]-b[1])
    dot = ab[0]*cb[0] + ab[1]*cb[1]
    mag = (math.hypot(*ab) * math.hypot(*cb)) + 1e-6
    return math.degrees(math.acos(max(-1, min(1, dot/mag))))

def norm_y(p):
    """Normalise y so 0=top, invert so up=positive."""
    return -(p[1] - 0.5) * 2   # range ≈ -1..1

def norm_x(p):
    """Normalise x: -1=left, +1=right."""
    return (p[0] - 0.5) * 2

def finger_extended(hand_lms, tip_id, pip_id):
    """True if finger tip is higher (smaller y) than pip joint."""
    return hand_lms[tip_id].y < hand_lms[pip_id].y

def hand_is_open(hand_lms):
    """Return True if 3+ fingers are extended."""
    extended = sum([
        finger_extended(hand_lms, 8,  6),   # index
        finger_extended(hand_lms, 12, 10),  # middle
        finger_extended(hand_lms, 16, 14),  # ring
        finger_extended(hand_lms, 20, 18),  # pinky
    ])
    return extended >= 3

# ─── GESTURE CLASSIFIER ───────────────────────────────────────────────────────
PL = mp_pose.PoseLandmark

def wrist_angle(hand_lms):
    """
    Compute wrist bend angle using wrist(0), middle_mcp(9), middle_tip(12).
    Returns angle in degrees. <90 = bent, >150 = straight/open.
    """
    w  = (hand_lms[0].x,  hand_lms[0].y)
    m  = (hand_lms[9].x,  hand_lms[9].y)
    t  = (hand_lms[12].x, hand_lms[12].y)
    return angle_between(w, m, t)

def hand_bend_direction(hand_lms):
    """
    Detect if hand/wrist is bent LEFT or RIGHT relative to forearm.
    Uses wrist(0) vs index_mcp(5) vs pinky_mcp(17) horizontal offset.
    Returns: 'left', 'right', or 'straight'
    """
    wrist_x  = hand_lms[0].x
    index_x  = hand_lms[5].x
    pinky_x  = hand_lms[17].x
    mid_x    = (index_x + pinky_x) / 2
    diff     = mid_x - wrist_x
    if diff > 0.06:
        return "right"
    elif diff < -0.06:
        return "left"
    return "straight"

def classify_gesture(pose_res, hand_res):
    """
    NEW GESTURE LOGIC:
    ─────────────────────────────────────────────────────
    ONE hand open (palm)          → Walk Forward
    ONE hand closed (fist)        → Walk Backward
    ONE hand bent LEFT            → Turn Left
    ONE hand bent RIGHT           → Turn Right
    NO hands visible              → Idle
    BOTH hands open               → Circular Rotation
    BOTH hands closed (fists)     → Back Flip
    ─────────────────────────────────────────────────────
    """
    result = {
        "gesture"       : "idle",
        "body_height"   : 0.0,
        "body_tilt"     : 0.0,
        "body_roll"     : 0.0,
        "walk_speed"    : 0.0,
        "turn_direction": 0.0,
        "hand_open_l"   : False,
        "hand_open_r"   : False,
        "backflip"      : False,
        "circular"      : False,
        "landmarks"     : {},
    }

    # ── Count visible hands & their states ───────────────────────────────────
    hand_data = []   # list of dicts per detected hand

    if hand_res.multi_hand_landmarks and hand_res.multi_handedness:
        for hnd, cls in zip(hand_res.multi_hand_landmarks,
                            hand_res.multi_handedness):
            label    = cls.classification[0].label   # "Left" / "Right"
            is_open  = hand_is_open(hnd.landmark)
            bend_dir = hand_bend_direction(hnd.landmark)
            wrist_x  = hnd.landmark[0].x
            wrist_y  = hnd.landmark[0].y

            hand_data.append({
                "label"   : label,
                "open"    : is_open,
                "bend"    : bend_dir,
                "wrist_x" : wrist_x,
                "wrist_y" : wrist_y,
            })

            if label == "Left":
                result["hand_open_l"] = is_open
                result["landmarks"]["wrist_l_x"] = round(wrist_x, 2)
                result["landmarks"]["wrist_l_y"] = round(wrist_y, 2)
            else:
                result["hand_open_r"] = is_open
                result["landmarks"]["wrist_r_x"] = round(wrist_x, 2)
                result["landmarks"]["wrist_r_y"] = round(wrist_y, 2)

    num_hands = len(hand_data)

    # ── NO HANDS → IDLE ───────────────────────────────────────────────────────
    if num_hands == 0:
        result["gesture"]    = "idle"
        result["walk_speed"] = 0.0
        return result

    # ── TWO HANDS ─────────────────────────────────────────────────────────────
    if num_hands >= 2:
        both_open   = all(h["open"] for h in hand_data)
        both_closed = all(not h["open"] for h in hand_data)

        if both_open:
            # BOTH OPEN → Circular rotation
            result["gesture"]        = "circular_rotation"
            result["turn_direction"] = 1.0          # constant spin
            result["walk_speed"]     = 0.6
            result["body_height"]    = 0.3
            result["circular"]       = True
            return result

        if both_closed:
            # BOTH CLOSED → Back flip
            result["gesture"]     = "backflip"
            result["body_height"] = 1.0
            result["body_roll"]   = 1.0
            result["walk_speed"]  = 0.0
            result["backflip"]    = True
            return result

    # ── ONE HAND ──────────────────────────────────────────────────────────────
    h = hand_data[0]   # use the primary (first) detected hand

    if h["open"]:
        # OPEN PALM → Walk Forward
        result["gesture"]    = "walk_forward"
        result["walk_speed"] = 0.9
        result["body_height"]= 0.1

    elif not h["open"]:
        # Check bend direction first
        if h["bend"] == "left":
            # BENT LEFT → Turn Left
            result["gesture"]        = "turn_left"
            result["turn_direction"] = -1.0
            result["walk_speed"]     = 0.5

        elif h["bend"] == "right":
            # BENT RIGHT → Turn Right
            result["gesture"]        = "turn_right"
            result["turn_direction"] = 1.0
            result["walk_speed"]     = 0.5

        else:
            # FIST STRAIGHT → Walk Backward
            result["gesture"]        = "walk_backward"
            result["walk_speed"]     = 0.7
            result["turn_direction"] = 0.0
            result["body_height"]    = -0.2
            result["body_roll"]      = -0.2   # lean back signal

    # Pose body tilt from shoulders if available
    if pose_res.pose_landmarks:
        ls  = lm(pose_res, PL.LEFT_SHOULDER)
        rs  = lm(pose_res, PL.RIGHT_SHOULDER)
        if ls and rs:
            sw = abs(ls[0] - rs[0])
            shoulder_tilt = (ls[1] - rs[1]) / max(sw, 0.01)
            result["body_tilt"] = max(-1.0, min(1.0, shoulder_tilt * 1.2))
            result["landmarks"]["shoulder_tilt"] = round(shoulder_tilt, 2)

    return result

# ─── VISION THREAD ────────────────────────────────────────────────────────────
def vision_loop():
    cap = cv2.VideoCapture(0)
    cap.set(cv2.CAP_PROP_FRAME_WIDTH,  640)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
    cap.set(cv2.CAP_PROP_FPS, 30)

    prev_time = time.time()

    while True:
        ok, frame = cap.read()
        if not ok:
            time.sleep(0.05)
            continue

        frame = cv2.flip(frame, 1)  # mirror
        rgb   = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)

        pose_res  = pose.process(rgb)
        hand_res  = hands.process(rgb)

        # Classify gestures
        data = classify_gesture(pose_res, hand_res)

        # FPS
        now  = time.time()
        fps  = 1.0 / max(now - prev_time, 1e-6)
        prev_time = now
        data["fps"] = round(fps, 1)

        # Update global command
        with lock:
            for k, v in data.items():
                setattr(cmd, k, v)

        # ── Draw overlays on frame ────────────────────────────────────────────
        if pose_res.pose_landmarks:
            mp_drawing.draw_landmarks(
                frame, pose_res.pose_landmarks,
                mp_pose.POSE_CONNECTIONS,
                landmark_drawing_spec=mp_drawing.DrawingSpec(
                    color=(0,255,180), thickness=2, circle_radius=3),
                connection_drawing_spec=mp_drawing.DrawingSpec(
                    color=(0,180,100), thickness=2),
            )
        if hand_res.multi_hand_landmarks:
            for hnd in hand_res.multi_hand_landmarks:
                mp_drawing.draw_landmarks(
                    frame, hnd,
                    mp_hands.HAND_CONNECTIONS,
                    mp_drawing.DrawingSpec(color=(255,200,0), thickness=2, circle_radius=3),
                    mp_drawing.DrawingSpec(color=(200,150,0), thickness=2),
                )

        # HUD
        g = data["gesture"]
        cv2.putText(frame, f"Gesture : {g}",
                    (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0,255,180), 2)
        cv2.putText(frame, f"Height  : {data['body_height']:+.2f}",
                    (10, 60), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0,220,160), 1)
        cv2.putText(frame, f"Tilt    : {data['body_tilt']:+.2f}",
                    (10, 85), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0,220,160), 1)
        cv2.putText(frame, f"Speed   : {data['walk_speed']:.2f}",
                    (10, 110), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0,220,160), 1)
        cv2.putText(frame, f"FPS     : {fps:.1f}",
                    (10, 135), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (100,200,255), 1)

        cv2.imshow("Spider Robot — Vision Feed", frame)
        if cv2.waitKey(1) & 0xFF == ord('q'):
            break

    cap.release()
    cv2.destroyAllWindows()

# ─── WEBSOCKET ENDPOINT ───────────────────────────────────────────────────────
connected_clients: list[WebSocket] = []

@app.websocket("/ws")
async def websocket_endpoint(ws: WebSocket):
    await ws.accept()
    connected_clients.append(ws)
    try:
        while True:
            with lock:
                payload = cmd.to_dict()
            await ws.send_text(json.dumps(payload))
            await asyncio.sleep(0.033)   # ~30 fps to frontend
    except WebSocketDisconnect:
        connected_clients.remove(ws)

@app.get("/status")
def status():
    with lock:
        return cmd.to_dict()

# ─── ENTRY POINT ──────────────────────────────────────────────────────────────
if __name__ == "__main__":
    # Start vision in background thread
    t = threading.Thread(target=vision_loop, daemon=True)
    t.start()
    print("✅ Vision thread started")
    print("🌐 WebSocket: ws://localhost:8000/ws")
    print("📊 Status API: http://localhost:8000/status")
    print("Press Q in the OpenCV window to quit.")
    uvicorn.run(app, host="0.0.0.0", port=8000)