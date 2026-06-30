"""
Driver Drowsiness Detection System
====================================
Compatible with MediaPipe 0.10.30+ (new API — no mp.solutions)
Uses: opencv-python, mediapipe, scipy, pygame, numpy

Usage:
    python detector.py [--camera 0] [--ear-thresh 0.25] [--ear-frames 20]
                       [--mar-thresh 0.6] [--no-sound] [--log events.csv]
"""

import cv2
import numpy as np
import time
import csv
import os
import argparse
import threading
import wave
import struct
import math
from datetime import datetime
from scipy.spatial import distance as dist

import mediapipe as mp
from mediapipe.tasks import python as mp_python
from mediapipe.tasks.python import vision as mp_vision

# ────────────────────────────────────────────────
# MediaPipe landmark indices (468-point Face Mesh)
# ────────────────────────────────────────────────
LEFT_EYE  = [362, 385, 387, 263, 373, 380]
RIGHT_EYE = [33,  160, 158, 133, 153, 144]

MOUTH_TOP    = 13
MOUTH_BOTTOM = 14
MOUTH_LEFT   = 61
MOUTH_RIGHT  = 291

NOSE_TIP    = 1
CHIN        = 152
LEFT_CHEEK  = 234
RIGHT_CHEEK = 454

# ────────────────────────────────────────────────
# Metric calculations
# ────────────────────────────────────────────────

def eye_aspect_ratio(landmarks, eye_indices, w, h):
    pts = np.array([[landmarks[i].x * w, landmarks[i].y * h] for i in eye_indices])
    A = dist.euclidean(pts[1], pts[5])
    B = dist.euclidean(pts[2], pts[4])
    C = dist.euclidean(pts[0], pts[3])
    return (A + B) / (2.0 * C + 1e-6)

def mouth_aspect_ratio(landmarks, w, h):
    top    = np.array([landmarks[MOUTH_TOP].x * w,    landmarks[MOUTH_TOP].y * h])
    bottom = np.array([landmarks[MOUTH_BOTTOM].x * w, landmarks[MOUTH_BOTTOM].y * h])
    left   = np.array([landmarks[MOUTH_LEFT].x * w,   landmarks[MOUTH_LEFT].y * h])
    right  = np.array([landmarks[MOUTH_RIGHT].x * w,  landmarks[MOUTH_RIGHT].y * h])
    return dist.euclidean(top, bottom) / (dist.euclidean(left, right) + 1e-6)

def head_tilt_ratio(landmarks, w, h):
    nose = np.array([landmarks[NOSE_TIP].x * w, landmarks[NOSE_TIP].y * h])
    chin = np.array([landmarks[CHIN].x * w,     landmarks[CHIN].y * h])
    lc   = np.array([landmarks[LEFT_CHEEK].x * w,  landmarks[LEFT_CHEEK].y * h])
    rc   = np.array([landmarks[RIGHT_CHEEK].x * w, landmarks[RIGHT_CHEEK].y * h])
    return dist.euclidean(nose, chin) / (dist.euclidean(lc, rc) + 1e-6)

# ────────────────────────────────────────────────
# Alert sound
# ────────────────────────────────────────────────

def generate_beep_wav(filename="alert.wav", freq=880, duration=0.4, volume=0.9):
    sample_rate = 44100
    n_samples   = int(sample_rate * duration)
    with wave.open(filename, "w") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sample_rate)
        for i in range(n_samples):
            t   = i / sample_rate
            env = math.sin(math.pi * t / duration) ** 0.5
            val = int(32767 * volume * env * math.sin(2 * math.pi * freq * t))
            wf.writeframes(struct.pack("<h", val))

class AlertEngine:
    def __init__(self, use_sound=True):
        self._playing   = False
        self._pygame_ok = False
        if use_sound:
            try:
                import pygame
                pygame.mixer.init(frequency=44100, size=-16, channels=1, buffer=512)
                if not os.path.exists("alert.wav"):
                    generate_beep_wav("alert.wav")
                self._sound     = pygame.mixer.Sound("alert.wav")
                self._pygame_ok = True
            except Exception as e:
                print(f"[Audio] Sound disabled: {e}")

    def play(self):
        if self._pygame_ok and not self._playing:
            def _play():
                self._playing = True
                self._sound.play()
                time.sleep(0.5)
                self._playing = False
            threading.Thread(target=_play, daemon=True).start()

    def stop(self):
        if self._pygame_ok:
            try:
                import pygame
                pygame.mixer.stop()
            except:
                pass
        self._playing = False

# ────────────────────────────────────────────────
# CSV Logger
# ────────────────────────────────────────────────

class EventLogger:
    def __init__(self, path):
        self.path = path
        if not os.path.exists(path):
            with open(path, "w", newline="") as f:
                csv.writer(f).writerow(["timestamp", "event", "ear", "mar", "head"])

    def log(self, event, ear=None, mar=None, head=None):
        with open(self.path, "a", newline="") as f:
            csv.writer(f).writerow([
                datetime.now().strftime("%Y-%m-%d %H:%M:%S"), event,
                f"{ear:.3f}" if ear is not None else "",
                f"{mar:.3f}" if mar is not None else "",
                f"{head:.3f}" if head is not None else "",
            ])

# ────────────────────────────────────────────────
# Drawing helpers
# ────────────────────────────────────────────────

PALETTE = {
    "green":  (0, 220, 120),
    "yellow": (0, 200, 255),
    "red":    (40,  40, 255),
    "white":  (255, 255, 255),
    "bar_bg": (60,  60,  60),
}

def draw_bar(frame, x, y, w, h, value, max_val, color, label):
    cv2.rectangle(frame, (x, y), (x + w, y + h), PALETTE["bar_bg"], -1)
    fill = int(w * min(value / max_val, 1.0))
    cv2.rectangle(frame, (x, y), (x + fill, y + h), color, -1)
    cv2.rectangle(frame, (x, y), (x + w, y + h), PALETTE["white"], 1)
    cv2.putText(frame, f"{label}: {value:.2f}", (x + 4, y + h - 4),
                cv2.FONT_HERSHEY_SIMPLEX, 0.45, PALETTE["white"], 1, cv2.LINE_AA)

def draw_hud(frame, ear, mar, head, ear_thresh, mar_thresh,
             frame_counter, fps, alert_state, yawn_state, nod_state,
             total_alerts, total_yawns, session_secs):
    H, W = frame.shape[:2]

    # Top status bar
    cv2.rectangle(frame, (0, 0), (W, 44), (10, 10, 10), -1)
    status_color = PALETTE["red"] if alert_state else PALETTE["green"]
    status_txt   = "WARNING: DROWSY!" if alert_state else "ALERT"
    cv2.putText(frame, status_txt, (10, 30),
                cv2.FONT_HERSHEY_DUPLEX, 0.9, status_color, 2, cv2.LINE_AA)
    cv2.putText(frame, f"FPS: {fps:.0f}", (W - 120, 30),
                cv2.FONT_HERSHEY_SIMPLEX, 0.6, PALETTE["white"], 1, cv2.LINE_AA)

    # Bottom panel
    panel_h = 130
    cv2.rectangle(frame, (0, H - panel_h), (W, H), (12, 12, 12), -1)

    ear_color = PALETTE["red"]   if ear < ear_thresh  else PALETTE["green"]
    mar_color = PALETTE["yellow"] if mar > mar_thresh else PALETTE["green"]
    head_color= PALETTE["yellow"] if nod_state        else PALETTE["green"]

    draw_bar(frame, 10, H - panel_h + 10, 180, 22, ear,  0.5, ear_color,  "EAR")
    draw_bar(frame, 10, H - panel_h + 40, 180, 22, mar,  1.2, mar_color,  "MAR (Yawn)")
    draw_bar(frame, 10, H - panel_h + 70, 180, 22, head, 0.8, head_color, "Head")

    sess = time.strftime("%H:%M:%S", time.gmtime(session_secs))
    lines = [
        f"Drowsy Alerts : {total_alerts}",
        f"Yawns Detected: {total_yawns}",
        f"Session Time  : {sess}",
        f"Frames (low EAR): {frame_counter}",
    ]
    for i, line in enumerate(lines):
        cv2.putText(frame, line, (210, H - panel_h + 20 + i * 26),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.52, PALETTE["white"], 1, cv2.LINE_AA)

    bx = W - 160
    if yawn_state:
        cv2.rectangle(frame, (bx, H - panel_h + 10), (bx + 140, H - panel_h + 38),
                      PALETTE["yellow"], -1)
        cv2.putText(frame, "YAWNING", (bx + 8, H - panel_h + 30),
                    cv2.FONT_HERSHEY_DUPLEX, 0.65, (0, 0, 0), 2, cv2.LINE_AA)
    if nod_state:
        cv2.rectangle(frame, (bx, H - panel_h + 48), (bx + 140, H - panel_h + 76),
                      PALETTE["red"], -1)
        cv2.putText(frame, "HEAD NOD", (bx + 8, H - panel_h + 68),
                    cv2.FONT_HERSHEY_DUPLEX, 0.65, PALETTE["white"], 2, cv2.LINE_AA)

def draw_alert_overlay(frame):
    overlay = frame.copy()
    cv2.rectangle(overlay, (0, 0), (frame.shape[1], frame.shape[0]), (0, 0, 200), -1)
    cv2.addWeighted(overlay, 0.35, frame, 0.65, 0, frame)
    H, W = frame.shape[:2]
    cv2.putText(frame, "WAKE UP!", (W // 2 - 160, H // 2 - 30),
                cv2.FONT_HERSHEY_DUPLEX, 2.0, (255, 255, 255), 4, cv2.LINE_AA)
    cv2.putText(frame, "DROWSINESS DETECTED", (W // 2 - 220, H // 2 + 40),
                cv2.FONT_HERSHEY_SIMPLEX, 0.9, (200, 200, 255), 2, cv2.LINE_AA)

def draw_landmarks(frame, landmarks, indices, color, w, h):
    for i in indices:
        x = int(landmarks[i].x * w)
        y = int(landmarks[i].y * h)
        cv2.circle(frame, (x, y), 2, color, -1)

# ────────────────────────────────────────────────
# Main detection loop — new MediaPipe API
# ────────────────────────────────────────────────

def run(camera=0, ear_thresh=0.25, ear_frames=20, mar_thresh=0.60,
        head_thresh=0.35, log_path="drowsiness_log.csv", use_sound=True):

    # ── Build FaceLandmarker using new Tasks API ──
    base_options = mp_python.BaseOptions(
        model_asset_path=None,   # uses bundled model
        delegate=mp_python.BaseOptions.Delegate.CPU
    )

    # Download bundled model if not present
    model_path = "face_landmarker.task"
    if not os.path.exists(model_path):
        print("[INFO] Downloading face_landmarker.task model (~5 MB)...")
        import urllib.request
        url = ("https://storage.googleapis.com/mediapipe-models/"
               "face_landmarker/face_landmarker/float16/latest/face_landmarker.task")
        urllib.request.urlretrieve(url, model_path)
        print("[INFO] Model downloaded.")

    options = mp_vision.FaceLandmarkerOptions(
        base_options=mp_python.BaseOptions(model_asset_path=model_path),
        output_face_blendshapes=False,
        output_facial_transformation_matrixes=False,
        num_faces=1,
        min_face_detection_confidence=0.6,
        min_face_presence_confidence=0.6,
        min_tracking_confidence=0.6,
    )
    detector = mp_vision.FaceLandmarker.create_from_options(options)

    cap = cv2.VideoCapture(camera)
    if not cap.isOpened():
        print(f"[ERROR] Cannot open camera {camera}")
        return

    cap.set(cv2.CAP_PROP_FRAME_WIDTH,  1280)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)

    alert_engine = AlertEngine(use_sound)
    logger       = EventLogger(log_path)

    ear_counter       = 0
    alert_active      = False
    yawn_active       = False
    nod_active        = False
    total_alerts      = 0
    total_yawns       = 0
    start_time        = time.time()
    fps_counter       = 0
    fps_timer         = time.time()
    fps               = 0.0
    head_baseline     = None
    baseline_buf      = []
    BASELINE_FRAMES   = 30

    print("[INFO] Drowsiness Detection started. Press 'q' to quit, 'r' to reset baseline.")

    while True:
        ret, frame = cap.read()
        if not ret:
            break

        frame  = cv2.flip(frame, 1)
        H, W   = frame.shape[:2]
        rgb    = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)

        # New API: wrap in mp.Image then detect
        mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
        result   = detector.detect(mp_image)

        ear = mar = head = 0.0

        if result.face_landmarks:
            lm = result.face_landmarks[0]   # list of NormalizedLandmark

            left_ear  = eye_aspect_ratio(lm, LEFT_EYE,  W, H)
            right_ear = eye_aspect_ratio(lm, RIGHT_EYE, W, H)
            ear       = (left_ear + right_ear) / 2.0
            mar       = mouth_aspect_ratio(lm, W, H)
            head      = head_tilt_ratio(lm, W, H)

            # Build head baseline
            if head_baseline is None:
                baseline_buf.append(head)
                if len(baseline_buf) >= BASELINE_FRAMES:
                    head_baseline = float(np.median(baseline_buf))
                    print(f"[INFO] Head baseline set: {head_baseline:.3f}")

            nod_active = (head_baseline is not None and
                          head < head_baseline * head_thresh)

            # Draw landmarks
            draw_landmarks(frame, lm, LEFT_EYE,  PALETTE["green"], W, H)
            draw_landmarks(frame, lm, RIGHT_EYE, PALETTE["green"], W, H)
            draw_landmarks(frame, lm,
                           [MOUTH_TOP, MOUTH_BOTTOM, MOUTH_LEFT, MOUTH_RIGHT],
                           PALETTE["yellow"], W, H)

            # Drowsiness decision
            if ear < ear_thresh:
                ear_counter += 1
                if ear_counter >= ear_frames and not alert_active:
                    alert_active = True
                    total_alerts += 1
                    logger.log("DROWSY_ALERT", ear=ear, mar=mar, head=head)
            else:
                if alert_active:
                    alert_active = False
                    alert_engine.stop()
                ear_counter = 0

            # Yawn decision
            if mar > mar_thresh:
                if not yawn_active:
                    yawn_active = True
                    total_yawns += 1
                    logger.log("YAWN", ear=ear, mar=mar, head=head)
            else:
                yawn_active = False

        if alert_active:
            draw_alert_overlay(frame)
            alert_engine.play()

        draw_hud(frame, ear, mar, head,
                 ear_thresh, mar_thresh,
                 ear_counter, fps, alert_active, yawn_active, nod_active,
                 total_alerts, total_yawns, int(time.time() - start_time))

        fps_counter += 1
        if time.time() - fps_timer >= 1.0:
            fps         = fps_counter / (time.time() - fps_timer)
            fps_counter = 0
            fps_timer   = time.time()

        cv2.imshow("Driver Drowsiness Detection", frame)
        key = cv2.waitKey(1) & 0xFF
        if key == ord("q"):
            break
        elif key == ord("r"):
            baseline_buf.clear()
            head_baseline = None
            print("[INFO] Head baseline reset.")

    cap.release()
    cv2.destroyAllWindows()
    detector.close()
    logger.log("SESSION_END")
    print(f"[INFO] Done. Log saved to '{log_path}'.")

# ────────────────────────────────────────────────
if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Driver Drowsiness Detection")
    parser.add_argument("--camera",      type=int,   default=0)
    parser.add_argument("--ear-thresh",  type=float, default=0.25)
    parser.add_argument("--ear-frames",  type=int,   default=20)
    parser.add_argument("--mar-thresh",  type=float, default=0.60)
    parser.add_argument("--head-thresh", type=float, default=0.35)
    parser.add_argument("--log",         type=str,   default="drowsiness_log.csv")
    parser.add_argument("--no-sound",    action="store_true")
    args = parser.parse_args()

    run(
        camera      = args.camera,
        ear_thresh  = args.ear_thresh,
        ear_frames  = args.ear_frames,
        mar_thresh  = args.mar_thresh,
        head_thresh = args.head_thresh,
        log_path    = args.log,
        use_sound   = not args.no_sound,
    )
    