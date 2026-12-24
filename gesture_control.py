"""
Open/Fist Slide Controller for Windows 11 (Owner Face Lock Edition)
==================================================================
Minimal, low-CPU webcam presenter using OpenCV, MediaPipe Hands, and PyAutoGUI.

State-transition slide control:
- Open Palm -> Closed Fist  -> Next Slide          (`right` arrow)
- Closed Fist -> Open Palm  -> Previous Slide/Page (`left` arrow)

Drop your hand out of frame (or wait briefly) to reset the starting pose
without triggering a slide change.

Includes owner face lock (OpenCV YuNet + SFace) so only the registered laptop
owner's gestures change slides. Set `"require_owner_face": false` in `config.json`
to allow any presenter.

Controls:
- R (preview) / F10 (global) : Register / re-register owner face
- U (preview)                : Clear saved owner face profile
- Q / Esc (preview)          : Quit cleanly
"""

from __future__ import annotations

import ctypes
import json
import math
import sys
import time
import urllib.error
import urllib.request
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import cv2
import numpy as np
import pyautogui

# Safety & zero artificial sleep delay
pyautogui.FAILSAFE = True
pyautogui.PAUSE = 0.0

# ---------------------------------------------------------------------------
# Model Files & Download URLs
# ---------------------------------------------------------------------------
MODEL_FILENAME = "hand_landmarker.task"
MODEL_DOWNLOAD_URL = (
    "https://storage.googleapis.com/mediapipe-models/hand_landmarker/"
    "hand_landmarker/float16/1/hand_landmarker.task"
)

YUNET_MODEL_FILENAME = "face_detection_yunet_2023mar.onnx"
YUNET_MODEL_URL = (
    "https://github.com/opencv/opencv_zoo/raw/main/models/"
    "face_detection_yunet/face_detection_yunet_2023mar.onnx"
)

SFACE_MODEL_FILENAME = "face_recognition_sface_2021dec.onnx"
SFACE_MODEL_URL = (
    "https://github.com/opencv/opencv_zoo/raw/main/models/"
    "face_recognition_sface/face_recognition_sface_2021dec.onnx"
)

OWNER_PROFILE_FILENAME = "owner_face.json"

# 21-landmark hand skeleton (defined locally — no dependency on deprecated mp.solutions)
HAND_CONNECTIONS: Tuple[Tuple[int, int], ...] = (
    (0, 1), (1, 2), (2, 3), (3, 4),
    (0, 5), (5, 6), (6, 7), (7, 8),
    (0, 9), (9, 10), (10, 11), (11, 12),
    (0, 13), (13, 14), (14, 15), (15, 16),
    (0, 17), (17, 18), (18, 19), (19, 20),
    (5, 9), (9, 13), (13, 17),
)

WRIST = 0
THUMB_IP, THUMB_TIP = 3, 4
INDEX_MCP, INDEX_PIP, INDEX_TIP = 5, 6, 8
MIDDLE_MCP, MIDDLE_PIP, MIDDLE_TIP = 9, 10, 12
RING_MCP, RING_PIP, RING_TIP = 13, 14, 16
PINKY_MCP, PINKY_PIP, PINKY_TIP = 17, 18, 20

VK_F10 = 0x79

# ---------------------------------------------------------------------------
# Default Configuration (auto-saved to config.json)
# ---------------------------------------------------------------------------
DEFAULT_CONFIG: Dict[str, object] = {
    # Camera settings (low resolution keeps CPU usage minimal)
    "camera_index": 0,
    "frame_width": 640,
    "frame_height": 480,
    "target_fps": 30,

    # MediaPipe detection / tracking
    "max_hands": 2,
    "min_detection_confidence": 0.60,
    "min_presence_confidence": 0.55,
    "min_tracking_confidence": 0.55,

    # Open-Palm <-> Closed-Fist transition settings
    "pose_confirm_frames": 2,          # Consecutive frames to confirm OPEN or FIST
    "transition_cooldown": 0.80,       # Minimum seconds between slide triggers

    # Owner face recognition (uses saved owner_face.json when enabled)
    "require_owner_face": True,
    "owner_match_threshold": 0.40,
    "owner_enroll_samples": 12,
    "owner_verify_interval_frames": 4,  # Slightly lower frequency for even lower CPU
    "owner_missing_grace_seconds": 1.20,
    "owner_face_min_score": 0.72,
    "owner_min_enroll_face_px": 60,
    "owner_hand_max_dist": 4.2,

    # Minimal preview window
    "preview_window_name": "Slide Control - Open/Fist (Q Quit)",
    "preview_scale": 1.0,
    "max_read_failures": 30,
}


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------
def get_app_dir() -> Path:
    if getattr(sys, "frozen", False):
        return Path(sys.executable).resolve().parent
    return Path(__file__).resolve().parent


def get_bundled_resource_path(filename: str) -> Optional[Path]:
    candidates: List[Path] = []
    meipass = getattr(sys, "_MEIPASS", None)
    if meipass:
        candidates.append(Path(meipass) / filename)
    candidates.append(get_app_dir() / filename)
    candidates.append(Path.cwd() / filename)
    for path in candidates:
        if path.is_file():
            return path
    return None


def ensure_model_file(filename: str, url: str, min_bytes: int, label: str) -> Path:
    found = get_bundled_resource_path(filename)
    if found is not None and found.stat().st_size >= min_bytes:
        return found

    target = get_app_dir() / filename
    print(f"[Model] Downloading '{filename}' ({label}, one-time setup)...")
    try:
        def _progress(block_num: int, block_size: int, total_size: int) -> None:
            if total_size > 0:
                pct = min(100, int(block_num * block_size * 100 / total_size))
                print(f"\r[Model] {filename}: {pct:3d}%", end="", flush=True)

        tmp_target = target.with_name(f"{filename}.part")
        req = urllib.request.Request(
            url,
            headers={"User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64)"},
        )
        with urllib.request.urlopen(req, timeout=60) as resp:
            total = int(resp.headers.get("Content-Length", "0") or "0")
            downloaded = 0
            chunk_size = 64 * 1024
            block_num = 0
            with tmp_target.open("wb") as out:
                while True:
                    chunk = resp.read(chunk_size)
                    if not chunk:
                        break
                    out.write(chunk)
                    downloaded += len(chunk)
                    block_num += 1
                    _progress(block_num, chunk_size, total)
        print()

        if tmp_target.stat().st_size < min_bytes:
            tmp_target.unlink(missing_ok=True)
            raise RuntimeError(f"Downloaded '{filename}' is too small ({downloaded} bytes).")

        tmp_target.replace(target)
        print(f"[Model] Saved {filename} to {target}")
        return target
    except (urllib.error.URLError, OSError, RuntimeError) as exc:
        raise RuntimeError(
            f"Failed to download '{filename}' from {url}\nError: {exc}\n"
            f"Place it manually at {target}."
        ) from exc


def clamp(value: float, low: float, high: float) -> float:
    return max(low, min(high, value))


def l2_normalize(vec: np.ndarray) -> np.ndarray:
    arr = np.asarray(vec, dtype=np.float32).reshape(-1)
    norm = float(np.linalg.norm(arr))
    return arr / norm if norm >= 1e-8 else arr


def load_config() -> Dict[str, object]:
    config = dict(DEFAULT_CONFIG)
    cfg_path = get_app_dir() / "config.json"

    if cfg_path.is_file():
        try:
            with cfg_path.open("r", encoding="utf-8") as f:
                user_cfg = json.load(f)
            if isinstance(user_cfg, dict):
                for key, value in user_cfg.items():
                    if key in config:
                        config[key] = value
            print(f"[Config] Loaded settings from {cfg_path}")
        except Exception as exc:
            print(f"[Config] Could not read {cfg_path} ({exc}). Using defaults.")
    else:
        try:
            with cfg_path.open("w", encoding="utf-8") as f:
                json.dump(config, f, indent=2)
            print(f"[Config] Created default config at {cfg_path}")
        except Exception as exc:
            print(f"[Config] Could not write {cfg_path} ({exc}).")

    config["pose_confirm_frames"] = max(1, min(10, int(config["pose_confirm_frames"])))
    config["transition_cooldown"] = clamp(float(config["transition_cooldown"]), 0.25, 3.0)
    config["owner_match_threshold"] = clamp(float(config["owner_match_threshold"]), 0.20, 0.85)
    config["owner_enroll_samples"] = max(5, min(30, int(config["owner_enroll_samples"])))
    config["owner_verify_interval_frames"] = max(1, min(15, int(config["owner_verify_interval_frames"])))
    config["owner_missing_grace_seconds"] = clamp(float(config["owner_missing_grace_seconds"]), 0.0, 10.0)
    config["preview_scale"] = clamp(float(config["preview_scale"]), 0.5, 2.0)
    config["max_hands"] = max(1, min(4, int(config["max_hands"])))
    return config


# ---------------------------------------------------------------------------
# Landmark Data & Open-Palm Check
# ---------------------------------------------------------------------------
@dataclass
class Landmark:
    x: float
    y: float
    z: float = 0.0


@dataclass
class FaceInfo:
    box: Tuple[int, int, int, int]
    norm_box: Tuple[float, float, float, float]
    score: float
    similarity: float
    is_owner: bool


def dist2d(a: Landmark, b: Landmark) -> float:
    return math.hypot(a.x - b.x, a.y - b.y)


def hand_scale(landmarks: List[Landmark]) -> float:
    return max(dist2d(landmarks[WRIST], landmarks[MIDDLE_MCP]), 1e-4)


def classify_hand_pose(landmarks: List[Landmark]) -> Optional[str]:
    """
    Classify hand pose with a deadband between OPEN and FIST to avoid flicker:
    - 'open': All 4 fingers extended + thumb extended.
    - 'fist': All 4 fingers curled tightly toward the palm.
    - None  : Halfway / transition / ambiguous pose.
    """
    wrist = landmarks[WRIST]
    scale = hand_scale(landmarks)

    def is_extended(tip_idx: int, pip_idx: int, mcp_idx: int) -> bool:
        d_tip = dist2d(wrist, landmarks[tip_idx])
        d_pip = dist2d(wrist, landmarks[pip_idx])
        d_mcp = dist2d(wrist, landmarks[mcp_idx])
        return d_tip > d_pip * 1.10 and d_tip > d_mcp * 1.22

    def is_curled(tip_idx: int, pip_idx: int) -> bool:
        d_tip = dist2d(wrist, landmarks[tip_idx])
        d_pip = dist2d(wrist, landmarks[pip_idx])
        return d_tip < d_pip * 1.05

    thumb_extended = (
        dist2d(landmarks[THUMB_TIP], landmarks[PINKY_MCP])
        > dist2d(landmarks[THUMB_IP], landmarks[PINKY_MCP]) * 1.06
        and dist2d(landmarks[THUMB_TIP], landmarks[INDEX_MCP]) > scale * 0.40
    )

    ext_count = sum([
        is_extended(INDEX_TIP, INDEX_PIP, INDEX_MCP),
        is_extended(MIDDLE_TIP, MIDDLE_PIP, MIDDLE_MCP),
        is_extended(RING_TIP, RING_PIP, RING_MCP),
        is_extended(PINKY_TIP, PINKY_PIP, PINKY_MCP),
    ])
    curled_count = sum([
        is_curled(INDEX_TIP, INDEX_PIP),
        is_curled(MIDDLE_TIP, MIDDLE_PIP),
        is_curled(RING_TIP, RING_PIP),
        is_curled(PINKY_TIP, PINKY_PIP),
    ])

    if ext_count == 4 and thumb_extended:
        return "open"
    if curled_count == 4:
        return "fist"
    return None


# ---------------------------------------------------------------------------
# Owner Face Verification (OpenCV YuNet + SFace)
# ---------------------------------------------------------------------------
class OwnerFaceVerifier:
    def __init__(self, config: Dict[str, object]) -> None:
        self.cfg = config
        self.enabled: bool = bool(config["require_owner_face"])
        self.profile_path = get_app_dir() / OWNER_PROFILE_FILENAME
        self.owner_embedding: Optional[np.ndarray] = None

        self._detector = None
        self._recognizer = None
        self._input_size: Tuple[int, int] = (0, 0)
        self._frame_counter = 0

        self.faces: List[FaceInfo] = []
        self.owner_present: bool = False
        self.owner_authorized: bool = not self.enabled
        self._last_owner_seen_time: float = -1e9
        self._last_owner_norm_box: Optional[Tuple[float, float, float, float]] = None

        self.enrolling: bool = False
        self._enroll_samples: List[np.ndarray] = []
        self.enroll_message: str = ""

        if not self.enabled:
            print("[OwnerAuth] Disabled in config.json — accepting any hand.")
            return

        if not hasattr(cv2, "FaceDetectorYN") or not hasattr(cv2, "FaceRecognizerSF"):
            raise RuntimeError("OpenCV build lacks FaceDetectorYN / FaceRecognizerSF.")

        yunet_path = ensure_model_file(
            YUNET_MODEL_FILENAME, YUNET_MODEL_URL, min_bytes=100_000, label="~0.2 MB"
        )
        sface_path = ensure_model_file(
            SFACE_MODEL_FILENAME, SFACE_MODEL_URL, min_bytes=5_000_000, label="~37 MB"
        )

        self._input_size = (int(config["frame_width"]), int(config["frame_height"]))
        self._detector = cv2.FaceDetectorYN.create(
            str(yunet_path), "", self._input_size, float(config["owner_face_min_score"]), 0.30, 5000
        )
        self._recognizer = cv2.FaceRecognizerSF.create(str(sface_path), "")
        print("[OwnerAuth] YuNet + SFace ready.")
        self._load_owner_profile()

    @property
    def is_registered(self) -> bool:
        return self.owner_embedding is not None

    @property
    def enroll_target(self) -> int:
        return int(self.cfg["owner_enroll_samples"])

    @property
    def enroll_progress(self) -> float:
        if not self.enrolling:
            return 0.0
        return clamp(len(self._enroll_samples) / max(self.enroll_target, 1), 0.0, 1.0)

    def _load_owner_profile(self) -> None:
        if not self.profile_path.is_file():
            print("[OwnerAuth] No owner face saved. Press R (or F10) to register.")
            return
        try:
            data = json.loads(self.profile_path.read_text(encoding="utf-8"))
            emb = l2_normalize(np.asarray(data["embedding"], dtype=np.float32))
            if emb.size != 128:
                raise ValueError(f"Expected 128-D embedding, got {emb.size}")
            self.owner_embedding = emb
            print(f"[OwnerAuth] Loaded owner face from {self.profile_path}")
        except Exception as exc:
            print(f"[OwnerAuth] Failed to load {self.profile_path}: {exc}")
            self.owner_embedding = None

    def _save_owner_profile(self, embedding: np.ndarray, sample_count: int) -> None:
        payload = {
            "model": "SFace_2021dec",
            "samples": sample_count,
            "registered_at": datetime.now().isoformat(timespec="seconds"),
            "embedding": [round(float(x), 7) for x in embedding.tolist()],
        }
        try:
            self.profile_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
            print(f"[OwnerAuth] Saved owner face to {self.profile_path}")
        except Exception as exc:
            print(f"[OwnerAuth] Could not save profile ({exc}).")

    def start_enrollment(self) -> None:
        if not self.enabled or self._detector is None or self._recognizer is None:
            return
        self.enrolling = True
        self._enroll_samples = []
        self.enroll_message = "Look at camera (owner only)"
        print("[OwnerAuth] Registration started — keep only owner in frame.")

    def clear_owner_profile(self) -> None:
        self.owner_embedding = None
        self.enrolling = False
        self._enroll_samples = []
        self.owner_present = False
        self.owner_authorized = False
        self._last_owner_seen_time = -1e9
        self._last_owner_norm_box = None
        try:
            self.profile_path.unlink(missing_ok=True)
        except Exception:
            pass
        print("[OwnerAuth] Owner face cleared. Press R / F10 to register again.")

    def _detect_and_embed(
        self, frame_bgr: np.ndarray, compute_embedding: bool = True
    ) -> List[Tuple[FaceInfo, Optional[np.ndarray]]]:
        h, w = frame_bgr.shape[:2]
        if (w, h) != self._input_size:
            self._input_size = (w, h)
            self._detector.setInputSize(self._input_size)

        _, raw_faces = self._detector.detect(frame_bgr)
        if raw_faces is None or len(raw_faces) == 0:
            return []

        results: List[Tuple[FaceInfo, Optional[np.ndarray]]] = []
        for raw in raw_faces:
            fx, fy, fw, fh = [float(v) for v in raw[:4]]
            score = float(raw[-1])
            x1 = max(0, int(round(fx)))
            y1 = max(0, int(round(fy)))
            x2 = min(w, int(round(fx + fw)))
            y2 = min(h, int(round(fy + fh)))
            bw = max(x2 - x1, 1)
            bh = max(y2 - y1, 1)

            emb: Optional[np.ndarray] = None
            if compute_embedding:
                aligned = self._recognizer.alignCrop(frame_bgr, raw)
                emb = l2_normalize(self._recognizer.feature(aligned))

            results.append(
                (FaceInfo((x1, y1, bw, bh), (x1 / w, y1 / h, bw / w, bh / h), score, 0.0, False), emb)
            )
        return results

    def update(self, frame_bgr: np.ndarray, now: float) -> Tuple[bool, Optional[str]]:
        if not self.enabled:
            self.owner_authorized = True
            return True, None

        self._frame_counter += 1
        interval = int(self.cfg["owner_verify_interval_frames"])

        if self.enrolling:
            detections = self._detect_and_embed(frame_bgr, compute_embedding=True)
            self.faces = [d[0] for d in detections]
            self.owner_authorized = False
            self.owner_present = False

            if len(detections) == 0:
                self.enroll_message = "No face found — look at camera"
                return False, None
            if len(detections) > 1:
                self.enroll_message = "Multiple faces! Keep ONLY owner in frame"
                return False, None

            info, emb = detections[0]
            if info.box[2] < int(self.cfg["owner_min_enroll_face_px"]):
                self.enroll_message = "Move closer to the camera"
                return False, None

            self._enroll_samples.append(emb)  # type: ignore[arg-type]
            count = len(self._enroll_samples)
            target = self.enroll_target
            self.enroll_message = f"Registering owner... {count}/{target}"

            if count >= target:
                centroid = l2_normalize(np.mean(np.stack(self._enroll_samples, axis=0), axis=0))
                self.owner_embedding = centroid
                self._save_owner_profile(centroid, count)
                self.enrolling = False
                self._enroll_samples = []
                self.enroll_message = ""
                self._last_owner_seen_time = now
                self._last_owner_norm_box = info.norm_box
                self.owner_present = True
                self.owner_authorized = True
                return True, "Owner Face Registered!"
            return False, None

        if self.owner_embedding is None:
            if self._frame_counter % max(interval, 2) == 1:
                detections = self._detect_and_embed(frame_bgr, compute_embedding=False)
                self.faces = [d[0] for d in detections]
            self.owner_present = False
            self.owner_authorized = False
            return False, None

        if self._frame_counter % interval == 1 or not self.faces:
            detections = self._detect_and_embed(frame_bgr, compute_embedding=True)
            threshold = float(self.cfg["owner_match_threshold"])
            best_idx: Optional[int] = None
            best_sim = -1.0
            faces_out: List[FaceInfo] = []

            for idx, (info, emb) in enumerate(detections):
                sim = float(np.dot(self.owner_embedding, emb))  # type: ignore[arg-type]
                info.similarity = sim
                if sim >= threshold and sim > best_sim:
                    best_sim = sim
                    best_idx = idx
                faces_out.append(info)

            if best_idx is not None:
                faces_out[best_idx].is_owner = True
                self.owner_present = True
                self._last_owner_seen_time = now
                self._last_owner_norm_box = faces_out[best_idx].norm_box
            else:
                self.owner_present = False
            self.faces = faces_out

        grace = float(self.cfg["owner_missing_grace_seconds"])
        self.owner_authorized = self.owner_present or ((now - self._last_owner_seen_time) <= grace)
        return self.owner_authorized, None

    @staticmethod
    def _torso_distance(
        hx: float, hy: float, norm_box: Tuple[float, float, float, float]
    ) -> float:
        fx, fy, fw, fh = norm_box
        cx = fx + fw * 0.5
        anchor_y = fy + fh * 1.35
        scale = max(fh, 0.08)
        return math.hypot((hx - cx) * 1.20, (hy - anchor_y) * 0.90) / scale

    def filter_owner_hands(
        self, hands: List[List[Landmark]]
    ) -> Tuple[List[int], Dict[int, str]]:
        if not hands:
            return [], {}
        if not self.enabled:
            return list(range(len(hands))), {}
        if not self.owner_authorized:
            label = "REGISTER FACE" if not self.is_registered else "LOCKED"
            return [], {i: label for i in range(len(hands))}

        owner_box: Optional[Tuple[float, float, float, float]] = None
        other_boxes: List[Tuple[float, float, float, float]] = []
        for f in self.faces:
            if f.is_owner:
                owner_box = f.norm_box
            else:
                other_boxes.append(f.norm_box)

        if owner_box is None:
            owner_box = self._last_owner_norm_box
        if owner_box is None:
            return [], {i: "NO OWNER" for i in range(len(hands))}

        max_dist = float(self.cfg["owner_hand_max_dist"])
        owner_indices: List[int] = []
        rejected: Dict[int, str] = {}

        for idx, lm in enumerate(hands):
            hx, hy = lm[MIDDLE_MCP].x, lm[MIDDLE_MCP].y
            d_owner = self._torso_distance(hx, hy, owner_box)
            closer_to_other = any(
                self._torso_distance(hx, hy, ob) < d_owner * 0.92 for ob in other_boxes
            )
            if closer_to_other or (d_owner > max_dist and other_boxes):
                rejected[idx] = "NOT OWNER"
            elif d_owner > max_dist * 1.45:
                rejected[idx] = "TOO FAR"
            else:
                owner_indices.append(idx)

        return owner_indices, rejected


# ---------------------------------------------------------------------------
# Global F10 Hotkey for Face Registration (Windows)
# ---------------------------------------------------------------------------
def poll_f10(prev_state: bool) -> Tuple[bool, bool]:
    if sys.platform != "win32":
        return False, False
    down = bool(ctypes.windll.user32.GetAsyncKeyState(VK_F10) & 0x8000)
    return (down and not prev_state), down


# ---------------------------------------------------------------------------
# Unified MediaPipe Hand Tracker (Tasks API or legacy mp.solutions)
# ---------------------------------------------------------------------------
class HandTracker:
    def __init__(
        self,
        max_hands: int,
        min_detection_confidence: float,
        min_presence_confidence: float,
        min_tracking_confidence: float,
    ) -> None:
        import mediapipe as mp

        self._mp = mp
        self._mode = "tasks"
        self._legacy_hands = None
        self._landmarker = None
        self._start_mono = time.monotonic()
        self._last_ts_ms = -1

        if hasattr(mp, "solutions") and hasattr(mp.solutions, "hands"):
            self._mode = "solutions"
            self._legacy_hands = mp.solutions.hands.Hands(
                static_image_mode=False,
                max_num_hands=max_hands,
                model_complexity=0,
                min_detection_confidence=min_detection_confidence,
                min_tracking_confidence=min_tracking_confidence,
            )
            print("[MediaPipe] Using legacy `mp.solutions.hands` backend.")
        else:
            from mediapipe.tasks import python as mp_python
            from mediapipe.tasks.python import vision as mp_vision

            model_path = ensure_model_file(
                MODEL_FILENAME, MODEL_DOWNLOAD_URL, min_bytes=1_000_000, label="~7.8 MB"
            )
            options = mp_vision.HandLandmarkerOptions(
                base_options=mp_python.BaseOptions(model_asset_buffer=model_path.read_bytes()),
                running_mode=mp_vision.RunningMode.VIDEO,
                num_hands=max_hands,
                min_hand_detection_confidence=min_detection_confidence,
                min_hand_presence_confidence=min_presence_confidence,
                min_tracking_confidence=min_tracking_confidence,
            )
            self._landmarker = mp_vision.HandLandmarker.create_from_options(options)
            print("[MediaPipe] Using modern `tasks.vision.HandLandmarker` backend.")

    def detect(self, frame_bgr: np.ndarray) -> List[List[Landmark]]:
        rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
        if self._mode == "solutions":
            rgb.flags.writeable = False
            result = self._legacy_hands.process(rgb)
            if not result.multi_hand_landmarks:
                return []
            return [
                [Landmark(lm.x, lm.y, lm.z) for lm in h.landmark]
                for h in result.multi_hand_landmarks
            ]

        mp_image = self._mp.Image(image_format=self._mp.ImageFormat.SRGB, data=rgb)
        ts_ms = int((time.monotonic() - self._start_mono) * 1000.0)
        if ts_ms <= self._last_ts_ms:
            ts_ms = self._last_ts_ms + 1
        self._last_ts_ms = ts_ms

        result = self._landmarker.detect_for_video(mp_image, ts_ms)
        if not result.hand_landmarks:
            return []
        return [[Landmark(lm.x, lm.y, lm.z) for lm in h] for h in result.hand_landmarks]

    def close(self) -> None:
        if self._legacy_hands is not None:
            try:
                self._legacy_hands.close()
            except Exception:
                pass
            self._legacy_hands = None
        if self._landmarker is not None:
            try:
                self._landmarker.close()
            except Exception:
                pass
            self._landmarker = None


# ---------------------------------------------------------------------------
# Open Palm <-> Closed Fist Slide Controller
# ---------------------------------------------------------------------------
class OpenFistSlideController:
    """
    Triggers slide changes on confirmed OPEN <-> FIST transitions:
    - Open Palm -> Closed Fist  -> Next Slide          ('right' arrow)
    - Closed Fist -> Open Palm  -> Previous Slide/Page ('left' arrow)
    """

    def __init__(self, config: Dict[str, object]) -> None:
        self.cfg = config
        self._committed_pose: Optional[str] = None
        self._pending_pose: Optional[str] = None
        self._pending_count: int = 0
        self._last_trigger_time: float = -1e9
        self._last_palm_pos: Optional[Tuple[float, float]] = None

        self.current_pose: Optional[str] = None
        self.last_action: str = "Show OPEN or FIST"
        self.flash_until: float = 0.0

    def reset_history(self) -> None:
        self._committed_pose = None
        self._pending_pose = None
        self._pending_count = 0
        self.current_pose = None

    def select_primary_hand(
        self, hands: List[List[Landmark]], candidate_indices: List[int]
    ) -> Tuple[Optional[int], Optional[List[Landmark]]]:
        if not candidate_indices:
            self._last_palm_pos = None
            return None, None
        if len(candidate_indices) == 1:
            idx = candidate_indices[0]
            lm = hands[idx]
            self._last_palm_pos = (lm[MIDDLE_MCP].x, lm[MIDDLE_MCP].y)
            return idx, lm

        best_idx = candidate_indices[0]
        best_score = -1.0
        for idx in candidate_indices:
            lm = hands[idx]
            score = hand_scale(lm)
            cx, cy = lm[MIDDLE_MCP].x, lm[MIDDLE_MCP].y
            if self._last_palm_pos is not None:
                if math.hypot(cx - self._last_palm_pos[0], cy - self._last_palm_pos[1]) < 0.20:
                    score *= 1.20
            if score > best_score:
                best_score = score
                best_idx = idx

        chosen = hands[best_idx]
        self._last_palm_pos = (chosen[MIDDLE_MCP].x, chosen[MIDDLE_MCP].y)
        return best_idx, chosen

    def in_cooldown(self, now: float) -> bool:
        return (now - self._last_trigger_time) < float(self.cfg["transition_cooldown"])

    def process(self, landmarks: Optional[List[Landmark]], now: float) -> Optional[str]:
        """
        Process primary hand landmarks.
        Returns `'Next Slide'`, `'Previous Slide'`, or `None`.
        """
        # Hand left the frame -> reset state so re-entry never fires a false slide.
        if landmarks is None:
            self.reset_history()
            return None

        pose = classify_hand_pose(landmarks)
        self.current_pose = pose

        # Ignore ambiguous / halfway transition frames without resetting committed state.
        if pose is None:
            self._pending_pose = None
            self._pending_count = 0
            return None

        # Debounce: require N consecutive frames of the same pose to confirm.
        if pose == self._pending_pose:
            self._pending_count += 1
        else:
            self._pending_pose = pose
            self._pending_count = 1

        if self._pending_count < int(self.cfg["pose_confirm_frames"]):
            return None

        # First confirmed pose since entering the frame just sets the baseline.
        if self._committed_pose is None:
            self._committed_pose = pose
            return None

        # No change from committed pose.
        if pose == self._committed_pose:
            return None

        # Pose changed (open <-> fist): respect cooldown before triggering.
        if self.in_cooldown(now):
            return None

        prev_pose = self._committed_pose
        self._committed_pose = pose
        self._last_trigger_time = now

        if prev_pose == "open" and pose == "fist":
            pyautogui.press("right", _pause=False)
            self.last_action = "Next Slide"
        elif prev_pose == "fist" and pose == "open":
            pyautogui.press("left", _pause=False)
            self.last_action = "Previous Slide"
        else:
            return None

        self.flash_until = now + 0.85
        print(f"[Slide] {prev_pose.upper()} -> {pose.upper()} : {self.last_action}")
        return self.last_action


# ---------------------------------------------------------------------------
# Minimal Preview Renderer
# ---------------------------------------------------------------------------
def draw_skeleton(
    canvas: np.ndarray,
    landmarks: List[Landmark],
    is_primary: bool,
    current_pose: Optional[str],
    reject_label: Optional[str] = None,
) -> None:
    h, w = canvas.shape[:2]
    pts = [(int(lm.x * w), int(lm.y * h)) for lm in landmarks]

    if reject_label:
        bone_color, joint_color, thick = (75, 75, 180), (85, 85, 210), 1
    elif is_primary and current_pose == "open":
        bone_color, joint_color, thick = (80, 230, 120), (60, 255, 150), 2
    elif is_primary and current_pose == "fist":
        bone_color, joint_color, thick = (0, 195, 255), (0, 230, 255), 2
    elif is_primary:
        bone_color, joint_color, thick = (180, 180, 180), (140, 140, 140), 1
    else:
        bone_color, joint_color, thick = (100, 100, 100), (100, 100, 100), 1

    for a, b in HAND_CONNECTIONS:
        cv2.line(canvas, pts[a], pts[b], bone_color, thick, cv2.LINE_AA)
    for pt in pts:
        cv2.circle(canvas, pt, 2, joint_color, -1, cv2.LINE_AA)

    if reject_label:
        tx, ty = pts[MIDDLE_MCP]
        cv2.putText(
            canvas, reject_label, (max(tx - 32, 4), max(ty - 10, 56)),
            cv2.FONT_HERSHEY_SIMPLEX, 0.42, (110, 110, 255), 1, cv2.LINE_AA,
        )
    elif is_primary and current_pose in ("open", "fist"):
        tx, ty = pts[MIDDLE_MCP]
        label = "OPEN" if current_pose == "open" else "FIST"
        cv2.putText(
            canvas, label, (max(tx - 18, 4), max(ty - 12, 56)),
            cv2.FONT_HERSHEY_SIMPLEX, 0.50, bone_color, 2, cv2.LINE_AA,
        )


def draw_faces(canvas: np.ndarray, verifier: OwnerFaceVerifier) -> None:
    for face in verifier.faces:
        x, y, fw, fh = face.box
        if verifier.enrolling:
            color, label = (0, 220, 255), "ENROLLING"
        elif not verifier.is_registered:
            color, label = (0, 185, 255), "PRESS R"
        elif face.is_owner:
            color, label = (60, 220, 100), f"OWNER ({face.similarity:.2f})"
        else:
            color, label = (70, 70, 235), f"OTHER ({face.similarity:.2f})"

        cv2.rectangle(canvas, (x, y), (x + fw, y + fh), color, 2, cv2.LINE_AA)
        cv2.putText(
            canvas, label, (x, max(y - 6, 52)),
            cv2.FONT_HERSHEY_SIMPLEX, 0.44, color, 1, cv2.LINE_AA,
        )


def render_preview(
    frame: np.ndarray,
    hands: List[List[Landmark]],
    primary_idx: Optional[int],
    rejected_hands: Dict[int, str],
    controller: OpenFistSlideController,
    verifier: OwnerFaceVerifier,
    fps: float,
    now: float,
) -> np.ndarray:
    canvas = frame.copy()
    h, w = canvas.shape[:2]

    if verifier.enabled:
        draw_faces(canvas, verifier)

    for idx, lm in enumerate(hands):
        if idx != primary_idx:
            draw_skeleton(canvas, lm, False, None, reject_label=rejected_hands.get(idx))
    if primary_idx is not None and primary_idx < len(hands):
        draw_skeleton(canvas, hands[primary_idx], True, controller.current_pose)

    # Minimal top status bar & footer
    overlay = canvas.copy()
    cv2.rectangle(overlay, (0, 0), (w, 40), (18, 18, 22), -1)
    cv2.rectangle(overlay, (0, h - 22), (w, h), (18, 18, 22), -1)
    cv2.addWeighted(overlay, 0.72, canvas, 0.28, 0, canvas)

    if verifier.enrolling:
        status, scolor = "SETUP", (0, 220, 255)
    elif verifier.enabled and not verifier.is_registered:
        status, scolor = "SETUP", (0, 185, 255)
    elif verifier.enabled and not verifier.owner_authorized:
        status, scolor = "LOCKED", (70, 70, 240)
    elif controller.in_cooldown(now):
        status, scolor = "WAIT", (60, 185, 255)
    else:
        status, scolor = "READY", (60, 225, 105)

    cv2.circle(canvas, (16, 20), 6, scolor, -1, cv2.LINE_AA)
    cv2.putText(canvas, status, (28, 25), cv2.FONT_HERSHEY_SIMPLEX, 0.50, scolor, 2, cv2.LINE_AA)

    action_color = (0, 235, 255) if now < controller.flash_until else (235, 235, 235)
    cv2.putText(
        canvas, controller.last_action, (108, 25),
        cv2.FONT_HERSHEY_SIMPLEX, 0.54, action_color, 2 if now < controller.flash_until else 1, cv2.LINE_AA,
    )

    fps_text = f"{fps:4.1f} FPS"
    (tw, _), _ = cv2.getTextSize(fps_text, cv2.FONT_HERSHEY_SIMPLEX, 0.45, 1)
    cv2.putText(canvas, fps_text, (w - tw - 10, 25), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (180, 215, 250), 1, cv2.LINE_AA)

    if verifier.enrolling:
        msg = verifier.enroll_message
        cv2.putText(canvas, msg, (14, 66), cv2.FONT_HERSHEY_SIMPLEX, 0.54, (0, 225, 255), 2, cv2.LINE_AA)
        bar_w = int(w * 0.50)
        bx, by = (w - bar_w) // 2, h - 42
        cv2.rectangle(canvas, (bx, by), (bx + bar_w, by + 10), (45, 45, 50), -1)
        cv2.rectangle(canvas, (bx, by), (bx + int(bar_w * verifier.enroll_progress), by + 10), (0, 220, 255), -1)
    elif verifier.enabled and not verifier.is_registered:
        cv2.putText(
            canvas, "Press R (or F10) to Register Owner Face",
            (14, 66), cv2.FONT_HERSHEY_SIMPLEX, 0.54, (0, 195, 255), 2, cv2.LINE_AA,
        )

    hint = "OPEN->FIST: Next  |  FIST->OPEN: Prev  |  R/F10: Face  |  Q: Quit"
    cv2.putText(canvas, hint, (10, h - 6), cv2.FONT_HERSHEY_SIMPLEX, 0.40, (200, 200, 205), 1, cv2.LINE_AA)

    scale = float(controller.cfg["preview_scale"])
    if abs(scale - 1.0) > 0.01:
        canvas = cv2.resize(canvas, (int(w * scale), int(h * scale)), interpolation=cv2.INTER_LINEAR)
    return canvas


# ---------------------------------------------------------------------------
# Camera & Main Loop
# ---------------------------------------------------------------------------
def open_camera(index: int, width: int, height: int, fps: int) -> cv2.VideoCapture:
    backend = cv2.CAP_DSHOW if sys.platform == "win32" else cv2.CAP_ANY
    cap = cv2.VideoCapture(index, backend)
    if not cap.isOpened():
        cap.release()
        cap = cv2.VideoCapture(index)
    if not cap.isOpened():
        raise RuntimeError(f"Could not open webcam (camera_index={index}).")

    cap.set(cv2.CAP_PROP_FRAME_WIDTH, width)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, height)
    cap.set(cv2.CAP_PROP_FPS, fps)
    cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
    return cap


def main() -> int:
    config = load_config()
    window_name = str(config["preview_window_name"])
    max_read_failures = int(config["max_read_failures"])

    print("=" * 60)
    print("  Open/Fist Slide Controller (Windows 11)")
    print("=" * 60)
    print("    Open Palm -> Closed Fist  -> Next Slide          (Right Arrow)")
    print("    Closed Fist -> Open Palm  -> Previous Slide/Page (Left Arrow)")
    print("  Controls:")
    print("    R / F10      -> Register owner face")
    print("    U            -> Clear saved owner face")
    print("    Q / Esc      -> Quit")
    print("=" * 60)

    controller = OpenFistSlideController(config)
    verifier = OwnerFaceVerifier(config)
    tracker = HandTracker(
        max_hands=int(config["max_hands"]),
        min_detection_confidence=float(config["min_detection_confidence"]),
        min_presence_confidence=float(config["min_presence_confidence"]),
        min_tracking_confidence=float(config["min_tracking_confidence"]),
    )
    cap = open_camera(
        int(config["camera_index"]),
        int(config["frame_width"]),
        int(config["frame_height"]),
        int(config["target_fps"]),
    )

    window_created = False
    prev_f10 = False
    read_failures = 0
    fps_ema = 0.0
    prev_t = time.perf_counter()

    try:
        while True:
            now = time.monotonic()

            f10_pressed, prev_f10 = poll_f10(prev_f10)
            if f10_pressed:
                controller.reset_history()
                verifier.start_enrollment()

            ok, frame = cap.read()
            if not ok or frame is None:
                read_failures += 1
                if read_failures >= max_read_failures:
                    print("[Error] Lost webcam feed. Exiting.")
                    break
                time.sleep(0.02)
                continue
            read_failures = 0

            # Mirror horizontally so left/right matches real-world movement
            frame = cv2.flip(frame, 1)

            t_curr = time.perf_counter()
            inst_fps = 1.0 / max(t_curr - prev_t, 1e-4)
            prev_t = t_curr
            fps_ema = inst_fps if fps_ema == 0.0 else (0.90 * fps_ema + 0.10 * inst_fps)

            _, enroll_toast = verifier.update(frame, now)
            if enroll_toast:
                controller.last_action = enroll_toast
                controller.flash_until = now + 1.5

            hands: List[List[Landmark]] = []
            primary_idx: Optional[int] = None
            primary_hand: Optional[List[Landmark]] = None
            rejected_hands: Dict[int, str] = {}

            if not verifier.enrolling and (not verifier.enabled or verifier.is_registered):
                hands = tracker.detect(frame)
                owner_indices, rejected_hands = verifier.filter_owner_hands(hands)
                primary_idx, primary_hand = controller.select_primary_hand(hands, owner_indices)

            try:
                controller.process(primary_hand, now)
            except pyautogui.FailSafeException:
                print("[Safety] PyAutoGUI FailSafe triggered. Exiting.")
                break

            preview = render_preview(
                frame, hands, primary_idx, rejected_hands, controller, verifier, fps_ema, now
            )
            if not window_created:
                cv2.namedWindow(window_name, cv2.WINDOW_NORMAL)
                cv2.resizeWindow(window_name, preview.shape[1], preview.shape[0])
                window_created = True
            cv2.imshow(window_name, preview)

            key = cv2.waitKey(1) & 0xFF
            if key in (ord("q"), ord("Q"), 27):
                break
            if key in (ord("r"), ord("R")):
                controller.reset_history()
                verifier.start_enrollment()
            elif key in (ord("u"), ord("U")):
                controller.reset_history()
                verifier.clear_owner_profile()
                controller.last_action = "Owner Face Cleared"
                controller.flash_until = now + 1.2

            try:
                if cv2.getWindowProperty(window_name, cv2.WND_PROP_VISIBLE) < 1:
                    break
            except cv2.error:
                break

    except KeyboardInterrupt:
        print("\n[Exit] Interrupted by user.")
    finally:
        cap.release()
        tracker.close()
        cv2.destroyAllWindows()
        print("[Exit] Resources released cleanly.")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
