#!/usr/bin/env python3
"""
ClipAI Reframer — Universal 16:9 → 9:16 Video Reframing Engine

Five-stage pipeline:
  1. PERCEIVE  — Extract faces, scenes, motion signals
  2. CLASSIFY  — Route each scene to the best strategy
  3. DECIDE    — Generate keyframed crop positions (RenderPlan)
  4. SMOOTH    — Velocity clamp, deadzone, face integrity
  5. RENDER    — Export via FFmpeg pipe (guaranteed preview/export parity)

Strategies:
  S1: Single Focus Track     S2: Speaker Switch (Cut)
  S3: Dynamic Pan            S4: Split / PIP
  S5: Center Crop            S6: Artistic / Beat-Sync

Usage:
  CLI:  python clipai_reframer.py input.mp4 -o output_9x16.mp4
  GUI:  python clipai_reframer.py --gui
  Lib:  from clipai_reframer import ReframeEngine; engine = ReframeEngine("input.mp4")

Requirements:
  pip install opencv-python-headless numpy pillow
  ffmpeg on PATH
"""

import cv2
import numpy as np
import json
import subprocess
import threading
import os
import sys
import math
import argparse

# Suppress Windows DLL-load-failure modal dialogs ("Entry Point Not Found",
# "Procedure not found"). These pop when torchvision/torchaudio DLLs were
# compiled against a different torch ABI than the installed one. The dialog
# blocks the GUI and confuses the user; we'd rather see the underlying
# Python exception (which downstream `try/except` blocks already handle).
if sys.platform == 'win32':
    try:
        import ctypes
        # SEM_FAILCRITICALERRORS | SEM_NOGPFAULTERRORBOX | SEM_NOOPENFILEERRORBOX
        ctypes.windll.kernel32.SetErrorMode(0x0001 | 0x0002 | 0x8000)
    except Exception:
        pass
import logging
import time as _time
from datetime import datetime, timedelta
from dataclasses import dataclass, field, asdict
from typing import List, Optional, Tuple, Callable, Dict
from pathlib import Path


# ═══════════════════════════════════════════════════════════════════════════
#  LOGGING — Structured log output for every pipeline stage
# ═══════════════════════════════════════════════════════════════════════════

class ReframeLogger:
    """
    Structured logger that writes to both console and a per-session log file.
    Log files go to ./logs/ with timestamp-based names.
    """

    def __init__(self, log_dir: str = None):
        self.session_id = datetime.now().strftime("%Y%m%d_%H%M%S")
        if log_dir:
            self.log_dir = log_dir
        else:
            try:
                self.log_dir = os.path.join(os.path.dirname(os.path.abspath(__file__)), "logs")
            except NameError:
                self.log_dir = os.path.join(os.getcwd(), "logs")
        os.makedirs(self.log_dir, exist_ok=True)
        self.log_path = os.path.join(self.log_dir, f"reframe_{self.session_id}.log")
        self.entries: List[dict] = []
        self._timers: Dict[str, float] = {}

        # Python logger
        self.logger = logging.getLogger(f"clipai_reframer_{self.session_id}")
        self.logger.setLevel(logging.DEBUG)
        self.logger.handlers.clear()

        # File handler — full detail
        fh = logging.FileHandler(self.log_path, encoding='utf-8')
        fh.setLevel(logging.DEBUG)
        fh.setFormatter(logging.Formatter(
            '%(asctime)s [%(levelname)-5s] %(message)s',
            datefmt='%Y-%m-%d %H:%M:%S'
        ))
        self.logger.addHandler(fh)

        # Console handler — info and above
        ch = logging.StreamHandler()
        ch.setLevel(logging.INFO)
        ch.setFormatter(logging.Formatter('[%(levelname)-5s] %(message)s'))
        self.logger.addHandler(ch)

        self.logger.info(f"Session started: {self.session_id}")
        self.logger.info(f"Log file: {self.log_path}")

    def start_timer(self, name: str):
        self._timers[name] = _time.monotonic()
        self.logger.debug(f"Timer started: {name}")

    def stop_timer(self, name: str) -> float:
        if name not in self._timers:
            return 0
        elapsed = _time.monotonic() - self._timers[name]
        self.logger.info(f"Timer [{name}]: {elapsed:.2f}s")
        return elapsed

    def log_stage(self, stage: str, msg: str, **data):
        entry = {
            'timestamp': datetime.now().isoformat(),
            'stage': stage,
            'message': msg,
            **data
        }
        self.entries.append(entry)
        self.logger.info(f"[{stage}] {msg}")
        for k, v in data.items():
            self.logger.debug(f"  {k}: {v}")

    def log_error(self, stage: str, msg: str, exc: Exception = None):
        self.logger.error(f"[{stage}] {msg}")
        if exc:
            self.logger.error(f"  Exception: {exc}", exc_info=True)

    def log_metric(self, name: str, value, unit: str = ""):
        self.logger.info(f"  {name}: {value}{' ' + unit if unit else ''}")

    def get_summary(self) -> dict:
        """Return a summary dict of all timers and key metrics."""
        summary = {
            'session_id': self.session_id,
            'log_path': self.log_path,
            'timers': {},
            'entries': self.entries,
        }
        return summary

    def save_summary(self, path: str = None):
        """Save a JSON summary alongside the log file."""
        path = path or self.log_path.replace('.log', '_summary.json')
        with open(path, 'w') as f:
            json.dump(self.get_summary(), f, indent=2, default=str)
        self.logger.info(f"Summary saved: {path}")
        return path


# Global logger instance — set per session
_logger: Optional[ReframeLogger] = None

def get_logger(log_dir: str = None) -> ReframeLogger:
    global _logger
    if _logger is None:
        _logger = ReframeLogger(log_dir)
    return _logger

def reset_logger(log_dir: str = None) -> ReframeLogger:
    global _logger
    _logger = ReframeLogger(log_dir)
    return _logger


# ═══════════════════════════════════════════════════════════════════════════
#  RENDERPLAN IR — The single source of truth consumed by preview + export
# ═══════════════════════════════════════════════════════════════════════════

@dataclass
class RenderPlan:
    version: str = "2.0"
    source_width: int = 1920
    source_height: int = 1080
    target_width: int = 1080
    target_height: int = 1920
    fps: float = 30.0
    duration_ms: int = 0
    crop_w: int = 608
    crop_h: int = 1080
    crop_y: int = 0
    keyframes: List[dict] = field(default_factory=list)
    scenes: List[dict] = field(default_factory=list)
    strategy_log: List[dict] = field(default_factory=list)

    def save(self, path: str):
        with open(path, 'w') as f:
            json.dump(asdict(self), f, indent=2)

    @classmethod
    def load(cls, path: str) -> 'RenderPlan':
        with open(path) as f:
            d = json.load(f)
        p = cls()
        for k, v in d.items():
            if hasattr(p, k):
                setattr(p, k, v)
        return p

    @property
    def max_x(self) -> int:
        return max(0, self.source_width - self.crop_w)


# ═══════════════════════════════════════════════════════════════════════════
#  INTERPOLATION — The shared contract. Both preview and export call this.
# ═══════════════════════════════════════════════════════════════════════════

def interpolate_x(keyframes: List[dict], time_ms: float) -> int:
    """
    Canonical crop-x resolver. Returns integer pixel position.
    BOTH the preview canvas AND the FFmpeg export pipe call this function.
    """
    if not keyframes:
        return 0

    n = len(keyframes)
    # Before first keyframe
    if time_ms <= keyframes[0]['time_ms']:
        return keyframes[0]['x']
    # After last keyframe
    if time_ms >= keyframes[-1]['time_ms']:
        return keyframes[-1]['x']

    # Find bracketing keyframes
    prev_idx = 0
    for i in range(n):
        if keyframes[i]['time_ms'] <= time_ms:
            prev_idx = i

    prev_kf = keyframes[prev_idx]
    next_idx = prev_idx + 1
    if next_idx >= n:
        return prev_kf['x']
    next_kf = keyframes[next_idx]

    # CUT transition: hold prev value until exact next time
    if next_kf.get('transition', 'cut') == 'cut':
        return prev_kf['x'] if time_ms < next_kf['time_ms'] else next_kf['x']

    # Eased/linear transitions
    trans_ms = next_kf.get('transition_ms', 300)
    t_start = next_kf['time_ms'] - trans_ms
    t_end = next_kf['time_ms']

    if time_ms <= t_start:
        return prev_kf['x']
    if time_ms >= t_end:
        return next_kf['x']

    dur = t_end - t_start
    if dur <= 0:
        return next_kf['x']

    p = (time_ms - t_start) / dur

    if next_kf['transition'] == 'linear':
        eased = p
    elif next_kf['transition'] == 'ease_in_out':
        eased = 4*p*p*p if p < 0.5 else 1 - (-2*p + 2)**3 / 2
    else:
        eased = p

    return round(prev_kf['x'] + (next_kf['x'] - prev_kf['x']) * eased)


def clamp_x(x: int, max_x: int) -> int:
    return max(0, min(x, max_x))


# ═══════════════════════════════════════════════════════════════════════════
#  STAGE 1 — PERCEIVE  (signal extraction at sample_fps)
# ═══════════════════════════════════════════════════════════════════════════

@dataclass
class PerceptionResult:
    """All signals extracted from a video, consumed by the planner."""
    src_w: int = 0
    src_h: int = 0
    fps: float = 30.0
    duration_ms: int = 0
    total_frames: int = 0

    # time_ms → list of face bboxes [{x,y,w,h,cx,cy}]
    face_timeline: Dict[int, list] = field(default_factory=dict)

    # Scene cut timestamps
    scene_cuts: List[int] = field(default_factory=list)

    # time_ms → motion magnitude (0-inf, typically 0-20)
    motion_timeline: Dict[int, float] = field(default_factory=dict)

    # time_ms → motion hotspot {cx, cy, intensity} for faceless content
    # This is where the most movement is happening in the frame
    motion_hotspot: Dict[int, dict] = field(default_factory=dict)

    # Speaker diarization: time_ms → speaker_id (from audio analysis)
    # Maps each moment to which speaker is active (e.g. "SPEAKER_00", "SPEAKER_01")
    speaker_timeline: Dict[int, str] = field(default_factory=dict)

    # Track-to-speaker mapping: track_id → speaker_id
    # Links face tracks to audio speakers via spatial/temporal correlation
    track_speaker_map: Dict[int, str] = field(default_factory=dict)

    # Speech activity: time_ms → bool (True = someone is speaking)
    # From Whisper transcription timestamps — more accurate than motion heuristics
    speech_active: Dict[int, bool] = field(default_factory=dict)

    # Transcription segments: [{start_sec, end_sec, text}]
    # Full transcript with timestamps, used for subtitle generation and context
    transcript_segments: List[dict] = field(default_factory=list)

    # Detected language (from Whisper auto-detect)
    detected_language: str = ""


class FaceDetector:
    """
    Tiered face detector — prioritizes ACTUAL face detectors over person detectors.

    Tier 1: OpenCV DNN ResNet-10 SSD — real face detector, high accuracy
            Auto-downloads ~5MB model on first run
    Tier 2: YOLO-assisted DNN — uses YOLO to find people, then runs DNN
            face detection within each person region (catches angled faces)
    Tier 3: Haar cascade + skin/eye validation — always available fallback

    IMPORTANT: YOLO detects PERSONS not faces. Using person bboxes as face
    bboxes produced oversized boxes covering hats/shoulders/mics. YOLO is
    now only used as a region hint for the real face detector.
    """

    def __init__(self, model_dir: str = None, confidence: float = 0.30):
        self.confidence = confidence
        self.tier = 'none'
        self._yolo_model = None
        self._dnn_net = None
        self._haar_face = None
        self._haar_eye = None

        if model_dir is None:
            try:
                model_dir = os.path.dirname(os.path.abspath(__file__))
            except NameError:
                model_dir = os.getcwd()
        self.model_dir = os.path.join(model_dir, "models")
        os.makedirs(self.model_dir, exist_ok=True)

        log = get_logger()

        # ── Tier 1: OpenCV YuNet face detector (330KB ONNX, built into OpenCV) ──
        self._yunet = None
        yunet_path = os.path.join(self.model_dir, "face_detection_yunet_2023mar.onnx")
        try:
            if not os.path.exists(yunet_path) or os.path.getsize(yunet_path) < 50000:
                log.log_stage('PERCEIVE', 'Downloading YuNet face model (330KB)...')
                import urllib.request
                yunet_urls = [
                    "https://github.com/opencv/opencv_zoo/raw/main/models/face_detection_yunet/face_detection_yunet_2023mar.onnx",
                    "https://raw.githubusercontent.com/opencv/opencv_zoo/main/models/face_detection_yunet/face_detection_yunet_2023mar.onnx",
                    "https://github.com/opencv/opencv_zoo/raw/refs/heads/main/models/face_detection_yunet/face_detection_yunet_2023mar.onnx",
                ]
                for url in yunet_urls:
                    try:
                        req = urllib.request.Request(url, headers={'User-Agent': 'ClipAI-Reframer/1.0'})
                        with urllib.request.urlopen(req, timeout=30) as resp:
                            data = resp.read()
                            if len(data) > 50000:
                                with open(yunet_path, 'wb') as f:
                                    f.write(data)
                                log.log_stage('PERCEIVE', f'YuNet downloaded: {len(data)//1024}KB')
                                break
                    except Exception:
                        continue

            if os.path.exists(yunet_path) and os.path.getsize(yunet_path) > 50000:
                self._yunet = cv2.FaceDetectorYN.create(yunet_path, '', (640, 360),
                                                         score_threshold=self.confidence)
                self.tier = 'yunet'
                log.log_stage('PERCEIVE', 'Face detector: YuNet (primary)')
            else:
                raise ValueError("YuNet model download failed")
        except Exception as e:
            log.log_stage('PERCEIVE', f'YuNet unavailable: {str(e)[:80]}')

        # ── Try loading YOLO as a secondary helper (not primary detector) ──
        _saved_cuda_visible = os.environ.get('CUDA_VISIBLE_DEVICES')
        try:
            from ultralytics import YOLO

            model_path = os.path.join(self.model_dir, "yolov8n.pt")
            if not os.path.exists(model_path):
                model_path = "yolov8n.pt"

            # Hide GPU from YOLO to prevent torchvision::nms CUDA backend error
            # This forces YOLO to use CPU for all operations including NMS
            os.environ['CUDA_VISIBLE_DEVICES'] = ''
            self._yolo_model = YOLO(model_path)

            # Test inference
            test = np.zeros((64, 64, 3), dtype=np.uint8)
            self._yolo_model.predict(test, verbose=False, device='cpu')

            if self.tier == 'dnn':
                log.log_stage('PERCEIVE', 'YOLO loaded as person-detection helper (CPU)')
            elif self.tier == 'yunet':
                # YuNet is already the primary detector. YOLO is just an
                # assist for the YOLO-assisted-YuNet pass. Do NOT overwrite
                # the tier — that would discard YuNet entirely.
                log.log_stage('PERCEIVE', 'YOLO loaded as person-detection helper for YuNet (CPU)')
            else:
                self.tier = 'yolo_only'
                log.log_stage('PERCEIVE', 'Face detector: YOLO + Haar combined (CPU)')
        except Exception as e:
            log.log_stage('PERCEIVE', f'YOLO unavailable: {str(e)[:100]}')
        finally:
            # Restore CUDA_VISIBLE_DEVICES so Whisper can still use GPU
            if _saved_cuda_visible is not None:
                os.environ['CUDA_VISIBLE_DEVICES'] = _saved_cuda_visible
            else:
                os.environ.pop('CUDA_VISIBLE_DEVICES', None)

        # ── Haar fallback (always works) ──
        if self.tier == 'none':
            self.tier = 'haar'
            log.log_stage('PERCEIVE', 'Face detector: Haar cascade (fallback)')
        self._haar_face = cv2.CascadeClassifier(
            cv2.data.haarcascades + 'haarcascade_frontalface_alt2.xml')
        self._haar_eye = cv2.CascadeClassifier(
            cv2.data.haarcascades + 'haarcascade_eye.xml')

    def detect(self, frame_bgr, min_confidence: float = None) -> List[dict]:
        """Detect faces by unioning every available detector.

        No early-stop — full-frame YuNet finds large/lit faces; YOLO-assisted
        YuNet recovers small/occluded faces; tiled YuNet picks up faces in
        wide group shots. Results are merged and deduplicated. Better recall
        on panel/group shots at the cost of extra detection passes per frame.
        """
        conf = min_confidence or self.confidence
        try:
            if self.tier == 'yunet':
                # ── FAST PATH (v5.2) ──
                # Run full-frame YuNet first. If it already returns ≥2 faces
                # (or the user-set minimum), skip the expensive YOLO and
                # tiled passes — those exist to recover faces full-frame
                # YuNet missed, which only happens on ~10% of frames in
                # typical content. On the Verzuz test video full-frame
                # caught 2 faces on virtually every frame, but v5.1 ran
                # the auxiliary passes anyway. That's where most of the
                # ~12-minute detection time was going.
                #
                # If you need every-frame group-shot recovery (e.g. for
                # large panel content with 4+ people), set the env var
                # CLIPAI_FULL_DETECT=1 to disable the fast path.
                full_frame_faces = self._detect_yunet(frame_bgr, conf)
                fast_path_enabled = (
                    os.environ.get('CLIPAI_FULL_DETECT') != '1')
                if fast_path_enabled and len(full_frame_faces) >= 2:
                    # Still apply the YOLO person-bbox gate IF YOLO is
                    # cheap enough to have already run on a recent frame
                    # — otherwise just trust YuNet. We'll fall back to
                    # the slow path next frame if track count drops.
                    if not full_frame_faces:
                        return self._detect_haar(frame_bgr)
                    return self._dedupe_faces(full_frame_faces)

                # Slow path: full audit. Used when full-frame YuNet
                # found <2 faces (or env var forces it).
                # Get YOLO person bboxes once per frame (used for both the
                # YOLO-assisted path AND for gating phantom face detections
                # in the full-frame and tiled passes — toys, posters, and
                # other face-shaped objects don't fall inside person boxes).
                person_bboxes = self._get_person_bboxes(frame_bgr) \
                    if self._yolo_model is not None else None

                all_faces = list(full_frame_faces)  # already have these
                # 2. YOLO-assisted YuNet (recovers small/occluded faces)
                if person_bboxes:
                    all_faces.extend(
                        self._detect_yolo_assisted_yunet(frame_bgr, conf, person_bboxes))
                # 3. Tiled YuNet (recovers faces in wide group shots)
                all_faces.extend(self._detect_yunet_tiled(frame_bgr, conf))
                # 4. Gate: drop faces that aren't inside any YOLO person bbox.
                # This is the single biggest false-positive killer — toys,
                # cartoon figurines, and poster faces don't have person bodies.
                # Only applied when YOLO ran AND found at least one person; if
                # no people detected we keep all faces (low-traffic frames).
                if person_bboxes:
                    all_faces = self._gate_by_person_bboxes(all_faces, person_bboxes)
                # 5. If everything missed, fall back to Haar
                if not all_faces:
                    return self._detect_haar(frame_bgr)
                return self._dedupe_faces(all_faces)
            elif self.tier == 'dnn':
                faces = self._detect_dnn(frame_bgr, conf)
                if not faces and self._yolo_model is not None:
                    faces = self._detect_yolo_assisted_dnn(frame_bgr, conf)
                if not faces:
                    faces = self._detect_haar(frame_bgr)
                return faces
            elif self.tier == 'yolo_only':
                # No DNN, no YuNet — but YOLO is available. Union YOLO-assisted
                # Haar with plain Haar so we don't lose hits from either path.
                all_faces = []
                all_faces.extend(self._detect_haar(frame_bgr))
                if self._yolo_model is not None:
                    all_faces.extend(self._detect_yolo_assisted_haar(frame_bgr, conf))
                if not all_faces:
                    return self._detect_haar_relaxed(frame_bgr)
                return self._dedupe_faces(all_faces)
            else:
                # Pure Haar fallback — no DNN, no YuNet, no YOLO
                faces = self._detect_haar(frame_bgr)
                if faces:
                    return faces
                return self._detect_haar_relaxed(frame_bgr)
        except Exception:
            return self._detect_haar(frame_bgr)

    def _detect_yunet(self, frame_bgr, conf) -> List[dict]:
        """YuNet face detection — fast, accurate, handles all angles."""
        h, w = frame_bgr.shape[:2]
        self._yunet.setInputSize((w, h))
        self._yunet.setScoreThreshold(conf)
        _, raw = self._yunet.detect(frame_bgr)

        if raw is None:
            return []

        faces = []
        for det in raw:
            fx, fy, fw, fh = int(det[0]), int(det[1]), int(det[2]), int(det[3])
            score = float(det[-1])

            # Loose size floor — keep small faces from panel shots, group framings,
            # and distant subjects. Absolute minimum 18px on the longer side, plus
            # 1.5% of frame width to scale with resolution.
            min_dim = max(18, int(w * 0.015))
            if fw < min_dim or fh < min_dim:
                continue
            # Aspect ratio sanity (kept generous for tilted/profile heads)
            aspect = fw / max(1, fh)
            if aspect < 0.4 or aspect > 2.5:
                continue

            faces.append({
                'x': max(0, fx), 'y': max(0, fy),
                'w': fw, 'h': fh,
                'cx': fx + fw // 2, 'cy': fy + fh // 2,
                'area': fw * fh,
                'confidence': round(score, 3),
                'source': 'yunet',
            })
        return faces

    def _get_person_bboxes(self, frame_bgr) -> List[Tuple[int, int, int, int]]:
        """Run YOLO once and return person bboxes as (x1, y1, x2, y2) tuples.
        Used by both the YOLO-assisted YuNet path and as a phantom-face gate
        for full-frame and tiled passes."""
        if self._yolo_model is None:
            return []
        try:
            results = self._yolo_model.predict(
                frame_bgr, verbose=False, conf=0.3, classes=[0], max_det=15,
                device='cpu')
        except Exception:
            return []
        boxes = []
        for r in results:
            for box in r.boxes:
                x1, y1, x2, y2 = map(int, box.xyxy[0].tolist())
                if x2 - x1 < 30 or y2 - y1 < 30:
                    continue
                boxes.append((x1, y1, x2, y2))
        return boxes

    def _gate_by_person_bboxes(self, faces: List[dict],
                                person_bboxes: List[Tuple[int, int, int, int]]) -> List[dict]:
        """Keep only faces that look like heads attached to bodies.

        A real human head sits in the UPPER portion of a person bbox — roughly
        the top 35% from a slightly-extended top edge. A toy/figurine that
        happens to sit beside a person (e.g. on a table next to a seated
        guest) might fall *inside* the person's bbox at chest or knee level
        but won't be in the head zone.

        Gate logic per face:
          1. Face center must be horizontally inside the person bbox.
          2. Face center must vertically fall in the head zone:
             from 10% above the bbox top (slack for under-framed heads)
             to 35% down from the bbox top.
          3. Face area must be plausible relative to the person bbox —
             no more than 40% of the bbox area (rejects detections where
             the entire bbox is treated as one giant face).

        If YOLO found no persons, we keep all faces (the caller skips the
        gate in that case)."""
        if not person_bboxes:
            return faces
        kept = []
        for f in faces:
            cx, cy = f['cx'], f['cy']
            face_area = f.get('area', f['w'] * f['h'])
            for px1, py1, px2, py2 in person_bboxes:
                ph = py2 - py1
                pw = px2 - px1
                # Horizontal: center inside the bbox
                if not (px1 <= cx <= px2):
                    continue
                # Vertical: head zone is upper ~35% of bbox, with 10% slack on top
                top_slack = int(ph * 0.10)
                head_zone_top = py1 - top_slack
                head_zone_bottom = py1 + int(ph * 0.35)
                if not (head_zone_top <= cy <= head_zone_bottom):
                    continue
                # Sanity: face must not be too large relative to person bbox
                # (rejects bbox-sized phantom detections)
                bbox_area = max(1, pw * ph)
                if face_area > bbox_area * 0.40:
                    continue
                kept.append(f)
                break
        return kept

    def _detect_yolo_assisted_yunet(self, frame_bgr, conf,
                                     person_bboxes: Optional[List] = None) -> List[dict]:
        """Use YOLO person bboxes to run YuNet on each person crop.
        Recall booster for panel/group shots where YuNet at full scale misses
        small or partially-occluded faces. The full-frame YuNet pass catches
        big, well-lit faces; this catches the rest.

        person_bboxes can be passed in to avoid redundant YOLO inference;
        otherwise it's computed here."""
        if self._yunet is None:
            return []
        if person_bboxes is None:
            person_bboxes = self._get_person_bboxes(frame_bgr)
        if not person_bboxes:
            return []
        h, w = frame_bgr.shape[:2]

        faces = []
        # Per-crop threshold: the person crop already constrains where a face
        # can plausibly be, so we tolerate slightly weaker scores than full
        # frame — but not so low that we hallucinate faces in clothing/hands.
        crop_thresh = max(0.25, conf - 0.05)

        for px1, py1, px2, py2 in person_bboxes:
            pw, ph = px2 - px1, py2 - py1

            # Crop the person region with a 10% margin for context.
            margin = int(max(pw, ph) * 0.1)
            rx1 = max(0, px1 - margin)
            ry1 = max(0, py1 - margin)
            rx2 = min(w, px2 + margin)
            ry2 = min(h, py2 + margin)
            person_crop = frame_bgr[ry1:ry2, rx1:rx2]
            if person_crop.size == 0:
                continue
            ch, cw = person_crop.shape[:2]

            # Upscale small crops so YuNet has enough pixels to work with.
            scale = 1.0
            if max(cw, ch) < 320:
                scale = 320 / max(cw, ch)
                person_crop = cv2.resize(
                    person_crop, (int(cw * scale), int(ch * scale)),
                    interpolation=cv2.INTER_LINEAR)
                ch, cw = person_crop.shape[:2]

            try:
                self._yunet.setInputSize((cw, ch))
                self._yunet.setScoreThreshold(crop_thresh)
                _, raw = self._yunet.detect(person_crop)
            except Exception:
                continue

            if raw is None:
                continue

            for det in raw:
                fx, fy, fw, fh = int(det[0]), int(det[1]), int(det[2]), int(det[3])
                score = float(det[-1])
                # Map back to full-frame coordinates, accounting for upscale
                inv = 1.0 / scale
                abs_x = rx1 + int(fx * inv)
                abs_y = ry1 + int(fy * inv)
                abs_w = int(fw * inv)
                abs_h = int(fh * inv)
                if abs_w < 12 or abs_h < 12:
                    continue
                aspect = abs_w / max(1, abs_h)
                if aspect < 0.4 or aspect > 2.5:
                    continue
                faces.append({
                    'x': max(0, abs_x), 'y': max(0, abs_y),
                    'w': abs_w, 'h': abs_h,
                    'cx': abs_x + abs_w // 2,
                    'cy': abs_y + abs_h // 2,
                    'area': abs_w * abs_h,
                    'confidence': round(score, 3),
                    'source': 'yunet_yolo',
                })

        return faces

    def _detect_yunet_tiled(self, frame_bgr, conf) -> List[dict]:
        """Tile the frame into overlapping quadrants and run YuNet on each.
        Increases effective resolution per-tile so small faces in wide shots
        are detected. Tiles overlap by 20% so faces near tile boundaries
        aren't cut. Skipped on small frames where it would add no benefit."""
        if self._yunet is None:
            return []
        h, w = frame_bgr.shape[:2]
        # Tile only when there are enough pixels to gain anything. At small
        # detection resolutions a tile would be lower-res than the full frame.
        if w < 960 or h < 540:
            return []

        # 2x2 tile grid with 20% overlap
        tw = int(w * 0.6)
        th = int(h * 0.6)
        # tile origins for 2x2 layout
        origins = [
            (0, 0),
            (w - tw, 0),
            (0, h - th),
            (w - tw, h - th),
        ]

        # Tiled threshold: tile edges produce odd patterns that can match
        # face features at low scores. Stay above the full-frame threshold.
        tile_thresh = max(0.32, conf + 0.02)

        faces = []
        for ox, oy in origins:
            tile = frame_bgr[oy:oy + th, ox:ox + tw]
            if tile.size == 0:
                continue
            try:
                self._yunet.setInputSize((tw, th))
                self._yunet.setScoreThreshold(tile_thresh)
                _, raw = self._yunet.detect(tile)
            except Exception:
                continue
            if raw is None:
                continue
            min_dim = max(15, int(w * 0.012))
            for det in raw:
                fx, fy, fw, fh = int(det[0]), int(det[1]), int(det[2]), int(det[3])
                score = float(det[-1])
                if fw < min_dim or fh < min_dim:
                    continue
                aspect = fw / max(1, fh)
                if aspect < 0.4 or aspect > 2.5:
                    continue
                abs_x = ox + fx
                abs_y = oy + fy
                faces.append({
                    'x': max(0, abs_x), 'y': max(0, abs_y),
                    'w': fw, 'h': fh,
                    'cx': abs_x + fw // 2, 'cy': abs_y + fh // 2,
                    'area': fw * fh,
                    'confidence': round(score, 3),
                    'source': 'yunet_tile',
                })

        return faces

    def _detect_dnn(self, frame_bgr, conf) -> List[dict]:
        """DNN SSD face detection — the primary detector."""
        h, w = frame_bgr.shape[:2]
        blob = cv2.dnn.blobFromImage(
            frame_bgr, 1.0, (300, 300), (104.0, 177.0, 123.0), False, False)
        self._dnn_net.setInput(blob)
        detections = self._dnn_net.forward()

        faces = []
        for i in range(detections.shape[2]):
            confidence = float(detections[0, 0, i, 2])
            if confidence < conf:
                continue
            x1 = max(0, int(detections[0, 0, i, 3] * w))
            y1 = max(0, int(detections[0, 0, i, 4] * h))
            x2 = min(w, int(detections[0, 0, i, 5] * w))
            y2 = min(h, int(detections[0, 0, i, 6] * h))
            fw, fh = x2 - x1, y2 - y1
            if fw < w * 0.03 or fh < h * 0.03:
                continue
            aspect = fw / max(1, fh)
            if aspect < 0.5 or aspect > 2.0:
                continue
            faces.append({
                'x': x1, 'y': y1, 'w': fw, 'h': fh,
                'cx': x1 + fw // 2, 'cy': y1 + fh // 2,
                'area': fw * fh, 'confidence': round(confidence, 3),
            })
        return faces

    def _detect_yolo_assisted_dnn(self, frame_bgr, conf) -> List[dict]:
        """Use YOLO to find people, then run DNN face detector on each person region.
        Catches faces that DNN misses at full-frame scale (angled, small, occluded)."""
        h, w = frame_bgr.shape[:2]
        results = self._yolo_model.predict(
            frame_bgr, verbose=False, conf=0.4, classes=[0], max_det=10,
            device='cpu')

        faces = []
        for r in results:
            for box in r.boxes:
                px1, py1, px2, py2 = map(int, box.xyxy[0].tolist())
                pw, ph = px2 - px1, py2 - py1
                if pw < 30 or ph < 30:
                    continue

                # Expand person region slightly for DNN context
                margin = int(max(pw, ph) * 0.1)
                rx1 = max(0, px1 - margin)
                ry1 = max(0, py1 - margin)
                rx2 = min(w, px2 + margin)
                ry2 = min(h, py2 + margin)

                person_crop = frame_bgr[ry1:ry2, rx1:rx2]
                if person_crop.size == 0:
                    continue

                # Run DNN on the person crop
                blob = cv2.dnn.blobFromImage(
                    person_crop, 1.0, (300, 300), (104.0, 177.0, 123.0), False, False)
                self._dnn_net.setInput(blob)
                detections = self._dnn_net.forward()

                ch, cw = person_crop.shape[:2]
                for i in range(detections.shape[2]):
                    confidence = float(detections[0, 0, i, 2])
                    if confidence < conf:
                        continue
                    fx1 = max(0, int(detections[0, 0, i, 3] * cw))
                    fy1 = max(0, int(detections[0, 0, i, 4] * ch))
                    fx2 = min(cw, int(detections[0, 0, i, 5] * cw))
                    fy2 = min(ch, int(detections[0, 0, i, 6] * ch))
                    fw, fh = fx2 - fx1, fy2 - fy1
                    if fw < 15 or fh < 15:
                        continue

                    # Map back to full frame coordinates
                    abs_x = rx1 + fx1
                    abs_y = ry1 + fy1
                    faces.append({
                        'x': abs_x, 'y': abs_y, 'w': fw, 'h': fh,
                        'cx': abs_x + fw // 2, 'cy': abs_y + fh // 2,
                        'area': fw * fh, 'confidence': round(confidence, 3),
                    })

        return self._dedupe_faces(faces)

    def _detect_yolo_assisted_haar(self, frame_bgr, conf) -> List[dict]:
        """Use YOLO to find people, then run relaxed Haar inside each person's head region."""
        h, w = frame_bgr.shape[:2]
        results = self._yolo_model.predict(
            frame_bgr, verbose=False, conf=0.3, classes=[0], max_det=10,
            device='cpu')

        all_faces = []
        for r in results:
            for box in r.boxes:
                px1, py1, px2, py2 = map(int, box.xyxy[0].tolist())
                pw, ph = px2 - px1, py2 - py1
                if pw < 30 or ph < 30:
                    continue

                # Search for face in upper 50% of person bbox (not 40%)
                # and expand horizontally for people at angles
                margin_x = int(pw * 0.15)
                head_x1 = max(0, px1 - margin_x)
                head_x2 = min(w, px2 + margin_x)
                head_y1 = max(0, py1)
                head_y2 = min(h, py1 + int(ph * 0.50))

                head_region = frame_bgr[head_y1:head_y2, head_x1:head_x2]
                if head_region.size == 0:
                    continue

                gray = cv2.cvtColor(head_region, cv2.COLOR_BGR2GRAY)
                eq = cv2.equalizeHist(gray)
                min_face = max(12, int(pw * 0.15))

                # Relaxed params: scaleFactor=1.15 (finer scan), minNeighbors=3 (more detections)
                raw = self._haar_face.detectMultiScale(
                    eq, scaleFactor=1.15, minNeighbors=3,
                    minSize=(min_face, min_face))

                for (fx, fy, fw, fh) in (raw if len(raw) > 0 else []):
                    abs_x = head_x1 + fx
                    abs_y = head_y1 + fy

                    # Basic skin check on the detected region
                    roi = frame_bgr[abs_y:abs_y+fh, abs_x:abs_x+fw]
                    if roi.size > 0 and not self._has_skin_region(roi):
                        continue

                    all_faces.append({
                        'x': abs_x, 'y': abs_y, 'w': int(fw), 'h': int(fh),
                        'cx': abs_x + fw // 2, 'cy': abs_y + fh // 2,
                        'area': int(fw * fh), 'confidence': 0.6,
                    })

        return all_faces

    def _detect_haar_relaxed(self, frame_bgr) -> List[dict]:
        """Full-frame Haar with relaxed parameters — catches more faces at the
        cost of slightly more false positives. Skin check filters the worst."""
        h, w = frame_bgr.shape[:2]
        gray = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2GRAY)
        eq = cv2.equalizeHist(gray)

        min_face = max(25, int(w * 0.05))
        max_face = int(w * 0.80)

        # More permissive: scaleFactor=1.15, minNeighbors=3
        raw = self._haar_face.detectMultiScale(
            eq, scaleFactor=1.15, minNeighbors=3,
            minSize=(min_face, min_face), maxSize=(max_face, max_face),
            flags=cv2.CASCADE_SCALE_IMAGE)

        faces = []
        for (fx, fy, fw, fh) in (raw if len(raw) > 0 else []):
            aspect = fw / max(1, fh)
            if aspect < 0.6 or aspect > 1.5:
                continue
            # Skip watermark zone
            if fy + fh > h * 0.90 and fh < h * 0.15:
                continue
            # Skin check
            roi = frame_bgr[fy:fy+fh, fx:fx+fw]
            if roi.size > 0 and not self._has_skin_region(roi):
                continue

            faces.append({
                'x': int(fx), 'y': int(fy), 'w': int(fw), 'h': int(fh),
                'cx': int(fx + fw // 2), 'cy': int(fy + fh // 2),
                'area': int(fw * fh), 'confidence': 0.45,
            })
        return faces

    def _detect_haar(self, frame_bgr) -> List[dict]:
        """Haar cascade with skin tone validation. Eye check is advisory, not mandatory."""
        h, w = frame_bgr.shape[:2]
        gray = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2GRAY)
        eq = cv2.equalizeHist(gray)

        min_face = max(30, int(w * 0.06))
        max_face = int(w * 0.80)

        raw = self._haar_face.detectMultiScale(
            eq, scaleFactor=1.15, minNeighbors=4,
            minSize=(min_face, min_face), maxSize=(max_face, max_face),
            flags=cv2.CASCADE_SCALE_IMAGE)

        faces = []
        for (fx, fy, fw, fh) in (raw if len(raw) > 0 else []):
            aspect = fw / max(1, fh)
            if aspect < 0.6 or aspect > 1.5:
                continue
            if fy + fh > h * 0.90 and fh < h * 0.15:
                continue
            # Skin tone is mandatory
            roi = frame_bgr[fy:fy+fh, fx:fx+fw]
            if roi.size > 0 and not self._has_skin_region(roi):
                continue

            # Eye check: if eyes found → higher confidence, if not → still accept
            conf = 0.5
            if fw > min_face * 1.3:
                eye_roi = gray[fy:fy + int(fh * 0.6), fx:fx + fw]
                if eye_roi.size > 0:
                    eyes = self._haar_eye.detectMultiScale(
                        eye_roi, scaleFactor=1.15, minNeighbors=2,
                        minSize=(int(fw * 0.08), int(fw * 0.08)),
                        maxSize=(int(fw * 0.45), int(fw * 0.45)))
                    conf = 0.7 if len(eyes) >= 1 else 0.4

            faces.append({
                'x': int(fx), 'y': int(fy), 'w': int(fw), 'h': int(fh),
                'cx': int(fx + fw // 2), 'cy': int(fy + fh // 2),
                'area': int(fw * fh), 'confidence': conf,
            })
        return faces

    def _has_skin_region(self, roi_bgr) -> bool:
        """Check if a region contains skin-like colors."""
        try:
            ycrcb = cv2.cvtColor(roi_bgr, cv2.COLOR_BGR2YCrCb)
            lower = np.array([0, 130, 70], dtype=np.uint8)
            upper = np.array([255, 180, 135], dtype=np.uint8)
            mask = cv2.inRange(ycrcb, lower, upper)
            return np.count_nonzero(mask) / max(1, mask.size) > 0.10
        except Exception:
            return True

    def _write_embedded_prototxt(self, path):
        """Try multiple sources for the ResNet-10 SSD deploy.prototxt.
        This config file must match the caffemodel layer names exactly."""
        log = get_logger()
        import urllib.request

        urls = [
            "https://raw.githubusercontent.com/sr6033/face-detection-with-OpenCV-and-DNN/master/deploy.prototxt.txt",
            "https://raw.githubusercontent.com/keyurr2/face-detection/master/deploy.prototxt",
            "https://raw.githubusercontent.com/opencv/opencv/master/samples/dnn/face_detector/deploy.prototxt",
            "https://raw.githubusercontent.com/opencv/opencv/4.x/samples/dnn/face_detector/deploy.prototxt",
            "https://raw.githubusercontent.com/LZQthePlane/Face-detection-base-on-ResnetSSD/master/deploy.prototxt",
            "https://raw.githubusercontent.com/thegopieffect/computer_vision/master/CAFFE_DNN/deploy.prototxt.txt",
        ]

        for url in urls:
            try:
                req = urllib.request.Request(url, headers={
                    'User-Agent': 'Mozilla/5.0 (Windows NT 10.0; Win64; x64)'})
                resp = urllib.request.urlopen(req, timeout=10)
                data = resp.read()
                # Validate: must contain Caffe layer definitions
                if len(data) > 5000 and b'Convolution' in data and b'detection_out' in data:
                    with open(path, 'wb') as f:
                        f.write(data)
                    log.log_stage('PERCEIVE', f'Prototxt downloaded from {url.split("/")[4]}')
                    return True
            except Exception:
                continue

        log.log_stage('PERCEIVE', 'All prototxt download URLs failed — DNN tier unavailable')
        return False

    def _dedupe_faces(self, faces: List[dict]) -> List[dict]:
        """Remove overlapping face detections, keeping highest confidence.

        Source priority for tie-breaking: full-frame YuNet > tiled YuNet >
        YOLO-assisted YuNet. Full-frame is the most reliable; the other two
        are recall boosters that occasionally hallucinate.

        Corroboration boost: when full-frame YuNet AND another detector
        agree on the same face, that's strong evidence — bump confidence.
        When tiled YuNet and YOLO-assisted YuNet agree without full-frame,
        DON'T boost — both share the small-face/edge-effect failure mode
        and can produce correlated false positives in busy backgrounds."""
        if len(faces) <= 1:
            return faces
        source_priority = {
            'yunet': 3,        # full-frame, primary
            'yunet_tile': 2,   # tiled
            'yunet_yolo': 1,   # person-cropped
        }

        def sort_key(f):
            return (f.get('confidence', 0),
                    source_priority.get(f.get('source', ''), 0))
        faces = sorted(faces, key=sort_key, reverse=True)

        keep = []
        for f in faces:
            is_dup = False
            for k in keep:
                # Intersection-over-min-area
                ox = max(0, min(f['x']+f['w'], k['x']+k['w']) - max(f['x'], k['x']))
                oy = max(0, min(f['y']+f['h'], k['y']+k['h']) - max(f['y'], k['y']))
                overlap = ox * oy
                min_area = min(f['area'], k['area'])
                # Tightened from 0.30 → 0.25: more aggressive merging cuts
                # down on near-duplicate ghosts that survived previous dedupe
                if min_area > 0 and overlap / min_area > 0.25:
                    is_dup = True
                    # Only boost confidence when full-frame YuNet corroborates.
                    # tile+yolo agreement alone can be a shared hallucination.
                    if (f.get('source') != k.get('source')
                            and (f.get('source') == 'yunet'
                                 or k.get('source') == 'yunet')):
                        k['confidence'] = round(min(0.99, k['confidence'] + 0.05), 3)
                    break
            if not is_dup:
                keep.append(f)
        return keep


class AudioIntelligence:
    """
    Whisper-based audio analysis for reframing intelligence.

    Model selection (speed vs accuracy tradeoff):
      - 'base'           : ~10x realtime on CPU, ~50x on GPU. Good enough for speech detection.
      - 'small'           : ~5x realtime on CPU, ~30x on GPU. Better accuracy.
      - 'large-v3-turbo'  : ~1x realtime on CPU, ~10x on GPU. Best accuracy, slowest.

    Default is 'small' — good balance of speed and accuracy for reframing.
    The model is cached between runs to avoid re-downloading.

    Requires: pip install faster-whisper
    """

    # Class-level model cache — survives across Perceiver instances
    _cached_engine = None
    _cached_model_name = None
    _cached_device = None

    def __init__(self, model_name: str = 'small'):
        self.available = False
        self.engine = None
        self.model_name = model_name
        self.device_used = 'unknown'

    def try_load(self) -> bool:
        """Load faster-whisper with GPU → CPU fallback.
        Uses cached model if same model was already loaded."""
        log = get_logger()

        try:
            from faster_whisper import WhisperModel
            log.log_stage('AUDIO', 'faster-whisper imported OK')
        except ImportError:
            log.log_stage('AUDIO',
                'faster-whisper not installed. Run: pip install faster-whisper')
            return False

        # Check if we already have this model loaded (skip re-download)
        if (AudioIntelligence._cached_engine is not None
                and AudioIntelligence._cached_model_name == self.model_name):
            self.engine = AudioIntelligence._cached_engine
            self.device_used = AudioIntelligence._cached_device
            self.available = True
            log.log_stage('AUDIO',
                f'Whisper {self.model_name} already loaded ({self.device_used}) — using cached')
            return True

        # ── Diagnose CUDA ──
        cuda_available = False
        cuda_reason = "unknown"

        try:
            import torch
            torch_cuda = torch.cuda.is_available()
            torch_build = 'CUDA' if torch_cuda else 'CPU-ONLY'
            log.log_stage('AUDIO', f'PyTorch {torch.__version__} ({torch_build})')
            if torch_cuda:
                gpu_name = torch.cuda.get_device_name(0)
                vram_gb = torch.cuda.get_device_properties(0).total_mem / 1073741824
                log.log_stage('AUDIO', f'GPU: {gpu_name} ({vram_gb:.1f} GB)')
            else:
                log.log_stage('AUDIO',
                    '*** PyTorch is CPU-only. Batched transcription will fail. ***\n'
                    '  FIX: pip install torch --index-url https://download.pytorch.org/whl/cu121')
        except Exception:
            pass

        try:
            import ctranslate2
            try:
                cuda_types = ctranslate2.get_supported_compute_types('cuda')
                if cuda_types:
                    cuda_available = True
                    cuda_reason = "ctranslate2 CUDA OK"
                    log.log_stage('AUDIO', f'CTranslate2 CUDA: {cuda_types}')
                else:
                    cuda_reason = "ctranslate2 no CUDA"
                    log.log_stage('AUDIO',
                        'CTranslate2 has no CUDA support. Fix: pip install ctranslate2 --force-reinstall')
            except Exception as e:
                cuda_reason = f"ctranslate2 error: {e}"
                log.log_stage('AUDIO', f'CTranslate2 CUDA check failed: {e}')
        except ImportError:
            try:
                import torch
                if torch.cuda.is_available():
                    cuda_available = True
                    cuda_reason = "torch CUDA"
            except Exception:
                pass

        log.log_stage('AUDIO', f'CUDA: available={cuda_available}, reason={cuda_reason}')

        # ── Try loading (CUDA float16 → CUDA int8 → CPU int8) ──
        for tier, device, compute in [
            ('CUDA fp16', 'cuda', 'float16'),
            ('CUDA int8', 'cuda', 'int8'),
            ('CPU int8', 'cpu', 'int8'),
        ]:
            if device == 'cuda' and not cuda_available:
                continue
            try:
                log.log_stage('AUDIO', f'Loading {self.model_name} on {tier}...')
                self.engine = WhisperModel(
                    self.model_name, device=device, compute_type=compute)
                self.available = True
                self.device_used = f'{device}_{compute}'
                # Cache for reuse
                AudioIntelligence._cached_engine = self.engine
                AudioIntelligence._cached_model_name = self.model_name
                AudioIntelligence._cached_device = self.device_used
                log.log_stage('AUDIO', f'Whisper ready: {tier}')
                return True
            except Exception as e:
                log.log_stage('AUDIO', f'{tier} FAILED: {type(e).__name__}: {str(e)[:150]}')

        # Last resort: try 'base' model on CPU
        if self.model_name != 'base':
            try:
                log.log_stage('AUDIO', 'Trying base model on CPU...')
                self.engine = WhisperModel('base', device='cpu', compute_type='int8')
                self.available = True
                self.model_name = 'base'
                self.device_used = 'cpu_int8_base'
                AudioIntelligence._cached_engine = self.engine
                AudioIntelligence._cached_model_name = 'base'
                AudioIntelligence._cached_device = self.device_used
                log.log_stage('AUDIO', 'Whisper ready: CPU int8 base (lowest quality)')
                return True
            except Exception as e:
                log.log_stage('AUDIO', f'Base model FAILED: {e}')

        log.log_stage('AUDIO', 'ALL Whisper tiers failed')
        return False

    def transcribe(self, video_path: str, duration_ms: int,
                    language: str = 'auto',
                    on_progress: Callable = None) -> dict:
        """Transcribe the video's audio track.
        Optimized for speed: beam_size=1 (greedy), larger batch_size."""
        if not self.available:
            return {'speech_active': {}, 'segments': [], 'language': ''}

        log = get_logger()
        log.start_timer('transcribe')

        whisper_lang = None if language in ('auto', '', None) else language

        try:
            import tempfile
            audio_path = tempfile.mktemp(suffix='.wav')
            log.log_stage('AUDIO', f'Extracting audio from {os.path.basename(video_path)}...')
            result = subprocess.run([
                'ffmpeg', '-y', '-i', video_path,
                '-vn', '-ac', '1', '-ar', '16000', '-c:a', 'pcm_s16le',
                audio_path
            ], capture_output=True, timeout=120)

            if not os.path.exists(audio_path):
                log.log_error('AUDIO', f'Audio extraction failed (exit={result.returncode})')
                return {'speech_active': {}, 'segments': [], 'language': ''}

            audio_size = os.path.getsize(audio_path)
            log.log_stage('AUDIO', f'Audio extracted: {audio_size/1048576:.1f} MB')
            log.log_stage('AUDIO', f'Transcribing with {self.model_name} ({self.device_used})...'
                           f' language={whisper_lang or "auto"}')

            # Speed-optimized parameters:
            #   beam_size=1 (greedy decode — 3-5x faster than beam=5)
            #   batch_size=24 (more parallel on GPU)
            #   condition_on_previous_text=False (faster, no hallucination loops)
            try:
                from faster_whisper import BatchedInferencePipeline
                batched = BatchedInferencePipeline(model=self.engine)
                segments_iter, info = batched.transcribe(
                    audio_path, batch_size=24,
                    language=whisper_lang,
                    beam_size=1, vad_filter=True,
                    vad_parameters={"min_silence_duration_ms": 500},
                    word_timestamps=False,
                    condition_on_previous_text=False,
                )
                log.log_stage('AUDIO', 'Using batched inference (batch=24, beam=1)')
            except Exception as e:
                err_str = str(e)
                log.log_stage('AUDIO', f'Batched inference failed: {err_str[:120]}')
                if 'cublas' in err_str.lower() or 'cuda' in err_str.lower():
                    # Distinguish "no CUDA torch at all" from "CUDA torch
                    # but wrong version" — both produce cublas errors but
                    # need different fixes.
                    diag = ''
                    try:
                        import torch
                        if not torch.cuda.is_available():
                            diag = ('Your PyTorch is CPU-only. Install CUDA torch:\n'
                                    '  pip install --force-reinstall '
                                    'torch torchvision torchaudio '
                                    '--index-url https://download.pytorch.org/whl/cu124')
                        else:
                            tv = torch.__version__
                            cuda_tag = (tv.split('+', 1)[1]
                                        if '+cu' in tv else 'unknown')
                            if cuda_tag.startswith('cu1') and cuda_tag < 'cu120':
                                diag = (f'PyTorch is on {cuda_tag} but CTranslate2 '
                                        f'(faster-whisper) needs cuBLAS 12. Reinstall '
                                        f'torch with cu124:\n'
                                        f'  pip install --force-reinstall '
                                        f'torch torchvision torchaudio '
                                        f'--index-url '
                                        f'https://download.pytorch.org/whl/cu124')
                            else:
                                diag = ('CUDA libs may be incomplete. Try:\n'
                                        '  pip install --force-reinstall '
                                        'nvidia-cublas-cu12 nvidia-cudnn-cu12')
                    except Exception:
                        diag = ('Try: pip install --force-reinstall torch '
                                '--index-url '
                                'https://download.pytorch.org/whl/cu124')
                    log.log_stage('AUDIO', f'FIX: {diag}')
                log.log_stage('AUDIO', 'Falling back to sequential transcription (slower)')
                segments_iter, info = self.engine.transcribe(
                    audio_path, language=whisper_lang,
                    beam_size=1, vad_filter=True,
                    vad_parameters={"min_silence_duration_ms": 500},
                    condition_on_previous_text=False,
                )

            duration_sec = float(getattr(info, 'duration', 0)) or duration_ms / 1000
            language = getattr(info, 'language', 'unknown')

            segments = []
            speech_active = {}
            last_log_pct = 0
            transcribe_start = _time.monotonic()

            for seg in segments_iter:
                start_ms = int(seg.start * 1000)
                end_ms = int(seg.end * 1000)
                segments.append({
                    'start_sec': round(seg.start, 3),
                    'end_sec': round(seg.end, 3),
                    'text': seg.text.strip(),
                })

                for t in range(start_ms, end_ms, 100):
                    speech_active[t] = True

                if on_progress and duration_sec > 0:
                    on_progress(min(1.0, seg.end / duration_sec))

                if duration_sec > 0:
                    pct = int(seg.end / duration_sec * 100)
                    if pct >= last_log_pct + 25:
                        elapsed_so_far = _time.monotonic() - transcribe_start
                        remaining = (elapsed_so_far / max(0.01, seg.end / duration_sec)) - elapsed_so_far
                        log.log_stage('AUDIO',
                            f'  Transcribing {pct}% — {len(segments)} segments, '
                            f'{elapsed_so_far:.1f}s elapsed, ~{remaining:.0f}s remaining')
                        last_log_pct = pct

            try:
                os.remove(audio_path)
            except Exception:
                pass

            elapsed = log.stop_timer('transcribe')
            speed_ratio = duration_sec / max(0.01, elapsed)
            log.log_stage('AUDIO',
                f'Transcription complete: {len(segments)} segments, language={language}, '
                f'{elapsed:.1f}s ({speed_ratio:.1f}x realtime)',
                speech_seconds=round(len(speech_active) * 0.1, 1))

            if on_progress:
                on_progress(1.0)

            return {
                'speech_active': speech_active,
                'segments': segments,
                'language': language,
            }

        except Exception as e:
            log.log_error('AUDIO', f'Transcription failed: {e}')
            return {'speech_active': {}, 'segments': [], 'language': ''}


class SpeakerDiarizer:
    """
    Audio-based speaker diarization using pyannote.audio.

    Extracts the audio track from the video, runs speaker segmentation,
    and produces a timeline of who is speaking when (SPEAKER_00, SPEAKER_01, etc.)

    Requires: pip install pyannote.audio torch torchaudio
    Falls back gracefully if unavailable — the reframer still works,
    just without audio-driven speaker identification.
    """

    def __init__(self):
        self.available = False
        self.pipeline = None

    def try_load(self) -> bool:
        """Attempt to load the diarization pipeline."""
        log = get_logger()
        try:
            from pyannote.audio import Pipeline as PyannotePipeline
            import torch

            # Use the pretrained pipeline (requires accepting HF terms)
            # Falls back to a simpler approach if HF token isn't set
            hf_token = os.environ.get('HF_TOKEN') or os.environ.get('HUGGINGFACE_TOKEN')
            if hf_token:
                self.pipeline = PyannotePipeline.from_pretrained(
                    "pyannote/speaker-diarization-3.1",
                    use_auth_token=hf_token)
                if torch.cuda.is_available():
                    self.pipeline.to(torch.device("cuda"))
                self.available = True
                log.log_stage('PERCEIVE', 'Speaker diarization: pyannote 3.1 loaded (GPU)'
                              if torch.cuda.is_available()
                              else 'Speaker diarization: pyannote 3.1 loaded (CPU)')
            else:
                log.log_stage('PERCEIVE',
                    'Speaker diarization: HF_TOKEN not set. '
                    'Set HF_TOKEN env var with a Hugging Face token that has '
                    'accepted pyannote/speaker-diarization-3.1 terms. '
                    'Falling back to mouth-motion heuristic.')
                return False

        except ImportError:
            log.log_stage('PERCEIVE',
                'Speaker diarization unavailable (pip install pyannote.audio). '
                'Using mouth-motion heuristic instead.')
        except Exception as e:
            log.log_stage('PERCEIVE', f'Speaker diarization failed to load: {str(e)[:150]}')
        return self.available

    def diarize(self, video_path: str, duration_ms: int) -> Dict[int, str]:
        """Run diarization on the video's audio track.
        Returns {time_ms: speaker_id} at 200ms resolution."""
        if not self.available:
            return {}

        log = get_logger()
        log.start_timer('diarize')

        try:
            # Extract audio to temp WAV
            import tempfile
            audio_path = tempfile.mktemp(suffix='.wav')
            subprocess.run([
                'ffmpeg', '-y', '-i', video_path,
                '-vn', '-acodec', 'pcm_s16le', '-ar', '16000', '-ac', '1',
                audio_path
            ], capture_output=True, timeout=120)

            if not os.path.exists(audio_path):
                log.log_error('PERCEIVE', 'Audio extraction failed')
                return {}

            # Run diarization
            diarization = self.pipeline(audio_path)

            # Convert to timeline at 200ms resolution
            timeline = {}
            for turn, _, speaker in diarization.itertracks(yield_label=True):
                start_ms = int(turn.start * 1000)
                end_ms = int(turn.end * 1000)
                for t in range(start_ms, end_ms, 200):
                    timeline[t] = speaker

            # Cleanup
            try:
                os.remove(audio_path)
            except Exception:
                pass

            elapsed = log.stop_timer('diarize')
            n_speakers = len(set(timeline.values()))
            log.log_stage('PERCEIVE', f'Diarization complete: {n_speakers} speakers found',
                           elapsed_sec=round(elapsed, 2),
                           segments=len(timeline))
            return timeline

        except Exception as e:
            log.log_error('PERCEIVE', f'Diarization failed: {e}')
            return {}


class Perceiver:
    """
    Stage 1: Extract faces, scenes, motion from video.

    Face detection: DNN ResNet-10 SSD (auto-downloaded, ~50x more accurate
    than Haar cascades). Falls back to Haar if model download fails.

    Performance:
      - SEEK to sample frames (skip non-analyzed frames)
      - Downscale to 640px for detection, scale coords back
      - Frame differencing for motion + spatial hotspot
      - Temporal smoothing + persistent track IDs
    """

    def __init__(self, video_path: str, sample_fps: float = 3.0,
                 source_language: str = 'auto'):
        self.path = video_path
        self.sample_fps = sample_fps
        self.source_language = source_language
        self.cancelled = False

        # Tiered face detector: YOLO → DNN → Haar
        self.face_detector = FaceDetector()

        # Audio intelligence: Whisper transcription for speech detection
        self.audio_intel = AudioIntelligence()

        # Speaker diarization (optional — needs pyannote + HF token)
        self.diarizer = SpeakerDiarizer()

        # Track state
        self._next_track_id = 0
        self._active_tracks: List[dict] = []
        self._prev_gray_for_motion = None
        self._prev_frame_for_face_motion = None

    def run(self, on_progress: Callable = None) -> PerceptionResult:
        log = get_logger()
        log.start_timer('perceive')
        log.log_stage('PERCEIVE', f'Starting analysis: {self.path}',
                       sample_fps=self.sample_fps)

        cap = cv2.VideoCapture(self.path)
        if not cap.isOpened():
            log.log_error('PERCEIVE', f'Cannot open: {self.path}')
            raise FileNotFoundError(f"Cannot open: {self.path}")

        r = PerceptionResult()
        r.fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
        r.src_w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        r.src_h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        r.total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        r.duration_ms = int(r.total_frames / r.fps * 1000)

        log.log_stage('PERCEIVE', f'Source: {r.src_w}x{r.src_h} @ {r.fps:.1f}fps, '
                       f'{r.total_frames} frames, {r.duration_ms/1000:.1f}s')
        log.log_stage('PERCEIVE', f'Face detector: {self.face_detector.tier}')

        # Detection resolution: scale down for speed, but keep enough pixels
        # to resolve small faces on high-res sources. 720p/1080p → 640px wide,
        # 1440p+ → 960px wide, 4K+ → 1280px wide. The extra pixels matter
        # most for tiled and YOLO-assisted YuNet passes.
        #
        # NOTE: v5.1 briefly bumped 4K to 1920px hoping it would reduce
        # track fragmentation. Empirically the opposite happened — going
        # 1280→1920 produced MORE tracks (74→101 on the Verzuz test) AND
        # took 50% longer per frame. Reverted to 1280 in v5.2. The real
        # fragmentation fix is the track-merge post-pass, not detection
        # resolution.
        if r.src_w >= 3840:
            target_det_w = 1280
        elif r.src_w >= 2560:
            target_det_w = 960
        else:
            target_det_w = 640
        det_scale = min(1.0, float(target_det_w) / r.src_w)
        det_w = int(r.src_w * det_scale)
        det_h = int(r.src_h * det_scale)
        log.log_stage('PERCEIVE', f'Detection resolution: {det_w}x{det_h} '
                       f'(scale {det_scale:.2f}x)')

        # Min/max face sizes at detection resolution
        min_face = max(20, int(det_w * 0.04))
        max_face = int(det_w * 0.80)

        # Compute which frames to sample (seek directly to them)
        sample_interval_ms = 1000.0 / self.sample_fps
        sample_times_ms = []
        t = 0.0
        while t < r.duration_ms:
            sample_times_ms.append(int(t))
            t += sample_interval_ms
        total_samples = len(sample_times_ms)
        log.log_stage('PERCEIVE', f'Will analyze {total_samples} samples '
                       f'({self.sample_fps} fps, every {sample_interval_ms:.0f}ms)')

        prev_gray_small = None
        prev_hist = None
        recent_raw: List[List[dict]] = []

        for i, time_ms in enumerate(sample_times_ms):
            if self.cancelled:
                break

            # Smart frame reading: sequential read when samples are close together,
            # seek only when jumping more than 5 frames ahead
            target_frame = int(time_ms / 1000.0 * r.fps)
            current_pos = int(cap.get(cv2.CAP_PROP_POS_FRAMES))
            gap = target_frame - current_pos

            if gap < 0 or gap > 5:
                # Need to seek — we're behind or too far ahead
                cap.set(cv2.CAP_PROP_POS_FRAMES, min(target_frame, r.total_frames - 1))
            elif gap > 1:
                # Skip a few frames by grabbing without decoding
                for _ in range(gap - 1):
                    cap.grab()

            ret, frame = cap.read()
            if not ret:
                continue

            # Downscale ONCE — INTER_LINEAR is 2x faster than INTER_AREA
            # and visually identical at this scale ratio
            small_bgr = cv2.resize(frame, (det_w, det_h), interpolation=cv2.INTER_LINEAR)
            gray_small = cv2.cvtColor(small_bgr, cv2.COLOR_BGR2GRAY)

            # ── Face detection at low res ──
            raw_faces = self._detect_faces_fast(
                gray_small, small_bgr, min_face, max_face, det_w, det_h, det_scale)

            # Temporal smoothing
            recent_raw.append(raw_faces)
            if len(recent_raw) > 4:
                recent_raw.pop(0)
            confirmed = self._temporal_filter(recent_raw)

            # Track assignment
            tracked = self._assign_tracks(confirmed, time_ms)
            r.face_timeline[time_ms] = tracked

            # ── Scene cuts (histogram at low res — very fast) ──
            hist = cv2.calcHist([gray_small], [0], None, [32], [0, 256])
            cv2.normalize(hist, hist)
            if prev_hist is not None:
                diff = cv2.compareHist(prev_hist, hist, cv2.HISTCMP_BHATTACHARYYA)
                if diff > 0.35:
                    r.scene_cuts.append(time_ms)
            prev_hist = hist.copy()

            # ── Motion (vectorized frame diff + hotspot) ──
            if prev_gray_small is not None:
                diff_frame = cv2.absdiff(prev_gray_small, gray_small)
                motion_mag = float(np.mean(diff_frame)) / 255.0 * 10.0
                r.motion_timeline[time_ms] = motion_mag

                # Vectorized motion hotspot: reshape into grid, sum each cell
                grid_rows, grid_cols = 3, 6
                cell_h = det_h // grid_rows
                cell_w = det_w // grid_cols
                # Crop to exact grid size
                cropped_diff = diff_frame[:cell_h * grid_rows, :cell_w * grid_cols]
                # Reshape into (grid_rows, cell_h, grid_cols, cell_w) and mean over cells
                grid = cropped_diff.reshape(grid_rows, cell_h, grid_cols, cell_w)
                cell_means = grid.mean(axis=(1, 3))  # (grid_rows, grid_cols)
                best_idx = np.argmax(cell_means)
                best_gy, best_gx = divmod(best_idx, grid_cols)
                best_intensity = float(cell_means[best_gy, best_gx])

                r.motion_hotspot[time_ms] = {
                    'cx': int((best_gx + 0.5) * cell_w / det_scale),
                    'cy': int((best_gy + 0.5) * cell_h / det_scale),
                    'intensity': round(best_intensity / 255.0, 4),
                }
            prev_gray_small = gray_small  # cvtColor creates new array each iteration

            if on_progress and i % 20 == 0:
                on_progress(i / total_samples)

            # Periodic progress log every 25%
            if i > 0 and total_samples > 20 and i % (total_samples // 4) == 0:
                pct = int(i / total_samples * 100)
                faces_so_far = sum(1 for t2 in list(r.face_timeline.keys())[:i+1]
                                   if r.face_timeline.get(t2))
                log.log_stage('PERCEIVE',
                    f'  Face detection {pct}%: {faces_so_far} samples with faces '
                    f'({i+1}/{total_samples} processed)')

        cap.release()
        if on_progress:
            on_progress(1.0)

        # Face detection summary
        total_face_samples = sum(1 for faces in r.face_timeline.values() if faces)
        total_faces_detected = sum(len(faces) for faces in r.face_timeline.values())
        unique_tracks = set()
        track_sample_counts = {}
        for faces in r.face_timeline.values():
            for f in faces:
                tid = f.get('track_id', -1)
                if tid >= 0:
                    unique_tracks.add(tid)
                    track_sample_counts[tid] = track_sample_counts.get(tid, 0) + 1

        log.log_stage('PERCEIVE',
            f'Face detection complete:\n'
            f'  Total samples: {len(r.face_timeline)}\n'
            f'  Samples with faces: {total_face_samples} '
            f'({total_face_samples*100//max(1,len(r.face_timeline))}%)\n'
            f'  Total detections: {total_faces_detected}\n'
            f'  Unique tracks: {len(unique_tracks)}\n'
            f'  Scene cuts: {len(r.scene_cuts)}\n'
            f'  Detector tier: {self.face_detector.tier}')

        # Log each track's stats
        if track_sample_counts:
            for tid in sorted(track_sample_counts.keys()):
                count = track_sample_counts[tid]
                log.log_stage('PERCEIVE',
                    f'  Track {tid}: {count} samples '
                    f'({count*100//max(1,len(r.face_timeline))}% of video)')

        # ── Audio intelligence (Whisper transcription) ──
        if self.audio_intel.try_load():
            audio_result = self.audio_intel.transcribe(
                self.path, r.duration_ms,
                language=self.source_language,
                on_progress=on_progress)
            r.speech_active = audio_result.get('speech_active', {})
            r.transcript_segments = audio_result.get('segments', [])
            r.detected_language = audio_result.get('language', '')

        # ── Track merge post-pass ──
        # The frame-by-frame tracker is conservative: any occlusion, motion
        # blur, or missed detection over a few hundred ms creates a new
        # track ID. On a 10-minute interview that often produces 50-100
        # track IDs for 2-3 actual people. Each fragment break breaks the
        # speaker_lock chain, costs saliency accuracy, and corrupts the
        # diarization-to-track mapping. Merge fragments that look like the
        # same person resuming after a brief gap.
        self._merge_fragmented_tracks(r)

        # ── Identity-based re-ID merge ──
        # The heuristic merge above only handles brief gaps + similar
        # position. For multi-camera-angle content (TV interviews, podcasts
        # with 3+ cameras), the same person reappears at a new x-position,
        # different scale, different lighting — heuristic merge misses
        # these and we end up with one canonical track per camera angle
        # per person. v5.5 adds an embedding-based pass: extract a face
        # signature for each track, cluster by cosine similarity, merge
        # tracks that match the same identity.
        #
        # This requires InsightFace; if not installed we silently skip
        # and the heuristic merge is the final word.
        try:
            self._reid_merge_tracks(r)
        except Exception as e:
            log = get_logger()
            log.log_stage('PERCEIVE',
                f'Re-ID merge skipped: {type(e).__name__}: {str(e)[:100]}')

        # ── Speaker diarization (audio-based) ──
        if self.diarizer.try_load():
            r.speaker_timeline = self.diarizer.diarize(self.path, r.duration_ms)

            # Link tracks to speakers: for each tracked face, find which speaker
            # is active at the times when that face has the most mouth motion
            if r.speaker_timeline:
                self._link_tracks_to_speakers(r)

        elapsed = log.stop_timer('perceive')
        total_faces = sum(1 for faces in r.face_timeline.values() if faces)
        log.log_stage('PERCEIVE', 'Analysis complete',
                       elapsed_sec=round(elapsed, 2),
                       face_samples=len(r.face_timeline),
                       samples_with_faces=total_faces,
                       scene_cuts=len(r.scene_cuts),
                       motion_samples=len(r.motion_timeline),
                       source_resolution=f'{r.src_w}x{r.src_h}',
                       detection_resolution=f'{det_w}x{det_h}',
                       source_fps=r.fps,
                       duration_sec=round(r.duration_ms / 1000, 2))

        return r

    def _detect_faces_fast(self, gray, frame_bgr, min_face, max_face,
                       det_w, det_h, scale) -> List[dict]:
        """Detect faces at detection resolution (BGR input, no conversion needed)."""
        # Use the detector's own default confidence (lowered to 0.30 in this
        # build for better recall on dim/angled faces in panel shots). The
        # previous hardcoded 0.40 silently overrode that default.
        raw_faces = self.face_detector.detect(frame_bgr)

        validated = []
        for face in raw_faces:
            fx, fy, fw, fh = face['x'], face['y'], face['w'], face['h']

            if fy + fh > det_h * 0.92 and fh < det_h * 0.12:
                continue

            motion_score = 0.0
            mouth_motion = 0.0

            if self._prev_frame_for_face_motion is not None:
                prev_g = self._prev_frame_for_face_motion
                try:
                    cur_roi = gray[fy:fy+fh, fx:fx+fw]
                    prev_roi = prev_g[fy:fy+fh, fx:fx+fw]
                    if cur_roi.shape == prev_roi.shape and cur_roi.size > 0:
                        # Normalize face ROI to a fixed size before absdiff.
                        # Small faces (~30px) otherwise produce noisy motion
                        # readings dominated by single-pixel quantization.
                        target = (96, 96)
                        cur_n = cv2.resize(cur_roi, target,
                                           interpolation=cv2.INTER_LINEAR)
                        prev_n = cv2.resize(prev_roi, target,
                                            interpolation=cv2.INTER_LINEAR)
                        diff = cv2.absdiff(cur_n, prev_n)
                        motion_score = float(np.mean(diff)) / 255.0

                    mouth_y = fy + int(fh * 0.6)
                    cur_m = gray[mouth_y:fy+fh, fx:fx+fw]
                    prev_m = prev_g[mouth_y:fy+fh, fx:fx+fw]
                    if cur_m.shape == prev_m.shape and cur_m.size > 0:
                        # Same trick for the mouth strip — resize to a fixed
                        # size so a 30px-wide face's mouth signal is comparable
                        # to a 200px-wide face's mouth signal.
                        target_m = (64, 24)
                        cur_mn = cv2.resize(cur_m, target_m,
                                            interpolation=cv2.INTER_LINEAR)
                        prev_mn = cv2.resize(prev_m, target_m,
                                             interpolation=cv2.INTER_LINEAR)
                        diff_m = cv2.absdiff(cur_mn, prev_mn)
                        mouth_motion = float(np.mean(diff_m)) / 255.0
                except (IndexError, ValueError, cv2.error):
                    pass

            self._prev_frame_for_face_motion = gray  # reuse, don't copy

            inv_scale = 1.0 / scale
            src_x = int(fx * inv_scale)
            src_y = int(fy * inv_scale)
            src_w = int(fw * inv_scale)
            src_h = int(fh * inv_scale)

            area_score = (src_w * src_h) / max(1, (det_w * det_h) * inv_scale * inv_scale)
            saliency = area_score * 0.3 + motion_score * 0.3 + mouth_motion * 0.4

            validated.append({
                'x': src_x, 'y': src_y,
                'w': src_w, 'h': src_h,
                'cx': src_x + src_w // 2,
                'cy': src_y + src_h // 2,
                'area': src_w * src_h,
                'confidence': face.get('confidence', 0.5),
                'motion': round(motion_score, 4),
                'mouth_motion': round(mouth_motion, 4),
                'saliency': round(saliency, 4),
            })

        return validated

    def _temporal_filter(self, recent_raw: List[List[dict]]) -> List[dict]:
        """Confirm faces by requiring persistence across multiple recent samples.

        A face is kept only if it has a near-position match in at least one
        of the last few samples. The current sample is the candidate set;
        we look back over recent_raw[:-1] for confirmation.

        Critical: when the previous sample is empty (e.g. right after a
        scene cut), we DO NOT auto-accept the current sample's faces —
        that previously let ghost detections through unfiltered. Instead
        we look further back to find ANY recent confirmation.
        """
        if not recent_raw:
            return []
        current = recent_raw[-1]
        if not current:
            return []

        # Look back at the last 3 samples for confirmation. With 5 fps
        # sampling that's a 600ms window — enough to bridge a single
        # missed detection without letting ghosts through.
        history = recent_raw[-4:-1] if len(recent_raw) >= 4 else recent_raw[:-1]
        prev_pool = []
        for sample in history:
            prev_pool.extend(sample)

        # If we have no history at all (literally the first sample of a
        # video), accept current — there's nothing to compare against.
        if not prev_pool and len(recent_raw) <= 1:
            return current

        # If history exists but is empty (scene cut just happened),
        # require the current sample to have multiple coherent faces
        # before accepting any. Single-face detections after an empty
        # window are the highest-risk false positives.
        if not prev_pool:
            if len(current) < 2:
                return []
            return current

        confirmed = []
        for face in current:
            for pf in prev_pool:
                # Manhattan distance is faster than sqrt and good enough
                dist = abs(face['cx'] - pf['cx']) + abs(face['cy'] - pf['cy'])
                # Slightly tighter linking (was 3.0 face widths) — at
                # 5 fps a face shouldn't move more than ~2 widths between
                # samples unless it's a scene cut, and scene cuts get
                # handled by the no-history branch above.
                if dist < face['w'] * 2.5:
                    confirmed.append(face)
                    break

        return confirmed

    def _assign_tracks(self, faces: List[dict], time_ms: int) -> List[dict]:
        """Assign persistent track IDs via position proximity.
        Uses wider linking and longer gap tolerance to avoid track fragmentation."""
        max_gap_ms = 5000    # 5 seconds before a track expires (was 3s)
        max_link_dist_ratio = 4.0  # 4x face width linking distance (was 2.5x)

        self._active_tracks = [
            t for t in self._active_tracks
            if time_ms - t['last_seen_ms'] < max_gap_ms
        ]

        result = []
        used_tracks = set()

        for face in faces:
            best_track = None
            best_dist = float('inf')
            for track in self._active_tracks:
                if track['id'] in used_tracks:
                    continue
                dist = math.sqrt(
                    (face['cx'] - track['cx'])**2 + (face['cy'] - track['cy'])**2)
                max_dist = max(face['w'], track['w']) * max_link_dist_ratio
                if dist < max_dist and dist < best_dist:
                    best_dist = dist
                    best_track = track

            if best_track:
                track_id = best_track['id']
                # Smooth track position with exponential moving average
                # This prevents the track from jumping on noisy detections
                alpha = 0.6  # 60% new position, 40% old
                best_track.update({
                    'cx': int(face['cx'] * alpha + best_track['cx'] * (1 - alpha)),
                    'cy': int(face['cy'] * alpha + best_track['cy'] * (1 - alpha)),
                    'w': int(face['w'] * alpha + best_track['w'] * (1 - alpha)),
                    'h': int(face['h'] * alpha + best_track['h'] * (1 - alpha)),
                    'last_seen_ms': time_ms,
                })
                used_tracks.add(track_id)
            else:
                track_id = self._next_track_id
                self._next_track_id += 1
                self._active_tracks.append({
                    'id': track_id, 'cx': face['cx'], 'cy': face['cy'],
                    'w': face['w'], 'h': face['h'],
                    'last_seen_ms': time_ms,
                })

            result.append({**face, 'track_id': track_id})

        return result

    def _link_tracks_to_speakers(self, r: PerceptionResult):
        """Link face tracks to audio speakers.
        For each track, find which speaker is most often active when that
        track's face has high mouth motion (= that face is speaking)."""
        track_speaker_votes = {}  # track_id → {speaker_id: vote_count}

        for time_ms, faces in r.face_timeline.items():
            # Find nearest speaker label (within 200ms)
            speaker = None
            for offset in [0, -200, 200, -400, 400]:
                t = time_ms + offset
                if t in r.speaker_timeline:
                    speaker = r.speaker_timeline[t]
                    break
            if not speaker:
                continue

            # Vote: the face with most mouth motion at this time gets the speaker label
            speaking_faces = [f for f in faces if f.get('mouth_motion', 0) > 0.01]
            if speaking_faces:
                best = max(speaking_faces, key=lambda f: f.get('mouth_motion', 0))
                tid = best.get('track_id', -1)
                if tid >= 0:
                    track_speaker_votes.setdefault(tid, {})
                    track_speaker_votes[tid][speaker] = track_speaker_votes[tid].get(speaker, 0) + 1

        # Assign each track to its most-voted speaker
        for tid, votes in track_speaker_votes.items():
            if votes:
                best_speaker = max(votes, key=votes.get)
                r.track_speaker_map[tid] = best_speaker

        log = get_logger()
        log.log_stage('PERCEIVE', f'Track-speaker links: {len(r.track_speaker_map)} tracks mapped',
                       mapping={str(k): v for k, v in r.track_speaker_map.items()})

    def _merge_fragmented_tracks(self, r: PerceptionResult):
        """Collapse track IDs that are clearly the same person.

        The frame-tracker creates a new ID whenever the linking distance
        is exceeded for too long. On long videos with occlusions, mics,
        head-turns, and motion blur, this fragments 2-3 real subjects
        into dozens of tracks. We collapse fragments that:

          1. Don't temporally overlap (one track ends before the next
             begins, with at most a 4-second gap)
          2. Resume in roughly the same screen position (face center
             within 1.5× face width)
          3. Have similar face size (within 50%)

        Multiple fragments can chain into a single canonical ID via union-
        find: A→B and B→C both merge → A=B=C.

        This is intentionally conservative — it only merges when ALL three
        conditions hold. False merges (linking person A to person B) would
        be much worse than leaving fragmentation in place.
        """
        log = get_logger()

        # Build per-track summary: first/last seen time, position samples,
        # average face width
        track_info = {}  # tid → {first_t, last_t, positions: [(t, cx, cy, w)]}
        for time_ms in sorted(r.face_timeline.keys()):
            for f in r.face_timeline[time_ms]:
                tid = f.get('track_id', -1)
                if tid < 0:
                    continue
                if tid not in track_info:
                    track_info[tid] = {
                        'first_t': time_ms,
                        'last_t': time_ms,
                        'positions': [],
                    }
                track_info[tid]['last_t'] = time_ms
                track_info[tid]['positions'].append(
                    (time_ms, f['cx'], f['cy'], f['w']))

        if len(track_info) < 2:
            return

        # Union-find for chaining merges
        parent = {tid: tid for tid in track_info}

        def find(t):
            while parent[t] != t:
                parent[t] = parent[parent[t]]
                t = parent[t]
            return t

        def union(a, b):
            ra, rb = find(a), find(b)
            if ra != rb:
                parent[max(ra, rb)] = min(ra, rb)

        # Pair up tracks that could be fragments of the same person
        # Iterate in order of first appearance so chained merges stay stable
        sorted_tids = sorted(track_info.keys(),
                             key=lambda t: track_info[t]['first_t'])

        # Tuning: v5.1 used GAP=4000ms, POS=1.5x, SIZE=1.5x and still left
        # 73-101 tracks on a 10-min interview. The reality is that tracks
        # break on every camera angle change, even when the actual person
        # is the same. Two-person interviews realistically have ~5-15
        # canonical "appearances" per person (different mics positions,
        # leans, occlusions), so merging up to ~15s gaps and looser
        # spatial tolerance is appropriate. False merges are mitigated by
        # the size-ratio constraint and by the conservative AND of all
        # three conditions.
        MERGE_GAP_MS = 15000          # Up to 15s of absence between fragments
        POS_DIST_RATIO = 2.5          # Resume within 2.5× face width
        SIZE_RATIO_MAX = 2.0          # Width within 100% (2x range)

        merge_count = 0
        for i, a in enumerate(sorted_tids):
            a_info = track_info[a]
            a_end = a_info['last_t']
            # Last few positions of A (use median for robustness)
            a_tail = a_info['positions'][-min(5, len(a_info['positions'])):]
            a_med_cx = int(np.median([p[1] for p in a_tail]))
            a_med_cy = int(np.median([p[2] for p in a_tail]))
            a_med_w = int(np.median([p[3] for p in a_tail]))

            for b in sorted_tids[i + 1:]:
                b_info = track_info[b]
                b_start = b_info['first_t']

                # Cond 1: temporal — B starts after A ends, gap small enough
                gap = b_start - a_end
                if gap < 0:
                    continue  # they overlap → distinct people, never merge
                if gap > MERGE_GAP_MS:
                    # Sorted by start time, so further B's are even further
                    break

                # Cond 2: spatial — B starts where A left off
                b_head = b_info['positions'][:min(5, len(b_info['positions']))]
                b_med_cx = int(np.median([p[1] for p in b_head]))
                b_med_cy = int(np.median([p[2] for p in b_head]))
                b_med_w = int(np.median([p[3] for p in b_head]))

                dist = math.sqrt((a_med_cx - b_med_cx) ** 2 +
                                  (a_med_cy - b_med_cy) ** 2)
                max_dist = max(a_med_w, b_med_w) * POS_DIST_RATIO
                if dist > max_dist:
                    continue

                # Cond 3: size — face widths comparable
                size_ratio = max(a_med_w, b_med_w) / max(1, min(a_med_w, b_med_w))
                if size_ratio > SIZE_RATIO_MAX:
                    continue

                # All three conditions hold — merge B into A
                union(a, b)
                merge_count += 1

        if merge_count == 0:
            log.log_stage('PERCEIVE',
                f'Track merge: no fragments collapsed '
                f'({len(track_info)} tracks)')
            return

        # Apply the union-find map to every face record in the timeline
        for time_ms, faces in r.face_timeline.items():
            for f in faces:
                tid = f.get('track_id', -1)
                if tid >= 0:
                    f['track_id'] = find(tid)

        # Count distinct canonical IDs after merging
        canonical = {find(t) for t in track_info}
        log.log_stage('PERCEIVE',
            f'Track merge: collapsed {merge_count} fragments → '
            f'{len(canonical)} canonical tracks (was {len(track_info)})')

    def _reid_merge_tracks(self, r: PerceptionResult):
        """Merge tracks using face embeddings (InsightFace ArcFace).

        Strategy:
          1. For each track with ≥MIN_SAMPLES_FOR_REID samples, sample
             N_EMBED_SAMPLES face crops at evenly-spaced timestamps.
          2. Run each crop through InsightFace's ArcFace embedding model.
             Average the embeddings to get a per-track centroid.
          3. Cosine-similarity all pairs of centroids; build a same-identity
             graph (edge if sim > SIM_THRESHOLD).
          4. Run union-find over the graph; merge each connected component
             by rewriting track_ids in face_timeline.

        Why a track must have ≥MIN_SAMPLES to participate: phantom tracks
        (toys, posters, motion-blur ghosts) often only have 5-15 samples
        and produce noisy embeddings that can falsely cluster with a real
        identity. Setting a floor avoids this. Phantom tracks are NOT
        merged into real tracks — they remain unmerged and get filtered
        downstream by the real_tracks filter.

        Failure modes & fallbacks:
          - InsightFace not installed → return immediately, log nothing
          - Model download fails → log, return
          - Per-track embedding fails → skip that track, don't crash
          - Empty face crop → skip
        """
        log = get_logger()

        # Tunables
        MIN_SAMPLES_FOR_REID = 30   # ≥10s of screen time at 3fps
        N_EMBED_SAMPLES = 5          # 5 face crops per track for averaging
        SIM_THRESHOLD = 0.50         # cosine similarity for same-identity
        # 0.50 is a moderate threshold. ArcFace cosine sims:
        #   >0.65 = "definitely same person"
        #   0.50-0.65 = "probably same person, different angle/lighting"
        #   <0.40 = "different person"
        # We pick 0.50 to be aggressive about merging (the cost of a false
        # merge between two real subjects is high, but in practice
        # ArcFace's cross-identity floor is ~0.30-0.40 so 0.50 is safe).

        # Try to import — fail silently if missing (logged elsewhere)
        try:
            from insightface.app import FaceAnalysis
        except ImportError:
            return  # InsightFace not installed; just skip
        except Exception as e:
            log.log_stage('PERCEIVE',
                f'Re-ID: insightface import error: {e}')
            return

        # Identify tracks worth embedding
        track_samples = {}  # tid → [(time_ms, face_dict), ...]
        for time_ms, faces in r.face_timeline.items():
            for f in faces:
                tid = f.get('track_id', -1)
                if tid < 0:
                    continue
                track_samples.setdefault(tid, []).append((time_ms, f))

        eligible_tids = [tid for tid, samples in track_samples.items()
                          if len(samples) >= MIN_SAMPLES_FOR_REID]
        if len(eligible_tids) < 2:
            log.log_stage('PERCEIVE',
                f'Re-ID: only {len(eligible_tids)} eligible tracks '
                f'(≥{MIN_SAMPLES_FOR_REID} samples); skipping')
            return

        log.log_stage('PERCEIVE',
            f'Re-ID: embedding {len(eligible_tids)} eligible tracks '
            f'(of {len(track_samples)} total)')

        # Initialize FaceAnalysis with a small, CPU-friendly model pack.
        # `buffalo_s` is ~25MB, ArcFace + RetinaFace + landmarker.
        # We only use the recognition (embedding) part.
        try:
            face_app = FaceAnalysis(
                name='buffalo_s',
                allowed_modules=['recognition'],  # only need ArcFace
                providers=['CPUExecutionProvider'],
            )
            face_app.prepare(ctx_id=-1, det_size=(160, 160))  # CPU
        except Exception as e:
            log.log_stage('PERCEIVE',
                f'Re-ID: InsightFace init failed: {type(e).__name__}: '
                f'{str(e)[:120]}; skipping')
            return

        # Open the video for crop extraction
        try:
            cap = cv2.VideoCapture(self.path)
            if not cap.isOpened():
                log.log_stage('PERCEIVE',
                    f'Re-ID: could not open video for crops; skipping')
                return
            src_fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
        except Exception as e:
            log.log_stage('PERCEIVE',
                f'Re-ID: video open error: {e}; skipping')
            return

        # For each eligible track, gather embeddings
        track_embeds = {}  # tid → averaged 512-D numpy array
        for tid in eligible_tids:
            samples = track_samples[tid]
            if len(samples) > N_EMBED_SAMPLES:
                # Pick evenly-spaced indices
                step = len(samples) // N_EMBED_SAMPLES
                picks = [samples[i * step] for i in range(N_EMBED_SAMPLES)]
            else:
                picks = samples

            embeds = []
            for time_ms, f in picks:
                # Read the frame at this timestamp
                frame_idx = int(time_ms / 1000.0 * src_fps)
                cap.set(cv2.CAP_PROP_POS_FRAMES, frame_idx)
                ret, frame = cap.read()
                if not ret or frame is None:
                    continue

                # Crop the face region with a 25% margin
                fx, fy, fw, fh = f['x'], f['y'], f['w'], f['h']
                margin = int(max(fw, fh) * 0.25)
                x1 = max(0, fx - margin)
                y1 = max(0, fy - margin)
                x2 = min(frame.shape[1], fx + fw + margin)
                y2 = min(frame.shape[0], fy + fh + margin)
                if x2 - x1 < 40 or y2 - y1 < 40:
                    continue
                crop = frame[y1:y2, x1:x2]

                try:
                    # Build a synthetic Face object that InsightFace's
                    # recognition module can consume. We feed the crop's
                    # full bbox so it extracts the embedding from the
                    # whole region. (We bypass detection because we
                    # already have a known face here.)
                    from insightface.app.common import Face
                    bbox = np.array([0, 0, crop.shape[1], crop.shape[0]],
                                     dtype=np.float32)
                    # 5-point landmarks: eyes, nose, mouth corners — used
                    # for face alignment before embedding. We approximate
                    # them as proportional positions inside the crop, which
                    # is good enough for ArcFace's robustness.
                    h, w = crop.shape[:2]
                    kps = np.array([
                        [w*0.30, h*0.40],  # left eye
                        [w*0.70, h*0.40],  # right eye
                        [w*0.50, h*0.55],  # nose
                        [w*0.35, h*0.75],  # left mouth
                        [w*0.65, h*0.75],  # right mouth
                    ], dtype=np.float32)
                    face_obj = Face(bbox=bbox, kps=kps, det_score=1.0)
                    for model in face_app.models.values():
                        if hasattr(model, 'get'):
                            model.get(crop, face_obj)
                    if face_obj.normed_embedding is not None:
                        embeds.append(face_obj.normed_embedding)
                except Exception:
                    # Don't let one bad crop kill the whole track
                    continue

            if embeds:
                # Average and re-normalize
                avg = np.mean(np.stack(embeds), axis=0)
                norm = np.linalg.norm(avg)
                if norm > 1e-6:
                    track_embeds[tid] = avg / norm

        cap.release()

        if len(track_embeds) < 2:
            log.log_stage('PERCEIVE',
                f'Re-ID: only {len(track_embeds)} tracks produced embeddings; '
                f'skipping merge')
            return

        # Build similarity graph + union-find
        tids_list = sorted(track_embeds.keys())
        parent = {t: t for t in tids_list}
        def find(x):
            while parent[x] != x:
                parent[x] = parent[parent[x]]
                x = parent[x]
            return x
        def union(a, b):
            ra, rb = find(a), find(b)
            if ra != rb:
                parent[ra] = rb

        merge_pairs = []
        for i, a in enumerate(tids_list):
            for b in tids_list[i+1:]:
                sim = float(np.dot(track_embeds[a], track_embeds[b]))
                if sim >= SIM_THRESHOLD:
                    union(a, b)
                    merge_pairs.append((a, b, sim))

        if not merge_pairs:
            log.log_stage('PERCEIVE',
                f'Re-ID: no track pairs above similarity threshold '
                f'({SIM_THRESHOLD}); no merges')
            return

        # Apply merges to face_timeline
        # NOTE: tracks that didn't get embeddings (too few samples)
        # are NOT touched here — they keep their original ids and will
        # be filtered out by the downstream real_tracks check.
        rewrites = 0
        for time_ms, faces in r.face_timeline.items():
            for f in faces:
                tid = f.get('track_id', -1)
                if tid in track_embeds:
                    new_tid = find(tid)
                    if new_tid != tid:
                        f['track_id'] = new_tid
                        rewrites += 1

        # Count distinct canonical IDs in the embedded set
        canonical_after = {find(t) for t in track_embeds}
        log.log_stage('PERCEIVE',
            f'Re-ID merge: {len(track_embeds)} embedded tracks → '
            f'{len(canonical_after)} identities '
            f'({len(merge_pairs)} pair merges, {rewrites} face record rewrites)')


# ═══════════════════════════════════════════════════════════════════════════
#  STAGE 2+3 — CLASSIFY + DECIDE  (scene → strategy → keyframes)
# ═══════════════════════════════════════════════════════════════════════════

class Planner:
    """Route scenes to strategies, emit keyframed RenderPlan."""

    def __init__(self, perc: PerceptionResult, ar_w: int = 9, ar_h: int = 16):
        self.p = perc
        self.ar_w = ar_w
        self.ar_h = ar_h

        # Compute crop dimensions from aspect ratio
        # Key insight: we're cropping FROM a 16:9 source.
        # For any target ratio narrower than source: crop width (full height)
        # For any target ratio wider/equal to source: crop height (full width)
        src_ratio = perc.src_w / perc.src_h  # e.g. 1.778 for 16:9
        target_ratio = ar_w / ar_h

        if target_ratio < src_ratio:
            # Target is narrower/taller than source → crop width, keep full height
            self.crop_h = perc.src_h
            self.crop_w = round(perc.src_h * ar_w / ar_h)
            self.crop_y = 0
        else:
            # Target is wider/same as source → crop height, keep full width
            self.crop_w = perc.src_w
            self.crop_h = round(perc.src_w * ar_h / ar_w)
            self.crop_y = max(0, (perc.src_h - self.crop_h) // 2)

        self.crop_w = min(self.crop_w, perc.src_w)
        self.crop_h = min(self.crop_h, perc.src_h)
        self.max_x = max(0, perc.src_w - self.crop_w)

        # Target output resolution (scale to common sizes)
        if ar_h >= ar_w:
            self.target_h = 1920
            self.target_w = round(1920 * ar_w / ar_h)
        else:
            self.target_w = 1920
            self.target_h = round(1920 * ar_h / ar_w)

        self.sample_times = sorted(perc.face_timeline.keys())

    def generate(self) -> RenderPlan:
        log = get_logger()
        log.start_timer('plan')
        log.log_stage('CLASSIFY', 'Segmenting scenes and routing strategies',
                       crop_w=self.crop_w, crop_h=self.crop_h,
                       crop_y=self.crop_y, max_x=self.max_x,
                       target=f'{self.target_w}x{self.target_h}',
                       aspect=f'{self.ar_w}:{self.ar_h}')

        plan = RenderPlan(
            source_width=self.p.src_w,
            source_height=self.p.src_h,
            target_width=self.target_w,
            target_height=self.target_h,
            fps=self.p.fps,
            duration_ms=self.p.duration_ms,
            crop_w=self.crop_w,
            crop_h=self.crop_h,
            crop_y=self.crop_y,
        )

        scenes = self._segment_scenes()
        log.log_stage('CLASSIFY', f'Segmented into {len(scenes)} scenes')

        # Log what audio intelligence data is available for reframing
        n_speech = len(self.p.speech_active)
        n_transcript = len(self.p.transcript_segments)
        n_speaker_map = len(self.p.track_speaker_map)
        if n_speech > 0:
            log.log_stage('CLASSIFY',
                f'Using Whisper speech data for reframing: '
                f'{n_speech} speech timestamps, {n_transcript} segments, '
                f'{n_speaker_map} track-speaker links')
        else:
            log.log_stage('CLASSIFY',
                'No audio data available — reframing uses visual-only face scoring')

        # ── REAL TRACKS FILTER ──
        # A "real" track is one that has accumulated enough samples across the
        # whole video to be plausibly a person, not a phantom. With 5 fps
        # sampling and many short-lived ghost tracks, anything under ~25
        # samples (5 seconds of cumulative screen time) is almost certainly
        # noise — toys, posters, art, edge artifacts, or briefly-glimpsed
        # background figures. Both the classifier and the safety pass use
        # this gate so phantom tracks don't drive strategy or corrective cuts.
        global_track_counts = {}
        for faces in self.p.face_timeline.values():
            seen_tracks = set()
            for f in faces:
                tid = f.get('track_id', -1)
                if tid >= 0:
                    seen_tracks.add(tid)
            for tid in seen_tracks:
                global_track_counts[tid] = global_track_counts.get(tid, 0) + 1
        self._real_tracks = {tid for tid, n in global_track_counts.items() if n >= 25}
        log.log_stage('CLASSIFY',
            f'Real-track filter: {len(self._real_tracks)}/{len(global_track_counts)} '
            f'tracks have ≥25 samples (≥5s of screen time)')

        # ── SPEAKER LOCK ──
        # Use Whisper transcript segments as natural utterance boundaries.
        # For each segment, find the real track with the most mouth motion
        # during that segment — that's the active speaker. Build a map
        # of (segment_start_ms, segment_end_ms) → locked_track_id.
        # Both S1 and S2 consult this map and snap the crop to the locked
        # track for the duration of the segment, producing crisp
        # speaker-locked cuts instead of frame-by-frame drift.
        self._speaker_lock = self._build_speaker_lock()
        n_audio = sum(1 for L in self._speaker_lock
                      if L.get('source') == 'diarization')
        n_mouth = sum(1 for L in self._speaker_lock
                      if L.get('source') == 'mouth_motion')
        log.log_stage('CLASSIFY',
            f'Speaker lock: built {len(self._speaker_lock)} '
            f'speaker-locked utterance segments from {len(self.p.transcript_segments)} '
            f'transcript segments '
            f'(audio={n_audio}, mouth_motion={n_mouth})')

        all_kf = []
        for i, (s_start, s_end) in enumerate(scenes):
            strategy = self._classify(s_start, s_end)
            kfs = self._decide(s_start, s_end, strategy)
            all_kf.extend(kfs)
            plan.strategy_log.append({
                'time_range': [s_start, s_end],
                'strategy': strategy,
            })
            plan.scenes.append({
                'start_ms': s_start, 'end_ms': s_end, 'strategy': strategy
            })
            dur_sec = (s_end - s_start) / 1000
            log.log_stage('DECIDE',
                f'Scene {i+1}/{len(scenes)}: '
                f'{s_start/1000:.1f}-{s_end/1000:.1f}s ({dur_sec:.1f}s) → '
                f'{strategy} ({len(kfs)} keyframes)')

        # Sort and deduplicate by time
        all_kf.sort(key=lambda k: k['time_ms'])
        deduped = []
        seen = set()
        for kf in all_kf:
            if kf['time_ms'] not in seen:
                seen.add(kf['time_ms'])
                deduped.append(kf)
        plan.keyframes = deduped

        # ── SPEAKER LOCK APPLICATION ──
        # Walk the keyframes and override positions inside speaker-locked
        # utterance segments. For each lock, we:
        #   1. Insert a hard-cut keyframe at the lock's start_ms snapping to
        #      the locked anchor_x (the median position of the active speaker
        #      during this utterance).
        #   2. Replace the x-position of every existing keyframe inside the
        #      lock window with the locked anchor_x.
        #   3. Remove keyframes that would jitter the position within the lock.
        #
        # The result: the crop sits on the active speaker for the duration
        # of their utterance, then cuts cleanly to the next speaker on the
        # next lock boundary. No drift, no per-sample reactions to fidgety
        # listeners.
        if self._speaker_lock:
            locked_count = 0
            inserted_anchors = 0

            # Build a fast lookup: for each kf, find which lock (if any) covers it
            new_kfs = []
            for kf in plan.keyframes:
                t = kf['time_ms']
                lock = self._get_speaker_lock_at(t)
                if lock is not None:
                    # Decide whether to override this keyframe's x with the
                    # speaker-lock anchor.
                    #
                    # Old logic (v5.1) used position distance only: keep kf if
                    # it's within crop_w/3 of the anchor. That broke for the
                    # common podcast case where the scene's S1 anchor is
                    # locked on the dominant TALKER for the whole scene
                    # (track A) — but during a 4-second response from track
                    # B, the speaker_lock correctly identifies B as the
                    # talker, just at a position where A's centered keyframe
                    # already sits. In that case the keyframe is "close" to
                    # the anchor by position but pointing at the WRONG
                    # person.
                    #
                    # New logic (v5.3): override whenever the keyframe's
                    # implicit face target differs from the lock's track_id.
                    # We approximate "implicit face target" by finding the
                    # face track whose center is closest to (kf.x + crop_w/2).
                    lock_tid = lock.get('track_id', -1)
                    kf_target_tid = self._kf_implicit_track_id(t, kf['x'])
                    delta = abs(kf['x'] - lock['anchor_x'])

                    needs_override = False
                    if lock_tid >= 0 and kf_target_tid >= 0:
                        # If the keyframe is centered on a different track
                        # than the lock targets, override regardless of
                        # position distance.
                        if kf_target_tid != lock_tid:
                            needs_override = True
                    if delta > self.crop_w // 3:
                        # Position is far enough that even if track_id
                        # detection failed, this is clearly the wrong
                        # speaker. Override.
                        needs_override = True

                    if needs_override:
                        kf = {**kf, 'x': lock['anchor_x'], 'hard_cut': True}
                        locked_count += 1
                    # Otherwise: leave kf untouched. The strategy already has
                    # a sensibly-centered position pointing at the right
                    # speaker; we don't want to drag it to the segment-mean
                    # anchor and lose centering as the speaker moves.
                new_kfs.append(kf)

            # Insert a hard-cut anchor at the start of each speaker lock that
            # doesn't already have a keyframe within ±50ms. This guarantees
            # the lock activates cleanly.
            existing_times = {kf['time_ms'] for kf in new_kfs}
            for lock in self._speaker_lock:
                anchor_t = lock['start_ms']
                # Skip if a kf already exists very near this time
                if any(abs(t - anchor_t) < 50 for t in existing_times):
                    continue
                new_kfs.append({
                    'time_ms': anchor_t,
                    'x': lock['anchor_x'],
                    'transition': 'cut',
                    'transition_ms': 0,
                    'hard_cut': True,  # protected from smoother passes
                })
                existing_times.add(anchor_t)
                inserted_anchors += 1

            new_kfs.sort(key=lambda k: k['time_ms'])
            plan.keyframes = new_kfs

            log.log_stage('DECIDE',
                f'Speaker lock applied: {locked_count} keyframes overridden, '
                f'{inserted_anchors} segment-start anchors inserted')

        # ── FINAL SAFETY: Scan every sample, insert corrections where faces are missed ──
        # The strategies may leave gaps where the interpolated crop doesn't cover faces.
        # This pass walks every sample time, checks the interpolated crop, and inserts
        # a correction keyframe whenever a face is detected but not in the crop.
        # Only acts on real tracks (precomputed above) — phantoms are ignored.
        corrected = 0
        inserted = 0

        def _real_faces_at(t):
            """Return only faces from real tracks at time t."""
            return [f for f in self.p.face_timeline.get(t, [])
                    if f.get('track_id', -1) in self._real_tracks]

        # Pass 1: Fix existing keyframes
        # Helper: windowed mouth motion averaged over ±500ms around `t` for
        # a given face's track_id. This stops single-sample mouth flickers
        # (laugh, gasp, brief reaction) from pulling a corrective keyframe
        # to the wrong person mid-utterance. Using the track's own motion
        # over a 1s window is much more stable than the instantaneous value.
        def _windowed_mouth(tid, t, half_window_ms=500):
            if tid is None or tid < 0:
                return 0.0
            motions = []
            for s in self.sample_times:
                if s < t - half_window_ms or s > t + half_window_ms:
                    continue
                for f in self.p.face_timeline.get(s, []):
                    if f.get('track_id', -1) == tid:
                        motions.append(f.get('mouth_motion', 0))
                        break
            return float(np.mean(motions)) if motions else 0.0

        for kf in plan.keyframes:
            t = kf['time_ms']
            x = kf['x']

            # Don't second-guess speaker-locked keyframes — those positions
            # were chosen based on whole-utterance audio evidence and should
            # not be moved by single-frame face scoring.
            if self._get_speaker_lock_at(t) is not None:
                continue

            best_face = None
            best_score = -1
            speech_at_t = self.p.speech_active.get(t, False)
            if not speech_at_t:
                for dt2 in [-100, 100, -200, 200]:
                    if self.p.speech_active.get(t + dt2, False):
                        speech_at_t = True
                        break

            for dt in [0, -100, 100, -200, 200]:
                faces = _real_faces_at(t + dt)
                for f in faces:
                    # Use a windowed mouth average per-track instead of the
                    # instantaneous value. The instantaneous value is noisy
                    # at 5fps; a 1s window is much more representative of
                    # whether this person is actually the talker right now.
                    f_tid = f.get('track_id', -1)
                    win_mouth = _windowed_mouth(f_tid, t + dt)
                    if speech_at_t:
                        # Hybrid (Option B): mouth-first, motion as tiebreaker
                        score = (win_mouth * 15.0 +
                                 f.get('motion', 0) * 2.0 +
                                 f.get('area', 0) * 0.0001)
                    else:
                        score = (f.get('saliency', 0) +
                                 win_mouth * 2 +
                                 f.get('area', 0) * 0.0001)
                    if score > best_score:
                        best_score = score
                        best_face = f

            if best_face is None:
                continue

            face_cx = best_face['cx']
            # Check if face is in the crop at all (not just centered)
            if not (x <= face_cx <= x + self.crop_w):
                new_x = clamp_x(face_cx - self.crop_w // 2, self.max_x)
                kf['x'] = new_x
                corrected += 1
            else:
                # Check centering against the CENTER THIRD (matches the
                # evaluator's centering metric). Earlier versions used
                # center-half (crop_w/4 from edges); that was lenient
                # enough to leave ~25% of frames with face in the outer
                # third — visible as "Best face off-center" warnings in
                # the per-second log. Tightening to center-third moves
                # the corrections to where the metric actually applies.
                center_left = x + self.crop_w // 3
                center_right = x + (2 * self.crop_w) // 3
                if not (center_left <= face_cx <= center_right):
                    kf['x'] = clamp_x(face_cx - self.crop_w // 2, self.max_x)
                    corrected += 1

        # Pass 2: Check interpolated positions at every sample time
        # and insert new keyframes where faces are missed.
        # Only consider real-track faces here too — phantom detections
        # shouldn't trigger corrective cuts.
        existing_times = {kf['time_ms'] for kf in plan.keyframes}
        new_kfs = []

        # Track the last intra-lock correction time per lock so we don't
        # spam micro-glides at every 200ms sample. ~600ms cadence is
        # enough to follow a leaning subject smoothly.
        last_lock_correction_t = -10_000

        for t in self.sample_times:
            if t in existing_times:
                continue  # already has a keyframe

            # Within a speaker lock: only insert a soft correction if the
            # locked speaker's face has drifted significantly off-center
            # (e.g. they leaned forward, shifted on the couch). The
            # correction must target the SAME track_id as the lock — never
            # cut to a different person mid-utterance — and uses a soft
            # ease_in_out transition so we glide with the speaker rather
            # than snap. Lock boundaries themselves stay hard cuts; this
            # only adds intra-lock follow-keyframes.
            active_lock = self._get_speaker_lock_at(t)
            if active_lock is not None:
                # Throttle: at most one correction per 400ms inside a lock
                if t - last_lock_correction_t < 400:
                    continue
                lock_tid = active_lock.get('track_id', -1)
                if lock_tid < 0:
                    continue  # lock has no track to follow
                # Find the locked speaker's face at time t
                locked_face = None
                for f in self.p.face_timeline.get(t, []):
                    if f.get('track_id', -1) == lock_tid:
                        locked_face = f
                        break
                if locked_face is None:
                    continue
                interp_x_lock = clamp_x(
                    interpolate_x(plan.keyframes, t), self.max_x)
                face_cx_lock = locked_face['cx']
                # Center the face in the crop (anchor = cx - crop_w/2).
                # If the face has drifted >= 1/6 of crop_w from center
                # of interpolated crop, glide to follow.
                drift = abs(face_cx_lock - (interp_x_lock + self.crop_w // 2))
                if drift > self.crop_w // 6:
                    new_x = clamp_x(
                        face_cx_lock - self.crop_w // 2, self.max_x)
                    new_kfs.append({
                        'time_ms': t,
                        'x': new_x,
                        # Soft glide — NOT a hard cut. We're following the
                        # same speaker, not switching to a new one.
                        'transition': 'ease_in_out',
                        'transition_ms': 400,
                        # No hard_cut flag — Smoother may merge consecutive
                        # micro-glides if they're <300ms apart, which is
                        # the right behaviour.
                    })
                    inserted += 1
                    last_lock_correction_t = t
                continue

            faces = _real_faces_at(t)
            if not faces:
                continue

            # What would the interpolated crop position be at this time?
            interp_x = clamp_x(interpolate_x(plan.keyframes, t), self.max_x)

            # Is the best face in the interpolated crop?
            speech_at_t = self.p.speech_active.get(t, False)
            if speech_at_t:
                # Hybrid (Option B): mouth-first, motion as tiebreaker
                # Use a windowed mouth average per-track for stability.
                best_face = max(faces, key=lambda f: (
                    _windowed_mouth(f.get('track_id', -1), t) * 15.0 +
                    f.get('motion', 0) * 2.0 +
                    f.get('area', 0) * 0.0001))
            else:
                best_face = max(faces, key=lambda f: (
                    f.get('saliency', 0) +
                    _windowed_mouth(f.get('track_id', -1), t) * 2 +
                    f.get('area', 0) * 0.0001))
            face_cx = best_face['cx']
            crop_center = interp_x + self.crop_w // 2
            face_offset = face_cx - crop_center

            if not (interp_x <= face_cx <= interp_x + self.crop_w):
                # Face completely outside the interpolated crop — insert
                # a HARD cut to slam the crop onto the face.
                new_x = clamp_x(face_cx - self.crop_w // 2, self.max_x)
                new_kfs.append({
                    'time_ms': t, 'x': new_x,
                    'transition': 'cut', 'transition_ms': 0,
                    'hard_cut': True,
                })
                inserted += 1
            elif abs(face_offset) > self.crop_w // 6:
                # Face is in the crop but off-center by more than 1/6 of
                # crop width (= more than ~200px on a 1215px crop). This
                # is what produces the "MED off-center" / "MED less
                # salient face in crop" errors — face is technically in
                # frame but pushed to the edge. Insert a soft glide to
                # re-center on it. Throttled to once per 400ms so we
                # don't create dozens of micro-keyframes for a slow drift.
                if t - last_lock_correction_t < 400:
                    continue
                new_x = clamp_x(face_cx - self.crop_w // 2, self.max_x)
                new_kfs.append({
                    'time_ms': t, 'x': new_x,
                    'transition': 'ease_in_out', 'transition_ms': 350,
                })
                inserted += 1
                last_lock_correction_t = t

        if new_kfs:
            plan.keyframes.extend(new_kfs)
            plan.keyframes.sort(key=lambda k: k['time_ms'])
            # Dedupe
            seen = set()
            deduped2 = []
            for kf in plan.keyframes:
                if kf['time_ms'] not in seen:
                    seen.add(kf['time_ms'])
                    deduped2.append(kf)
            plan.keyframes = deduped2

        if corrected > 0 or inserted > 0:
            log.log_stage('DECIDE',
                f'Safety pass: corrected {corrected} keyframes, '
                f'inserted {inserted} new corrections '
                f'(total: {len(plan.keyframes)} keyframes)')

        elapsed = log.stop_timer('plan')
        log.log_stage('DECIDE', f'RenderPlan complete: {len(deduped)} keyframes, '
                       f'{len(plan.scenes)} scenes in {elapsed:.2f}s',
                       strategies=[s['strategy'] for s in plan.strategy_log])

        return plan

    # ── Scene segmentation ──

    def _segment_scenes(self) -> List[Tuple[int, int]]:
        """Segment based on visual cuts AND dominant-talker changes.

        Real podcast/interview content typically has 30-120s "scenes"
        between camera cuts, but speakers swap every 2-8s. Treating the
        whole scene as one S1_single_focus block locks the crop on
        whichever speaker dominates by samples, ignoring the actual
        back-and-forth.

        v5.3 used transcript-segment boundaries to detect speaker changes,
        but Whisper segments are 20-30 seconds long and span multiple
        turns — so the dom track per segment was always the same.

        v5.4 uses a sliding 4-second window over the raw face_timeline:
        compute dominant talker per window, cut the scene wherever the
        dominant talker changes for 2+ consecutive windows.
        """
        log = get_logger()
        raw_cuts = sorted(set([0] + self.p.scene_cuts + [self.p.duration_ms]))

        # Deduplicate cuts within 1 second
        deduped = [raw_cuts[0]]
        for c in raw_cuts[1:]:
            if c - deduped[-1] >= 1000:
                deduped.append(c)
        if deduped[-1] != self.p.duration_ms:
            deduped.append(self.p.duration_ms)

        scenes = []
        for i in range(len(deduped) - 1):
            if deduped[i+1] - deduped[i] >= 500:
                scenes.append((deduped[i], deduped[i+1]))

        if not scenes:
            scenes = [(0, self.p.duration_ms)]

        # Merge tiny scenes (< 3s) into neighbors
        merged = [scenes[0]]
        for i in range(1, len(scenes)):
            s, e = scenes[i]
            if e - s < 3000 and merged:
                merged[-1] = (merged[-1][0], e)
            else:
                merged.append((s, e))

        if not merged:
            return [(0, self.p.duration_ms)]

        # ── Speaker-turn sub-segmentation via sliding window ──
        # For each long (≥10s) scene, slide a 3-second window in 1.5s
        # steps. For each window position, find the track with the most
        # cumulative mouth motion. When the dominant track changes for
        # 2 consecutive windows (= 3 seconds of confirmed change), cut
        # the scene at the start of that change.
        WINDOW_MS = 3000
        STEP_MS = 1500
        MIN_SCENE_FOR_SPLIT_MS = 10000  # only split scenes ≥10s
        MIN_SUB_SCENE_MS = 2500  # don't create sub-scenes shorter than 2.5s

        sub_scenes = []
        total_splits = 0
        for scene_start, scene_end in merged:
            if scene_end - scene_start < MIN_SCENE_FOR_SPLIT_MS:
                sub_scenes.append((scene_start, scene_end))
                continue

            # Compute dominant track per sliding window
            window_doms = []  # [(window_center_ms, dom_track_id_or_None)]
            t = scene_start
            while t + WINDOW_MS <= scene_end:
                w_start = t
                w_end = t + WINDOW_MS
                dom = self._dominant_track_in_segment(w_start, w_end)
                window_doms.append((w_start + WINDOW_MS // 2, dom))
                t += STEP_MS

            if len(window_doms) < 2:
                sub_scenes.append((scene_start, scene_end))
                continue

            # Walk the windows: cut whenever dom changes for 2+ consecutive
            # windows. This requires sustained change, not single-window
            # noise (one outlier sample swinging a window).
            cuts = [scene_start]
            current_dom = window_doms[0][1]
            pending_change_to = None
            pending_change_count = 0
            pending_change_start_t = None

            for w_center, w_dom in window_doms[1:]:
                if w_dom is None:
                    continue  # no faces in this window
                if w_dom == current_dom:
                    # Confirms current dominant — reset pending
                    pending_change_to = None
                    pending_change_count = 0
                    continue
                # w_dom differs from current_dom
                if w_dom == pending_change_to:
                    pending_change_count += 1
                else:
                    pending_change_to = w_dom
                    pending_change_count = 1
                    pending_change_start_t = w_center - WINDOW_MS // 2

                if pending_change_count >= 2:
                    # Confirmed speaker change. Cut at the start of the
                    # first confirming window.
                    if (pending_change_start_t - cuts[-1]
                            >= MIN_SUB_SCENE_MS):
                        cuts.append(pending_change_start_t)
                    current_dom = pending_change_to
                    pending_change_to = None
                    pending_change_count = 0
            cuts.append(scene_end)

            # Build sub-scenes
            n_sub = 0
            for i in range(len(cuts) - 1):
                if cuts[i+1] - cuts[i] >= MIN_SUB_SCENE_MS:
                    sub_scenes.append((cuts[i], cuts[i+1]))
                    n_sub += 1
            if n_sub > 1:
                total_splits += n_sub - 1

        if total_splits > 0:
            log.log_stage('CLASSIFY',
                f'Sub-scene splitting: {len(merged)} → {len(sub_scenes)} '
                f'scenes (split {total_splits} times at speaker changes)')

        return sub_scenes if sub_scenes else merged

    def _kf_implicit_track_id(self, time_ms: int, kf_x: int) -> int:
        """For a keyframe at time_ms with crop position kf_x, return the
        track_id of the face that's closest to the crop's center (which
        is what the strategy was 'aiming at').

        Returns -1 if no face is found near that time.

        Used by the speaker_lock override logic to detect when an existing
        keyframe is targeting a different person than the lock requires —
        i.e. the strategy thought the answer was track A but the lock
        knows it's track B. In that case we should override regardless
        of position distance.
        """
        crop_center = kf_x + self.crop_w // 2
        # Snap to the nearest sample_time so we're checking real face data,
        # not arbitrary stride offsets that won't have entries in the
        # timeline.
        if not self.sample_times:
            return -1
        # Bisect for the closest sample time (sample_times is sorted)
        import bisect
        idx = bisect.bisect_left(self.sample_times, time_ms)
        candidates = []
        if idx > 0:
            candidates.append(self.sample_times[idx - 1])
        if idx < len(self.sample_times):
            candidates.append(self.sample_times[idx])
        if idx + 1 < len(self.sample_times):
            candidates.append(self.sample_times[idx + 1])

        best_tid = -1
        best_dist = self.crop_w
        for sample_t in candidates:
            # Reject samples too far from the keyframe (>500ms is unrelated)
            if abs(sample_t - time_ms) > 500:
                continue
            for f in self.p.face_timeline.get(sample_t, []):
                tid = f.get('track_id', -1)
                if tid < 0:
                    continue
                dist = abs(f['cx'] - crop_center)
                if dist < best_dist:
                    best_dist = dist
                    best_tid = tid
            if best_tid >= 0:
                break
        return best_tid

    def _dominant_track_in_segment(self, seg_start_ms: int,
                                     seg_end_ms: int) -> Optional[int]:
        """Return the track_id whose face has the most cumulative mouth
        motion during [seg_start_ms, seg_end_ms], or None if no clear
        winner.

        Used by _segment_scenes to detect speaker changes between
        consecutive transcript segments. We don't need a margin gate
        here — any clear leader is fine, since the consequence of
        being wrong is just that we split or don't split a scene.
        """
        real_tracks = getattr(self, '_real_tracks', None)
        track_mouth = {}
        for t in self.sample_times:
            if t < seg_start_ms or t >= seg_end_ms:
                continue
            for f in self.p.face_timeline.get(t, []):
                tid = f.get('track_id', -1)
                if tid < 0:
                    continue
                if real_tracks and tid not in real_tracks:
                    continue
                track_mouth[tid] = (
                    track_mouth.get(tid, 0) + f.get('mouth_motion', 0))
        if not track_mouth:
            return None
        return max(track_mouth, key=track_mouth.get)

    # ── Genre router ──

    def _classify(self, start: int, end: int) -> str:
        samples = [t for t in self.sample_times if start <= t < end]
        if not samples:
            return 'S5_center'

        # Face stats using track_ids — but only count tracks that are
        # globally "real" (present in the precomputed self._real_tracks set).
        # This prevents phantom tracks (toys, posters, art on walls that
        # YuNet briefly detects as faces) from driving scene classification.
        real_tracks = getattr(self, '_real_tracks', None)
        track_appearances = {}
        for t in samples:
            seen_tracks = set()
            for f in self.p.face_timeline.get(t, []):
                tid = f.get('track_id', -1)
                if tid >= 0 and (real_tracks is None or tid in real_tracks):
                    seen_tracks.add(tid)
            for tid in seen_tracks:
                track_appearances[tid] = track_appearances.get(tid, 0) + 1

        # Stability: a track must appear in 25% of the scene's samples AND
        # at least 5 absolute samples to count as "stable." Loose thresholds
        # let phantom tracks (false positives that fire 3-4 samples in a row
        # in busy backgrounds) get treated as real subjects, which over-routes
        # to S2_speaker_switch. Stricter floor cuts this off.
        min_appearances = max(5, len(samples) * 0.25)
        stable_tracks = {tid: count for tid, count in track_appearances.items()
                         if count >= min_appearances}
        n_stable = len(stable_tracks)

        face_counts = [len(self.p.face_timeline.get(t, [])) for t in samples]
        has_face_pct = sum(1 for c in face_counts if c > 0) / max(1, len(face_counts))

        motions = [self.p.motion_timeline.get(t, 0) for t in samples]
        avg_motion = np.mean(motions) if motions else 0

        # Motion hotspot variability — how much the action center moves
        hotspots = [self.p.motion_hotspot.get(t) for t in samples]
        hotspots = [h for h in hotspots if h is not None and h['intensity'] > 0.02]
        hotspot_spread = 0
        avg_hotspot_intensity = 0
        if len(hotspots) >= 2:
            hxs = [h['cx'] for h in hotspots]
            hotspot_spread = max(hxs) - min(hxs)
            avg_hotspot_intensity = np.mean([h['intensity'] for h in hotspots])

        spread = self._max_stable_face_spread(samples, stable_tracks)

        # ── Decision ──

        # S2_speaker_switch only when there's evidence of an ACTUAL back-and-forth.
        # The previous rule "≥2 stable tracks spread apart → S2" over-routed
        # because two visible tracks doesn't mean both are talking. Real S2
        # needs each track to be the dominant mouth-mover during DIFFERENT
        # parts of the scene. If only one track ever has high mouth motion,
        # the others are just listeners and we should single-focus on the
        # talker.
        if n_stable >= 2 and spread > self.crop_w * 0.3:
            if self._has_speaker_tradeoff(samples, stable_tracks):
                return 'S2_speaker_switch'
            # else fall through to S1 — single focus on the dominant talker
        # ANY face detected → single focus (faces always take priority)
        if has_face_pct > 0.05 or n_stable >= 1:
            return 'S1_single_focus'

        # No faces + significant moving hotspot → dynamic pan (action/sports)
        if avg_hotspot_intensity > 0.03 and hotspot_spread > self.crop_w * 0.2:
            return 'S3_dynamic_pan'

        # No faces + any motion → still try dynamic pan
        if avg_motion > 1.0:
            return 'S3_dynamic_pan'

        return 'S5_center'

    def _build_speaker_lock(self) -> List[dict]:
        """Build a list of speaker-locked utterance segments.

        For each Whisper transcript segment (a continuous utterance), find
        the real track with the highest cumulative mouth motion during that
        utterance. That's the active speaker for that segment. Return a list
        of dicts: {start_ms, end_ms, track_id, anchor_x}.

        anchor_x is computed as the median crop_x position the dominant
        track occupied during the segment — robust to outlier face positions
        and small head movements within the utterance.

        Segments where no clear speaker emerges (no real track has
        meaningful mouth motion) are skipped — those time ranges fall
        through to normal S1/S2 logic without locking.
        """
        if not self.p.transcript_segments:
            return []

        real_tracks = getattr(self, '_real_tracks', set())
        locks = []

        # If diarization is available AND we successfully linked tracks to
        # speakers, prefer audio-based speaker identification over mouth
        # motion. This is the single biggest accuracy lever — audio doesn't
        # care about low fps, occluded mouths, mics in front of faces, or
        # listeners who happen to react more visibly than the talker.
        # track_speaker_map: {track_id → speaker_label}
        # speaker_timeline:  {time_ms → speaker_label} at 200ms resolution
        has_diarization = bool(self.p.speaker_timeline
                                and self.p.track_speaker_map)
        # Build reverse map once: speaker_label → [track_ids]
        speaker_to_tracks = {}
        if has_diarization:
            for tid, spk in self.p.track_speaker_map.items():
                if real_tracks and tid not in real_tracks:
                    continue
                speaker_to_tracks.setdefault(spk, []).append(tid)

        for seg in self.p.transcript_segments:
            seg_start_ms = int(seg['start_sec'] * 1000)
            seg_end_ms = int(seg['end_sec'] * 1000)
            # Tiny utterances (under 300ms) aren't worth locking
            if seg_end_ms - seg_start_ms < 300:
                continue

            # ── Audio-first speaker identification ──
            # Find the dominant diarization speaker label across the segment.
            # If we can tie that label to a real face track, we lock with
            # high confidence and skip mouth-motion entirely.
            #
            # Sampling note: pyannote's speaker_timeline keys are aligned to
            # whatever the audio turns landed on (e.g. 15483, 15683, ...) —
            # not necessarily 0, 200, 400. We probe every 100ms so we hit
            # ≥1 key per 200ms diarization step regardless of phase, then
            # fall back to nearest-neighbor (within ±200ms) when no exact
            # key is found.
            if has_diarization and speaker_to_tracks:
                speaker_votes = {}
                # Pre-sort timeline keys once for efficient nearest-neighbor
                # lookup. Doing this per-segment is fine since the timeline
                # rarely exceeds a few thousand entries.
                tl_keys = sorted(self.p.speaker_timeline.keys())

                def _nearest_speaker(query_t):
                    """Find nearest speaker label within ±200ms of query_t."""
                    if not tl_keys:
                        return None
                    # Binary search would be faster; linear is fine for
                    # a few thousand keys per call.
                    import bisect
                    i = bisect.bisect_left(tl_keys, query_t)
                    best = None
                    best_d = 200
                    for cand in (tl_keys[i-1] if i > 0 else None,
                                  tl_keys[i] if i < len(tl_keys) else None):
                        if cand is None:
                            continue
                        d = abs(cand - query_t)
                        if d < best_d:
                            best_d = d
                            best = cand
                    return self.p.speaker_timeline.get(best) if best is not None else None

                for t in range(seg_start_ms, seg_end_ms, 100):
                    spk = self.p.speaker_timeline.get(t)
                    if spk is None:
                        spk = _nearest_speaker(t)
                    if spk is not None:
                        speaker_votes[spk] = speaker_votes.get(spk, 0) + 1

                if speaker_votes:
                    dom_speaker = max(speaker_votes, key=speaker_votes.get)
                    candidate_tracks = speaker_to_tracks.get(dom_speaker, [])

                    if candidate_tracks:
                        # Among the tracks linked to this speaker, prefer the
                        # one most visible during the segment (most samples
                        # and largest face area on average). We also collect
                        # face area so the anchor can be a weighted mean —
                        # bigger faces (closer to camera, more authoritative
                        # subject) pull the anchor more than incidental
                        # appearances at frame edges.
                        track_visibility = {}
                        track_positions_aud = {}
                        track_areas_aud = {}
                        for t in self.sample_times:
                            if t < seg_start_ms or t > seg_end_ms:
                                continue
                            for f in self.p.face_timeline.get(t, []):
                                tid = f.get('track_id', -1)
                                if tid not in candidate_tracks:
                                    continue
                                track_visibility[tid] = (
                                    track_visibility.get(tid, 0) + 1)
                                track_positions_aud.setdefault(
                                    tid, []).append(f['cx'])
                                track_areas_aud.setdefault(
                                    tid, []).append(f.get('area', 1))

                        if track_visibility:
                            best_tid = max(track_visibility,
                                            key=track_visibility.get)
                            cxs_aud = track_positions_aud[best_tid]
                            areas_aud = track_areas_aud[best_tid]
                            # Area-weighted mean instead of median: bigger
                            # face area = more weight on its position. This
                            # solves the "person leans forward / gestures
                            # with hand crossing the frame" problem where a
                            # raw median lands in dead space between subject
                            # extremes. v5.0 used the median and produced
                            # anchors *between* speakers on the couch.
                            total_area = sum(areas_aud)
                            if total_area > 0:
                                weighted_cx = int(sum(
                                    cx * a for cx, a in zip(cxs_aud, areas_aud)
                                ) / total_area)
                            else:
                                weighted_cx = int(np.mean(cxs_aud))
                            anchor_x_aud = clamp_x(
                                weighted_cx - self.crop_w // 2,
                                self.max_x)
                            locks.append({
                                'start_ms': seg_start_ms,
                                'end_ms': seg_end_ms,
                                'track_id': best_tid,
                                'anchor_x': anchor_x_aud,
                                'mouth_score': 0.0,  # not used for audio path
                                'source': 'diarization',
                            })
                            continue  # don't fall through to mouth-motion

            # ── Mouth-motion fallback (no diarization, or speaker not linked) ──
            # Per-track cumulative mouth motion + position/area samples within seg
            track_mouth_total = {}
            track_positions = {}
            track_areas = {}
            for t in self.sample_times:
                if t < seg_start_ms or t > seg_end_ms:
                    continue
                for f in self.p.face_timeline.get(t, []):
                    tid = f.get('track_id', -1)
                    if tid < 0:
                        continue
                    if real_tracks and tid not in real_tracks:
                        continue
                    track_mouth_total[tid] = (
                        track_mouth_total.get(tid, 0) + f.get('mouth_motion', 0))
                    track_positions.setdefault(tid, []).append(f['cx'])
                    track_areas.setdefault(tid, []).append(f.get('area', 1))

            if not track_mouth_total:
                continue

            # Pick the track with the most mouth motion during this segment,
            # AND require it to clearly beat the runner-up. Mouth motion at
            # 5 fps is noisy — a listener who happened to nod or laugh during
            # a 4-second utterance can rack up motion that rivals the speaker's.
            # Without a margin requirement we lock to whoever wins by 1-2
            # samples, which is essentially a coin flip and burns saliency
            # accuracy. With a 1.4× margin we only lock when the evidence is
            # decisive, and ambiguous segments fall through to S2 logic.
            sorted_tracks = sorted(track_mouth_total.items(),
                                    key=lambda kv: -kv[1])
            speaker_tid, speaker_score = sorted_tracks[0]
            runner_up_score = (sorted_tracks[1][1]
                                if len(sorted_tracks) > 1 else 0.0)

            # Require a minimum cumulative mouth motion to count this as a
            # real speaker lock — otherwise we're just picking the loudest
            # of zero. The threshold scales with segment length: a 5-second
            # utterance should accumulate more mouth motion than a 1-second
            # one to be considered locked.
            seg_dur_sec = (seg_end_ms - seg_start_ms) / 1000.0
            min_cumulative = 0.02 * max(1.0, seg_dur_sec)
            if speaker_score < min_cumulative:
                continue

            # Margin gate: speaker must clearly beat runner-up. Skip when:
            #   - only one track present (margin is implicitly infinite — keep)
            #   - leader doesn't beat runner-up by enough margin
            #
            # The required margin scales with how much data we have:
            #   - 5fps + 4s segment = 20 samples → margin 1.4× (strict)
            #   - 3fps + 4s segment = 12 samples → margin 1.25× (loose)
            #   - 3fps + 2s segment =  6 samples → margin 1.15× (very loose)
            #
            # With fewer samples per segment the noise floor is higher
            # (one outlier sample swings the cumulative more), so requiring
            # a tight margin rejects too many real speakers. We accept that
            # short utterances will sometimes lock to the wrong track —
            # better than not locking at all and falling back to scene-
            # level S1 which averages across speakers.
            n_samples = sum(1 for t in self.sample_times
                            if seg_start_ms <= t < seg_end_ms)
            if n_samples >= 20:
                margin = 1.40
            elif n_samples >= 10:
                margin = 1.25
            elif n_samples >= 5:
                margin = 1.15
            else:
                margin = 1.10
            if runner_up_score > 0 and speaker_score < runner_up_score * margin:
                continue

            # Anchor x = AREA-WEIGHTED mean of speaker's positions during
            # segment. Bigger face area = more weight, so transient gestures
            # at frame edges (hand crosses face, leans far forward) don't
            # pull the anchor as much as the steady torso-shot position.
            # v5.0 used the median, which produced anchors *between*
            # speakers when subjects gestured significantly during their
            # own utterance. v5.1 weighted-mean centers the talker.
            cxs = track_positions[speaker_tid]
            areas = track_areas[speaker_tid]
            total_area = sum(areas)
            if total_area > 0:
                weighted_cx = int(sum(cx * a for cx, a in zip(cxs, areas))
                                   / total_area)
            else:
                weighted_cx = int(np.mean(cxs))
            anchor_x = clamp_x(weighted_cx - self.crop_w // 2, self.max_x)

            locks.append({
                'start_ms': seg_start_ms,
                'end_ms': seg_end_ms,
                'track_id': speaker_tid,
                'anchor_x': anchor_x,
                'mouth_score': round(speaker_score, 4),
                'source': 'mouth_motion',
            })

        return locks

    def _get_speaker_lock_at(self, time_ms: int) -> Optional[dict]:
        """Return the speaker lock active at time_ms, or None if no lock applies."""
        for lock in self._speaker_lock:
            if lock['start_ms'] <= time_ms <= lock['end_ms']:
                return lock
        return None

    def _max_stable_face_spread(self, samples, stable_tracks) -> float:
        """Max horizontal distance between stable tracks in any frame."""
        if len(stable_tracks) < 2:
            return 0
        max_spread = 0
        stable_ids = set(stable_tracks.keys())
        for t in samples:
            faces = self.p.face_timeline.get(t, [])
            stable_faces = [f for f in faces if f.get('track_id', -1) in stable_ids]
            if len(stable_faces) >= 2:
                cxs = [f['cx'] for f in stable_faces]
                spread = max(cxs) - min(cxs)
                max_spread = max(max_spread, spread)
        return max_spread

    def _has_speaker_tradeoff(self, samples, stable_tracks) -> bool:
        """Decide whether 2+ stable tracks actually trade off speaking.

        Returns True only when at least two distinct tracks each become the
        dominant mouth-mover at different times during the scene. If one
        track is the dominant talker throughout (others are listeners), we
        return False — the scene is single-focus material.

        This is the gate that separates real shot/reverse-shot conversation
        from "two people are visible but only one is talking."

        With diarization available, this is decided from audio turns rather
        than mouth-motion voting, which is much more reliable on low-fps
        sampling.
        """
        stable_ids = set(stable_tracks.keys())
        if len(stable_ids) < 2:
            return False

        # ── Audio-first path: count distinct speaker turns ≥ 1.5s ──
        # If diarization gave us a speaker timeline, the question "did the
        # speakers trade off" reduces to "are there ≥2 audio speakers each
        # holding the mic for ≥1.5s during this scene?" That answers the
        # interview/podcast case correctly without relying on mouth motion.
        #
        # We probe every 100ms instead of 200ms so we never miss a 200ms-
        # spaced timeline entry due to phase misalignment between scene
        # boundaries and the diarizer's emission grid.
        if self.p.speaker_timeline:
            scene_start = min(samples) if samples else 0
            scene_end = max(samples) if samples else 0
            tl_keys = sorted(self.p.speaker_timeline.keys())
            spk_runs = {}  # speaker → total ms
            current_spk = None
            current_start = None
            import bisect

            def _nearest(query_t):
                if not tl_keys:
                    return None
                i = bisect.bisect_left(tl_keys, query_t)
                best, best_d = None, 200
                for cand in (tl_keys[i-1] if i > 0 else None,
                              tl_keys[i] if i < len(tl_keys) else None):
                    if cand is None: continue
                    d = abs(cand - query_t)
                    if d < best_d:
                        best_d = d; best = cand
                return self.p.speaker_timeline.get(best) if best is not None else None

            for t in range(scene_start, scene_end + 100, 100):
                spk = self.p.speaker_timeline.get(t) or _nearest(t)
                if spk != current_spk:
                    if current_spk is not None and current_start is not None:
                        run_ms = t - current_start
                        if run_ms >= 1500:  # only count meaningful turns
                            spk_runs[current_spk] = (
                                spk_runs.get(current_spk, 0) + run_ms)
                    current_spk = spk
                    current_start = t
            # Close the final run
            if current_spk is not None and current_start is not None:
                run_ms = scene_end - current_start
                if run_ms >= 1500:
                    spk_runs[current_spk] = (
                        spk_runs.get(current_spk, 0) + run_ms)

            # Need ≥2 distinct speakers each with ≥1.5s of speaking time
            qualifying = sum(1 for ms in spk_runs.values() if ms >= 1500)
            if qualifying >= 2:
                return True
            # If diarization clearly says one speaker, trust it
            if len(spk_runs) == 1:
                return False
            # If diarization data is sparse for this scene, fall through
            # to mouth-motion voting below.

        # ── Mouth-motion fallback ──
        # For each sample where speech is active, find which stable track
        # has the highest mouth motion. Count how many samples each track
        # "won" the speaker contest.
        wins = {tid: 0 for tid in stable_ids}
        speech_samples = 0
        for t in samples:
            speech_at_t = self.p.speech_active.get(t, False)
            if not speech_at_t:
                # Look ±200ms in case speech timestamps don't align exactly
                for dt in [-100, 100, -200, 200]:
                    if self.p.speech_active.get(t + dt, False):
                        speech_at_t = True
                        break
            if not speech_at_t:
                continue
            speech_samples += 1

            best_tid = None
            best_mouth = 0.0
            for f in self.p.face_timeline.get(t, []):
                tid = f.get('track_id', -1)
                if tid not in stable_ids:
                    continue
                m = f.get('mouth_motion', 0)
                if m > best_mouth:
                    best_mouth = m
                    best_tid = tid
            # Require some minimum mouth motion to count as "speaking" —
            # otherwise we're picking the highest of zero
            if best_tid is not None and best_mouth > 0.005:
                wins[best_tid] += 1

        # Need enough speech samples to make a reliable judgment
        if speech_samples < 5:
            return False

        # Sort wins descending
        win_counts = sorted(wins.values(), reverse=True)
        top = win_counts[0] if win_counts else 0
        second = win_counts[1] if len(win_counts) > 1 else 0

        # Real tradeoff: the second-place track wins at least 15% as often
        # as the dominant talker, AND wins at least 3 absolute samples.
        # Lowered from 25%/4-samples in v4 because at 5fps mouth motion is
        # too noisy to require a near-balanced split. Two-person podcasts
        # where one host dominates 70/30 should still route to S2 — they
        # really do switch back and forth, just unevenly.
        if top == 0:
            return False
        return second >= max(3, top * 0.15)

    # ── Strategy decision modules ──

    def _decide(self, start: int, end: int, strategy: str) -> List[dict]:
        if strategy == 'S1_single_focus':
            return self._s1_single_focus(start, end)
        elif strategy == 'S2_speaker_switch':
            return self._s2_speaker_switch(start, end)
        elif strategy == 'S3_dynamic_pan':
            return self._s3_dynamic_pan(start, end)
        else:
            return self._s5_center(start, end)

    def _s5_center(self, start: int, end: int) -> List[dict]:
        """S5: Center crop — but prefer faces or motion hotspots first.
        Only truly centers if there's zero signal in the scene."""
        samples = [t for t in self.sample_times if start <= t < end]

        # Check for faces
        for t in samples:
            if self.p.face_timeline.get(t, []):
                return self._s1_single_focus(start, end)

        # Check for significant motion hotspot
        hotspots = [self.p.motion_hotspot.get(t) for t in samples]
        active_hotspots = [h for h in hotspots if h and h['intensity'] > 0.03]
        if active_hotspots:
            # Center on average hotspot position
            avg_cx = int(np.mean([h['cx'] for h in active_hotspots]))
            x = clamp_x(avg_cx - self.crop_w // 2, self.max_x)
            return [{'time_ms': start, 'x': x, 'transition': 'cut', 'transition_ms': 0}]

        # Truly nothing — center
        x = clamp_x(self.max_x // 2, self.max_x)
        return [{'time_ms': start, 'x': x, 'transition': 'cut', 'transition_ms': 0}]

    def _s1_single_focus(self, start: int, end: int) -> List[dict]:
        """S1: Track the most salient face (moving/speaking preferred).

        Guarantees:
          - If ANY face exists in the scene, the crop ALWAYS contains a face
          - Moving/speaking faces are preferred over static ones
          - When no face detected at a sample, holds on last known face position
          - Validated at end: every keyframe's crop region contains a face
        """
        samples = [t for t in self.sample_times if start <= t < end]
        if not samples:
            return self._s5_center(start, end)

        # Score each track by cumulative saliency (not just appearance count)
        track_saliency = {}   # track_id → total saliency score
        track_counts = {}     # track_id → appearance count
        track_positions = {}  # track_id → list of cx
        for t in samples:
            for f in self.p.face_timeline.get(t, []):
                tid = f.get('track_id', -1)
                if tid >= 0:
                    s = f.get('saliency', 0) + f.get('mouth_motion', 0)
                    track_saliency[tid] = track_saliency.get(tid, 0) + s
                    track_counts[tid] = track_counts.get(tid, 0) + 1
                    track_positions.setdefault(tid, []).append(f['cx'])

        if not track_saliency:
            return self._s5_center(start, end)

        # Pick dominant track: highest total saliency, tie-break by count
        dominant_id = max(track_saliency,
                          key=lambda tid: (track_saliency[tid], track_counts.get(tid, 0)))

        # Anchor position from dominant track's average
        anchor_x = clamp_x(
            int(np.mean(track_positions[dominant_id])) - self.crop_w // 2, self.max_x)

        kfs = []
        prev_x = None
        # Smaller deadzone = tighter following (20px minimum movement to trigger update)
        deadzone = max(20, self.crop_w // 25)
        last_face_x = anchor_x

        for t in samples:
            faces = self.p.face_timeline.get(t, [])

            primary = None
            if faces:
                speech_is_active = self.p.speech_active.get(t, False)
                if not speech_is_active:
                    for offset in [-100, 100, -200, 200]:
                        if self.p.speech_active.get(t + offset, False):
                            speech_is_active = True
                            break

                def face_priority(f):
                    bonus = 0.5 if f.get('track_id') == dominant_id else 0
                    mouth = f.get('mouth_motion', 0)
                    motion = f.get('motion', 0)
                    area_norm = f.get('area', 0) * 0.0001  # restored from v2-era weight

                    if speech_is_active:
                        # Hybrid (Option B): mouth motion is the speech signal and
                        # dominates. Head motion only breaks ties between faces with
                        # similar mouth activity. Area gets a small say so a small
                        # but clearly talking face still wins over a larger fidgeter.
                        return mouth * 15.0 + motion * 2.0 + area_norm + bonus
                    else:
                        # During silence: saliency based
                        return f.get('saliency', 0) + mouth + motion + bonus

                primary = max(faces, key=face_priority)

            if primary:
                target_x = clamp_x(primary['cx'] - self.crop_w // 2, self.max_x)
                last_face_x = target_x
            else:
                target_x = last_face_x

            if prev_x is None:
                kfs.append({'time_ms': t, 'x': target_x,
                            'transition': 'cut', 'transition_ms': 0})
                prev_x = target_x
            elif abs(target_x - prev_x) > deadzone:
                # Adaptive transition: small moves ease slowly, large moves snap faster
                dist = abs(target_x - prev_x)
                if dist > self.crop_w * 0.5:
                    # Large jump (speaker switch) — quick cut
                    trans = 'cut'
                    trans_ms = 0
                elif dist > self.crop_w * 0.15:
                    # Medium move — fast ease
                    trans = 'ease_in_out'
                    trans_ms = 150
                else:
                    # Small adjustment — smooth glide
                    trans = 'ease_in_out'
                    trans_ms = 200
                kfs.append({'time_ms': t, 'x': target_x,
                            'transition': trans, 'transition_ms': trans_ms})
                prev_x = target_x

        if not kfs:
            kfs.append({'time_ms': start, 'x': anchor_x,
                        'transition': 'cut', 'transition_ms': 0})

        # ── Face-in-crop validation ──
        kfs = self._validate_face_in_crop(kfs, start, end)

        return kfs

    def _validate_face_in_crop(self, kfs: List[dict], start: int, end: int) -> List[dict]:
        """Post-process: enforce faces are CENTERED in crop at every keyframe.

        For each keyframe:
          1. Find faces within 500ms of the keyframe time
          2. If faces exist but aren't in the center third of the crop → re-center
          3. If faces exist but aren't in the crop at all → snap to them
          4. If no faces within 500ms → keep the crop where it is (hold position)

        This runs AFTER S1/S2/S3 generate keyframes, as a safety net.
        """
        if not kfs:
            return kfs

        last_good_x = None  # last crop position that had a face centered

        for kf in kfs:
            t = kf['time_ms']
            x = kf['x']

            # Find faces within 500ms of this keyframe
            nearby_faces = []
            for sample_t in self.sample_times:
                if abs(sample_t - t) <= 500:
                    faces = self.p.face_timeline.get(sample_t, [])
                    if faces:
                        nearby_faces.extend(faces)

            if not nearby_faces:
                # No faces nearby — hold on last good position if we have one
                if last_good_x is not None:
                    kf['x'] = last_good_x
                continue

            # Find the best face — mouth-first during speech (Option B hybrid)
            speech_here = any(self.p.speech_active.get(int(t) + dt, False)
                              for dt in [0, -100, 100, -200, 200])
            if speech_here:
                best_face = max(nearby_faces,
                                key=lambda f: (f.get('mouth_motion', 0) * 15.0 +
                                               f.get('motion', 0) * 2.0 +
                                               f.get('area', 0) * 0.0001))
            else:
                best_face = max(nearby_faces,
                                key=lambda f: (f.get('saliency', 0) +
                                               f.get('mouth_motion', 0) * 2 +
                                               f.get('area', 0) * 0.0001))

            face_cx = best_face['cx']
            crop_left = x
            crop_right = x + self.crop_w

            # Is the best face in the CENTER THIRD of the current crop?
            center_left = crop_left + self.crop_w // 3
            center_right = crop_left + (2 * self.crop_w) // 3
            face_centered = center_left <= face_cx <= center_right

            if not face_centered:
                # Re-center crop on the best face
                new_x = clamp_x(face_cx - self.crop_w // 2, self.max_x)
                kf['x'] = new_x
                last_good_x = new_x
            else:
                last_good_x = x

        return kfs

    def _s2_speaker_switch(self, start: int, end: int) -> List[dict]:
        """S2: Hard cut between speakers.

        Speaker selection priority:
          1. Audio diarization (pyannote) — if available, uses the track-speaker
             map to know exactly which face is speaking at each moment
          2. Mouth motion saliency — if no diarization, uses per-frame face
             motion scoring to pick the most active face
          3. Largest face — final fallback

        Guarantees:
          - Cuts to the active speaker, not the silent guest
          - When no face detected, holds on last active speaker
          - Every keyframe validated to contain a face
        """
        samples = [t for t in self.sample_times if start <= t < end]
        if not samples:
            return self._s5_center(start, end)

        has_diarization = bool(self.p.speaker_timeline and self.p.track_speaker_map)

        # Build per-track stats
        track_positions = {}
        track_saliency = {}
        track_appearances = {}
        for t in samples:
            for f in self.p.face_timeline.get(t, []):
                tid = f.get('track_id', -1)
                if tid >= 0:
                    track_positions.setdefault(tid, []).append(f['cx'])
                    track_saliency[tid] = track_saliency.get(tid, 0) + f.get('saliency', 0)
                    track_appearances[tid] = track_appearances.get(tid, 0) + 1

        if len(track_positions) < 2:
            return self._s1_single_focus(start, end)

        top_tracks = sorted(track_appearances, key=track_appearances.get, reverse=True)[:4]

        home_positions = {}
        for tid in top_tracks:
            # Use median instead of mean — robust to outlier positions
            median_cx = int(np.median(track_positions[tid]))
            home_positions[tid] = clamp_x(median_cx - self.crop_w // 2, self.max_x)

        default_tid = max(top_tracks, key=lambda t: track_saliency.get(t, 0))

        # Build reverse map: speaker_id → track_id
        speaker_to_track = {}
        if has_diarization:
            for tid, spk in self.p.track_speaker_map.items():
                if tid in home_positions:
                    speaker_to_track[spk] = tid

        kfs = []
        prev_tid = None
        last_known_tid = default_tid

        for t in samples:
            faces = self.p.face_timeline.get(t, [])
            best_tid = None

            # Method 1: Audio diarization (most accurate)
            if has_diarization:
                # Find the active speaker at this time
                active_speaker = None
                for offset in [0, -100, 100, -200, 200]:
                    s = self.p.speaker_timeline.get(t + offset)
                    if s:
                        active_speaker = s
                        break
                if active_speaker and active_speaker in speaker_to_track:
                    best_tid = speaker_to_track[active_speaker]

            # Method 2: Face scoring with speech awareness (fallback)
            if best_tid is None and faces:
                speech_is_active = self.p.speech_active.get(t, False)
                if not speech_is_active:
                    for offset in [-100, 100, -200, 200]:
                        if self.p.speech_active.get(t + offset, False):
                            speech_is_active = True
                            break

                best_score = -1
                for f in faces:
                    tid = f.get('track_id', -1)
                    if tid in home_positions:
                        mouth = f.get('mouth_motion', 0)
                        motion = f.get('motion', 0)
                        area_norm = f.get('area', 0) * 0.0001

                        if speech_is_active:
                            # Hybrid (Option B): mouth motion is the speech signal
                            # and dominates. Head motion is a tiebreaker. Area gives
                            # a small but clearly talking face a fair shot vs a
                            # larger fidgeting listener.
                            score = mouth * 15.0 + motion * 2.0 + area_norm
                        else:
                            score = (mouth * 3.0 + motion * 1.0 +
                                     f.get('saliency', 0) * 1.0)

                        if score > best_score:
                            best_score = score
                            best_tid = tid

            # Method 3: Largest face
            if best_tid is None and faces:
                for f in faces:
                    tid = f.get('track_id', -1)
                    if tid in home_positions:
                        best_tid = tid
                        break

            if best_tid is None:
                best_tid = last_known_tid
            else:
                last_known_tid = best_tid

            # Get crop position: use ACTUAL face position if available at this time,
            # fall back to home position if face not detected now
            crop_x = home_positions.get(best_tid, self.max_x // 2)
            for f in faces:
                if f.get('track_id') == best_tid:
                    # Use the actual face center RIGHT NOW, not the average
                    crop_x = clamp_x(f['cx'] - self.crop_w // 2, self.max_x)
                    break

            if best_tid != prev_tid:
                kfs.append({
                    'time_ms': t,
                    'x': crop_x,
                    'transition': 'cut',
                    'transition_ms': 0
                })
                prev_tid = best_tid
            elif abs(crop_x - (kfs[-1]['x'] if kfs else 0)) > 20:
                # Same speaker but they moved — smooth follow
                kfs.append({
                    'time_ms': t,
                    'x': crop_x,
                    'transition': 'ease_in_out',
                    'transition_ms': 150
                })

        if not kfs:
            kfs.append({'time_ms': start, 'x': home_positions[default_tid],
                        'transition': 'cut', 'transition_ms': 0})

        kfs = self._validate_face_in_crop(kfs, start, end)
        return kfs

    def _s3_dynamic_pan(self, start: int, end: int) -> List[dict]:
        """S3: Follow the action — tracks the motion hotspot across the frame.

        Works for sports, anime fights, gaming, action sequences — any content
        where the interesting thing is MOVING but may not have a detectable face.

        If faces appear during the scene, snaps to them (faces always win).
        Otherwise follows the spatial concentration of motion energy.
        """
        samples = [t for t in self.sample_times if start <= t < end]
        if not samples:
            return self._s5_center(start, end)

        # Check if faces exist — if so, delegate to S1
        has_any_face = any(self.p.face_timeline.get(t, []) for t in samples)
        if has_any_face:
            return self._s1_single_focus(start, end)

        # No faces — follow the motion hotspot
        kfs = []
        prev_x = None
        deadzone = max(50, self.crop_w // 8)

        # Start at the hotspot of the first sample with motion
        first_hotspot = None
        for t in samples:
            hs = self.p.motion_hotspot.get(t)
            if hs and hs['intensity'] > 0.02:
                first_hotspot = hs
                break

        if first_hotspot:
            start_x = clamp_x(first_hotspot['cx'] - self.crop_w // 2, self.max_x)
        else:
            start_x = self.max_x // 2

        kfs.append({'time_ms': start, 'x': start_x,
                    'transition': 'cut', 'transition_ms': 0})
        prev_x = start_x

        for t in samples:
            hs = self.p.motion_hotspot.get(t)
            if not hs or hs['intensity'] < 0.02:
                continue  # no significant motion — hold position

            target_x = clamp_x(hs['cx'] - self.crop_w // 2, self.max_x)

            # Only move if the hotspot is outside the current crop or far enough
            if abs(target_x - prev_x) > deadzone:
                # Scale transition speed to motion intensity
                # High intensity = snap faster, low = ease slowly
                if hs['intensity'] > 0.15:
                    trans = 'ease_in_out'
                    trans_ms = 200  # fast snap for intense action
                else:
                    trans = 'linear'
                    trans_ms = 500  # gentle drift for mild motion

                kfs.append({'time_ms': t, 'x': target_x,
                            'transition': trans, 'transition_ms': trans_ms})
                prev_x = target_x

        return kfs


# ═══════════════════════════════════════════════════════════════════════════
#  STAGE 4 — SMOOTH  (velocity clamp + deadzone merge)
# ═══════════════════════════════════════════════════════════════════════════

class Smoother:
    """Post-process keyframes for smooth, natural-feeling output."""

    def __init__(self, max_vel_px_per_sec: float = 2000):
        self.max_vel = max_vel_px_per_sec

    def smooth(self, plan: RenderPlan) -> RenderPlan:
        log = get_logger()
        kfs = plan.keyframes
        if len(kfs) < 2:
            log.log_stage('SMOOTH', f'Skipped (only {len(kfs)} keyframe)')
            return plan

        # Helper: a keyframe is "hard" if it carries hard_cut=True (set by
        # the speaker-lock layer for load-bearing switches) OR if its
        # transition is 'cut'. The smoother MUST NOT merge, dejitter, or
        # velocity-clamp across hard keyframes, or it will erase the snappy
        # speaker switches that drive saliency accuracy. This is the key
        # behavioural change vs. v5.0 — without it, ~25% of speaker cuts
        # were getting smoothed into 1+ second pans.
        def _is_hard(kf):
            return bool(kf.get('hard_cut')) or kf.get('transition') == 'cut'

        # Pass 1: Remove temporal duplicates and clamp velocity
        smoothed = [kfs[0]]
        clamped_count = 0
        removed_count = 0
        for i in range(1, len(kfs)):
            kf = dict(kfs[i])
            prev = smoothed[-1]
            dt = (kf['time_ms'] - prev['time_ms']) / 1000.0
            if dt <= 0.001:
                # Duplicate-time keyframes: keep the hard one, drop the soft one
                if _is_hard(kf) and not _is_hard(prev):
                    smoothed[-1] = kf
                removed_count += 1
                continue

            # Velocity clamp only applies to soft transitions between
            # soft keyframes. If either end is hard, the transition is a
            # cut and there's no velocity to clamp.
            if (kf.get('transition') != 'cut'
                    and not _is_hard(kf) and not _is_hard(prev)):
                dx = abs(kf['x'] - prev['x'])
                vel = dx / dt
                if vel > self.max_vel:
                    max_dx = int(self.max_vel * dt)
                    sign = 1 if kf['x'] > prev['x'] else -1
                    kf['x'] = clamp_x(prev['x'] + sign * max_dx, plan.max_x)
                    clamped_count += 1

            smoothed.append(kf)

        # Pass 2: Remove jitter — A→B→A oscillation within 1.5s, remove B.
        # Only applies if NONE of the three keyframes are hard cuts. A
        # speaker switch followed by a counter-cut is the snappy behaviour
        # we want, not jitter.
        dejittered = [smoothed[0]]
        jitter_count = 0
        for i in range(1, len(smoothed)):
            if i >= 2:
                prev2 = dejittered[-2] if len(dejittered) >= 2 else None
                prev1 = dejittered[-1]
                curr = smoothed[i]

                if (prev2 is not None
                        and not _is_hard(prev2)
                        and not _is_hard(prev1)
                        and not _is_hard(curr)):
                    # Check for A→B→A pattern (oscillation)
                    dt_total = (curr['time_ms'] - prev2['time_ms']) / 1000.0
                    dx_back = abs(curr['x'] - prev2['x'])
                    dx_out = abs(prev1['x'] - prev2['x'])

                    # If we bounced back to near where we were within 1.5s
                    if (dt_total < 1.5 and dx_back < plan.crop_w * 0.1
                            and dx_out > plan.crop_w * 0.05):
                        # Remove the middle keyframe (the bounce)
                        dejittered.pop()
                        jitter_count += 1

            dejittered.append(smoothed[i])

        # Pass 3: Merge keyframes very close in time and position.
        # NEVER merge a hard cut into anything — the cut is the point.
        # Also never merge anything INTO a hard cut, which would shift
        # the cut's timing.
        merged = [dejittered[0]]
        merge_count = 0
        for i in range(1, len(dejittered)):
            kf = dejittered[i]
            prev = merged[-1]
            dt = (kf['time_ms'] - prev['time_ms']) / 1000.0
            dx = abs(kf['x'] - prev['x'])

            # Skip merging if either end is hard
            if _is_hard(kf) or _is_hard(prev):
                merged.append(kf)
                continue

            # If less than 300ms apart and less than 30px movement, merge
            if dt < 0.3 and dx < 30:
                merge_count += 1
                continue

            merged.append(kf)

        plan.keyframes = merged

        # Count protected hard cuts for visibility — useful when grading
        n_hard = sum(1 for kf in merged if _is_hard(kf))
        log.log_stage('SMOOTH',
            f'Smoothed {len(kfs)} → {len(merged)} keyframes '
            f'(clamped {clamped_count} vel, removed {removed_count} dupes, '
            f'dejittered {jitter_count}, merged {merge_count}, '
            f'hard_cuts_preserved {n_hard})')
        return plan


# ═══════════════════════════════════════════════════════════════════════════
#  STAGE 5 — RENDER  (FFmpeg pipe — guaranteed parity with preview)
# ═══════════════════════════════════════════════════════════════════════════

class Exporter:
    """
    Export 9:16 video via FFmpeg.

    GPU acceleration strategy (auto-detected):
      1. NVENC encode (h264_nvenc) — 5-10x faster than libx264
      2. NVDEC decode (hwaccel cuda) — offloads decode to GPU
      3. GPU scaling (scale_cuda) — when full hw pipeline available
      4. Falls back to CPU gracefully if GPU unavailable

    Export methods (tried in order):
      A. Full GPU: hwaccel cuda decode → crop → scale_cuda → h264_nvenc
      B. GPU encode only: CPU decode → crop/scale → h264_nvenc
      C. CPU sendcmd: FFmpeg native crop → libx264
      D. CPU pipe: Python crop → FFmpeg libx264 (slowest, always works)
    """

    def __init__(self, video_path: str, plan: RenderPlan, output_path: str):
        self.video_path = video_path
        self.plan = plan
        self.output_path = output_path
        self.cancelled = False
        self._gpu_caps = None

    def _detect_gpu(self) -> dict:
        """Probe FFmpeg for NVIDIA GPU capabilities."""
        if self._gpu_caps is not None:
            return self._gpu_caps

        caps = {'nvenc': False, 'nvdec': False, 'scale_cuda': False}
        log = get_logger()

        try:
            # Check for h264_nvenc encoder
            result = subprocess.run(
                ['ffmpeg', '-hide_banner', '-encoders'],
                capture_output=True, text=True, timeout=10
            )
            if 'h264_nvenc' in result.stdout:
                caps['nvenc'] = True

            # Check for CUDA hwaccel
            result = subprocess.run(
                ['ffmpeg', '-hide_banner', '-hwaccels'],
                capture_output=True, text=True, timeout=10
            )
            if 'cuda' in result.stdout:
                caps['nvdec'] = True

            # Check for scale_cuda filter
            result = subprocess.run(
                ['ffmpeg', '-hide_banner', '-filters'],
                capture_output=True, text=True, timeout=10
            )
            if 'scale_cuda' in result.stdout or 'scale_npp' in result.stdout:
                caps['scale_cuda'] = True

        except (FileNotFoundError, subprocess.TimeoutExpired):
            pass

        self._gpu_caps = caps
        log.log_stage('RENDER', 'GPU detection',
                       nvenc=caps['nvenc'], nvdec=caps['nvdec'],
                       scale_cuda=caps['scale_cuda'])
        return caps

    def export(self, on_progress: Callable = None) -> bool:
        """Try export methods in order of speed until one succeeds."""
        log = get_logger()
        log.start_timer('export')
        caps = self._detect_gpu()

        tw = self.plan.target_width
        th = self.plan.target_height
        total_frames = int(self.plan.duration_ms / 1000.0 * self.plan.fps)
        log.log_stage('RENDER', f'Export: {tw}x{th}, {total_frames} frames')

        # Build the crop-x FFmpeg expression from keyframes
        x_expr = self._build_crop_expression()

        # Check if expression is too long for FFmpeg command line
        expr_ok = len(x_expr) < 6000
        log.log_stage('RENDER', f'Crop expression: {len(x_expr)} chars, '
                       f'{len(self.plan.keyframes)} keyframes, '
                       f'{"OK" if expr_ok else "TOO LONG — will use pipe"}')

        # ── Method A: GPU expression crop (fastest) ──
        if caps['nvenc'] and expr_ok:
            log.log_stage('RENDER', '[Method A] Trying NVENC + expression crop')
            ok = self._export_gpu(x_expr, caps, on_progress)
            if ok:
                self._log_success(log)
                return True
            log.log_stage('RENDER', '[Method A] GPU export failed')

        # ── Method B: CPU expression crop (fast, reliable) ──
        if expr_ok:
            log.log_stage('RENDER', '[Method B] Trying CPU expression crop (libx264)')
            ok = self._export_expression(x_expr, on_progress)
            if ok:
                self._log_success(log)
                return True
            log.log_stage('RENDER', '[Method B] Expression crop failed')

        # ── Method C: Python pipe (always works) ──
        log.log_stage('RENDER', '[Method C] Using Python pipe export (slowest, always works)')
        ok = self._export_pipe(caps.get('nvenc', False), on_progress)
        if ok:
            self._log_success(log)
            return True

        log.log_error('RENDER', 'All export methods failed')
        return False

    def _build_crop_expression(self) -> str:
        """Build an FFmpeg expression for dynamic crop x position.
        Uses simple step values at keyframe times (no interpolation in FFmpeg).
        Interpolation happens at the keyframe level in the planner — FFmpeg
        just needs to step between the computed x positions."""
        kfs = self.plan.keyframes
        max_x = self.plan.max_x

        if not kfs:
            return str(max_x // 2)

        if len(kfs) == 1:
            return str(max(0, min(kfs[0]['x'], max_x)))

        # Build simple nested if(lt(t,T),X,...) — no interpolation, just steps
        # This is much more reliable than trying to do easing in FFmpeg expressions
        parts = []
        for i in range(len(kfs) - 1):
            x = max(0, min(kfs[i]['x'], max_x))
            next_t = kfs[i + 1]['time_ms'] / 1000.0
            parts.append(f"if(lt(t,{next_t:.3f}),{x},")

        # Last value
        last_x = max(0, min(kfs[-1]['x'], max_x))
        parts.append(str(last_x))

        # Close all parentheses
        expr = ''.join(parts) + ')' * (len(kfs) - 1)
        return expr

    def _export_gpu(self, x_expr: str, caps: dict, on_progress) -> bool:
        """Export using NVIDIA GPU: hwaccel decode + crop + NVENC encode."""
        crop_w = self.plan.crop_w
        crop_h = self.plan.crop_h
        crop_y = self.plan.crop_y
        tw = self.plan.target_width
        th = self.plan.target_height

        cmd = ['ffmpeg', '-y']

        if caps.get('nvdec'):
            cmd.extend(['-hwaccel', 'cuda', '-hwaccel_output_format', 'cuda'])

        cmd.extend(['-i', self.video_path])

        if caps.get('nvdec') and caps.get('scale_cuda'):
            vf = f"crop={crop_w}:{crop_h}:'{x_expr}':{crop_y},scale_cuda={tw}:{th}"
        else:
            vf = f"crop={crop_w}:{crop_h}:'{x_expr}':{crop_y},scale={tw}:{th}:flags=lanczos"

        cmd.extend(['-vf', vf])

        # NVENC encoder — high quality settings
        cmd.extend([
            '-c:v', 'h264_nvenc',
            '-preset', 'p4',          # balanced speed/quality
            '-tune', 'hq',            # high quality tuning
            '-rc', 'vbr',             # variable bitrate
            '-cq', '20',              # quality level (lower = better, 18-23 good range)
            '-b:v', '0',              # let CQ drive quality
            '-maxrate', '20M',        # cap bitrate for large files
            '-bufsize', '40M',
            '-pix_fmt', 'yuv420p',
            '-c:a', 'aac', '-b:a', '192k',
            '-movflags', '+faststart',
            self.output_path
        ])

        return self._run_ffmpeg(cmd, on_progress)

    def _export_expression(self, x_expr: str, on_progress) -> bool:
        """Export using FFmpeg expression-based crop + libx264 (CPU).
        Wraps the expression in single quotes so FFmpeg doesn't split on commas."""
        crop_w = self.plan.crop_w
        crop_h = self.plan.crop_h
        crop_y = self.plan.crop_y
        tw = self.plan.target_width
        th = self.plan.target_height

        # Single quotes around the expression protect commas from FFmpeg filter parser
        vf = f"crop={crop_w}:{crop_h}:'{x_expr}':{crop_y},scale={tw}:{th}:flags=lanczos"

        cmd = [
            'ffmpeg', '-y', '-i', self.video_path,
            '-vf', vf,
            '-c:v', 'libx264', '-preset', 'medium', '-crf', '18',
            '-pix_fmt', 'yuv420p',
            '-c:a', 'aac', '-b:a', '192k',
            '-movflags', '+faststart',
            self.output_path
        ]

        return self._run_ffmpeg(cmd, on_progress)

    def _export_pipe(self, use_nvenc: bool, on_progress) -> bool:
        """Fallback: Python crops frames, pipes to FFmpeg."""
        log = get_logger()
        cap = cv2.VideoCapture(self.video_path)
        if not cap.isOpened():
            return False

        total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        fps = cap.get(cv2.CAP_PROP_FPS) or self.plan.fps
        tw = self.plan.target_width
        th = self.plan.target_height
        crop_w = self.plan.crop_w
        crop_h = self.plan.crop_h
        crop_y = self.plan.crop_y
        max_x = self.plan.max_x

        cmd = [
            'ffmpeg', '-y',
            '-f', 'rawvideo', '-pix_fmt', 'bgr24',
            '-s', f'{tw}x{th}', '-r', str(fps), '-i', '-',
            '-i', self.video_path,
            '-map', '0:v:0', '-map', '1:a:0?',
        ]

        if use_nvenc:
            cmd.extend(['-c:v', 'h264_nvenc', '-preset', 'p4', '-cq', '20',
                        '-b:v', '0'])
        else:
            cmd.extend(['-c:v', 'libx264', '-preset', 'fast', '-crf', '20'])

        cmd.extend([
            '-pix_fmt', 'yuv420p',
            '-c:a', 'aac', '-b:a', '192k',
            '-movflags', '+faststart', '-shortest',
            self.output_path
        ])

        try:
            proc = subprocess.Popen(cmd, stdin=subprocess.PIPE,
                                     stdout=subprocess.DEVNULL, stderr=subprocess.PIPE)
        except FileNotFoundError:
            cap.release()
            return False

        frame_idx = 0
        export_start = _time.monotonic()

        while True:
            if self.cancelled:
                proc.stdin.close()
                proc.terminate()
                cap.release()
                return False

            ret, frame = cap.read()
            if not ret:
                break

            time_ms = (frame_idx / fps) * 1000
            x = clamp_x(interpolate_x(self.plan.keyframes, time_ms), max_x)

            cropped = frame[crop_y:crop_y + crop_h, x:x + crop_w]
            scaled = cv2.resize(cropped, (tw, th), interpolation=cv2.INTER_LINEAR)

            try:
                proc.stdin.write(scaled.tobytes())
            except BrokenPipeError:
                break

            frame_idx += 1
            if frame_idx % 30 == 0 and on_progress:
                progress = frame_idx / total
                elapsed = _time.monotonic() - export_start
                remaining = (elapsed / max(0.01, progress)) - elapsed if progress > 0.01 else 0
                fps_actual = frame_idx / max(0.001, elapsed)
                on_progress(progress, elapsed, remaining, fps_actual)

        if proc.stdin and not proc.stdin.closed:
            try:
                proc.stdin.close()
            except Exception:
                pass
        proc.wait()
        cap.release()
        return proc.returncode == 0

    def _run_ffmpeg(self, cmd: list, on_progress) -> bool:
        """Run an FFmpeg command, parse progress, return success."""
        import re
        export_start = _time.monotonic()
        duration_sec = self.plan.duration_ms / 1000.0

        try:
            proc = subprocess.Popen(
                cmd, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE,
                universal_newlines=True
            )
        except FileNotFoundError:
            return False

        time_pattern = re.compile(r'time=(\d+):(\d+):(\d+)\.(\d+)')

        while True:
            if self.cancelled:
                proc.terminate()
                return False

            line = proc.stderr.readline()
            if not line:
                break

            match = time_pattern.search(line)
            if match and on_progress:
                h, m, s, cs = (int(match.group(1)), int(match.group(2)),
                               int(match.group(3)), int(match.group(4)))
                current_sec = h * 3600 + m * 60 + s + cs / 100.0
                progress = min(1.0, current_sec / max(0.1, duration_sec))
                elapsed = _time.monotonic() - export_start
                if progress > 0.01:
                    remaining = (elapsed / progress) - elapsed
                    enc_fps = (current_sec * self.plan.fps) / max(0.001, elapsed)
                else:
                    remaining, enc_fps = 0, 0
                on_progress(progress, elapsed, remaining, enc_fps)

        proc.wait()

        if proc.returncode != 0:
            return False

        if on_progress:
            elapsed = _time.monotonic() - export_start
            on_progress(1.0, elapsed, 0, 0)
        return True

    def _log_success(self, log):
        elapsed = log.stop_timer('export')
        output_size = os.path.getsize(self.output_path) if os.path.exists(self.output_path) else 0
        log.log_stage('RENDER', 'Export complete',
                       elapsed_sec=round(elapsed, 2),
                       output_path=self.output_path,
                       output_size_mb=round(output_size / 1048576, 2))


# ═══════════════════════════════════════════════════════════════════════════
#  REFRAME ENGINE — High-level API for ClipAI integration
# ═══════════════════════════════════════════════════════════════════════════

class ReframeEngine:
    """
    Single entry point for the full pipeline.
    Use this in ClipAI container code.

    Example:
        engine = ReframeEngine("input.mp4")
        engine.analyze(on_progress=print)
        engine.plan.save("renderplan.json")
        engine.export("output_9x16.mp4", on_progress=print)

    Supported aspect ratios: '9:16', '1:1', '4:5', '4:3', '3:4', '16:9'
    """

    ASPECT_RATIOS = {
        '9:16': (9, 16),
        '1:1': (1, 1),
        '4:5': (4, 5),
        '4:3': (4, 3),
        '3:4': (3, 4),
        '16:9': (16, 9),
    }

    def __init__(self, video_path: str, sample_fps: float = 3.0,
                 log_dir: str = None, aspect_ratio: str = '9:16',
                 source_language: str = 'auto'):
        self.video_path = video_path
        self.sample_fps = sample_fps
        self.aspect_ratio = aspect_ratio
        self.source_language = source_language
        self.perception: Optional[PerceptionResult] = None
        self.plan: Optional[RenderPlan] = None
        self.log = reset_logger(log_dir)

        # Parse aspect ratio
        if aspect_ratio in self.ASPECT_RATIOS:
            self.ar_w, self.ar_h = self.ASPECT_RATIOS[aspect_ratio]
        else:
            # Try parsing "W:H" format
            try:
                parts = aspect_ratio.split(':')
                self.ar_w, self.ar_h = int(parts[0]), int(parts[1])
            except (ValueError, IndexError):
                self.ar_w, self.ar_h = 9, 16

    def analyze(self, on_progress: Callable = None) -> RenderPlan:
        """Run stages 1-4: perceive → classify → decide → smooth."""
        self.log.log_stage('ENGINE', f'Pipeline start: {os.path.basename(self.video_path)}',
                           aspect_ratio=f'{self.ar_w}:{self.ar_h}',
                           sample_fps=self.sample_fps,
                           source_language=self.source_language)
        self.log.start_timer('total_pipeline')

        # Stage 1: Perception (faces + audio + motion)
        self.log.log_stage('ENGINE', '═══ STAGE 1: PERCEIVE (faces, audio, motion) ═══')
        perceiver = Perceiver(self.video_path, self.sample_fps,
                              source_language=self.source_language)
        self.perception = perceiver.run(on_progress=on_progress)

        # Store audio device info for GUI display
        if hasattr(perceiver, 'audio_intel') and perceiver.audio_intel.available:
            self._perceiver_audio_device = getattr(
                perceiver.audio_intel, 'device_used', 'unknown')

        # Stage 2+3: Classify + Decide
        self.log.log_stage('ENGINE', '═══ STAGE 2+3: CLASSIFY + DECIDE ═══')
        planner = Planner(self.perception, self.ar_w, self.ar_h)
        self.plan = planner.generate()

        # Stage 4: Smooth
        self.log.log_stage('ENGINE', '═══ STAGE 4: SMOOTH ═══')
        self.log.start_timer('smooth')
        smoother = Smoother()
        self.plan = smoother.smooth(self.plan)
        self.log.stop_timer('smooth')

        total_elapsed = self.log.stop_timer('total_pipeline')

        # Final summary
        perc = self.perception
        n_faces = sum(1 for v in perc.face_timeline.values() if v) if perc else 0
        n_segs = len(perc.transcript_segments) if perc else 0
        lang = perc.detected_language if perc else ''
        self.log.log_stage('ENGINE',
            f'═══ PIPELINE COMPLETE ({total_elapsed:.1f}s) ═══\n'
            f'  Face samples with detections: {n_faces}\n'
            f'  Transcript segments: {n_segs} (lang={lang})\n'
            f'  Scenes: {len(self.plan.scenes)}\n'
            f'  Keyframes: {len(self.plan.keyframes)}\n'
            f'  Strategies: {[s["strategy"] for s in self.plan.strategy_log]}')

        return self.plan

    def load_plan(self, path: str):
        """Load a previously generated RenderPlan."""
        self.plan = RenderPlan.load(path)

    def export(self, output_path: str, on_progress: Callable = None) -> bool:
        """Stage 5: render to file."""
        if not self.plan:
            raise RuntimeError("No RenderPlan — call analyze() or load_plan() first")
        exporter = Exporter(self.video_path, self.plan, output_path)
        return exporter.export(on_progress=on_progress)

    def get_crop_at(self, time_ms: float) -> int:
        """Get crop x position at a given time. Used by preview player."""
        if not self.plan or not self.plan.keyframes:
            return 0
        return clamp_x(
            interpolate_x(self.plan.keyframes, time_ms),
            self.plan.max_x
        )

    def evaluate(self, on_progress: Callable = None) -> 'ReframeReport':
        """
        Stage 6: EVALUATE — Automated quality assessment of the reframe.

        Scores every second of the reframed output on five criteria:
          1. Face coverage   — Is a face in the crop when faces exist in source?
          2. Saliency focus  — Is the MOST salient face in the crop?
          3. Stability       — How much does the crop jitter? (lower = better)
          4. Cut coherence   — Do cuts happen at reasonable intervals?
          5. Edge violations  — Are faces cut off at crop edges?

        Returns a ReframeReport with per-second scores, flagged problem
        moments, and an overall grade.
        """
        if not self.plan or not self.perception:
            raise RuntimeError("Run analyze() first")

        log = self.log
        log.start_timer('evaluate')
        log.log_stage('EVALUATE', 'Starting reframe quality assessment')

        evaluator = ReframeEvaluator(self.plan, self.perception)
        report = evaluator.run(on_progress)

        log.stop_timer('evaluate')
        log.log_stage('EVALUATE', 'Assessment complete',
                       overall_grade=report.grade,
                       overall_score=report.overall_score,
                       face_coverage_pct=report.face_coverage_pct,
                       saliency_accuracy_pct=report.saliency_accuracy_pct,
                       problem_count=len(report.problems))

        return report


@dataclass
class ReframeReport:
    """Structured quality report from the evaluator."""
    overall_score: float = 0.0          # 0-100
    grade: str = 'F'                     # A/B/C/D/F
    face_coverage_pct: float = 0.0       # % of face-present seconds with face in crop
    saliency_accuracy_pct: float = 0.0   # % of seconds with BEST face in crop
    centering_pct: float = 0.0           # % of seconds with best face in center third
    stability_score: float = 0.0         # 0-100 (100 = no jitter)
    cut_coherence_score: float = 0.0     # 0-100
    edge_violation_pct: float = 0.0      # % of seconds with face cut at edge

    # Per-second detail
    second_scores: List[dict] = field(default_factory=list)

    # Flagged problems (timestamps + descriptions)
    problems: List[dict] = field(default_factory=list)

    # Summary stats
    total_seconds: int = 0
    seconds_with_faces: int = 0
    seconds_face_in_crop: int = 0
    seconds_best_face_in_crop: int = 0
    seconds_face_centered: int = 0

    # Per-strategy breakdown: strategy → {seconds, faces, face_in_crop,
    # best_face_in_crop}. Lets us see which strategy is dragging down the
    # grade and target fixes precisely (e.g. "S2_speaker_switch is 92% but
    # S1_single_focus is 65% → the problem is in single-focus selection").
    strategy_breakdown: Dict[str, Dict[str, int]] = field(default_factory=dict)

    def to_json(self, path: str = None) -> str:
        d = asdict(self)
        s = json.dumps(d, indent=2)
        if path:
            with open(path, 'w') as f:
                f.write(s)
        return s

    def summary(self) -> str:
        """Human-readable summary."""
        lines = [
            f"═══ Reframe Quality Report ═══",
            f"Overall: {self.grade} ({self.overall_score:.0f}/100)",
            f"",
            f"Face coverage:    {self.face_coverage_pct:.0f}%  "
            f"({self.seconds_face_in_crop}/{self.seconds_with_faces} seconds with face in crop)",
            f"Saliency focus:   {self.saliency_accuracy_pct:.0f}%  "
            f"(best face in crop)",
            f"Centering:        {self.centering_pct:.0f}%  "
            f"(best face in center third)",
            f"Stability:        {self.stability_score:.0f}/100",
            f"Cut coherence:    {self.cut_coherence_score:.0f}/100",
            f"Edge violations:  {self.edge_violation_pct:.0f}%",
        ]

        # Per-strategy breakdown — pinpoints which strategy needs fixing
        if self.strategy_breakdown:
            lines.append("")
            lines.append("Per-strategy accuracy:")
            for strat, s in sorted(self.strategy_breakdown.items()):
                if s.get('faces', 0) == 0:
                    continue
                lines.append(
                    f"  {strat:24s}  "
                    f"{s['seconds']:>4d}s  "
                    f"face_cov {s.get('face_coverage_pct', 0):>5.1f}%  "
                    f"saliency {s.get('saliency_accuracy_pct', 0):>5.1f}%  "
                    f"center {s.get('centering_pct', 0):>5.1f}%")

        lines.extend([
            f"",
            f"Problems found: {len(self.problems)}",
        ])
        if self.problems:
            lines.append("")
            for p in self.problems[:20]:
                t = p['time_sec']
                lines.append(f"  {int(t//60):02d}:{t%60:05.2f}  [{p['severity']}] {p['message']}")
            if len(self.problems) > 20:
                lines.append(f"  ... and {len(self.problems) - 20} more")
        return '\n'.join(lines)


class ReframeEvaluator:
    """Automated quality auditor for reframed video."""

    def __init__(self, plan: RenderPlan, perception: PerceptionResult):
        self.plan = plan
        self.perc = perception

    def run(self, on_progress: Callable = None) -> ReframeReport:
        report = ReframeReport()
        duration_sec = self.plan.duration_ms / 1000.0
        report.total_seconds = int(duration_sec)

        if report.total_seconds == 0:
            return report

        crop_w = self.plan.crop_w
        max_x = self.plan.max_x

        # Pre-build a fast scene→strategy lookup. plan.scenes is a list of
        # {start_ms, end_ms, strategy}. We bin each evaluated second to its
        # owning scene so we can break down accuracy per strategy.
        def _strategy_at(time_ms):
            for sc in self.plan.scenes:
                if sc['start_ms'] <= time_ms < sc['end_ms']:
                    return sc.get('strategy', 'unknown')
            return 'unknown'

        # Per-strategy counters: {strategy: {seconds, faces, face_in_crop,
        # best_face_in_crop, centered}}
        strat_stats = {}

        def _bump(strategy, key):
            if strategy not in strat_stats:
                strat_stats[strategy] = {
                    'seconds': 0, 'faces': 0, 'face_in_crop': 0,
                    'best_face_in_crop': 0, 'centered': 0,
                }
            strat_stats[strategy][key] += 1

        # ── Evaluate every second ──
        prev_x = None
        x_deltas = []
        cut_intervals = []
        last_cut_sec = 0

        for sec in range(report.total_seconds):
            time_ms = sec * 1000
            crop_x = clamp_x(interpolate_x(self.plan.keyframes, time_ms), max_x)
            strategy = _strategy_at(time_ms)
            _bump(strategy, 'seconds')

            # Find nearest face data
            nearest_t = self._nearest_sample(time_ms)
            faces = self.perc.face_timeline.get(nearest_t, []) if nearest_t is not None else []

            has_faces = len(faces) > 0
            face_in_crop = False
            best_face_in_crop = False
            edge_violation = False

            if has_faces:
                report.seconds_with_faces += 1
                _bump(strategy, 'faces')

                # Check if ANY face center is in crop
                crop_left = crop_x
                crop_right = crop_x + crop_w
                for f in faces:
                    if crop_left <= f['cx'] <= crop_right:
                        face_in_crop = True
                        # Check edge violation (face bbox extends past crop edge)
                        if f['x'] < crop_left or f['x'] + f['w'] > crop_right:
                            edge_violation = True
                        break

                if face_in_crop:
                    report.seconds_face_in_crop += 1
                    _bump(strategy, 'face_in_crop')

                # Check if the BEST (most salient) face is in crop
                best_face = max(faces, key=lambda f: f.get('saliency', 0) +
                                f.get('mouth_motion', 0))
                if crop_left <= best_face['cx'] <= crop_right:
                    best_face_in_crop = True
                    report.seconds_best_face_in_crop += 1
                    _bump(strategy, 'best_face_in_crop')

                    # Check centering: is best face in center third of crop?
                    center_left = crop_left + crop_w // 3
                    center_right = crop_left + (2 * crop_w) // 3
                    face_centered = center_left <= best_face['cx'] <= center_right
                    if face_centered:
                        report.seconds_face_centered += 1
                        _bump(strategy, 'centered')

            # Stability: track crop position delta
            if prev_x is not None:
                delta = abs(crop_x - prev_x)
                x_deltas.append(delta)
                # Detect cuts (large jumps)
                if delta > crop_w * 0.3:
                    interval = sec - last_cut_sec
                    cut_intervals.append(interval)
                    last_cut_sec = sec

            prev_x = crop_x

            # Score this second
            sec_score = {
                'time_sec': sec,
                'crop_x': crop_x,
                'n_faces': len(faces),
                'face_in_crop': face_in_crop,
                'best_face_in_crop': best_face_in_crop,
                'edge_violation': edge_violation,
            }
            report.second_scores.append(sec_score)

            # Flag problems
            if has_faces and not face_in_crop:
                report.problems.append({
                    'time_sec': sec,
                    'severity': 'HIGH',
                    'message': f'Face detected but NOT in crop (crop_x={crop_x}, '
                               f'faces at {[f["cx"] for f in faces]})',
                    'type': 'face_missing',
                })
            elif has_faces and not best_face_in_crop and face_in_crop:
                report.problems.append({
                    'time_sec': sec,
                    'severity': 'MED',
                    'message': f'Less salient face in crop; best face at cx={best_face["cx"]}',
                    'type': 'wrong_face',
                })
            if edge_violation:
                report.problems.append({
                    'time_sec': sec,
                    'severity': 'LOW',
                    'message': 'Face partially cut off at crop edge',
                    'type': 'edge_cut',
                })
            if has_faces and best_face_in_crop and not face_centered:
                report.problems.append({
                    'time_sec': sec,
                    'severity': 'MED',
                    'message': f'Best face off-center (cx={best_face["cx"]}, '
                               f'crop center={crop_x + crop_w//2})',
                    'type': 'off_center',
                })

            if on_progress and sec % 10 == 0:
                on_progress(sec / report.total_seconds)

        # ── Compute scores ──

        # Save per-strategy breakdown so callers/logs can see which
        # strategy is dragging the grade down. Each entry is augmented
        # with derived percentages for convenience.
        for strat, s in strat_stats.items():
            faces_n = max(1, s['faces'])
            s['face_coverage_pct'] = round(
                s['face_in_crop'] / faces_n * 100, 1)
            s['saliency_accuracy_pct'] = round(
                s['best_face_in_crop'] / faces_n * 100, 1)
            s['centering_pct'] = round(s['centered'] / faces_n * 100, 1)
        report.strategy_breakdown = strat_stats

        # Face coverage
        if report.seconds_with_faces > 0:
            report.face_coverage_pct = (
                report.seconds_face_in_crop / report.seconds_with_faces * 100)
            report.saliency_accuracy_pct = (
                report.seconds_best_face_in_crop / report.seconds_with_faces * 100)
            report.centering_pct = (
                report.seconds_face_centered / report.seconds_with_faces * 100)
        else:
            report.face_coverage_pct = 100
            report.saliency_accuracy_pct = 100
            report.centering_pct = 100

        # Stability — measure jitter, NOT intentional speaker switches
        # Exclude large cuts (>30% of crop width) from the average since those are
        # intentional speaker switches, not jitter
        if x_deltas:
            jitter_deltas = [d for d in x_deltas if d < crop_w * 0.3]
            if jitter_deltas:
                avg_jitter = np.mean(jitter_deltas)
                max_reasonable_jitter = crop_w * 0.08  # 8% of crop width per second
                report.stability_score = max(0, min(100,
                    100 - (avg_jitter / max(1, max_reasonable_jitter)) * 50))
            else:
                report.stability_score = 100  # all movements were intentional cuts
        else:
            report.stability_score = 100

        # Cut coherence
        if cut_intervals:
            rapid_cuts = sum(1 for i in cut_intervals if i < 1)
            report.cut_coherence_score = max(0, min(100,
                100 - rapid_cuts * 15))
        else:
            report.cut_coherence_score = 100

        # Edge violations
        edge_violations = sum(1 for s in report.second_scores if s['edge_violation'])
        report.edge_violation_pct = edge_violations / max(1, report.total_seconds) * 100

        # ── Overall score (centering now weighted) ──
        report.overall_score = (
            report.face_coverage_pct * 0.30 +
            report.saliency_accuracy_pct * 0.20 +
            report.centering_pct * 0.15 +
            report.stability_score * 0.15 +
            report.cut_coherence_score * 0.15 +
            (100 - report.edge_violation_pct) * 0.05
        )

        # Grade
        if report.overall_score >= 90:
            report.grade = 'A'
        elif report.overall_score >= 75:
            report.grade = 'B'
        elif report.overall_score >= 60:
            report.grade = 'C'
        elif report.overall_score >= 40:
            report.grade = 'D'
        else:
            report.grade = 'F'

        if on_progress:
            on_progress(1.0)

        return report

    def _nearest_sample(self, time_ms: int) -> Optional[int]:
        """Find the nearest perception sample to a given time."""
        best_t = None
        best_d = float('inf')
        for t in self.perc.face_timeline:
            d = abs(t - time_ms)
            if d < best_d:
                best_d = d
                best_t = t
        return best_t if best_d < 1000 else None


# ═══════════════════════════════════════════════════════════════════════════
#  GUI — Preview player with source overlay + 9:16 output
# ═══════════════════════════════════════════════════════════════════════════

def run_gui(initial_path: str = None):
    """Launch the tkinter GUI."""
    print("[ClipAI] Starting GUI...")
    try:
        import tkinter as tk
        from tkinter import ttk, filedialog, messagebox
        print("  tkinter imported OK")
    except ImportError as e:
        print(f"\nERROR: tkinter not available: {e}")
        print("Install Python from python.org with 'tcl/tk and IDLE' checked.")
        print("Press Enter to exit...")
        input()
        return

    try:
        from PIL import Image, ImageTk
        print("  Pillow imported OK")
    except ImportError as e:
        import tkinter as tk
        from tkinter import messagebox
        root = tk.Tk()
        root.withdraw()
        messagebox.showerror("Missing Dependency",
            f"Pillow is not installed.\n\nRun:\n  pip install Pillow\n\nError: {e}")
        root.destroy()
        return

    class App:
        def __init__(self, root):
            self.root = root
            root.title("ClipAI Reframer — 16:9 → 9:16")
            root.geometry("1300x860")
            root.configure(bg='#1a1a1a')

            self.engine: Optional[ReframeEngine] = None
            self.cap: Optional[cv2.VideoCapture] = None
            self._video_path: Optional[str] = None
            self.playing = False
            self.frame_idx = 0
            self.total_frames = 0
            self.fps = 30.0
            self.src_w = 0
            self.src_h = 0
            self._photos = {}  # prevent GC
            self._analyze_start = 0.0
            self._export_start = 0.0
            self._ffplay_proc = None  # audio playback subprocess
            self._play_wall_start = 0.0   # wall clock when play started
            self._play_frame_start = 0    # frame index when play started

            self._build()
            if initial_path:
                root.after(100, lambda: self._open(initial_path))

        def _build(self):
            BG = '#1a1a1a'
            FG = '#e0e0e0'
            BTN = {'bg': '#2d2d2d', 'fg': FG, 'activebackground': '#444',
                   'activeforeground': '#fff', 'bd': 0,
                   'font': ('Segoe UI', 10), 'cursor': 'hand2',
                   'padx': 10, 'pady': 4}

            # ── Toolbar ──
            bar = tk.Frame(self.root, bg=BG)
            bar.pack(fill='x', padx=10, pady=(8, 2))

            tk.Label(bar, text="ClipAI Reframer", bg=BG, fg='#fff',
                     font=('Segoe UI', 15, 'bold')).pack(side='left')

            r = tk.Frame(bar, bg=BG)
            r.pack(side='right')
            self.btn_load = tk.Button(r, text="Open Video", **BTN, command=self._browse)
            self.btn_load.pack(side='left', padx=3)
            self.btn_analyze = tk.Button(r, text="Analyze", **BTN, state='disabled',
                                         command=self._run_analyze)
            self.btn_analyze.pack(side='left', padx=3)
            self.btn_export = tk.Button(r, text="Export", **{**BTN, 'bg': '#c04828'},
                                        state='disabled', command=self._run_export)
            self.btn_export.pack(side='left', padx=3)
            self.btn_save = tk.Button(r, text="Save Plan", **BTN, state='disabled',
                                      command=self._save_plan)
            self.btn_save.pack(side='left', padx=3)
            self.btn_loadp = tk.Button(r, text="Load Plan", **BTN, state='disabled',
                                       command=self._load_plan)
            self.btn_loadp.pack(side='left', padx=3)
            self.btn_logs = tk.Button(r, text="View Logs", **BTN,
                                      command=self._view_logs)
            self.btn_logs.pack(side='left', padx=3)
            self.btn_grade = tk.Button(r, text="Grade", **BTN, state='disabled',
                                       command=self._run_evaluate)
            self.btn_grade.pack(side='left', padx=3)

            # Aspect ratio selector
            tk.Label(r, text="Ratio:", bg=BG, fg='#aaa',
                     font=('Segoe UI', 9)).pack(side='left', padx=(12, 2))
            self._aspect_var = tk.StringVar(value='9:16')
            aspect_menu = ttk.Combobox(r, textvariable=self._aspect_var,
                                        values=['9:16', '1:1', '4:5', '4:3', '3:4'],
                                        state='readonly', width=5)
            aspect_menu.pack(side='left', padx=2)
            aspect_menu.bind('<<ComboboxSelected>>',
                             lambda e: self.btn_export.configure(
                                 text=f"Export {self._aspect_var.get()}"))

            # ── Second toolbar row: Language + SRT ──
            bar2 = tk.Frame(self.root, bg=BG)
            bar2.pack(fill='x', padx=10, pady=(0, 2))

            tk.Label(bar2, text="Source:", bg=BG, fg='#aaa',
                     font=('Segoe UI', 9)).pack(side='left')
            self._src_lang_var = tk.StringVar(value='auto')
            src_lang = ttk.Combobox(bar2, textvariable=self._src_lang_var,
                                     values=['auto', 'en', 'es', 'fr', 'de', 'it', 'pt',
                                             'ja', 'ko', 'zh', 'ar', 'hi', 'ru', 'nl',
                                             'tr', 'pl', 'sv', 'th', 'vi', 'id'],
                                     state='readonly', width=5)
            src_lang.pack(side='left', padx=(2, 8))

            tk.Label(bar2, text="Translate to:", bg=BG, fg='#aaa',
                     font=('Segoe UI', 9)).pack(side='left')
            self._tgt_lang_var = tk.StringVar(value='none')
            tgt_lang = ttk.Combobox(bar2, textvariable=self._tgt_lang_var,
                                     values=['none', 'en', 'es', 'fr', 'de', 'it', 'pt',
                                             'ja', 'ko', 'zh', 'ar', 'hi', 'ru', 'nl',
                                             'tr', 'pl', 'sv', 'th', 'vi', 'id'],
                                     state='readonly', width=5)
            tgt_lang.pack(side='left', padx=2)

            self.btn_srt = tk.Button(bar2, text="Save SRT", **BTN,
                                      command=lambda: self._save_transcript_as('srt'))
            self.btn_srt.pack(side='left', padx=(12, 3))

            self.btn_txt = tk.Button(bar2, text="Save TXT", **BTN,
                                      command=lambda: self._save_transcript_as('txt'))
            self.btn_txt.pack(side='left', padx=3)

            self.btn_translate = tk.Button(bar2, text="Translate", **BTN,
                                            command=self._run_translate)
            self.btn_translate.pack(side='left', padx=3)

            # ── Canvases ──
            mid = tk.Frame(self.root, bg=BG)
            mid.pack(fill='both', expand=True, padx=10, pady=4)

            left = tk.Frame(mid, bg=BG)
            left.pack(side='left', fill='both', expand=True)
            tk.Label(left, text="Source — orange = crop region, green = faces",
                     bg=BG, fg='#999', font=('Segoe UI', 9)).pack(anchor='w')
            self.c_src = tk.Canvas(left, bg='#0d0d0d', highlightthickness=0,
                                   width=720, height=405)
            self.c_src.pack(pady=2)

            right = tk.Frame(mid, bg=BG)
            right.pack(side='right', padx=(10, 0))
            tk.Label(right, text="9:16 Preview",
                     bg=BG, fg='#999', font=('Segoe UI', 9)).pack(anchor='w')
            self.c_prev = tk.Canvas(right, bg='#0d0d0d', highlightthickness=0,
                                    width=240, height=427)
            self.c_prev.pack(pady=2)

            # ── Info ──
            info = tk.Frame(right, bg=BG)
            info.pack(fill='x', pady=(6, 0))
            self.lbl_strat = tk.Label(info, text="Strategy: —", bg=BG, fg=FG,
                                      font=('Segoe UI', 10))
            self.lbl_strat.pack(anchor='w')
            self.lbl_cropx = tk.Label(info, text="Crop X: —", bg=BG, fg=FG,
                                      font=('Segoe UI', 10))
            self.lbl_cropx.pack(anchor='w')
            self.lbl_nfaces = tk.Label(info, text="Faces: —", bg=BG, fg=FG,
                                       font=('Segoe UI', 10))
            self.lbl_nfaces.pack(anchor='w')
            self.lbl_kfs = tk.Label(info, text="Keyframes: —", bg=BG, fg=FG,
                                    font=('Segoe UI', 10))
            self.lbl_kfs.pack(anchor='w')
            self.lbl_audio = tk.Label(info, text="Audio: —", bg=BG, fg=FG,
                                      font=('Segoe UI', 10))
            self.lbl_audio.pack(anchor='w')

            # ── Controls ──
            ctrl = tk.Frame(self.root, bg=BG)
            ctrl.pack(fill='x', padx=10, pady=(2, 0))

            self.btn_play = tk.Button(ctrl, text="▶", bg='#333', fg='#eee',
                                      activebackground='#555', bd=0,
                                      font=('Segoe UI', 16), width=3,
                                      command=self._toggle_play)
            self.btn_play.pack(side='left')

            tk.Button(ctrl, text="⏮", bg='#333', fg='#aaa', bd=0,
                      font=('Segoe UI', 12), width=3,
                      command=self._prev_kf).pack(side='left', padx=2)
            tk.Button(ctrl, text="⏭", bg='#333', fg='#aaa', bd=0,
                      font=('Segoe UI', 12), width=3,
                      command=self._next_kf).pack(side='left', padx=2)

            self.lbl_time = tk.Label(ctrl, text="00:00.000 / 00:00.000",
                                     bg=BG, fg='#ccc', font=('Consolas', 10))
            self.lbl_time.pack(side='left', padx=12)

            # ── Seek ──
            self.seek_var = tk.IntVar(value=0)
            self.seek = tk.Scale(ctrl, from_=0, to=100, orient='horizontal',
                                 variable=self.seek_var, command=self._on_seek,
                                 bg=BG, fg='#888', troughcolor='#333',
                                 highlightthickness=0, showvalue=False,
                                 sliderrelief='flat', activebackground='#d85a30')
            self.seek.pack(side='left', fill='x', expand=True, padx=(8, 0))

            # Volume control
            tk.Label(ctrl, text="🔊", bg=BG, fg='#888',
                     font=('Segoe UI', 10)).pack(side='left', padx=(8, 0))
            self._volume_var = tk.IntVar(value=100)
            self._vol_slider = tk.Scale(ctrl, from_=0, to=100, orient='horizontal',
                                         variable=self._volume_var,
                                         command=self._on_volume_change,
                                         bg=BG, fg='#888', troughcolor='#333',
                                         highlightthickness=0, showvalue=False,
                                         sliderrelief='flat', activebackground='#d85a30',
                                         length=80)
            self._vol_slider.pack(side='left', padx=(2, 0))

            # ── Timeline ──
            self.c_tl = tk.Canvas(self.root, bg='#222', highlightthickness=0, height=44)
            self.c_tl.pack(fill='x', padx=10, pady=(4, 0))

            # ── Status ──
            sf = tk.Frame(self.root, bg='#222', height=26)
            sf.pack(fill='x', side='bottom')
            sf.pack_propagate(False)
            self.lbl_status = tk.Label(sf, text="Ready", bg='#222', fg='#888',
                                       font=('Segoe UI', 9), anchor='w')
            self.lbl_status.pack(fill='x', padx=8, pady=3)

            # ── Keys ──
            self._scrub_active = False
            self._scrub_direction = 0
            self.root.bind('<space>', lambda e: self._toggle_play())
            self.root.bind('<Left>', lambda e: self._step(-1))
            self.root.bind('<Right>', lambda e: self._step(1))
            self.root.bind('<Home>', lambda e: self._goto(0))
            # Held arrow keys for scrubbing
            self.root.bind('<KeyPress-Left>', self._on_key_press)
            self.root.bind('<KeyRelease-Left>', self._on_key_release)
            self.root.bind('<KeyPress-Right>', self._on_key_press)
            self.root.bind('<KeyRelease-Right>', self._on_key_release)
            self.root.bind('<KeyPress-Down>', self._on_key_press)
            self.root.bind('<KeyRelease-Down>', self._on_key_release)

            # Double-click canvases for fullscreen
            self.c_src.bind('<Double-Button-1>', self._fullscreen_source)
            self.c_prev.bind('<Double-Button-1>', self._fullscreen_preview)

        # ── File ops ──

        def _browse(self):
            p = filedialog.askopenfilename(
                filetypes=[("Video", "*.mp4 *.mkv *.avi *.mov *.webm"), ("All", "*.*")])
            if p:
                self._open(p)

        def _open(self, path):
            if self.cap:
                self.cap.release()
            self.cap = cv2.VideoCapture(path)
            if not self.cap.isOpened():
                messagebox.showerror("Error", f"Cannot open {path}")
                return

            self._video_path = path
            self.engine = None  # will be created on Analyze with current ratio
            self.fps = self.cap.get(cv2.CAP_PROP_FPS) or 30.0
            self.total_frames = int(self.cap.get(cv2.CAP_PROP_FRAME_COUNT))
            self.src_w = int(self.cap.get(cv2.CAP_PROP_FRAME_WIDTH))
            self.src_h = int(self.cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
            self.frame_idx = 0
            self.seek.configure(to=max(1, self.total_frames - 1))
            self.btn_analyze.configure(state='normal')
            self.btn_loadp.configure(state='normal')
            self.btn_export.configure(text=f"Export {self._aspect_var.get()}")
            self._status(f"Loaded: {os.path.basename(path)} "
                         f"({self.src_w}×{self.src_h} @ {self.fps:.1f}fps)")
            self._render_frame(0)

        def _save_plan(self):
            if not self.engine or not self.engine.plan:
                return
            p = filedialog.asksaveasfilename(defaultextension=".json",
                                              filetypes=[("JSON", "*.json")])
            if p:
                self.engine.plan.save(p)
                self._status(f"Plan saved: {p}")

        def _load_plan(self):
            p = filedialog.askopenfilename(filetypes=[("JSON", "*.json")])
            if not p or not self.engine:
                return
            self.engine.load_plan(p)
            self._on_plan_ready()

        # ── Analysis ──

        def _run_analyze(self):
            if not self.cap or not self._video_path:
                return
            ar = self._aspect_var.get()
            src_lang = self._src_lang_var.get()
            self.engine = ReframeEngine(self._video_path,
                log_dir=os.path.join(os.path.dirname(os.path.abspath(__file__)), "logs"),
                aspect_ratio=ar, source_language=src_lang)
            self.btn_analyze.configure(state='disabled', text="Analyzing...")
            self.btn_export.configure(text=f"Export {ar}")
            self._analyze_start = _time.monotonic()
            self._analyze_current_stage = 'faces'
            self._analyze_stage_start = self._analyze_start
            self._analyze_stage_times = {}  # stage_name → elapsed seconds
            self._status(f"[1/4] Detecting faces ({ar})...")

            def work():
                # Stage 1: Perceive (faces + motion)
                self._analyze_current_stage = 'faces'
                self._analyze_stage_start = _time.monotonic()

                perceiver = Perceiver(self._video_path, self.engine.sample_fps,
                                      source_language=src_lang)

                def face_progress(p):
                    self.root.after(0, self._prog, 'faces', p)

                self.engine.perception = perceiver.run(on_progress=face_progress)
                self._analyze_stage_times['faces'] = _time.monotonic() - self._analyze_stage_start

                # Store audio device info
                if hasattr(perceiver, 'audio_intel') and perceiver.audio_intel.available:
                    self.engine._perceiver_audio_device = getattr(
                        perceiver.audio_intel, 'device_used', 'unknown')

                # Stage 2: Audio was already done inside Perceiver.run()
                # Check if transcription happened
                perc = self.engine.perception
                if perc and perc.transcript_segments:
                    self.root.after(0, self._prog, 'audio_done', 1.0)

                # Stage 3: Plan
                self._analyze_current_stage = 'plan'
                self._analyze_stage_start = _time.monotonic()
                self.root.after(0, self._prog, 'plan', 0.0)

                planner = Planner(self.engine.perception, self.engine.ar_w, self.engine.ar_h)
                self.engine.plan = planner.generate()
                self._analyze_stage_times['plan'] = _time.monotonic() - self._analyze_stage_start
                self.root.after(0, self._prog, 'plan', 1.0)

                # Stage 4: Smooth
                self._analyze_current_stage = 'smooth'
                self._analyze_stage_start = _time.monotonic()
                self.root.after(0, self._prog, 'smooth', 0.0)

                smoother = Smoother()
                self.engine.plan = smoother.smooth(self.engine.plan)
                self._analyze_stage_times['smooth'] = _time.monotonic() - self._analyze_stage_start

                self.root.after(0, self._on_plan_ready)

            threading.Thread(target=work, daemon=True).start()

        def _prog(self, stage, p):
            total_elapsed = _time.monotonic() - self._analyze_start

            # Stage weights (approximate % of total pipeline time):
            # faces=40%, audio=40%, plan=15%, smooth=5%
            stage_weights = {'faces': 0.40, 'audio': 0.40, 'plan': 0.15, 'smooth': 0.05}
            stage_offsets = {'faces': 0.0, 'audio': 0.40, 'plan': 0.80, 'smooth': 0.95}

            if stage == 'audio_done':
                overall_pct = 80
                stage_label = "[2/4] Audio transcription complete"
            elif stage == 'faces':
                overall_pct = int(p * stage_weights['faces'] * 100)
                nf = 0
                perc = self.engine.perception if self.engine else None
                if perc and perc.face_timeline:
                    nf = sum(1 for v in perc.face_timeline.values() if v)
                stage_label = f"[1/4] Detecting faces ({nf} found)"
            elif stage == 'plan':
                overall_pct = int((stage_offsets['plan'] + p * stage_weights['plan']) * 100)
                stage_label = "[3/4] Planning reframe"
            elif stage == 'smooth':
                overall_pct = int((stage_offsets['smooth'] + p * stage_weights['smooth']) * 100)
                stage_label = "[4/4] Smoothing keyframes"
            else:
                overall_pct = int(p * 100)
                stage_label = "Analyzing"

            overall_pct = min(99, max(0, overall_pct))
            elapsed_str = self._fmt_duration(total_elapsed)

            if overall_pct > 2:
                total_estimated = total_elapsed / (overall_pct / 100.0)
                remaining = max(0, total_estimated - total_elapsed)
                eta_str = self._fmt_duration(remaining)
            else:
                eta_str = "calculating..."

            # Show per-stage timing if we have completed stages
            stage_info = ""
            if self._analyze_stage_times:
                parts = []
                for s, t in self._analyze_stage_times.items():
                    parts.append(f"{s}={t:.0f}s")
                stage_info = f"  [{', '.join(parts)}]"

            self._status(
                f"{stage_label}  {overall_pct}%  |  "
                f"{elapsed_str} elapsed, ~{eta_str} remaining{stage_info}")

        def _on_plan_ready(self):
            elapsed = _time.monotonic() - self._analyze_start
            self.btn_analyze.configure(state='normal', text="Analyze")
            self.btn_export.configure(state='normal')
            self.btn_save.configure(state='normal')
            self.btn_grade.configure(state='normal')
            plan = self.engine.plan
            n_kf = len(plan.keyframes)
            strats = set(s['strategy'] for s in plan.strategy_log)
            self.lbl_kfs.configure(text=f"Keyframes: {n_kf}")

            # ── Summary of what was completed ──
            perc = self.engine.perception
            completed = []

            # Face detection results
            n_face_samples = sum(1 for v in perc.face_timeline.values() if v) if perc else 0
            completed.append(f"{n_face_samples} face samples")

            # Transcription results
            if perc and perc.transcript_segments:
                n_seg = len(perc.transcript_segments)
                lang = perc.detected_language or '?'
                speech_secs = len(perc.speech_active) * 0.1
                # Show which device Whisper used
                whisper_dev = ''
                try:
                    if hasattr(self.engine, '_perceiver_audio_device'):
                        whisper_dev = f" [{self.engine._perceiver_audio_device}]"
                except Exception:
                    pass
                self.lbl_audio.configure(
                    text=f"Audio: {n_seg} segments, {lang}, {speech_secs:.0f}s speech{whisper_dev}")
                self.btn_srt.configure(state='normal')
                self.btn_translate.configure(state='normal')
                completed.append(f"{n_seg} transcript segments ({lang})")

                # Auto-save source SRT + TXT
                if self._video_path:
                    base = os.path.splitext(self._video_path)[0]
                    self._write_srt(perc.transcript_segments, f"{base}.{lang}.srt")
                    self._write_txt(perc.transcript_segments, f"{base}.{lang}.txt")
                    self.btn_srt.configure(text=f"Save SRT ({lang})")
                    self.btn_txt.configure(text=f"Save TXT ({lang})")
                    completed.append(f"saved {lang}.srt + {lang}.txt")

                # Auto-translate if target language differs from source
                tgt = self._tgt_lang_var.get()
                src = perc.detected_language or self._src_lang_var.get()
                if src == 'auto':
                    src = lang
                if tgt not in ('none', '', src):
                    self.btn_translate.configure(state='disabled')
                    self._status(f"[4/4] Translating {src} → {tgt}...")

                    def auto_translate():
                        translated = self._translate_segments(
                            perc.transcript_segments, src, tgt)
                        self.root.after(0, self._on_translate_done, translated, src, tgt)

                    threading.Thread(target=auto_translate, daemon=True).start()
                else:
                    self._status(f"Done in {self._fmt_duration(elapsed)} — "
                                 f"{', '.join(completed)}")
            elif perc and perc.speaker_timeline:
                self.lbl_audio.configure(
                    text=f"Audio: diarization ({len(set(perc.speaker_timeline.values()))} speakers)")
                self._status(f"Done in {self._fmt_duration(elapsed)} — {', '.join(completed)}")
            else:
                self.lbl_audio.configure(text="Audio: run 'pip install faster-whisper' for transcription")
                self._status(f"Done in {self._fmt_duration(elapsed)} — {', '.join(completed)}")

            self._draw_timeline()
            self._render_frame(self.frame_idx)

        # ── Export ──

        def _run_export(self):
            if not self.engine or not self.engine.plan:
                return
            p = filedialog.asksaveasfilename(defaultextension=".mp4",
                                              filetypes=[("MP4", "*.mp4")])
            if not p:
                return
            self.btn_export.configure(state='disabled')
            self._export_start = _time.monotonic()
            self._status("Exporting...")

            def export_progress(progress, elapsed, remaining, enc_fps):
                self.root.after(0, self._export_prog,
                                progress, elapsed, remaining, enc_fps)

            def work():
                ok = self.engine.export(p, on_progress=export_progress)
                # Save log summary after export
                try:
                    self.engine.log.save_summary()
                except Exception:
                    pass
                self.root.after(0, self._export_done, ok, p)

            threading.Thread(target=work, daemon=True).start()

        def _export_prog(self, progress, elapsed, remaining, enc_fps):
            pct = int(progress * 100)
            elapsed_str = self._fmt_duration(elapsed)
            remain_str = self._fmt_duration(remaining)
            self._status(f"Exporting {pct}%  |  {elapsed_str} elapsed, "
                         f"~{remain_str} remaining  |  {enc_fps:.0f} fps")

        def _export_done(self, ok, path):
            self.btn_export.configure(state='normal')
            elapsed = _time.monotonic() - self._export_start

            # Enable transcript buttons if we have transcript data
            if self.engine and self.engine.perception and self.engine.perception.transcript_segments:
                self.btn_srt.configure(state='normal')
                self.btn_translate.configure(state='normal')

            if ok:
                size_mb = os.path.getsize(path) / 1048576 if os.path.exists(path) else 0
                ar = self._aspect_var.get()
                self._status(f"Exported {ar} in {self._fmt_duration(elapsed)}: "
                             f"{os.path.basename(path)} ({size_mb:.1f} MB)")
                log_path = self.engine.log.log_path if self.engine else ""
                messagebox.showinfo("Export Complete",
                    f"{ar} video saved:\n{path}\n\n"
                    f"Time: {self._fmt_duration(elapsed)}\n"
                    f"Size: {size_mb:.1f} MB\n\n"
                    f"Log: {log_path}")
            else:
                self._status("Export failed — check logs")
                log_path = self.engine.log.log_path if self.engine else ""
                messagebox.showerror("Export Failed",
                    f"FFmpeg export failed.\n\nCheck log:\n{log_path}")

        # ── Playback ──

        def _toggle_play(self):
            if not self.cap:
                return
            self.playing = not self.playing
            self.btn_play.configure(text="⏸" if self.playing else "▶")
            if self.playing:
                # Start both video and audio from current frame
                self.cap.set(cv2.CAP_PROP_POS_FRAMES, self.frame_idx)
                self._play_wall_start = _time.monotonic()
                self._play_frame_start = self.frame_idx
                self._start_audio(self.frame_idx / self.fps)
                self._play_tick()
            else:
                self._stop_audio()

        def _play_tick(self):
            if not self.playing:
                return

            # Wall-clock sync: calculate target frame from elapsed time
            elapsed = _time.monotonic() - self._play_wall_start
            target_frame = self._play_frame_start + int(elapsed * self.fps)

            if target_frame >= self.total_frames:
                self.playing = False
                self.btn_play.configure(text="▶")
                self._stop_audio()
                self.frame_idx = self.total_frames - 1
                self._render_frame(self.frame_idx)
                self.seek_var.set(self.frame_idx)
                return

            # Skip frames to keep up with wall clock
            frames_behind = target_frame - self.frame_idx
            if frames_behind > 1:
                skip = min(frames_behind - 1, 10)
                for _ in range(skip):
                    self.cap.grab()
                self.frame_idx += skip
            elif frames_behind < 0:
                # Video ahead of clock — wait
                self.root.after(8, self._play_tick)
                return

            ret, frame = self.cap.read()
            if not ret:
                self.playing = False
                self.btn_play.configure(text="▶")
                self._stop_audio()
                return

            self.frame_idx += 1
            self._render_frame_fast(self.frame_idx, frame)
            self.seek_var.set(self.frame_idx)

            self.root.after(8, self._play_tick)

        def _render_frame_fast(self, idx, frame):
            """Lightweight render for playback — skips face boxes and label updates."""
            time_ms = idx / self.fps * 1000

            if self.engine and self.engine.plan and self.engine.plan.keyframes:
                crop_w = self.engine.plan.crop_w
                crop_h = self.engine.plan.crop_h
                crop_y = self.engine.plan.crop_y
                max_x = self.engine.plan.max_x
                crop_x = clamp_x(interpolate_x(self.engine.plan.keyframes, time_ms), max_x)
            else:
                ar = self._aspect_var.get()
                ar_parts = ar.split(':')
                ar_w, ar_h = int(ar_parts[0]), int(ar_parts[1])
                crop_h = self.src_h
                crop_w = round(self.src_h * ar_w / ar_h) if ar_h > ar_w else self.src_w
                crop_w = min(crop_w, self.src_w)
                crop_h = min(crop_h, self.src_h)
                crop_y = max(0, (self.src_h - crop_h) // 2)
                max_x = max(0, self.src_w - crop_w)
                crop_x = max_x // 2

            # Source canvas — fast path (no face boxes, no overlay math)
            dw, dh = 720, 405
            scale = dw / self.src_w
            disp = cv2.resize(frame, (dw, dh), interpolation=cv2.INTER_NEAREST)
            dx = int(crop_x * scale)
            dcw = int(crop_w * scale)
            cv2.rectangle(disp, (dx, 0), (dx + dcw - 1, dh - 1), (216, 90, 48), 2)

            rgb = cv2.cvtColor(disp, cv2.COLOR_BGR2RGB)
            img = Image.fromarray(rgb)
            self._photos['src'] = ImageTk.PhotoImage(img)
            self.c_src.delete('all')
            self.c_src.create_image(0, 0, anchor='nw', image=self._photos['src'])

            # Preview canvas
            safe_x = max(0, min(crop_x, self.src_w - crop_w))
            cropped = frame[crop_y:crop_y + crop_h, safe_x:safe_x + crop_w]
            pw, ph = 240, 427
            prev = cv2.resize(cropped, (pw, ph), interpolation=cv2.INTER_NEAREST)
            prev_rgb = cv2.cvtColor(prev, cv2.COLOR_BGR2RGB)
            img_p = Image.fromarray(prev_rgb)
            self._photos['prev'] = ImageTk.PhotoImage(img_p)
            self.c_prev.delete('all')
            self.c_prev.create_image(0, 0, anchor='nw', image=self._photos['prev'])

            # Lightweight time display
            ts = time_ms / 1000
            total_s = self.total_frames / self.fps
            self.lbl_time.configure(
                text=f"{int(ts//60):02d}:{ts%60:06.3f} / "
                     f"{int(total_s//60):02d}:{total_s%60:06.3f}")

        def _step(self, d):
            """Step one frame. Called on single arrow key press."""
            self.playing = False
            self.btn_play.configure(text="▶")
            self._stop_audio()
            self.frame_idx = max(0, min(self.total_frames - 1, self.frame_idx + d))
            self._render_frame(self.frame_idx)
            self.seek_var.set(self.frame_idx)

        def _on_seek(self, val):
            f = int(val)
            if f != self.frame_idx:
                self.frame_idx = f
                self._render_frame(f)
                if self.playing:
                    # Restart sync from new position
                    self.cap.set(cv2.CAP_PROP_POS_FRAMES, f)
                    self._play_wall_start = _time.monotonic()
                    self._play_frame_start = f
                    self._start_audio(f / self.fps)

        def _goto(self, f):
            self.frame_idx = f
            self._render_frame(f)
            self.seek_var.set(f)
            if self.playing:
                self.cap.set(cv2.CAP_PROP_POS_FRAMES, f)
                self._play_wall_start = _time.monotonic()
                self._play_frame_start = f
                self._start_audio(f / self.fps)

        # ── Arrow key hold for scrubbing ──

        def _on_key_press(self, event):
            """Handle held arrow keys for continuous scrubbing."""
            if event.keysym == 'Left':
                if not self._scrub_active:
                    self._scrub_active = True
                    self._scrub_direction = -1
                    self._stop_audio()
                    self._scrub_tick()
            elif event.keysym == 'Right':
                if not self._scrub_active:
                    self._scrub_active = True
                    self._scrub_direction = 1
                    self._stop_audio()
                    self._scrub_tick()
            elif event.keysym == 'Down':
                # Down arrow: frame-by-frame forward with audio
                if not self._scrub_active:
                    self._scrub_active = True
                    self._scrub_direction = 1
                    self._start_audio(self.frame_idx / self.fps)
                    self._scrub_tick()

        def _on_key_release(self, event):
            """Stop scrubbing when arrow key is released."""
            if event.keysym in ('Left', 'Right', 'Down'):
                self._scrub_active = False
                if event.keysym == 'Down':
                    self._stop_audio()

        def _scrub_tick(self):
            """Advance one frame in scrub direction, repeat while held."""
            if not self._scrub_active:
                return
            self.playing = False
            self.btn_play.configure(text="▶")
            self.frame_idx = max(0, min(self.total_frames - 1,
                                        self.frame_idx + self._scrub_direction))
            self._render_frame(self.frame_idx)
            self.seek_var.set(self.frame_idx)
            # Repeat at ~10fps for scrubbing (fast enough to see, slow enough to control)
            self.root.after(100, self._scrub_tick)

        # ── Fullscreen ──

        def _fullscreen_source(self, event=None):
            """Open the source frame in a fullscreen window."""
            self._open_fullscreen('source')

        def _fullscreen_preview(self, event=None):
            """Open the preview frame in a fullscreen window."""
            self._open_fullscreen('preview')

        def _open_fullscreen(self, which):
            """Create a fullscreen window showing the source or preview frame."""
            if not self.cap:
                return

            win = tk.Toplevel(self.root)
            win.attributes('-fullscreen', True)
            win.configure(bg='black')
            win.title(f"ClipAI — {which.title()} (ESC to exit)")

            canvas = tk.Canvas(win, bg='black', highlightthickness=0)
            canvas.pack(fill='both', expand=True)

            # Close on Escape or click
            win.bind('<Escape>', lambda e: win.destroy())
            win.bind('<Button-1>', lambda e: win.destroy())

            # Render current frame at full resolution
            self.cap.set(cv2.CAP_PROP_POS_FRAMES, self.frame_idx)
            ret, frame = self.cap.read()
            if not ret:
                win.destroy()
                return

            time_ms = self.frame_idx / self.fps * 1000

            if which == 'preview':
                # Show the cropped 9:16 (or whatever aspect) frame
                if self.engine and self.engine.plan and self.engine.plan.keyframes:
                    crop_w = self.engine.plan.crop_w
                    crop_h = self.engine.plan.crop_h
                    crop_y = self.engine.plan.crop_y
                    max_x = self.engine.plan.max_x
                    crop_x = clamp_x(interpolate_x(self.engine.plan.keyframes, time_ms), max_x)
                else:
                    crop_w = round(self.src_h * 9 / 16)
                    crop_h = self.src_h
                    crop_y = 0
                    max_x = self.src_w - crop_w
                    crop_x = max_x // 2

                safe_x = max(0, min(crop_x, self.src_w - crop_w))
                frame = frame[crop_y:crop_y + crop_h, safe_x:safe_x + crop_w]

            # Scale to fit screen
            screen_w = win.winfo_screenwidth()
            screen_h = win.winfo_screenheight()
            fh, fw = frame.shape[:2]
            scale = min(screen_w / fw, screen_h / fh)
            new_w, new_h = int(fw * scale), int(fh * scale)
            resized = cv2.resize(frame, (new_w, new_h), interpolation=cv2.INTER_LANCZOS4)
            rgb = cv2.cvtColor(resized, cv2.COLOR_BGR2RGB)
            img = Image.fromarray(rgb)
            photo = ImageTk.PhotoImage(img)

            # Center on screen
            x_offset = (screen_w - new_w) // 2
            y_offset = (screen_h - new_h) // 2
            canvas.create_image(x_offset, y_offset, anchor='nw', image=photo)
            canvas._photo = photo  # prevent GC

        # ── Audio playback via ffplay ──

        def _start_audio(self, start_sec: float):
            """Start playing audio from the given position."""
            self._stop_audio()
            if not self._video_path:
                return

            volume = self._volume_var.get()
            if volume <= 0:
                return

            try:
                vol_filter = f"volume={volume / 100.0:.2f}"
                cmd = [
                    'ffplay', '-nodisp', '-autoexit',
                    '-ss', f'{start_sec:.3f}',
                    '-i', self._video_path,
                    '-af', vol_filter,
                    '-loglevel', 'quiet',
                ]
                self._ffplay_proc = subprocess.Popen(
                    cmd, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
            except FileNotFoundError:
                self._ffplay_proc = None

        def _stop_audio(self):
            """Stop the ffplay audio process."""
            if self._ffplay_proc:
                try:
                    self._ffplay_proc.kill()
                except Exception:
                    pass
                try:
                    self._ffplay_proc.wait(timeout=2)
                except Exception:
                    pass
                self._ffplay_proc = None

                if sys.platform == 'win32':
                    try:
                        subprocess.run(['taskkill', '/f', '/im', 'ffplay.exe'],
                                       capture_output=True, timeout=3)
                    except Exception:
                        pass

        def _on_volume_change(self, val):
            """Volume changed — DON'T restart ffplay (causes desync).
            Just store the value. It will be used on next play/seek."""
            # Only restart if currently playing AND user released the slider
            # (we'll restart on the next seek or play toggle)
            pass

        def _prev_kf(self):
            if not self.engine or not self.engine.plan:
                return
            t = self.frame_idx / self.fps * 1000
            for kf in reversed(self.engine.plan.keyframes):
                if kf['time_ms'] < t - 50:
                    self._goto(int(kf['time_ms'] / 1000 * self.fps))
                    return

        def _next_kf(self):
            if not self.engine or not self.engine.plan:
                return
            t = self.frame_idx / self.fps * 1000
            for kf in self.engine.plan.keyframes:
                if kf['time_ms'] > t + 50:
                    self._goto(int(kf['time_ms'] / 1000 * self.fps))
                    return

        # ── Rendering ──

        def _render_frame(self, idx):
            if not self.cap:
                return
            self.cap.set(cv2.CAP_PROP_POS_FRAMES, idx)
            ret, frame = self.cap.read()
            if not ret:
                return

            time_ms = idx / self.fps * 1000
            # Get crop dimensions from plan or compute from aspect ratio
            if self.engine and self.engine.plan and self.engine.plan.keyframes:
                crop_w = self.engine.plan.crop_w
                crop_h = self.engine.plan.crop_h
                crop_y = self.engine.plan.crop_y
                max_x = self.engine.plan.max_x
                crop_x = clamp_x(
                    interpolate_x(self.engine.plan.keyframes, time_ms), max_x)

                # Live face correction: if perception data shows a face near this time
                # but the crop doesn't center on it, override
                if self.engine.perception:
                    perc = self.engine.perception
                    # Check faces within 200ms of current time
                    best_face = None
                    best_score = -1
                    speech_now = perc.speech_active.get(int(time_ms), False)
                    if not speech_now:
                        for dt2 in [-100, 100, -200, 200]:
                            if perc.speech_active.get(int(time_ms) + dt2, False):
                                speech_now = True
                                break

                    for dt in [0, -100, 100, -200, 200]:
                        faces = perc.face_timeline.get(int(time_ms) + dt, [])
                        for f in faces:
                            if speech_now:
                                # Hybrid (Option B): mouth-first, motion as tiebreaker
                                score = (f.get('mouth_motion', 0) * 15.0 +
                                         f.get('motion', 0) * 2.0 +
                                         f.get('area', 0) * 0.0001)
                            else:
                                score = (f.get('saliency', 0) +
                                         f.get('mouth_motion', 0) * 2 +
                                         f.get('area', 0) * 0.0001)
                            if score > best_score:
                                best_score = score
                                best_face = f

                    if best_face:
                        face_cx = best_face['cx']
                        # Check if face is in the center half of the crop
                        center_l = crop_x + crop_w // 4
                        center_r = crop_x + (3 * crop_w) // 4
                        if not (center_l <= face_cx <= center_r):
                            # Face not centered — override crop position
                            crop_x = clamp_x(face_cx - crop_w // 2, max_x)
            else:
                # Before analysis: compute from selected aspect ratio
                ar = self._aspect_var.get()
                ar_parts = ar.split(':')
                ar_w, ar_h = int(ar_parts[0]), int(ar_parts[1])
                if ar_h > ar_w:
                    crop_h = self.src_h
                    crop_w = round(self.src_h * ar_w / ar_h)
                elif ar_h < ar_w:
                    crop_w = self.src_w
                    crop_h = round(self.src_w * ar_h / ar_w)
                else:
                    crop_h = self.src_h
                    crop_w = self.src_h
                crop_w = min(crop_w, self.src_w)
                crop_h = min(crop_h, self.src_h)
                crop_y = (self.src_h - crop_h) // 2
                max_x = max(0, self.src_w - crop_w)
                crop_x = max_x // 2  # center before analysis

            # ── Source canvas ──
            dw, dh = 720, 405
            scale = dw / self.src_w
            disp = cv2.resize(frame, (dw, dh))

            # Dim outside crop
            dx = int(crop_x * scale)
            dcw = int(crop_w * scale)
            overlay = disp.copy()
            overlay[:, :max(0, dx)] = (overlay[:, :max(0, dx)] * 0.25).astype(np.uint8)
            right_edge = min(dw, dx + dcw)
            overlay[:, right_edge:] = (overlay[:, right_edge:] * 0.25).astype(np.uint8)

            # Crop border
            cv2.rectangle(overlay, (dx, 0), (dx + dcw - 1, dh - 1), (216, 90, 48), 2)
            # Center marker
            cv2.line(overlay, (dx + dcw//2, 0), (dx + dcw//2, 8), (216, 90, 48), 1)
            cv2.line(overlay, (dx + dcw//2, dh-8), (dx + dcw//2, dh), (216, 90, 48), 1)

            # Face boxes from perception
            if self.engine and self.engine.perception:
                # Step 1: try to find the nearest sample (any sample, even empty)
                # within 1 second. This is the "exact" match for the current frame.
                best_t = None
                best_d = float('inf')
                # Step 2: separately track the nearest sample that ACTUALLY HAS
                # faces, within a wider 2-second window. This is the fallback
                # so the GUI doesn't show "Faces: 0" just because we landed on
                # a single bad sample (e.g. a scene-cut frame the temporal
                # filter rejected).
                best_t_with_faces = None
                best_d_with_faces = float('inf')
                for t, fs in self.engine.perception.face_timeline.items():
                    d = abs(t - time_ms)
                    if d < best_d:
                        best_d = d
                        best_t = t
                    if fs and d < best_d_with_faces:
                        best_d_with_faces = d
                        best_t_with_faces = t

                exact_faces = []
                if best_t is not None and best_d < 1000:
                    exact_faces = self.engine.perception.face_timeline[best_t]

                # If the exact sample has faces, use those. Otherwise fall back
                # to the nearest non-empty sample within 2s and label the
                # boxes as "interp" so the user knows they're not from this
                # exact frame.
                display_faces = exact_faces
                interpolated = False
                if not display_faces and best_t_with_faces is not None and best_d_with_faces < 2000:
                    display_faces = self.engine.perception.face_timeline[best_t_with_faces]
                    interpolated = True

                for f in display_faces:
                    fx = int(f['x'] * scale)
                    fy = int(f['y'] * scale)
                    fw = int(f['w'] * scale)
                    fh = int(f['h'] * scale)
                    # Dimmer green (29, 158, 117) for exact, even dimmer
                    # (60, 130, 100) for interpolated so the user can tell
                    color = (60, 130, 100) if interpolated else (29, 158, 117)
                    cv2.rectangle(overlay, (fx, fy), (fx+fw, fy+fh), color, 2)

                # Always update the label, even when no faces — otherwise stale.
                if interpolated:
                    self.lbl_nfaces.configure(
                        text=f"Faces: {len(display_faces)} (~{best_d_with_faces}ms)")
                else:
                    self.lbl_nfaces.configure(text=f"Faces: {len(display_faces)}")

            rgb = cv2.cvtColor(overlay, cv2.COLOR_BGR2RGB)
            img = Image.fromarray(rgb)
            self._photos['src'] = ImageTk.PhotoImage(img)
            self.c_src.delete('all')
            self.c_src.create_image(0, 0, anchor='nw', image=self._photos['src'])

            # ── Preview canvas ──
            safe_x = max(0, min(crop_x, self.src_w - crop_w))
            cropped = frame[crop_y:crop_y + crop_h, safe_x:safe_x + crop_w]
            pw, ph = 240, 427
            prev = cv2.resize(cropped, (pw, ph))
            prev_rgb = cv2.cvtColor(prev, cv2.COLOR_BGR2RGB)
            img_p = Image.fromarray(prev_rgb)
            self._photos['prev'] = ImageTk.PhotoImage(img_p)
            self.c_prev.delete('all')
            self.c_prev.create_image(0, 0, anchor='nw', image=self._photos['prev'])

            # ── Labels ──
            ts = time_ms / 1000
            total_s = self.total_frames / self.fps
            self.lbl_time.configure(
                text=f"{int(ts//60):02d}:{ts%60:06.3f} / "
                     f"{int(total_s//60):02d}:{total_s%60:06.3f}")
            self.lbl_cropx.configure(text=f"Crop X: {crop_x} / {max_x}")

            # Current strategy
            if self.engine and self.engine.plan:
                strat = "—"
                for s in self.engine.plan.strategy_log:
                    tr = s['time_range']
                    if tr[0] <= time_ms < tr[1]:
                        strat = s['strategy']
                        break
                self.lbl_strat.configure(text=f"Strategy: {strat}")

        # ── Timeline ──

        def _draw_timeline(self):
            self.c_tl.delete('all')
            if not self.engine or not self.engine.plan:
                return
            self.root.update_idletasks()
            w = self.c_tl.winfo_width()
            if w < 20:
                w = 1200
            plan = self.engine.plan
            dur = max(1, plan.duration_ms)

            colors = {
                'S1_single_focus': '#378ADD',
                'S2_speaker_switch': '#1D9E75',
                'S3_dynamic_pan': '#D85A30',
                'S5_center': '#666',
            }

            # Strategy bands
            for s in plan.strategy_log:
                x1 = int(s['time_range'][0] / dur * w)
                x2 = int(s['time_range'][1] / dur * w)
                c = colors.get(s['strategy'], '#555')
                self.c_tl.create_rectangle(x1, 0, x2, 16, fill=c, outline='')
                if x2 - x1 > 50:
                    self.c_tl.create_text((x1+x2)//2, 8, text=s['strategy'][:2],
                                          fill='#fff', font=('Segoe UI', 7))

            # Keyframe dots
            for kf in plan.keyframes:
                x = int(kf['time_ms'] / dur * w)
                c = '#ff6633' if kf['transition'] == 'cut' else '#33cc88'
                self.c_tl.create_oval(x-3, 20, x+3, 26, fill=c, outline='#111')

            # X-position curve
            if plan.keyframes and plan.max_x > 0:
                pts = []
                for pct in range(0, 101, 2):
                    t = pct / 100 * dur
                    xv = interpolate_x(plan.keyframes, t)
                    px = int(pct / 100 * w)
                    py = 42 - int(xv / plan.max_x * 12)
                    pts.extend([px, py])
                if len(pts) >= 4:
                    self.c_tl.create_line(*pts, fill='#d85a30', width=1, smooth=True)

            # Legend
            lx = 4
            for label, c in [('S1 focus', '#378ADD'), ('S2 switch', '#1D9E75'),
                              ('S3 pan', '#D85A30'), ('S5 center', '#666')]:
                self.c_tl.create_rectangle(lx, 30, lx+8, 38, fill=c, outline='')
                self.c_tl.create_text(lx+12, 34, text=label, fill='#aaa',
                                       font=('Segoe UI', 7), anchor='w')
                lx += 70

        def _status(self, t):
            self.lbl_status.configure(text=t)

        def _fmt_duration(self, seconds: float) -> str:
            """Format seconds into human-readable duration."""
            if seconds < 0:
                return "0s"
            if seconds < 60:
                return f"{seconds:.1f}s"
            m = int(seconds // 60)
            s = seconds % 60
            if m < 60:
                return f"{m}m {s:.0f}s"
            h = m // 60
            m = m % 60
            return f"{h}h {m}m {s:.0f}s"

        # ── SRT Export + Translation ──

        def _write_srt(self, segments, path):
            """Write segments to SRT file."""
            with open(path, 'w', encoding='utf-8') as f:
                for i, seg in enumerate(segments, 1):
                    start = self._srt_timestamp(seg['start_sec'])
                    end = self._srt_timestamp(seg['end_sec'])
                    f.write(f"{i}\n{start} --> {end}\n{seg['text']}\n\n")

        def _save_transcript_as(self, fmt='srt'):
            """Save transcript as SRT or TXT. fmt = 'srt' or 'txt'."""
            if not self.engine or not self.engine.perception:
                messagebox.showinfo("Transcript",
                    "Click Analyze first to generate the transcript.")
                return
            segments = self.engine.perception.transcript_segments
            if not segments:
                try:
                    from faster_whisper import WhisperModel
                    whisper_ok = True
                except ImportError:
                    whisper_ok = False

                if not whisper_ok:
                    messagebox.showinfo("Transcript",
                        "Transcription requires faster-whisper.\n\n"
                        "Install it by running:\n"
                        "  pip install faster-whisper\n\n"
                        "Then click Analyze again — the transcript will be\n"
                        "generated automatically along with the reframe.")
                else:
                    messagebox.showinfo("Transcript",
                        "No speech was detected in this video.\n\n"
                        "The transcript is empty — the video may be\n"
                        "silent or contain only music/sound effects.")
                return

            # Pick between source and translated
            src_lang = self.engine.perception.detected_language or self._src_lang_var.get()
            has_translated = hasattr(self, '_translated_segments') and self._translated_segments
            tgt_lang = self._tgt_lang_var.get() if has_translated else None

            if has_translated:
                choice = messagebox.askyesnocancel("Save Transcript",
                    f"Source: {src_lang} ({len(segments)} segments)\n"
                    f"Translated: {tgt_lang} ({len(self._translated_segments)} segments)\n\n"
                    f"Save translated ({tgt_lang})?\n\n"
                    f"Yes = translated, No = source, Cancel = cancel")
                if choice is None:
                    return
                save_segments = self._translated_segments if choice else segments
                save_lang = tgt_lang if choice else src_lang
            else:
                save_segments = segments
                save_lang = src_lang

            base = os.path.splitext(os.path.basename(self._video_path))[0] if self._video_path else "transcript"

            if fmt == 'srt':
                path = filedialog.asksaveasfilename(
                    initialfile=f"{base}.{save_lang}.srt",
                    defaultextension=".srt",
                    filetypes=[("SRT subtitles", "*.srt")])
                if path:
                    self._write_srt(save_segments, path)
                    self._status(f"Saved SRT: {os.path.basename(path)} ({len(save_segments)} segments)")
            else:
                path = filedialog.asksaveasfilename(
                    initialfile=f"{base}.{save_lang}.txt",
                    defaultextension=".txt",
                    filetypes=[("Text file", "*.txt")])
                if path:
                    self._write_txt(save_segments, path)
                    self._status(f"Saved TXT: {os.path.basename(path)} ({len(save_segments)} segments)")

        def _write_txt(self, segments, path):
            """Write segments as plain text with timestamps."""
            with open(path, 'w', encoding='utf-8') as f:
                for seg in segments:
                    m1, s1 = divmod(seg['start_sec'], 60)
                    m2, s2 = divmod(seg['end_sec'], 60)
                    f.write(f"[{int(m1):02d}:{s1:05.2f} - {int(m2):02d}:{s2:05.2f}]  "
                            f"{seg['text']}\n")

        def _srt_timestamp(self, seconds: float) -> str:
            """Convert seconds to SRT timestamp format HH:MM:SS,mmm"""
            h = int(seconds // 3600)
            m = int((seconds % 3600) // 60)
            s = int(seconds % 60)
            ms = int((seconds % 1) * 1000)
            return f"{h:02d}:{m:02d}:{s:02d},{ms:03d}"

        def _run_translate(self):
            """Translate transcript segments."""
            if not self.engine or not self.engine.perception:
                messagebox.showinfo("Translate",
                    "Click Analyze first to generate the transcript.")
                return
            segments = self.engine.perception.transcript_segments
            if not segments:
                messagebox.showinfo("Translate",
                    "No transcript to translate.\n\n"
                    "Make sure faster-whisper is installed:\n"
                    "  pip install faster-whisper\n\n"
                    "Then click Analyze to transcribe the video first.")
                return

            tgt = self._tgt_lang_var.get()
            if tgt == 'none':
                messagebox.showinfo("Translate",
                    "Select a target language in the toolbar.")
                return

            src = self.engine.perception.detected_language or self._src_lang_var.get()
            if src == 'auto':
                src = 'en'  # default source if auto-detect didn't run

            self.btn_translate.configure(state='disabled')
            self._status(f"Translating {src} → {tgt}...")

            def work():
                translated = self._translate_segments(segments, src, tgt)
                self.root.after(0, self._on_translate_done, translated, src, tgt)

            threading.Thread(target=work, daemon=True).start()

        def _translate_segments(self, segments, src_lang, tgt_lang) -> List[dict]:
            """Translate segments using argostranslate (local, from transcribe3)."""
            log = get_logger() if self.engine else None

            try:
                import argostranslate.package
                import argostranslate.translate

                # Install language pack if needed
                argostranslate.package.update_package_index()
                available = argostranslate.package.get_available_packages()
                pkg = next((p for p in available
                            if p.from_code == src_lang and p.to_code == tgt_lang), None)
                if pkg:
                    argostranslate.package.install_from_path(pkg.download())

                translated = []
                for i, seg in enumerate(segments):
                    text = argostranslate.translate.translate(
                        seg['text'], src_lang, tgt_lang)
                    translated.append({
                        'start_sec': seg['start_sec'],
                        'end_sec': seg['end_sec'],
                        'text': text,
                    })
                return translated

            except ImportError:
                if log:
                    log.log_stage('TRANSLATE',
                        'argostranslate not installed. pip install argostranslate')
                # Fallback: try deep_translator (Google)
                try:
                    from deep_translator import GoogleTranslator
                    translator = GoogleTranslator(source=src_lang, target=tgt_lang)
                    translated = []
                    for seg in segments:
                        text = translator.translate(seg['text'])
                        translated.append({
                            'start_sec': seg['start_sec'],
                            'end_sec': seg['end_sec'],
                            'text': text or seg['text'],
                        })
                    return translated
                except ImportError:
                    return []

            except Exception as e:
                if log:
                    log.log_error('TRANSLATE', f'Translation failed: {e}')
                return []

        def _on_translate_done(self, translated, src, tgt):
            self.btn_translate.configure(state='normal')
            if not translated:
                self._status("Translation failed — check logs")
                messagebox.showerror("Translate",
                    "Translation failed.\n\n"
                    "Install a translation engine:\n"
                    "  pip install argostranslate\n"
                    "  or: pip install deep-translator")
                return

            # Store translated segments
            self._translated_segments = translated
            base = os.path.splitext(self._video_path)[0] if self._video_path else "output"

            # Auto-save translated SRT
            srt_path = f"{base}.{tgt}.srt"
            self._write_srt(translated, srt_path)

            # Auto-save translated TXT
            txt_path = f"{base}.{tgt}.txt"
            self._write_txt(translated, txt_path)

            # Update button to show translation is ready
            self.btn_srt.configure(text=f"Save SRT ({tgt})")
            self.btn_txt.configure(text=f"Save TXT ({tgt})")

            # Update audio label
            self.lbl_audio.configure(
                text=f"Audio: {src} → {tgt} ({len(translated)} segments)")

            self._status(f"Translated {src}→{tgt}: {len(translated)} segments saved")
            messagebox.showinfo("Translation Complete",
                f"Translated {len(translated)} segments ({src} → {tgt})\n\n"
                f"Saved:\n"
                f"  {os.path.basename(srt_path)}\n"
                f"  {os.path.basename(txt_path)}")

        # ── Evaluate ──

        def _run_evaluate(self):
            """Run the reframe quality evaluator and show the report."""
            if not self.engine or not self.engine.plan or not self.engine.perception:
                messagebox.showinfo("Grade", "Run Analyze first.")
                return

            self.btn_grade.configure(state='disabled')
            self._status("Evaluating reframe quality...")

            def work():
                report = self.engine.evaluate()
                # Save report JSON
                try:
                    report_path = os.path.join(
                        self.engine.log.log_dir,
                        f"grade_{self.engine.log.session_id}.json")
                    report.to_json(report_path)
                except Exception:
                    report_path = None
                self.root.after(0, self._show_report, report, report_path)

            threading.Thread(target=work, daemon=True).start()

        def _show_report(self, report, report_path):
            """Display the quality report in a popup window."""
            self.btn_grade.configure(state='normal')
            self._status(f"Grade: {report.grade} ({report.overall_score:.0f}/100)")

            win = tk.Toplevel(self.root)
            win.title(f"Reframe Quality — Grade {report.grade}")
            win.geometry("750x650")
            win.configure(bg='#1a1a1a')

            BG = '#1a1a1a'
            FG = '#e0e0e0'

            # Grade header
            grade_colors = {'A': '#22c55e', 'B': '#84cc16', 'C': '#eab308',
                            'D': '#f97316', 'F': '#ef4444'}
            gc = grade_colors.get(report.grade, '#888')

            hdr = tk.Frame(win, bg=BG)
            hdr.pack(fill='x', padx=16, pady=(12, 4))

            tk.Label(hdr, text=report.grade, bg=BG, fg=gc,
                     font=('Segoe UI', 48, 'bold')).pack(side='left')

            scores_frame = tk.Frame(hdr, bg=BG)
            scores_frame.pack(side='left', padx=20)

            tk.Label(scores_frame, text=f"Overall: {report.overall_score:.0f}/100",
                     bg=BG, fg=FG, font=('Segoe UI', 14, 'bold')).pack(anchor='w')

            metrics = [
                (f"Face coverage: {report.face_coverage_pct:.0f}%", 0.35),
                (f"Saliency focus: {report.saliency_accuracy_pct:.0f}%", 0.25),
                (f"Stability: {report.stability_score:.0f}/100", 0.20),
                (f"Cut coherence: {report.cut_coherence_score:.0f}/100", 0.15),
                (f"Edge clean: {100-report.edge_violation_pct:.0f}%", 0.05),
            ]
            for label, weight in metrics:
                tk.Label(scores_frame, text=f"  {label}  (×{weight:.0%})",
                         bg=BG, fg='#aaa', font=('Segoe UI', 10)).pack(anchor='w')

            # Stats
            stats = tk.Frame(win, bg='#222', padx=12, pady=8)
            stats.pack(fill='x', padx=16, pady=8)
            tk.Label(stats, text=(
                f"{report.total_seconds}s total  ·  "
                f"{report.seconds_with_faces}s with faces  ·  "
                f"{report.seconds_face_in_crop}s face in crop  ·  "
                f"{len(report.problems)} problems"
            ), bg='#222', fg='#ccc', font=('Segoe UI', 10)).pack()

            # Problems list
            tk.Label(win, text="Problems:", bg=BG, fg=FG,
                     font=('Segoe UI', 11, 'bold')).pack(anchor='w', padx=16, pady=(8, 2))

            prob_frame = tk.Frame(win, bg='#111')
            prob_frame.pack(fill='both', expand=True, padx=16, pady=(0, 8))

            scrollbar = tk.Scrollbar(prob_frame)
            scrollbar.pack(side='right', fill='y')

            prob_text = tk.Text(prob_frame, bg='#111', fg='#ccc',
                                font=('Consolas', 10), wrap='word',
                                yscrollcommand=scrollbar.set, state='normal')
            prob_text.pack(fill='both', expand=True)
            scrollbar.configure(command=prob_text.yview)

            prob_text.tag_configure('HIGH', foreground='#ef4444')
            prob_text.tag_configure('MED', foreground='#f97316')
            prob_text.tag_configure('LOW', foreground='#eab308')
            prob_text.tag_configure('header', foreground='#888')

            if report.problems:
                for p in report.problems:
                    t = p['time_sec']
                    ts = f"{int(t//60):02d}:{t%60:05.2f}"
                    sev = p['severity']
                    prob_text.insert('end', f"{ts}  ", 'header')
                    prob_text.insert('end', f"[{sev}] ", sev)
                    prob_text.insert('end', f"{p['message']}\n")
            else:
                prob_text.insert('end', "  No problems found! Perfect reframe.", 'header')

            prob_text.configure(state='disabled')

            # Jump-to-problem: click a timestamp to seek there
            def on_click(event):
                idx = prob_text.index(f"@{event.x},{event.y}")
                line = prob_text.get(f"{idx} linestart", f"{idx} lineend")
                # Parse MM:SS.ss
                import re
                m = re.match(r'(\d+):(\d+\.\d+)', line)
                if m:
                    sec = int(m.group(1)) * 60 + float(m.group(2))
                    frame = int(sec * self.fps)
                    self._goto(frame)

            prob_text.bind('<Double-Button-1>', on_click)

            # Bottom bar
            bot = tk.Frame(win, bg=BG)
            bot.pack(fill='x', padx=16, pady=(0, 12))

            if report_path:
                tk.Label(bot, text=f"Report saved: {os.path.basename(report_path)}",
                         bg=BG, fg='#666', font=('Segoe UI', 9)).pack(side='left')

            tk.Button(bot, text="Close", bg='#333', fg='#eee', bd=0,
                      font=('Segoe UI', 10), command=win.destroy).pack(side='right')

        def _view_logs(self):
            """Open log viewer window showing current session log + past logs."""
            if self.engine and hasattr(self.engine, 'log'):
                log_dir = self.engine.log.log_dir
            else:
                try:
                    log_dir = os.path.join(os.path.dirname(os.path.abspath(__file__)), "logs")
                except NameError:
                    log_dir = os.path.join(os.getcwd(), "logs")
            os.makedirs(log_dir, exist_ok=True)

            win = tk.Toplevel(self.root)
            win.title("ClipAI Reframer — Logs")
            win.geometry("800x600")
            win.configure(bg='#1a1a1a')

            # Top bar with log file selector
            top = tk.Frame(win, bg='#1a1a1a')
            top.pack(fill='x', padx=10, pady=6)

            tk.Label(top, text="Log file:", bg='#1a1a1a', fg='#ccc',
                     font=('Segoe UI', 10)).pack(side='left')

            # List available log files
            log_files = sorted(Path(log_dir).glob("*.log"), reverse=True)
            log_names = [f.name for f in log_files]

            if not log_names:
                log_names = ["(no logs yet)"]

            self._log_var = tk.StringVar(value=log_names[0] if log_names else "")
            dropdown = ttk.Combobox(top, textvariable=self._log_var,
                                     values=log_names, state='readonly', width=40)
            dropdown.pack(side='left', padx=8)

            tk.Button(top, text="Refresh", bg='#333', fg='#eee', bd=0,
                      font=('Segoe UI', 9),
                      command=lambda: self._refresh_log(text_widget, log_dir)
                      ).pack(side='left', padx=4)

            tk.Button(top, text="Open Folder", bg='#333', fg='#eee', bd=0,
                      font=('Segoe UI', 9),
                      command=lambda: self._open_folder(log_dir)
                      ).pack(side='left', padx=4)

            # Current session info
            if self.engine and hasattr(self.engine, 'log'):
                tk.Label(top, text=f"Current: {self.engine.log.session_id}",
                         bg='#1a1a1a', fg='#d85a30',
                         font=('Segoe UI', 9)).pack(side='right')

            # Log content
            text_frame = tk.Frame(win, bg='#111')
            text_frame.pack(fill='both', expand=True, padx=10, pady=(0, 10))

            scrollbar = tk.Scrollbar(text_frame)
            scrollbar.pack(side='right', fill='y')

            text_widget = tk.Text(text_frame, bg='#111', fg='#ccc',
                                   font=('Consolas', 10), wrap='word',
                                   insertbackground='#ccc',
                                   yscrollcommand=scrollbar.set,
                                   state='normal')
            text_widget.pack(fill='both', expand=True)
            scrollbar.configure(command=text_widget.yview)

            # Color tags
            text_widget.tag_configure('INFO', foreground='#aaa')
            text_widget.tag_configure('DEBUG', foreground='#666')
            text_widget.tag_configure('ERROR', foreground='#e55')
            text_widget.tag_configure('stage', foreground='#d85a30')
            text_widget.tag_configure('timer', foreground='#1D9E75')

            # Load selected log
            def load_log(*args):
                name = self._log_var.get()
                path = os.path.join(log_dir, name)
                text_widget.configure(state='normal')
                text_widget.delete('1.0', 'end')
                if os.path.exists(path):
                    with open(path, 'r', encoding='utf-8', errors='replace') as f:
                        for line in f:
                            tag = 'INFO'
                            if '[DEBUG]' in line:
                                tag = 'DEBUG'
                            elif '[ERROR]' in line:
                                tag = 'ERROR'
                            elif 'Timer [' in line:
                                tag = 'timer'
                            elif any(s in line for s in ['[PERCEIVE]', '[CLASSIFY]',
                                      '[DECIDE]', '[RENDER]', '[ENGINE]', '[SMOOTH]']):
                                tag = 'stage'
                            text_widget.insert('end', line, tag)
                else:
                    text_widget.insert('end', f"No log file found: {path}\n")
                text_widget.configure(state='disabled')
                text_widget.see('end')

            dropdown.bind('<<ComboboxSelected>>', load_log)
            # Load first log
            if log_names and log_names[0] != "(no logs yet)":
                load_log()

        def _refresh_log(self, text_widget, log_dir):
            """Reload the currently selected log file."""
            name = self._log_var.get()
            path = os.path.join(log_dir, name)
            text_widget.configure(state='normal')
            text_widget.delete('1.0', 'end')
            if os.path.exists(path):
                with open(path, 'r', encoding='utf-8', errors='replace') as f:
                    text_widget.insert('end', f.read())
            text_widget.configure(state='disabled')
            text_widget.see('end')

        def _open_folder(self, path):
            """Open folder in system file manager."""
            if sys.platform == 'win32':
                os.startfile(path)
            elif sys.platform == 'darwin':
                subprocess.Popen(['open', path])
            else:
                subprocess.Popen(['xdg-open', path])

    print("  Creating window...")
    root = tk.Tk()

    # Ensure the window appears on top and is focused
    root.lift()
    root.attributes('-topmost', True)
    root.after(500, lambda: root.attributes('-topmost', False))
    root.focus_force()

    print("  Building UI...")
    try:
        app = App(root)
    except Exception as e:
        import traceback
        traceback.print_exc()
        messagebox.showerror("Startup Error",
            f"Failed to build the GUI:\n\n{e}\n\nCheck the console for details.")
        root.destroy()
        return

    def on_close():
        """Clean shutdown — release video capture and audio before destroying."""
        try:
            app._stop_audio()
            if app.cap:
                app.playing = False
                app.cap.release()
        except Exception:
            pass
        root.destroy()

    root.protocol("WM_DELETE_WINDOW", on_close)

    print("  GUI ready.")
    try:
        root.mainloop()
    except KeyboardInterrupt:
        on_close()
    except Exception as e:
        import traceback
        traceback.print_exc()
        try:
            messagebox.showerror("Error", f"Unexpected error:\n{e}")
        except Exception:
            pass
        on_close()


# ═══════════════════════════════════════════════════════════════════════════
#  CLI ENTRY POINT
# ═══════════════════════════════════════════════════════════════════════════

def main():
    parser = argparse.ArgumentParser(description="ClipAI Reframer — 16:9 → 9:16")
    parser.add_argument('input', nargs='?', help='Input video path')
    parser.add_argument('-o', '--output', help='Output 9:16 video path')
    parser.add_argument('--plan', help='Save/load RenderPlan JSON')
    parser.add_argument('--gui', action='store_true', help='Launch GUI')
    parser.add_argument('--sample-fps', type=float, default=3.0,
                        help='Analysis sample rate (default 3.0; raise to 5 for fast cuts)')
    parser.add_argument('--aspect', default='9:16',
                        help='Target aspect ratio: 9:16, 1:1, 4:5, 4:3, 3:4 (default 9:16)')
    parser.add_argument('--evaluate', nargs='?', const='auto', default=None,
                        help='Evaluate reframe quality. Optionally specify report path.')
    args = parser.parse_args()

    if args.gui:
        run_gui(args.input)
        return

    if not args.input:
        parser.print_help()
        return

    engine = ReframeEngine(args.input, args.sample_fps, aspect_ratio=args.aspect)

    if args.plan and os.path.exists(args.plan):
        print(f"Loading plan: {args.plan}")
        engine.load_plan(args.plan)
    else:
        print("Analyzing video...")
        engine.analyze(on_progress=lambda p: print(f"\r  {int(p*100):3d}%", end='', flush=True))
        print()
        plan = engine.plan
        print(f"  Keyframes: {len(plan.keyframes)}")
        print(f"  Scenes: {len(plan.scenes)}")
        for s in plan.strategy_log:
            t0, t1 = s['time_range']
            print(f"    {t0/1000:.1f}s–{t1/1000:.1f}s  {s['strategy']}")

        if args.plan:
            engine.plan.save(args.plan)
            print(f"  Plan saved: {args.plan}")

    if args.output:
        print(f"Exporting: {args.output}")
        def cli_export_progress(progress, elapsed, remaining, enc_fps):
            pct = int(progress * 100)
            print(f"\r  {pct:3d}% | {elapsed:.1f}s elapsed, ~{remaining:.1f}s remaining | {enc_fps:.0f} fps  ", end='', flush=True)
        ok = engine.export(args.output, on_progress=cli_export_progress)
        print()
        print("Done!" if ok else "FAILED")
    elif not args.plan and not args.evaluate:
        print("No output specified. Use -o output.mp4 to export, or --plan plan.json to save.")

    # Evaluate if requested
    if args.evaluate and engine.plan and engine.perception:
        print("\nEvaluating reframe quality...")
        report = engine.evaluate()
        print()
        print(report.summary())
        # Save report
        report_path = args.evaluate if args.evaluate != 'auto' else None
        if report_path:
            report.to_json(report_path)
            print(f"\nReport saved: {report_path}")
        else:
            # Auto-save next to the output or plan
            base = args.output or args.plan or args.input
            rpath = os.path.splitext(base)[0] + '_grade.json'
            report.to_json(rpath)
            print(f"\nReport saved: {rpath}")


if __name__ == '__main__':
    try:
        main()
    except Exception as e:
        import traceback
        print("\n" + "="*60)
        print("FATAL ERROR:")
        print("="*60)
        traceback.print_exc()
        print("="*60)
        print("\nPress Enter to exit...")
        try:
            input()
        except EOFError:
            pass
