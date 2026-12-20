"""
Project GlyphMotion v5.0.0 — GUI Backend Object Tracker
Self-contained tracking engine (no project-local imports, no sidecar JSON files).

Engine versions:
  --engine v5.0 / --v5_profile flagship  (default) BoT-SORT + Shared GMC + v5.0 surgical suite + 2-Pass 4K Stitcher
  --v5_profile fast                      ByteTrack + v5.0 surgical suite + 2-Pass Stitcher
  --v5_profile online                    0-delay 1-pass BoT-SORT + v5.0 surgical suite
  --engine v4.5 / --legacy_v45           Batch-8 FP16 + TrackTrack-Fast + ROI HFDR + NVENC
  --engine v4.0 / --legacy_v40           Serial Batch-1 FP32 + BoT-SORT GMC + HFDR
"""

from __future__ import annotations

import os
import sys

# Ensure ~/.local/lib (and optional sibling ffmpeg_local/lib) are discoverable by ffmpeg/ffprobe
if sys.platform != "win32":
    _extra_lib_dirs = [
        os.path.expanduser("~/.local/lib"),
        os.path.join(os.path.dirname(os.path.abspath(__file__)), "ffmpeg_local", "lib"),
    ]
    _cur_ld = [p for p in os.environ.get("LD_LIBRARY_PATH", "").split(os.pathsep) if p]
    _added_ld = False
    for _d in _extra_lib_dirs:
        if os.path.isdir(_d) and _d not in _cur_ld:
            _cur_ld.insert(0, _d)
            _added_ld = True
    if _added_ld:
        os.environ["LD_LIBRARY_PATH"] = os.pathsep.join(_cur_ld)

import contextlib
import inspect
import math
import pathlib
import queue
import re
import subprocess
import tempfile
import threading
import time
from collections import deque
from dataclasses import dataclass, replace
from typing import Any, Dict, Iterable, List, Optional, Tuple

# Lazy-loaded heavy modules (imported on first run so the GUI launches immediately)
cv2: Any = None
YOLO: Any = None
torch: Any = None
np: Any = None
tv_ops: Any = None
linear_sum_assignment: Any = None
csr_matrix: Any = None
_csgraph: Any = None
_dist: Any = None
scipy_cdist: Any = None

POT_AVAILABLE = False
pot_lib: Any = None

psutil: Any = None
PSUTIL_AVAILABLE = False

pynvml: Any = None
_PYNVML_HANDLE: Any = None
PYNVML_AVAILABLE = False


_RUNTIME_IMPORTS_LOCK = threading.Lock()
_RUNTIME_IMPORTS_DONE = False
# Prevent ffmpeg, ffprobe, and nvidia-smi calls from flashing console windows on Windows
_SUBPROC_FLAGS = subprocess.CREATE_NO_WINDOW if sys.platform == "win32" else 0


# Load optional psutil and pynvml bindings without pulling in PyTorch or OpenCV
def _init_lightweight_telemetry() -> None:
    global psutil, PSUTIL_AVAILABLE, pynvml, _PYNVML_HANDLE, PYNVML_AVAILABLE
    if not PSUTIL_AVAILABLE:
        try:
            import psutil as _psutil
            psutil = _psutil
            PSUTIL_AVAILABLE = True
        except ImportError:
            PSUTIL_AVAILABLE = False
    if not PYNVML_AVAILABLE:
        try:
            import pynvml as _pynvml
            _pynvml.nvmlInit()
            pynvml = _pynvml
            _PYNVML_HANDLE = pynvml.nvmlDeviceGetHandleByIndex(0)
            PYNVML_AVAILABLE = True
        except Exception:
            pynvml = None
            _PYNVML_HANDLE = None
            PYNVML_AVAILABLE = False


def _ensure_runtime_imports(silent: bool = False) -> None:
    """Load heavy AI/CV/scientific dependencies once on demand."""
    global _RUNTIME_IMPORTS_DONE
    global cv2, YOLO, torch, np, tv_ops
    global linear_sum_assignment, csr_matrix, _csgraph, _dist, scipy_cdist
    global pot_lib, POT_AVAILABLE

    if _RUNTIME_IMPORTS_DONE:
        return
    with _RUNTIME_IMPORTS_LOCK:
        if _RUNTIME_IMPORTS_DONE:
            return
        _init_lightweight_telemetry()


        import numpy as _np
        import cv2 as _cv2
        import torch as _torch
        import torchvision.ops as _tv_ops
        from scipy.optimize import linear_sum_assignment as _lsa
        from scipy.sparse import csr_matrix as _csr
        import scipy.sparse.csgraph as _sc_csgraph
        import scipy.spatial.distance as _sc_dist
        from scipy.spatial.distance import cdist as _cdist
        from ultralytics import YOLO as _yolo

        np = _np
        cv2 = _cv2
        torch = _torch
        tv_ops = _tv_ops
        linear_sum_assignment = _lsa
        csr_matrix = _csr
        _csgraph = _sc_csgraph
        _dist = _sc_dist
        scipy_cdist = _cdist
        YOLO = _yolo

        # Shadow-safe Python Optimal Transport (POT) import (root `ot.py` shadows package name `ot`)
        try:
            _pkg_root = os.path.normcase(os.path.dirname(os.path.abspath(__file__)))
            _orig_path = list(sys.path)
            sys.path = [
                p for p in sys.path
                if os.path.normcase(os.path.abspath(p or ".")) != _pkg_root and p not in ("", ".")
            ]
            _cached_ot = sys.modules.pop("ot", None)
            try:
                import ot as _pot_mod  # type: ignore[import]
                pot_lib = _pot_mod
                POT_AVAILABLE = hasattr(pot_lib, "gromov")
            finally:
                sys.path = _orig_path
                if _cached_ot is not None:
                    sys.modules["ot"] = _cached_ot
        except Exception:
            POT_AVAILABLE = False
            pot_lib = None

        try:
            from ultralytics.utils import LOGGER as _ultra_logger

            class _IgnoreGmcNoiseFilter:
                def filter(self, record) -> bool:
                    try:
                        msg = str(record.getMessage())
                    except Exception:
                        msg = str(getattr(record, "msg", ""))
                    if "not enough matching points" in msg or "findTransformECC failed" in msg:
                        return False
                    return True

            if not any(type(f).__name__ == "_IgnoreGmcNoiseFilter" for f in getattr(_ultra_logger, "filters", [])):
                _ultra_logger.addFilter(_IgnoreGmcNoiseFilter())
        except Exception:
            pass

        if not silent and not PSUTIL_AVAILABLE:
            print("⚠️ [WARNING] psutil library not found. RAM usage limiting and CPU/Memory utilization display will not be available.")

        _RUNTIME_IMPORTS_DONE = True


FFMPEG_AVAILABLE = False

def get_video_rotation(video_path: str) -> int:
    try:
        command = [
            "ffprobe",
            "-v", "error",
            "-select_streams", "v:0",
            "-show_entries", "stream_tags=rotate",
            "-of", "default=nokey=1:noprint_wrappers=1",
            video_path
        ]
        result = subprocess.run(command, stdin=subprocess.DEVNULL, capture_output=True, text=True, check=True, timeout=10, creationflags=_SUBPROC_FLAGS)
        rotation_str = result.stdout.strip()
        if rotation_str and rotation_str.isdigit():
            rotation_angle = int(rotation_str)
            if rotation_angle in [0, 90, 180, 270]:
                print(f"[INFO] Detected video rotation: {rotation_angle} degrees.")
                return rotation_angle
        print("[INFO] No rotation metadata found or invalid rotation value, assuming 0 degrees.")
        return 0
    except subprocess.CalledProcessError as e:
        print(f"⚠️ [WARNING] ffprobe failed to get rotation for '{video_path}': {e.stderr.strip()}")
        return 0
    except FileNotFoundError:
        print("⚠️ [WARNING] ffprobe command not found. Cannot determine video rotation.")
        return 0
    except subprocess.TimeoutExpired:
        print(f"⚠️ [WARNING] ffprobe timed out while getting rotation for '{video_path}'.")
        return 0
    except Exception as e:
        print(f"⚠️ [WARNING] An unexpected error occurred while getting video rotation: {e}")
        return 0


# Disable OpenCV's automatic rotation so portrait videos are rotated explicitly once
def open_video_capture(video_path: str):
    import cv2 as _cv2
    cap = _cv2.VideoCapture(video_path)
    try:
        cap.set(_cv2.CAP_PROP_ORIENTATION_AUTO, 0)
    except Exception:
        pass
    return cap


# Read rotation metadata from OpenCV first, falling back to ffprobe when unavailable
def resolve_video_rotation(cap, video_path: str) -> int:
    import cv2 as _cv2
    try:
        meta_rot = int(round(float(cap.get(_cv2.CAP_PROP_ORIENTATION_META)))) % 360
        if meta_rot in (90, 180, 270):
            return meta_rot
    except Exception:
        pass
    return get_video_rotation(video_path)


def apply_frame_rotation(frame, rotation_angle: int):
    if frame is None or rotation_angle not in (90, 180, 270):
        return frame
    import cv2 as _cv2
    if rotation_angle == 90:
        return _cv2.rotate(frame, _cv2.ROTATE_90_CLOCKWISE)
    if rotation_angle == 270:
        return _cv2.rotate(frame, _cv2.ROTATE_90_COUNTERCLOCKWISE)
    return _cv2.rotate(frame, _cv2.ROTATE_180)


# --- Engine Versioning & Tagging ---
GLYPHMOTION_VERSION = "5.0.0"


def detect_engine_version_tag(v5_profile: Optional[str] = None, v5_enabled: Optional[bool] = None) -> str:
    if v5_profile is not None:
        text = str(v5_profile).strip().lower()
        if text in ("legacy_v40", "v4.0", "4.0"):
            return "v4.0"
        if text in ("legacy_v45", "v4.5", "4.5"):
            return "v4.5"
        return "v5.0"
    return "v5.0" if (v5_enabled is None or bool(v5_enabled)) else "v4.5"

# --- P3+HSV Appearance & Witness Gossip ---
class P3Appearance:
    """Zero-extra-NN YOLOv8 P3 RoI-Align + HSV appearance extractor."""

    def __init__(self, model):
        self.enabled = False
        self.stride = 8
        self.features = None
        self.hook = None

        inner_model = getattr(model, "model", None)
        layers = getattr(inner_model, "model", None) if inner_model is not None else None
        if layers is None or not hasattr(layers, "__getitem__"):
            return
        try:
            head = layers[-1]
            stride_attr = getattr(head, "stride", None)
            if stride_attr is None or not hasattr(head, "register_forward_pre_hook"):
                return
            self.stride = int(stride_attr[0])
        except Exception:
            return
        self.hook = head.register_forward_pre_hook(self._capture)
        self.enabled = True

    def _capture(self, module, inputs):
        self.features = inputs[0][0].detach()

    def embeddings(self, image_index: int, boxes, frame: np.ndarray) -> Optional[np.ndarray]:
        if not self.enabled or self.features is None or boxes is None:
            return None
        return _extract_gpu_cnn_hsv_embeddings(self.features[image_index:image_index + 1], boxes, frame, self.stride)

    def close(self) -> None:
        if self.hook is not None:
            try:
                self.hook.remove()
            except Exception:
                pass
            self.hook = None
        self.features = None
        self.enabled = False


def _compute_hsv_16bin(xyxy_cpu: np.ndarray, frame_bgr: np.ndarray) -> np.ndarray:
    n = len(xyxy_cpu)
    oh, ow = frame_bgr.shape[:2]
    hsv_parts = np.zeros((n, 16), dtype=np.float32)
    for i in range(n):
        x1 = max(0, int(xyxy_cpu[i, 0]))
        y1 = max(0, int(xyxy_cpu[i, 1]))
        x2 = min(ow, int(xyxy_cpu[i, 2]))
        y2 = min(oh, int(xyxy_cpu[i, 3]))
        if (x2 - x1) > 4 and (y2 - y1) > 4:
            crop = cv2.resize(frame_bgr[y1:y2, x1:x2], (32, 32), interpolation=cv2.INTER_LINEAR)
            hsv = cv2.cvtColor(crop, cv2.COLOR_BGR2HSV)
            h_hist = cv2.calcHist([hsv], [0], None, [12], [0, 180]).flatten()
            s_hist = cv2.calcHist([hsv], [1], None, [4], [0, 256]).flatten()
            vec = np.concatenate([h_hist, s_hist]).astype(np.float32)
            v_norm = float(np.linalg.norm(vec))
            if v_norm > 1e-6:
                hsv_parts[i] = vec / v_norm
    return hsv_parts


def _letterbox_rois(
    xyxy_tensor: torch.Tensor,
    oh: int,
    ow: int,
    fh: int,
    fw: int,
    stride: int,
) -> torch.Tensor:
    n = len(xyxy_tensor)
    ih, iw = fh * stride, fw * stride
    gain = min(iw / ow, ih / oh)
    left = (iw - round(ow * gain)) // 2
    top = (ih - round(oh * gain)) // 2
    boxes_scaled = xyxy_tensor.float().clone() * gain
    boxes_scaled[:, [0, 2]] += left
    boxes_scaled[:, [1, 3]] += top
    boxes_scaled /= float(stride)
    batch_col = torch.zeros((n, 1), device=boxes_scaled.device, dtype=torch.float32)
    return torch.cat([batch_col, boxes_scaled], dim=1)


def _extract_gpu_cnn_hsv_embeddings(
    p3_feat: torch.Tensor,
    xyxy_tensor: torch.Tensor,
    frame_bgr: np.ndarray,
    stride: int,
) -> np.ndarray:
    n = len(xyxy_tensor)
    if n == 0:
        return np.empty((0, 4 * p3_feat.shape[1] + 16), dtype=np.float32)

    oh, ow = frame_bgr.shape[:2]
    rois = _letterbox_rois(xyxy_tensor, oh, ow, p3_feat.shape[2], p3_feat.shape[3], stride)

    pooled = tv_ops.roi_align(p3_feat.float(), rois, output_size=(2, 2), aligned=True).flatten(1)
    pooled_np = torch.nn.functional.normalize(pooled, dim=1).cpu().numpy().astype(np.float32)

    xyxy_cpu = xyxy_tensor.cpu().numpy()
    hsv_parts = _compute_hsv_16bin(xyxy_cpu, frame_bgr)

    combined = np.concatenate([pooled_np * 0.75, hsv_parts * 0.25], axis=1)
    norms = np.maximum(np.linalg.norm(combined, axis=1, keepdims=True), 1e-6)
    return (combined / norms).astype(np.float32)


SEMANTIC_REID_CUT_WINDOW = 4
SEMANTIC_REID_GALLERY_SHOTS = 3
SEMANTIC_REID_HIST_DIFF_THRESHOLD = 0.45
SEMANTIC_REID_HIST_CORR_THRESHOLD = 0.30
SEMANTIC_REID_GATE_TAU = 0.22
SEMANTIC_REID_EMA_WINDOW = 30
SEMANTIC_REID_MIN_CONF = 0.40
SEMANTIC_REID_LOST_MAX_FRAMES = 8
SEMANTIC_REID_VISUAL_UPDATE_INTERVAL = 3
SEMANTIC_REID_EGO_INTERVAL = 1
SEMANTIC_REID_MAX_AGE = 45
SEMANTIC_REID_MIN_CROP = (16, 32)
SEMANTIC_REID_PATCH_GRID = (4, 6)
SEMANTIC_REID_DCT_SIZE = 8


def _safe_normalize(vec: Optional[np.ndarray]) -> Optional[np.ndarray]:
    if vec is None:
        return None
    norm = float(np.linalg.norm(vec))
    if norm < 1e-6:
        return vec
    return vec / norm


def _cosine_similarity(a: Optional[np.ndarray], b: Optional[np.ndarray]) -> float:
    if a is None or b is None:
        return 0.0
    denom = float(np.linalg.norm(a)) * float(np.linalg.norm(b))
    if denom < 1e-6:
        return 0.0
    return float(np.dot(a, b) / denom)


def _extract_crop_hsv_hist(
    frame: Optional[np.ndarray],
    bbox: Tuple[float, float, float, float],
    scale_x: float = 1.0,
    scale_y: float = 1.0,
) -> Optional[np.ndarray]:
    if frame is None:
        return None
    try:
        fh, fw = frame.shape[:2]
        bx1 = max(0, int(bbox[0] * scale_x))
        by1 = max(0, int(bbox[1] * scale_y))
        bx2 = min(fw, int(bbox[2] * scale_x))
        by2 = min(fh, int(bbox[3] * scale_y))
        bw = bx2 - bx1
        bh = by2 - by1
        if bw <= 4 or bh <= 4:
            return None
        if bw >= 16 and bh >= 16:
            mx = int(bw * 0.12)
            my = int(bh * 0.12)
            bx1 += mx
            bx2 -= mx
            by1 += my
            by2 -= my
        crop = frame[by1:by2, bx1:bx2]
        if crop.size == 0:
            return None
        if crop.shape[0] > 48 or crop.shape[1] > 48:
            crop = cv2.resize(crop, (48, 48), interpolation=cv2.INTER_LINEAR)
        hsv_crop = cv2.cvtColor(crop, cv2.COLOR_BGR2HSV)
        hist = cv2.calcHist([hsv_crop], [0, 1, 2], None, [12, 4, 4], [0, 180, 0, 256, 0, 256])
        cv2.normalize(hist, hist)
        return hist.flatten().astype(np.float32)
    except Exception:
        return None


def _bbox_iou_xyxy(a: Tuple[float, float, float, float], b: Tuple[float, float, float, float]) -> float:
    ix1 = max(a[0], b[0])
    iy1 = max(a[1], b[1])
    ix2 = min(a[2], b[2])
    iy2 = min(a[3], b[3])
    inter = max(0.0, ix2 - ix1) * max(0.0, iy2 - iy1)
    if inter <= 0.0:
        return 0.0
    area_a = max(1e-6, (a[2] - a[0]) * (a[3] - a[1]))
    area_b = max(1e-6, (b[2] - b[0]) * (b[3] - b[1]))
    return float(inter / (area_a + area_b - inter + 1e-6))


def _extract_crop(frame: np.ndarray, x1: float, y1: float, x2: float, y2: float, pad: int = 2) -> Optional[np.ndarray]:
    if not isinstance(frame, np.ndarray):
        frame = np.asarray(frame)
    h, w = frame.shape[:2]
    x1_i = max(0, int(x1) - pad)
    y1_i = max(0, int(y1) - pad)
    x2_i = min(w, int(x2) + pad)
    y2_i = min(h, int(y2) + pad)
    if x2_i <= x1_i or y2_i <= y1_i:
        return None
    return frame[y1_i:y2_i, x1_i:x2_i]


def _compute_hf_signature(crop: np.ndarray) -> Optional[np.ndarray]:
    if crop is None:
        return None
    if crop.shape[0] < SEMANTIC_REID_MIN_CROP[1] or crop.shape[1] < SEMANTIC_REID_MIN_CROP[0]:
        return None
    gray = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY)
    resized = cv2.resize(gray, (64, 96), interpolation=cv2.INTER_AREA)
    dct = cv2.dct(np.float32(resized) / 255.0)
    block = dct[:SEMANTIC_REID_DCT_SIZE, :SEMANTIC_REID_DCT_SIZE].flatten()
    return _safe_normalize(block)


def _compute_topology_signature(crop: np.ndarray) -> Optional[np.ndarray]:
    if crop is None:
        return None
    if crop.shape[0] < SEMANTIC_REID_MIN_CROP[1] or crop.shape[1] < SEMANTIC_REID_MIN_CROP[0]:
        return None
    grid_w, grid_h = SEMANTIC_REID_PATCH_GRID
    target_w = grid_w * 8
    target_h = grid_h * 8
    hsv = cv2.cvtColor(crop, cv2.COLOR_BGR2HSV)
    resized = cv2.resize(hsv, (target_w, target_h), interpolation=cv2.INTER_AREA)
    patch_w = target_w // grid_w
    patch_h = target_h // grid_h
    features = []
    for gy in range(grid_h):
        for gx in range(grid_w):
            patch = resized[gy * patch_h:(gy + 1) * patch_h, gx * patch_w:(gx + 1) * patch_w]
            mean = patch.mean(axis=(0, 1)) / 255.0
            features.extend(mean.tolist())
    return _safe_normalize(np.array(features, dtype=np.float32))


def _build_visual_signature(crop: np.ndarray) -> Optional[np.ndarray]:
    hf = _compute_hf_signature(crop)
    topo = _compute_topology_signature(crop)
    if hf is None and topo is None:
        return None
    if hf is None:
        return topo
    if topo is None:
        return hf
    return _safe_normalize(np.concatenate([hf, topo]))


class WitnessRecord:
    __slots__ = (
        "class_name",
        "emb",
        "hsv_hist",
        "rel_height_ratio",
        "hop",
        "trust",
        "direct_frames",
        "last_frame",
    )

    def __init__(
        self,
        class_name: str,
        emb: Optional[np.ndarray],
        hsv_hist: Optional[np.ndarray],
        rel_height_ratio: float,
        hop: int,
        trust: float,
        last_frame: int,
        direct_frames: int = 0,
    ):
        self.class_name = class_name
        self.emb = emb.copy() if emb is not None else None
        self.hsv_hist = hsv_hist.copy() if hsv_hist is not None else None
        self.rel_height_ratio = float(max(0.05, min(20.0, rel_height_ratio)))
        self.hop = int(hop)
        self.trust = float(max(0.0, min(1.0, trust)))
        self.direct_frames = int(direct_frames)
        self.last_frame = int(last_frame)


class WitnessGossipGraph:
    """Bounded multi-hop relational witness graph for occlusion and cut recovery."""

    def __init__(
        self,
        max_hops: int = 2,
        hop_decay: float = 0.65,
        radius: float = 450.0,
        max_witnesses_per_track: int = 12,
        max_age: int = 150,
        occlusion_freeze_iou: float = 0.25,
    ):
        self.max_hops = max(1, int(max_hops))
        self.hop_decay = max(0.05, min(1.0, float(hop_decay)))
        self.radius = max(1.0, float(radius))
        self.max_witnesses_per_track = max(2, int(max_witnesses_per_track))
        self.max_age = max(10, int(max_age))
        self.occlusion_freeze_iou = max(0.0, float(occlusion_freeze_iou))

        self.memory: Dict[int, Dict[int, WitnessRecord]] = {}
        self.cannot_link: Dict[int, set] = {}
        self.coexist_counts: Dict[Tuple[int, int], int] = {}

        self.multi_agree_accepts = 0
        self.bidirectional_qubo_hits = 0

    @staticmethod
    def _det_height(det: Dict[str, object]) -> float:
        h = det.get("height")
        if h is not None:
            return max(1.0, float(h))
        bbox = det.get("bbox")
        if bbox is not None and len(bbox) >= 4:
            return max(1.0, float(bbox[3]) - float(bbox[1]))
        return 1.0

    def _appearance_similarity(
        self,
        det_emb: Optional[np.ndarray],
        rec_emb: Optional[np.ndarray],
        det_hsv: Optional[np.ndarray],
        rec_hsv: Optional[np.ndarray],
    ) -> float:
        hsv_sim: Optional[float] = None
        if det_hsv is not None and rec_hsv is not None and det_hsv.shape == rec_hsv.shape:
            try:
                bhatt = float(cv2.compareHist(
                    det_hsv.astype(np.float32).reshape(-1, 1),
                    rec_hsv.astype(np.float32).reshape(-1, 1),
                    cv2.HISTCMP_BHATTACHARYYA,
                ))
                hsv_sim = max(0.0, min(1.0, 1.0 - bhatt))
            except Exception:
                hsv_sim = None

        if det_emb is not None and rec_emb is not None and det_emb.shape == rec_emb.shape:
            raw_cos = _cosine_similarity(det_emb, rec_emb)
            if raw_cos < 0.68:
                return 0.0
            cal_p3 = max(0.0, min(1.0, (raw_cos - 0.65) / 0.35))
            if hsv_sim is not None:
                return max(0.0, min(1.0, 0.80 * cal_p3 + 0.20 * hsv_sim))
            return cal_p3

        if hsv_sim is not None:
            if hsv_sim < 0.60:
                return 0.0
            return max(0.0, min(1.0, (hsv_sim - 0.55) / 0.45))
        return 0.0

    @staticmethod
    def _scale_similarity(obs_ratio: float, expected_ratio: float) -> float:
        log_err = abs(math.log(max(0.05, obs_ratio) / max(0.05, expected_ratio)))
        return float(math.exp(-log_err / 0.45))

    def _prune_owner(self, owner_gid: int, frame_idx: int) -> None:
        mem = self.memory.get(owner_gid)
        if not mem:
            return
        stale = [k for k, rec in mem.items() if (frame_idx - rec.last_frame) > self.max_age]
        for k in stale:
            mem.pop(k, None)
        if len(mem) > self.max_witnesses_per_track:
            keep = sorted(mem.items(), key=lambda kv: (kv[1].trust, kv[1].last_frame), reverse=True)[: self.max_witnesses_per_track]
            self.memory[owner_gid] = dict(keep)

    def observe_frame(
        self,
        active_obs: List[Dict[str, object]],
        frame_idx: int,
        radius: Optional[float] = None,
    ) -> None:
        eff_radius = self.radius if radius is None else max(1.0, float(radius))
        n = len(active_obs)
        if n < 2:
            return

        # Symmetric cannot-link after >= 2 frames of co-existence (guards against 1-frame FP duplicates)
        gids = [int(obs["gid"]) for obs in active_obs]
        all_gids = set(gids)
        unique_gids = sorted(all_gids)
        ug_len = len(unique_gids)
        for ia in range(ug_len):
            ga = unique_gids[ia]
            cl_a = self.cannot_link.setdefault(ga, set())
            for ib in range(ia + 1, ug_len):
                gb = unique_gids[ib]
                if gb in cl_a:
                    continue
                pair_k = (ga, gb)
                cnt = self.coexist_counts.get(pair_k, 0) + 1
                self.coexist_counts[pair_k] = cnt
                if cnt >= 2:
                    cl_a.add(gb)
                    self.cannot_link.setdefault(gb, set()).add(ga)

        pts = np.array([[float(obs["center"][0]), float(obs["center"][1])] for obs in active_obs], dtype=np.float64)
        dists = scipy_cdist(pts, pts)
        heights = [self._det_height(obs) for obs in active_obs]
        max_k = min(8, self.max_witnesses_per_track)
        allow_far = (n <= 6)

        selected_pairs: Dict[Tuple[int, int], float] = {}
        for i in range(n):
            order = np.argsort(dists[i])
            added = 0
            for j_np in order:
                j = int(j_np)
                if j == i or gids[i] == gids[j]:
                    continue
                d = float(dists[i, j])
                if d > eff_radius and not allow_far:
                    break
                key = (i, j) if i < j else (j, i)
                if key not in selected_pairs:
                    selected_pairs[key] = d
                added += 1
                if added >= max_k:
                    break

        direct_pairs: List[Tuple[int, int, float]] = []
        for (i, j), dist in selected_pairs.items():
            obs_u, obs_v = active_obs[i], active_obs[j]
            gid_u, gid_v = gids[i], gids[j]
            hu, hv = heights[i], heights[j]
            prox_factor = 1.0 if dist <= eff_radius else 0.65

            for (owner_id, owner_h, target_obs, target_id, target_h) in (
                (gid_u, hu, obs_v, gid_v, hv),
                (gid_v, hv, obs_u, gid_u, hu),
            ):
                owner_mem = self.memory.setdefault(owner_id, {})
                ratio = max(0.05, min(20.0, target_h / max(1.0, owner_h)))
                t_emb = target_obs.get("emb")
                if t_emb is None:
                    t_emb = target_obs.get("p3")
                t_hsv = target_obs.get("hsv_hist")
                t_cls = str(target_obs.get("class_name", ""))

                rec = owner_mem.get(target_id)
                if rec is None or rec.hop > 1:
                    direct_f = 1
                    trust_val = prox_factor * (0.40 + 0.60 * (1.0 - math.exp(-direct_f / 3.0)))
                    owner_mem[target_id] = WitnessRecord(
                        class_name=t_cls,
                        emb=t_emb,
                        hsv_hist=t_hsv,
                        rel_height_ratio=ratio,
                        hop=1,
                        trust=trust_val,
                        last_frame=frame_idx,
                        direct_frames=direct_f,
                    )
                else:
                    rec.direct_frames += 1
                    rec.hop = 1
                    rec.last_frame = frame_idx
                    if t_cls:
                        rec.class_name = t_cls
                    rec.rel_height_ratio = 0.75 * rec.rel_height_ratio + 0.25 * ratio
                    target_occluded = (
                        self.occlusion_freeze_iou > 0.0
                        and float(target_obs.get("max_other_iou", 0.0)) >= self.occlusion_freeze_iou
                    )
                    if t_emb is not None and (not target_occluded or rec.emb is None):
                        if rec.emb is not None and rec.emb.shape == t_emb.shape:
                            rec.emb = _safe_normalize(0.80 * rec.emb + 0.20 * t_emb)
                        else:
                            rec.emb = t_emb.copy()
                    if t_hsv is not None and (not target_occluded or rec.hsv_hist is None):
                        if rec.hsv_hist is not None and rec.hsv_hist.shape == t_hsv.shape:
                            blended = 0.80 * rec.hsv_hist + 0.20 * t_hsv
                            bn = float(np.linalg.norm(blended))
                            rec.hsv_hist = (blended / bn) if bn > 1e-8 else t_hsv.copy()
                        else:
                            rec.hsv_hist = t_hsv.copy()
                    base_trust = 0.40 + 0.60 * (1.0 - math.exp(-rec.direct_frames / 3.0))
                    rec.trust = max(rec.trust * 0.95, min(1.0, prox_factor * base_trust))

            direct_pairs.append((gid_u, gid_v, dist))

        if self.max_hops >= 2 and direct_pairs:
            min_direct_for_gossip = 2 if n > 10 else 1
            snapshots = {
                g: dict(self.memory.get(g, {}))
                for g in all_gids
            }
            for gid_u, gid_w, dist in direct_pairs:
                if dist > eff_radius and not allow_far:
                    continue
                for sender_id, receiver_id in ((gid_w, gid_u), (gid_u, gid_w)):
                    w_direct = self.memory.get(receiver_id, {}).get(sender_id)
                    if w_direct is None or w_direct.direct_frames < min_direct_for_gossip:
                        continue
                    sender_mem = snapshots.get(sender_id, {})
                    receiver_mem = self.memory.setdefault(receiver_id, {})
                    for target_id, w_rec in sender_mem.items():
                        if target_id == receiver_id or target_id == sender_id:
                            continue
                        if w_rec.hop >= self.max_hops:
                            continue
                        if (frame_idx - w_rec.last_frame) > self.max_age:
                            continue
                        new_hop = w_rec.hop + 1
                        new_trust = min(w_direct.trust, w_rec.trust) * self.hop_decay
                        if new_trust < 0.08:
                            continue
                        chained_ratio = max(0.05, min(20.0, w_direct.rel_height_ratio * w_rec.rel_height_ratio))
                        existing = receiver_mem.get(target_id)
                        if existing is None:
                            receiver_mem[target_id] = WitnessRecord(
                                class_name=w_rec.class_name,
                                emb=w_rec.emb,
                                hsv_hist=w_rec.hsv_hist,
                                rel_height_ratio=chained_ratio,
                                hop=new_hop,
                                trust=new_trust,
                                last_frame=max(w_rec.last_frame, frame_idx),
                                direct_frames=0,
                            )
                        elif existing.hop > 1:
                            if new_hop < existing.hop or new_trust > existing.trust + 1e-4 or w_rec.last_frame > existing.last_frame:
                                existing.hop = min(existing.hop, new_hop)
                                existing.trust = max(existing.trust, new_trust)
                                existing.rel_height_ratio = 0.5 * existing.rel_height_ratio + 0.5 * chained_ratio
                                if w_rec.emb is not None:
                                    existing.emb = w_rec.emb.copy()
                                if w_rec.hsv_hist is not None:
                                    existing.hsv_hist = w_rec.hsv_hist.copy()
                                existing.last_frame = max(existing.last_frame, w_rec.last_frame)

        for g in all_gids:
            self._prune_owner(g, frame_idx)

    def compute_consensus_vouch(
        self,
        det: Dict[str, object],
        active_witnesses: List[Dict[str, object]],
        candidate_gid: int,
        active_frame_gids: Optional[set] = None,
        prior_gid: Optional[int] = None,
    ) -> Tuple[float, int, int]:
        cand = int(candidate_gid)
        if active_frame_gids is not None and cand in active_frame_gids:
            return -1.0, 0, 0
        if prior_gid is not None and int(prior_gid) != cand:
            if cand in self.cannot_link.get(int(prior_gid), ()):
                return -1.0, 0, 0

        det_cls = str(det.get("class_name", ""))
        det_emb = det.get("emb")
        if det_emb is None:
            det_emb = det.get("p3")
        det_hsv = det.get("hsv_hist")
        det_h = self._det_height(det)

        prod_miss = 1.0
        num_agreeing = 0
        num_queried = 0

        for w in active_witnesses:
            w_gid = int(w["gid"])
            if w_gid == cand:
                continue
            rec = self.memory.get(w_gid, {}).get(cand)
            if rec is None:
                continue
            if det_cls and rec.class_name and det_cls != rec.class_name:
                continue

            num_queried += 1
            app_sim = self._appearance_similarity(det_emb, rec.emb, det_hsv, rec.hsv_hist)
            if app_sim <= 0.0:
                continue

            w_h = self._det_height(w)
            obs_ratio = det_h / max(1.0, w_h)
            scale_sim = self._scale_similarity(obs_ratio, rec.rel_height_ratio)
            if scale_sim < 0.50:
                continue
            s_wk = 0.75 * app_sim + 0.25 * scale_sim
            vote_w = max(0.0, min(0.95, rec.trust * s_wk))
            prod_miss *= (1.0 - vote_w)
            num_agreeing += 1

        if num_agreeing == 0:
            return 0.0, 0, num_queried
        p_consensus = max(0.0, min(1.0, 1.0 - prod_miss))
        return p_consensus, num_agreeing, num_queried

    def get_telemetry(self) -> Dict[str, int]:
        return {
            "witness_multi_agree_accepts": self.multi_agree_accepts,
            "witness_bidirectional_qubo_hits": self.bidirectional_qubo_hits,
        }


# Runtime-populated POT handle initialized inside _ensure_runtime_imports()

class SceneCutDetector:
    def __init__(self, hist_bins: int = 32, diff_threshold: float = 0.45, hist_corr_threshold: float = 0.30, min_gap: int = 10):
        self.hist_bins = hist_bins
        self.diff_threshold = diff_threshold
        self.hist_corr_threshold = hist_corr_threshold
        self.min_gap = min_gap
        self.prev_hist = None
        self.prev_gray = None
        self.prev_obj_count = None
        self.last_cut_frame = -10000

    def update(self, gray_small: np.ndarray, obj_count: int, frame_idx: int) -> bool:
        hist = cv2.calcHist([gray_small], [0], None, [self.hist_bins], [0, 256])
        hist = cv2.normalize(hist, hist).flatten()
        diff_ratio = float(np.mean(cv2.absdiff(gray_small, self.prev_gray))) / 255.0 if self.prev_gray is not None else 0.0
        hist_corr = float(cv2.compareHist(self.prev_hist, hist, cv2.HISTCMP_CORREL)) if self.prev_hist is not None else 1.0
        obj_drop = self.prev_obj_count is not None and self.prev_obj_count > 0 and obj_count == 0
        cut = (diff_ratio > self.diff_threshold and hist_corr < self.hist_corr_threshold) or (obj_drop and diff_ratio > 0.25)
        is_cut = bool(cut and (frame_idx - self.last_cut_frame) >= self.min_gap)
        if is_cut:
            self.last_cut_frame = frame_idx
        self.prev_gray = gray_small
        self.prev_hist = hist
        self.prev_obj_count = obj_count
        return is_cut


# --- Scene Transitions, GMC & Optical Flow ---
class TransitionClassifier:
    def __init__(self, history_size=15):
        self.delta_history = deque(maxlen=history_size)
        self.grid_history = deque(maxlen=history_size)
        self.prev_hist = None
        self.prev_grid = None

    def _extract_hist_and_grid(self, frame):
        small = cv2.resize(frame, (320, 180), interpolation=cv2.INTER_LINEAR) if (frame.shape[1] > 320 or frame.shape[0] > 180) else frame
        hsv = cv2.cvtColor(small, cv2.COLOR_BGR2HSV)
        hist = cv2.calcHist([hsv], [0, 1, 2], None, [8, 8, 8], [0, 180, 0, 256, 0, 256])
        cv2.normalize(hist, hist)
        grid = cv2.resize(small, (16, 9), interpolation=cv2.INTER_AREA).astype(np.float32)
        return hist, grid

    def update_and_classify(self, current_frame):
        curr_hist, curr_grid = self._extract_hist_and_grid(current_frame)

        if self.prev_hist is None:
            self.prev_hist = curr_hist
            self.prev_grid = curr_grid
            self.delta_history.append(0.02)
            self.grid_history.append(0.02)
            return 'CONTINUOUS', 0.0

        delta = float(cv2.compareHist(self.prev_hist, curr_hist, cv2.HISTCMP_BHATTACHARYYA))
        grid_diff = float(np.mean(np.abs(curr_grid - self.prev_grid))) / 255.0
        self.prev_hist = curr_hist
        self.prev_grid = curr_grid

        if len(self.delta_history) < 3:
            if delta >= 0.45 and grid_diff >= 0.13:
                return 'HARD_CUT', delta
            self.delta_history.append(delta)
            self.grid_history.append(grid_diff)
            return 'CONTINUOUS', 0.0

        mean_delta = float(np.mean(self.delta_history))
        mean_grid = float(np.mean(self.grid_history))

        is_hard_cut = (
            (delta >= max(0.32, mean_delta + 0.25) and grid_diff >= max(0.12, mean_grid * 2.2))
            or (delta >= mean_delta + 0.40)
        )
        if is_hard_cut:
            classification = 'HARD_CUT'
        elif delta >= max(0.22, mean_delta + 0.15):
            classification = 'SOFT_CUT'
        else:
            classification = 'CONTINUOUS'
            self.delta_history.append(delta)
            self.grid_history.append(grid_diff)

        return classification, delta


class EgoMotionEstimator:
    def __init__(self, max_corners: int = 120, quality: float = 0.01, min_distance: int = 7, block_size: int = 7, update_interval: int = 1):
        self.max_corners = max_corners
        self.quality = quality
        self.min_distance = min_distance
        self.block_size = block_size
        self.update_interval = max(1, update_interval)
        self.prev_gray = None
        self.prev_pts = None
        self.last_velocity = (0.0, 0.0)
        self._frame_idx = 0
        self._last_affine = None

    def _detect_points(self, gray: np.ndarray, mask: Optional[np.ndarray] = None) -> Optional[np.ndarray]:
        return cv2.goodFeaturesToTrack(
            gray,
            maxCorners=self.max_corners,
            qualityLevel=self.quality,
            minDistance=self.min_distance,
            blockSize=self.block_size,
            mask=mask
        )

    def get_affine_matrix(self) -> Optional[np.ndarray]:
        return self._last_affine

    def update(self, gray_small: np.ndarray, scale_x: float = 1.0, scale_y: float = 1.0,
               detection_bboxes: Optional[List[Tuple[float, ...]]] = None) -> Tuple[float, float]:
        self._frame_idx += 1
        self._last_affine = None

        fg_mask = None
        if detection_bboxes and len(detection_bboxes) > 0:
            fg_mask = np.full(gray_small.shape[:2], 255, dtype=np.uint8)
            gh, gw = gray_small.shape[:2]
            for bbox in detection_bboxes:
                bx1 = max(0, int(bbox[0] / scale_x))
                by1 = max(0, int(bbox[1] / scale_y))
                bx2 = min(gw, int(bbox[2] / scale_x))
                by2 = min(gh, int(bbox[3] / scale_y))
                fg_mask[by1:by2, bx1:bx2] = 0

        if self.prev_gray is None:
            self.prev_gray = gray_small
            self.prev_pts = self._detect_points(gray_small, mask=fg_mask)
            return self.last_velocity

        if self.update_interval > 1 and (self._frame_idx % self.update_interval != 0):
            return self.last_velocity

        if self.prev_pts is None or len(self.prev_pts) < 8:
            self.prev_pts = self._detect_points(self.prev_gray, mask=fg_mask)
        if self.prev_pts is None:
            self.prev_gray = gray_small
            return self.last_velocity

        next_pts, status, _ = cv2.calcOpticalFlowPyrLK(
            self.prev_gray, gray_small, self.prev_pts, None,
            winSize=(15, 15),
            maxLevel=2,
            criteria=(cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 10, 0.03)
        )
        if next_pts is None or status is None:
            self.prev_gray = gray_small
            self.prev_pts = self._detect_points(self.prev_gray, mask=fg_mask)
            return self.last_velocity

        good_prev = self.prev_pts[status.flatten() == 1]
        good_next = next_pts[status.flatten() == 1]
        if len(good_prev) < 8:
            self.prev_gray = gray_small
            self.prev_pts = self._detect_points(self.prev_gray, mask=fg_mask)
            return self.last_velocity

        transform, _ = cv2.estimateAffinePartial2D(
            good_prev, good_next, method=cv2.RANSAC, ransacReprojThreshold=3.0
        )
        if transform is not None:
            dx = float(transform[0, 2]) * scale_x
            dy = float(transform[1, 2]) * scale_y
            H_full = transform.copy()
            H_full[0, 2] *= scale_x
            H_full[1, 2] *= scale_y
            self._last_affine = H_full
        else:
            flows = good_next - good_prev
            dx = float(np.median(flows[:, 0, 0])) * scale_x
            dy = float(np.median(flows[:, 0, 1])) * scale_y

        self.last_velocity = (dx, dy)
        self.prev_gray = gray_small
        self.prev_pts = good_next.reshape(-1, 1, 2)
        return self.last_velocity


# --- Semantic ReID & Constellation Cut Rescue ---
class SemanticReIDManager:
    def __init__(
        self,
        gate_tau: float = SEMANTIC_REID_GATE_TAU,
        cut_window: int = SEMANTIC_REID_CUT_WINDOW,
        max_age: int = SEMANTIC_REID_MAX_AGE,
        ema_window: int = SEMANTIC_REID_EMA_WINDOW,
        visual_update_interval: int = SEMANTIC_REID_VISUAL_UPDATE_INTERVAL,
        min_conf: float = SEMANTIC_REID_MIN_CONF,
        lost_max_frames: int = SEMANTIC_REID_LOST_MAX_FRAMES,
        frame_w: int = 3840,
        frame_h: int = 2160,
        witness_graph: Optional[WitnessGossipGraph] = None,
        witness_cut_weight: float = 0.35,
        tracker_map_max_age: int = 45,
        intra_reentry_max_age: int = 35,
        intra_shot_reentry_enabled: bool = True,
        occlusion_freeze_iou: float = 0.25,
        lowe_margin: float = 0.04,
        constellation_cut_rescue_enabled: bool = True,
    ):
        self.gate_tau = gate_tau
        self.cut_window = cut_window
        self.max_age = max_age
        self.ema_alpha = 2.0 / float(ema_window + 1)
        self.visual_update_interval = max(1, visual_update_interval)
        self.min_conf = max(0.0, min_conf)
        self.lost_max_frames = max(1, lost_max_frames)
        self.tracker_map_max_age = max(45, int(tracker_map_max_age))
        self.intra_reentry_max_age = max(self.lost_max_frames, int(intra_reentry_max_age))
        self.intra_shot_reentry_enabled = bool(intra_shot_reentry_enabled)
        self.intra_shot_reentry_matches = 0
        self.prototype_bank_enabled = True
        self.prototype_bank_max_slots = 5
        self.occlusion_freeze_iou = max(0.0, float(occlusion_freeze_iou))
        self.lowe_margin = max(0.0, float(lowe_margin))
        self.constellation_cut_rescue_enabled = bool(constellation_cut_rescue_enabled)
        self.constellation_cut_rescues = 0
        self.witness_graph = witness_graph
        self.witness_cut_weight = max(0.0, min(1.0, float(witness_cut_weight)))
        self.frame_w = frame_w
        self.frame_h = frame_h
        self.track_bank = {}
        self.tracker_id_map = {}
        self.tracker_last_seen = {}
        self.next_global_id = 1
        self.shot = 0
        self.gallery = {}
        self.cut_active_until = -1
        self.cut_snapshot = {}
        self.pre_cut_constellation = {}

    def _allocate_id(self) -> int:
        gid = self.next_global_id
        self.next_global_id += 1
        return gid

    def filter_detections_v7_gradient(self, raw_detections, intensity: float = 0.0):
        relax = max(0.0, min(1.0, float(intensity))) * 0.20
        base_thresh = 0.45
        dynamic_thresh = max(0.25, base_thresh - relax)
        filtered = []
        for det in raw_detections:
            try:
                conf = float(det.get('conf', det.get('score', 0.0)))
            except Exception:
                conf = 0.0
            if conf >= dynamic_thresh:
                filtered.append(det)
        return filtered

    def filter_detections_normal(self, raw_detections):
        filtered = []
        for det in raw_detections:
            try:
                conf = float(det.get('conf', det.get('score', 0.0)))
            except Exception:
                conf = 0.0
            if conf >= self.min_conf:
                filtered.append(det)
        return filtered

    def start_cut(self, frame_idx: int) -> None:
        self.cut_active_until = frame_idx + self.cut_window - 1
        for gid, entry in self.track_bank.items():
            self._remember(gid, entry)
        self.shot += 1
        self.gallery = {gid: entry for gid, entry in self.gallery.items()
                        if self.shot - entry["shot"] <= SEMANTIC_REID_GALLERY_SHOTS
                        and (entry["shot"] < self.shot - 1 or frame_idx - entry["last_seen"] <= self.max_age)}
        self.cut_snapshot = {
            gid: {
                **ent,
                "proto_bank": [p.copy() for p in ent.get("proto_bank", [])],
                "proto_bank_mat": (ent["proto_bank_mat"].copy() if ent.get("proto_bank_mat") is not None else None),
            }
            for gid, ent in self.gallery.items()
        }
        prev_shot_idx = self.shot - 1
        self.pre_cut_constellation = {
            gid: ent
            for gid, ent in self.cut_snapshot.items()
            if ent.get("shot") == prev_shot_idx
            and (frame_idx - int(ent.get("last_seen", -9999))) <= 5
            and ent.get("last_center") is not None
        }
        self.track_bank.clear()
        self.tracker_id_map.clear()
        self.tracker_last_seen.clear()

    def _remember(self, gid, entry):
        if entry["observations"] >= 2:
            cloned = entry.copy()
            if "proto_bank" in entry and entry["proto_bank"] is not None:
                cloned["proto_bank"] = [p.copy() for p in entry["proto_bank"]]
            if entry.get("proto_bank_mat") is not None:
                cloned["proto_bank_mat"] = entry["proto_bank_mat"].copy()
            self.gallery[gid] = cloned

    def is_cut_active(self, frame_idx: int) -> bool:
        return frame_idx <= self.cut_active_until

    def _update_entry(
        self,
        gid: int,
        det: Dict[str, object],
        frame_idx: int,
        camera_velocity: Tuple[float, float],
        frame_for_reid: Optional[np.ndarray],
        scale_x: float,
        scale_y: float,
        force_visual: bool,
        previous_identity: Optional[dict] = None,
    ) -> None:
        entry = self.track_bank.get(gid)
        if entry is None:
            prev_bank = (
                [p.copy() for p in previous_identity.get("proto_bank", [])]
                if (previous_identity and previous_identity.get("proto_bank"))
                else []
            )
            prev_bank_mat = np.stack(prev_bank, axis=0).astype(np.float32) if prev_bank else None
            prev_p3 = previous_identity.get("p3") if previous_identity else None
            entry = {
                "class_name": det["class_name"],
                "shot": self.shot,
                "observations": previous_identity["observations"] if previous_identity else 0,
                "p3": prev_p3.copy() if prev_p3 is not None else None,
                "proto_bank": prev_bank,
                "proto_bank_mat": prev_bank_mat,
                "visual": None,
                "ema_v": None,
                "last_seen": frame_idx,
                "last_center": det["center"],
                "aspect_ratio": 1.0,
                "hsv_hist": (previous_identity.get("hsv_hist").copy()
                             if (previous_identity and previous_identity.get("hsv_hist") is not None) else None),
                "lost_frames": 0,
                "state": "active"
            }
            self.track_bank[gid] = entry

        entry["observations"] += 1
        max_other_iou = float(det.get("max_other_iou", 0.0))
        is_occluded = (self.occlusion_freeze_iou > 0.0) and (max_other_iou >= self.occlusion_freeze_iou)
        allow_app_update = (not is_occluded) or (entry["observations"] == 1)

        embedding = det.get("p3")
        if embedding is not None and (allow_app_update or entry.get("p3") is None):
            previous = entry.get("p3")
            entry["p3"] = (embedding.copy() if previous is None else
                           _safe_normalize((1 - self.ema_alpha) * previous + self.ema_alpha * embedding))
            if self.prototype_bank_enabled:
                bank = entry.setdefault("proto_bank", [])
                bank_mat = entry.get("proto_bank_mat")
                if not bank:
                    e_copy = embedding.astype(np.float32, copy=True)
                    bank.append(e_copy)
                    entry["proto_bank_mat"] = e_copy[None, :]
                else:
                    if bank_mat is None or bank_mat.shape[0] != len(bank):
                        bank_mat = np.stack(bank, axis=0).astype(np.float32)
                    raw_sims = bank_mat @ embedding
                    best_slot_idx = int(np.argmax(raw_sims))
                    if float(raw_sims[best_slot_idx]) < 0.90 and len(bank) < self.prototype_bank_max_slots:
                        e_copy = embedding.astype(np.float32, copy=True)
                        bank.append(e_copy)
                        entry["proto_bank_mat"] = np.vstack([bank_mat, e_copy[None, :]])
                    else:
                        updated = _safe_normalize(0.80 * bank[best_slot_idx] + 0.20 * embedding).astype(np.float32)
                        bank[best_slot_idx] = updated
                        bank_mat[best_slot_idx] = updated
                        entry["proto_bank_mat"] = bank_mat
        entry["class_name"] = det["class_name"]
        entry["last_seen"] = frame_idx
        entry["last_center"] = det["center"]

        bbox = det.get("bbox")
        if bbox is not None:
            x1b, y1b, x2b, y2b = bbox
            w = max(1.0, float(x2b - x1b))
            h = max(1.0, float(y2b - y1b))
            entry["aspect_ratio"] = w / h
            entry["last_height"] = h
        else:
            entry["aspect_ratio"] = entry.get("aspect_ratio", 1.0)
            entry["last_height"] = entry.get("last_height", 1.0)

        det_hsv = det.get("hsv_hist")
        if det_hsv is None and frame_for_reid is not None and bbox is not None:
            det_hsv = _extract_crop_hsv_hist(frame_for_reid, bbox, scale_x=scale_x, scale_y=scale_y)
        if det_hsv is not None and (allow_app_update or entry.get("hsv_hist") is None):
            prev_hsv = entry.get("hsv_hist")
            if prev_hsv is not None and prev_hsv.shape == det_hsv.shape and not force_visual:
                blended_hsv = 0.80 * prev_hsv + 0.20 * det_hsv
                s_norm = float(np.linalg.norm(blended_hsv))
                entry["hsv_hist"] = (blended_hsv / s_norm) if s_norm > 1e-8 else det_hsv
            else:
                entry["hsv_hist"] = det_hsv

        screen_velocity = det.get("screen_velocity")
        if screen_velocity is None:
            world_velocity = (0.0, 0.0)
        else:
            world_velocity = (screen_velocity[0] - camera_velocity[0], screen_velocity[1] - camera_velocity[1])

        ema_v_prev = entry.get("ema_v")
        ema_v = ema_v_prev
        if ema_v is None:
            ema_v = np.array(world_velocity, dtype=np.float32)
        else:
            ema_v = (1.0 - self.ema_alpha) * ema_v + self.ema_alpha * np.array(world_velocity, dtype=np.float32)
        entry["ema_v"] = ema_v
        entry["lost_frames"] = 0
        entry["state"] = "active"

        update_visual = force_visual or (frame_idx % self.visual_update_interval == 0) or entry.get("visual") is None
        if update_visual and frame_for_reid is not None:
            x1, y1, x2, y2 = det["bbox"]
            crop = _extract_crop(
                frame_for_reid,
                x1 * scale_x,
                y1 * scale_y,
                x2 * scale_x,
                y2 * scale_y,
                pad=2
            )
            entry["visual"] = _build_visual_signature(crop)

    def _build_det_features(
        self,
        det: Dict[str, object],
        frame_idx: int,
        camera_velocity: Tuple[float, float],
        frame_for_reid: Optional[np.ndarray],
        scale_x: float,
        scale_y: float
    ) -> Tuple[Dict[str, object], List[float]]:
        visual_feature = None
        if frame_for_reid is not None:
            x1, y1, x2, y2 = det["bbox"]
            crop = _extract_crop(frame_for_reid, x1 * scale_x, y1 * scale_y, x2 * scale_x, y2 * scale_y, pad=2)
            visual_feature = _build_visual_signature(crop)
        det_bbox = det.get("bbox", [0, 0, 1, 1])
        det_hsv = det.get("hsv_hist")
        if det_hsv is None and frame_for_reid is not None:
            det_hsv = _extract_crop_hsv_hist(frame_for_reid, det["bbox"], scale_x=scale_x, scale_y=scale_y)
        return {
            "class_name": det["class_name"],
            "visual": visual_feature,
            "p3": det.get("p3"),
            "hsv_hist": det_hsv,
        }, list(det_bbox)

    def _get_proto_mat(self, entry: Dict[str, object]) -> Optional[np.ndarray]:
        bank_mat = entry.get("proto_bank_mat")
        if bank_mat is None:
            pb = entry.get("proto_bank")
            if pb:
                bank_mat = np.stack(pb, axis=0).astype(np.float32)
                entry["proto_bank_mat"] = bank_mat
        return bank_mat

    def _embedding_similarity(self, query_emb: np.ndarray, ref_emb: np.ndarray, bank_mat: Optional[np.ndarray] = None) -> float:
        ema_sim = float(np.dot(query_emb, ref_emb)) if (query_emb.shape == ref_emb.shape) else _cosine_similarity(query_emb, ref_emb)
        if bank_mat is not None and bank_mat.size > 0:
            return max(-1.0, min(1.0, 0.65 * float(np.max(bank_mat @ query_emb)) + 0.35 * ema_sim))
        return max(-1.0, min(1.0, ema_sim))

    def _direct_pair_scores(self, feat_dict: Dict[str, object], entry: Dict[str, object]) -> Tuple[Optional[float], Optional[float]]:
        det_cls = str(feat_dict.get("class_name", "") or "")
        ent_cls = str(entry.get("class_name", "") or "")
        if det_cls and ent_cls and det_cls != ent_cls:
            return None, None
        det_vis = feat_dict.get("visual")
        det_hsv = feat_dict.get("hsv_hist")
        det_ar = float(feat_dict.get("aspect_ratio", 1.0))
        vis_sim = _cosine_similarity(det_vis, entry.get("visual"))
        ent_hsv = entry.get("hsv_hist")
        if det_hsv is not None and ent_hsv is not None and det_hsv.shape == ent_hsv.shape:
            bhatt = float(cv2.compareHist(
                det_hsv.astype(np.float32).reshape(-1, 1),
                ent_hsv.astype(np.float32).reshape(-1, 1),
                cv2.HISTCMP_BHATTACHARYYA,
            ))
            hsv_sim = max(0.0, min(1.0, 1.0 - bhatt))
            app_sim = (0.50 * vis_sim + 0.50 * hsv_sim) if (det_vis is not None and entry.get("visual") is not None) else hsv_sim
        else:
            app_sim = vis_sim
        p3_cost = None
        if feat_dict["p3"] is not None and entry.get("p3") is not None:
            p3_sim = self._embedding_similarity(feat_dict["p3"], entry["p3"], self._get_proto_mat(entry))
            p3_cost = 1.0 - p3_sim
            app_sim = 0.80 * (1.0 - p3_cost) + 0.20 * app_sim
        ent_ar = float(entry.get("aspect_ratio", 1.0))
        ar_sim = max(0.0, 1.0 - min(1.0, abs(det_ar - ent_ar) / max(0.5, ent_ar)))
        sim = 0.85 * app_sim + 0.15 * ar_sim
        return 1.0 - sim, p3_cost

    @staticmethod
    def _pure_p3_slice(vec: Optional[np.ndarray]) -> Optional[np.ndarray]:
        if vec is None:
            return None
        arr = np.asarray(vec, dtype=np.float32).reshape(-1)
        if arr.shape[0] > 16:
            arr = arr[:-16]
        nrm = float(np.linalg.norm(arr))
        if nrm <= 1e-8:
            return None
        return arr / nrm

    def _pure_p3_cost(
        self,
        det_p3_pure: Optional[np.ndarray],
        entry_p3_pure: Optional[np.ndarray],
        entry_bank_pure: Optional[np.ndarray],
    ) -> Optional[float]:
        if det_p3_pure is None or entry_p3_pure is None or det_p3_pure.shape != entry_p3_pure.shape:
            return None
        ema_sim = float(np.dot(det_p3_pure, entry_p3_pure))
        if self.prototype_bank_enabled and entry_bank_pure is not None and entry_bank_pure.size > 0:
            if entry_bank_pure.shape[1] == det_p3_pure.shape[0]:
                bank_sim = float(np.max(entry_bank_pure @ det_p3_pure))
                sim = max(-1.0, min(1.0, 0.65 * bank_sim + 0.35 * ema_sim))
                return 1.0 - sim
        return 1.0 - max(-1.0, min(1.0, ema_sim))

    def _constellation_cut_rescue(
        self,
        detections: List[Dict[str, object]],
        assigned: List[Optional[int]],
        claimed_gids: set,
        frame_idx: int,
        camera_velocity: Tuple[float, float],
        frame_for_reid: Optional[np.ndarray],
        scale_x: float,
        scale_y: float,
    ) -> int:
        if not self.constellation_cut_rescue_enabled:
            return 0
        if len(detections) < 3 or not any(g is None for g in assigned):
            return 0

        if self.pre_cut_constellation:
            prev_source = self.pre_cut_constellation
        else:
            prev_source = {
                gid: ent for gid, ent in self.cut_snapshot.items()
                if ent.get("last_center") is not None
            }
        if len(prev_source) < 3:
            return 0
        if not any((gid not in claimed_gids and gid in self.cut_snapshot) for gid in prev_source):
            return 0

        prev_items: List[Dict[str, object]] = []
        for gid in sorted(prev_source.keys()):
            ent = prev_source[gid]
            lc = ent.get("last_center")
            if lc is None:
                continue
            p_h = ent.get("last_height")
            if p_h is None:
                eb = ent.get("bbox")
                if eb is not None and len(eb) >= 4:
                    p_h = float(eb[3]) - float(eb[1])
                else:
                    p_h = 1.0
            p_h = max(1.0, float(p_h))
            p_ar = max(0.05, float(ent.get("aspect_ratio", 1.0)))
            p3_pure = self._pure_p3_slice(ent.get("p3"))
            bank_pure_mat = None
            if self.prototype_bank_enabled and ent.get("proto_bank"):
                sliced = [s for s in (self._pure_p3_slice(p) for p in ent["proto_bank"]) if s is not None]
                if sliced and p3_pure is not None:
                    same_dim = [s for s in sliced if s.shape == p3_pure.shape]
                    if same_dim:
                        bank_pure_mat = np.stack(same_dim, axis=0).astype(np.float32)
            prev_items.append({
                "gid": int(gid),
                "cx": float(lc[0]),
                "cy": float(lc[1]),
                "w": p_h * p_ar,
                "h": p_h,
                "cls": str(ent.get("class_name", "") or ""),
                "is_avail": (gid not in claimed_gids and gid in self.cut_snapshot),
                "p3_pure": p3_pure,
                "bank_pure": bank_pure_mat,
            })

        n_prev = len(prev_items)
        n_curr = len(detections)
        if n_prev < 3 or n_curr < 3:
            return 0

        curr_items: List[Dict[str, object]] = []
        for idx, det in enumerate(detections):
            bbox = det.get("bbox")
            if bbox is not None and len(bbox) >= 4:
                c_w = max(1.0, float(bbox[2]) - float(bbox[0]))
                c_h = max(1.0, float(bbox[3]) - float(bbox[1]))
            else:
                c_h = max(1.0, float(det.get("height", 1.0)))
                c_w = c_h * max(0.05, float(det.get("aspect_ratio", 1.0)))
            ctr = det.get("center")
            if ctr is None and bbox is not None and len(bbox) >= 4:
                ctr = (0.5 * (float(bbox[0]) + float(bbox[2])), 0.5 * (float(bbox[1]) + float(bbox[3])))
            curr_items.append({
                "det_idx": idx,
                "cx": float(ctr[0]),
                "cy": float(ctr[1]),
                "w": c_w,
                "h": c_h,
                "cls": str(det.get("class_name", "") or ""),
                "assigned_gid": assigned[idx],
                "p3_pure": self._pure_p3_slice(det.get("p3")),
                "topo_gid": det.get("topology_gid"),
            })

        gid_to_pi = {p["gid"]: pi for pi, p in enumerate(prev_items)}
        fixed_anchors: List[Tuple[int, int]] = []
        fixed_anchor_by_prev: Dict[int, int] = {}
        fixed_anchor_by_curr: Dict[int, int] = {}
        for ci, c_item in enumerate(curr_items):
            agid = c_item["assigned_gid"]
            if agid is not None and int(agid) in gid_to_pi:
                pi = gid_to_pi[int(agid)]
                if pi not in fixed_anchor_by_prev:
                    fixed_anchors.append((pi, ci))
                    fixed_anchor_by_prev[pi] = ci
                    fixed_anchor_by_curr[ci] = pi

        frame_diag = math.hypot(float(max(1, self.frame_w)), float(max(1, self.frame_h)))
        min_base = max(10.0, 0.02 * frame_diag)

        prev_xy = np.array([[p["cx"], p["cy"]] for p in prev_items], dtype=np.float64)
        curr_xy = np.array([[c["cx"], c["cy"]] for c in curr_items], dtype=np.float64)
        prev_h = np.array([p["h"] for p in prev_items], dtype=np.float64)
        curr_h = np.array([c["h"] for c in curr_items], dtype=np.float64)
        height_ratio_mat = curr_h[None, :] / np.maximum(prev_h[:, None], 1.0)

        same_class = np.zeros((n_prev, n_curr), dtype=bool)
        p3_pure_mat = np.full((n_prev, n_curr), 1e6, dtype=np.float64)
        eligible_mask = np.zeros((n_prev, n_curr), dtype=bool)

        for pi, p_item in enumerate(prev_items):
            p_cls = p_item["cls"]
            p_fixed_ci = fixed_anchor_by_prev.get(pi)
            for ci, c_item in enumerate(curr_items):
                c_cls = c_item["cls"]
                if p_cls and c_cls and p_cls != c_cls:
                    continue
                same_class[pi, ci] = True
                pcost = self._pure_p3_cost(c_item["p3_pure"], p_item["p3_pure"], p_item["bank_pure"])
                p3_pure_mat[pi, ci] = 0.25 if pcost is None else float(pcost)
                if p_fixed_ci is not None:
                    eligible_mask[pi, ci] = (ci == p_fixed_ci)
                elif ci in fixed_anchor_by_curr:
                    eligible_mask[pi, ci] = False
                elif p_item["is_avail"] and c_item["assigned_gid"] is None:
                    eligible_mask[pi, ci] = True

        prev_std = float(np.sqrt(np.mean(np.sum((prev_xy - prev_xy.mean(axis=0)) ** 2, axis=1))))
        curr_std = float(np.sqrt(np.mean(np.sum((curr_xy - curr_xy.mean(axis=0)) ** 2, axis=1))))
        prev_norm = (prev_xy - prev_xy.mean(axis=0)) / max(prev_std, 1.0)
        curr_norm = (curr_xy - curr_xy.mean(axis=0)) / max(curr_std, 1.0)
        norm_dist_mat = scipy_cdist(prev_norm, curr_norm)

        cand_set: set = set()
        cand_pairs: List[Tuple[int, int]] = []
        for pi, ci in fixed_anchors:
            cand_set.add((pi, ci))
            cand_pairs.append((pi, ci))
        for pi in range(n_prev):
            if pi in fixed_anchor_by_prev or not prev_items[pi]["is_avail"]:
                continue
            valid_cis = [
                ci for ci in range(n_curr)
                if eligible_mask[pi, ci] and p3_pure_mat[pi, ci] <= 0.38
            ]
            if not valid_cis:
                continue
            by_p3 = sorted(valid_cis, key=lambda c: (round(p3_pure_mat[pi, c], 5), round(norm_dist_mat[pi, c], 5), c))[:6]
            by_pos = sorted(valid_cis, key=lambda c: (round(norm_dist_mat[pi, c], 5), round(p3_pure_mat[pi, c], 5), c))[:4]
            for ci in by_p3 + by_pos:
                if (pi, ci) not in cand_set:
                    cand_set.add((pi, ci))
                    cand_pairs.append((pi, ci))

        if len(cand_pairs) < 2:
            return 0

        quant_s = 0.03
        quant_t = max(8.0, 0.015 * frame_diag)
        seen_bins: set = set()
        hypotheses: List[Tuple[float, float, float]] = []

        def _add_hyp(s_val: float, tx_val: float, ty_val: float) -> None:
            if not (0.55 <= s_val <= 1.85):
                return
            bkey = (int(round(s_val / quant_s)), int(round(tx_val / quant_t)), int(round(ty_val / quant_t)))
            if bkey not in seen_bins:
                seen_bins.add(bkey)
                hypotheses.append((s_val, tx_val, ty_val))

        if len(fixed_anchors) >= 2:
            fp_pts = prev_xy[[a[0] for a in fixed_anchors]]
            fc_pts = curr_xy[[a[1] for a in fixed_anchors]]
            dp_f = fp_pts - fp_pts.mean(axis=0)
            dc_f = fc_pts - fc_pts.mean(axis=0)
            den_f = float(np.sum(dp_f * dp_f))
            if den_f > 1e-6:
                s_f = float(np.sum(dp_f * dc_f) / den_f)
                t_f = fc_pts.mean(axis=0) - s_f * fp_pts.mean(axis=0)
                _add_hyp(s_f, float(t_f[0]), float(t_f[1]))

        n_cands = len(cand_pairs)
        for m1 in range(n_cands):
            pa, cu = cand_pairs[m1]
            pxa, pya = prev_xy[pa, 0], prev_xy[pa, 1]
            cxu, cyu = curr_xy[cu, 0], curr_xy[cu, 1]
            hr_au = height_ratio_mat[pa, cu]
            for m2 in range(m1 + 1, n_cands):
                pb, cv = cand_pairs[m2]
                if pa == pb or cu == cv:
                    continue
                dp_ab = math.hypot(prev_xy[pb, 0] - pxa, prev_xy[pb, 1] - pya)
                if dp_ab < min_base:
                    continue
                dc_uv = math.hypot(curr_xy[cv, 0] - cxu, curr_xy[cv, 1] - cyu)
                s_val = dc_uv / max(dp_ab, 1e-3)
                if not (0.55 <= s_val <= 1.85):
                    continue
                ha_s = hr_au / s_val
                hb_s = height_ratio_mat[pb, cv] / s_val
                if not (0.70 <= ha_s <= 1.43 and 0.70 <= hb_s <= 1.43):
                    continue
                tx_val = 0.5 * ((cxu - s_val * pxa) + (curr_xy[cv, 0] - s_val * prev_xy[pb, 0]))
                ty_val = 0.5 * ((cyu - s_val * pya) + (curr_xy[cv, 1] - s_val * prev_xy[pb, 1]))
                _add_hyp(s_val, tx_val, ty_val)

        if not hypotheses:
            return 0

        fixed_mask = np.zeros((n_prev, n_curr), dtype=bool)
        for pi, ci in fixed_anchors:
            fixed_mask[pi, ci] = True
        p3_gate_ok = (p3_pure_mat <= 0.36) | fixed_mask

        prescored: List[Tuple[int, float, int, Tuple[float, float, float]]] = []
        for h_idx, (s_val, tx_val, ty_val) in enumerate(hypotheses):
            pred_xy = prev_xy * s_val + np.array([tx_val, ty_val], dtype=np.float64)
            res_mat = scipy_cdist(pred_xy, curr_xy)
            pos_tol = np.maximum(0.085 * frame_diag, 1.35 * s_val * prev_h)[:, None]
            h_scale = height_ratio_mat / s_val
            valid = (
                eligible_mask
                & p3_gate_ok
                & (res_mat <= pos_tol)
                & (h_scale >= 0.72)
                & (h_scale <= 1.39)
            )
            r_any = np.any(valid, axis=1)
            c_any = np.any(valid, axis=0)
            upper_inliers = int(min(np.sum(r_any), np.sum(c_any)))
            if upper_inliers < 3:
                continue
            masked_res = np.where(valid, res_mat / frame_diag, 1e6)
            row_mins = np.min(masked_res, axis=1)
            mean_best_res = float(np.mean(row_mins[r_any]))
            prescored.append((upper_inliers, -mean_best_res, -h_idx, (s_val, tx_val, ty_val)))

        if not prescored:
            return 0
        prescored.sort(reverse=True)
        top_hyps = [item[3] for item in prescored[:24]]

        def _solve_assignment_for_transform(
            s_val: float,
            tx_val: float,
            ty_val: float,
            witness_ref_inliers: Optional[List[Tuple[int, int]]] = None,
        ) -> Tuple[List[Tuple[int, int]], np.ndarray, np.ndarray]:
            pred_xy = prev_xy * s_val + np.array([tx_val, ty_val], dtype=np.float64)
            res_mat = scipy_cdist(pred_xy, curr_xy)
            pos_tol = np.maximum(0.085 * frame_diag, 1.35 * s_val * prev_h)[:, None]
            h_scale = height_ratio_mat / s_val
            valid = (
                eligible_mask
                & p3_gate_ok
                & (res_mat <= pos_tol)
                & (h_scale >= 0.72)
                & (h_scale <= 1.39)
            )
            cost_mat = np.full((n_prev, n_curr), 1e6, dtype=np.float64)
            v_rows, v_cols = np.where(valid)
            if len(v_rows) == 0:
                return [], res_mat, valid

            for pi_np, ci_np in zip(v_rows, v_cols):
                pi_i, ci_i = int(pi_np), int(ci_np)
                res_norm_tol = res_mat[pi_i, ci_i] / max(1.0, pos_tol[pi_i, 0])
                p3_term = min(1.0, p3_pure_mat[pi_i, ci_i])
                h_log_err = min(1.0, abs(math.log(max(0.05, h_scale[pi_i, ci_i]))) / 0.35)
                c_val = 0.50 * res_norm_tol + 0.30 * p3_term + 0.20 * h_log_err
                if curr_items[ci_i]["topo_gid"] == prev_items[pi_i]["gid"]:
                    c_val -= 0.04
                if fixed_mask[pi_i, ci_i]:
                    c_val -= 0.05
                if self.witness_graph is not None and witness_ref_inliers and len(witness_ref_inliers) >= 2:
                    gid_i = prev_items[pi_i]["gid"]
                    c_h_i = curr_items[ci_i]["h"]
                    n_other = 0
                    n_agree_w = 0
                    for pw, cw in witness_ref_inliers:
                        if pw == pi_i or cw == ci_i:
                            continue
                        n_other += 1
                        gid_w = prev_items[pw]["gid"]
                        rec = self.witness_graph.memory.get(gid_w, {}).get(gid_i)
                        if rec is not None:
                            obs_ratio = c_h_i / max(1.0, curr_items[cw]["h"])
                            if WitnessGossipGraph._scale_similarity(obs_ratio, rec.rel_height_ratio) >= 0.70:
                                n_agree_w += 1
                    if n_other > 0 and n_agree_w > 0:
                        c_val -= 0.06 * (float(n_agree_w) / float(n_other))
                cost_mat[pi_i, ci_i] = c_val

            abstain_c = 1.05
            dummy = np.full((n_prev, n_prev), abstain_c, dtype=np.float64)
            r_ind, c_ind = linear_sum_assignment(np.column_stack((cost_mat, dummy)))
            matched_inliers: List[Tuple[int, int]] = []
            for r_i, c_i in zip(r_ind, c_ind):
                if c_i < n_curr and valid[r_i, c_i] and cost_mat[r_i, c_i] < abstain_c:
                    matched_inliers.append((int(r_i), int(c_i)))
            return matched_inliers, res_mat, valid

        best_key: Optional[Tuple[int, float, float]] = None
        best_inliers: List[Tuple[int, int]] = []
        for s_val, tx_val, ty_val in top_hyps:
            inliers, res_mat, _ = _solve_assignment_for_transform(s_val, tx_val, ty_val, witness_ref_inliers=None)
            if len(inliers) < 3:
                continue
            mean_res_d = float(np.mean([res_mat[pi, ci] / frame_diag for pi, ci in inliers]))
            mean_p3 = float(np.mean([p3_pure_mat[pi, ci] for pi, ci in inliers]))
            cand_key = (len(inliers), -mean_res_d, -mean_p3)
            if best_key is None or cand_key > best_key:
                best_key = cand_key
                best_inliers = inliers

        if len(best_inliers) < 3:
            return 0

        p_in = prev_xy[[pi for pi, _ in best_inliers]]
        c_in = curr_xy[[ci for _, ci in best_inliers]]
        mu_p = p_in.mean(axis=0)
        mu_c = c_in.mean(axis=0)
        dp_in = p_in - mu_p
        dc_in = c_in - mu_c
        denom_ref = float(np.sum(dp_in * dp_in))
        if denom_ref <= 1e-6:
            return 0
        s_ref = float(np.sum(dp_in * dc_in) / denom_ref)
        if not (0.55 <= s_ref <= 1.85):
            return 0
        t_ref = mu_c - s_ref * mu_p
        tx_ref, ty_ref = float(t_ref[0]), float(t_ref[1])

        final_inliers, res_ref, _ = _solve_assignment_for_transform(
            s_ref, tx_ref, ty_ref, witness_ref_inliers=best_inliers
        )

        if len(final_inliers) < 3:
            return 0
        inlier_frac = float(len(final_inliers)) / float(min(n_prev, n_curr))
        if inlier_frac < 0.40:
            return 0
        mean_norm_res = float(np.mean([res_ref[pi, ci] / frame_diag for pi, ci in final_inliers]))
        if mean_norm_res > 0.055:
            return 0

        rel_errs: List[float] = []
        n_fi = len(final_inliers)
        for ia in range(n_fi):
            pa_i, ca_i = final_inliers[ia]
            for ib in range(ia + 1, n_fi):
                pb_i, cb_i = final_inliers[ib]
                dp_ab = math.hypot(prev_xy[pb_i, 0] - prev_xy[pa_i, 0], prev_xy[pb_i, 1] - prev_xy[pa_i, 1])
                if dp_ab < min_base:
                    continue
                dc_ab = math.hypot(curr_xy[cb_i, 0] - curr_xy[ca_i, 0], curr_xy[cb_i, 1] - curr_xy[ca_i, 1])
                exp_dc = max(s_ref * dp_ab, 1e-3)
                rel_errs.append(abs(dc_ab - exp_dc) / exp_dc)
        if not rel_errs or float(np.mean(rel_errs)) > 0.28:
            return 0

        rescued_now = 0
        for pi, ci in final_inliers:
            orig_idx = curr_items[ci]["det_idx"]
            if assigned[orig_idx] is not None:
                continue
            gid = prev_items[pi]["gid"]
            if gid in claimed_gids or gid not in self.cut_snapshot:
                continue
            det = detections[orig_idx]
            assigned[orig_idx] = gid
            claimed_gids.add(gid)
            rescued_now += 1
            self.constellation_cut_rescues += 1
            previous = self.cut_snapshot.pop(gid)
            self.gallery.pop(gid, None)
            self.tracker_id_map[det["tracker_id"]] = gid
            self.tracker_last_seen[det["tracker_id"]] = frame_idx
            self._update_entry(
                gid, det, frame_idx, camera_velocity, frame_for_reid, scale_x, scale_y,
                force_visual=True, previous_identity=previous,
            )
        return rescued_now

    def _match_on_cut(
        self,
        detections: List[Dict[str, object]],
        frame_idx: int,
        camera_velocity: Tuple[float, float],
        frame_for_reid: Optional[np.ndarray],
        scale_x: float,
        scale_y: float
    ) -> Tuple[List[int], int]:
        if not detections:
            return [], 0

        assigned: List[Optional[int]] = [None] * len(detections)
        claimed_gids: set = set()
        unmapped_det_indices: List[int] = []
        for idx, det in enumerate(detections):
            ntid = det["tracker_id"]
            existing_gid = self.tracker_id_map.get(ntid)
            if existing_gid is not None and existing_gid not in claimed_gids:
                assigned[idx] = existing_gid
                claimed_gids.add(existing_gid)
                self.cut_snapshot.pop(existing_gid, None)
                self.tracker_last_seen[ntid] = frame_idx
                self._update_entry(
                    existing_gid, det, frame_idx, camera_velocity, frame_for_reid, scale_x, scale_y, force_visual=False
                )
            else:
                unmapped_det_indices.append(idx)

        if not unmapped_det_indices:
            return [int(g) for g in assigned], 0

        entry_items = [(gid, ent) for gid, ent in self.cut_snapshot.items() if gid not in claimed_gids]
        if not entry_items:
            for idx in unmapped_det_indices:
                det = detections[idx]
                ntid = det["tracker_id"]
                gid = self._allocate_id()
                self.tracker_id_map[ntid] = gid
                self.tracker_last_seen[ntid] = frame_idx
                assigned[idx] = gid
                self._update_entry(
                    gid, det, frame_idx, camera_velocity, frame_for_reid, scale_x, scale_y, force_visual=True
                )
            return [int(g) for g in assigned], 0

        unmapped_features = []
        for idx in unmapped_det_indices:
            det = detections[idx]
            features, _ = self._build_det_features(det, frame_idx, camera_velocity, frame_for_reid, scale_x, scale_y)
            features["aspect_ratio"] = det.get("aspect_ratio", 1.0)
            unmapped_features.append(features)

        _direct_pair_scores = self._direct_pair_scores

        matched_count = 0

        if self.witness_graph is not None:
            # Pass 1: lock valid direct baseline matches (<= gate_tau) first so witnesses never override clean gallery hits
            anchor_tau = self.gate_tau
            active_witnesses: List[Dict[str, object]] = []
            for idx_a, gid_a in enumerate(assigned):
                if gid_a is not None:
                    d_a = detections[idx_a]
                    active_witnesses.append({
                        "gid": int(gid_a),
                        "bbox": d_a["bbox"],
                        "center": d_a["center"],
                        "class_name": d_a["class_name"],
                    })

            pass1_cost = np.full((len(unmapped_det_indices), len(entry_items)), 1e6, dtype=np.float32)
            raw_pair_cache: Dict[Tuple[int, int], Tuple[Optional[float], Optional[float]]] = {}
            for i, features in enumerate(unmapped_features):
                row_dcosts: List[float] = []
                row_has_valid = False
                for j, (cand_gid, entry) in enumerate(entry_items):
                    dcost, p3c = _direct_pair_scores(features, entry)
                    raw_pair_cache[(i, j)] = (dcost, p3c)
                    if dcost is None:
                        continue
                    row_dcosts.append(float(dcost))
                    if p3c is not None and p3c > anchor_tau:
                        continue
                    if dcost <= anchor_tau:
                        hint = detections[unmapped_det_indices[i]].get("topology_gid")
                        pass1_cost[i, j] = dcost - (0.02 if hint == cand_gid else 0.0)
                        row_has_valid = True
                if self.lowe_margin > 0.0 and row_has_valid and len(row_dcosts) >= 2:
                    row_dcosts.sort()
                    if (row_dcosts[1] - row_dcosts[0]) < self.lowe_margin:
                        pass1_cost[i, :] = 1e6

            dummy1 = np.full((len(unmapped_det_indices), len(unmapped_det_indices)), anchor_tau + 1e-6)
            r1_ind, c1_ind = linear_sum_assignment(np.column_stack((pass1_cost, dummy1)))
            locked_local_rows = set()
            for r, c in zip(r1_ind, c1_ind):
                if c < len(entry_items) and pass1_cost[r, c] <= anchor_tau:
                    gid = entry_items[c][0]
                    orig_idx = unmapped_det_indices[r]
                    det = detections[orig_idx]
                    assigned[orig_idx] = gid
                    claimed_gids.add(gid)
                    locked_local_rows.add(r)
                    matched_count += 1
                    previous = self.cut_snapshot.pop(gid)
                    self.gallery.pop(gid, None)
                    self.tracker_id_map[det["tracker_id"]] = gid
                    self.tracker_last_seen[det["tracker_id"]] = frame_idx
                    self._update_entry(
                        gid, det, frame_idx, camera_velocity, frame_for_reid, scale_x, scale_y,
                        force_visual=True, previous_identity=previous,
                    )
                    active_witnesses.append({
                        "gid": int(gid),
                        "bbox": det["bbox"],
                        "center": det["center"],
                        "class_name": det["class_name"],
                    })

            # Pass 2: witness-vouched recovery for remaining unmapped detections
            rem_rows = [i for i in range(len(unmapped_det_indices)) if i not in locked_local_rows]
            rem_cols = [j for j in range(len(entry_items)) if entry_items[j][0] not in claimed_gids]
            if rem_rows and rem_cols:
                w_cut = self.witness_cut_weight
                pass2_cost = np.full((len(rem_rows), len(rem_cols)), 1e6, dtype=np.float32)
                multi_agree_flags: Dict[Tuple[int, int], bool] = {}

                for ri, orig_r in enumerate(rem_rows):
                    det = detections[unmapped_det_indices[orig_r]]
                    feat_r = unmapped_features[orig_r]
                    det_for_vouch = {
                        "bbox": det["bbox"],
                        "class_name": det.get("class_name", ""),
                        "p3": feat_r.get("p3") if feat_r.get("p3") is not None else det.get("p3"),
                        "hsv_hist": feat_r.get("hsv_hist") if feat_r.get("hsv_hist") is not None else det.get("hsv_hist"),
                    }
                    row_dcosts_p2: List[float] = []
                    row_accepted_p2: List[Tuple[float, int, bool]] = []
                    for ci, orig_c in enumerate(rem_cols):
                        cand_gid, _ = entry_items[orig_c]
                        dcost, p3c = raw_pair_cache[(orig_r, orig_c)]
                        if dcost is None:
                            continue

                        p_cons, n_agree, n_queried = self.witness_graph.compute_consensus_vouch(
                            det=det_for_vouch,
                            active_witnesses=active_witnesses,
                            candidate_gid=cand_gid,
                            active_frame_gids=claimed_gids,
                        )
                        if p_cons < 0.0:
                            continue  # Hard cannot-link / active-frame block
                        row_dcosts_p2.append(float(dcost))
                        strong_witness = (n_agree >= 2 and p_cons >= 0.55)

                        if n_queried == 0:
                            if p3c is not None and p3c > self.gate_tau:
                                continue
                            eff_cost = dcost
                            accept_tau = self.gate_tau
                        elif n_agree >= 2 and p_cons >= 0.45:
                            if p3c is not None and p3c > (self.gate_tau + 0.06):
                                continue
                            eff_cost = (1.0 - w_cut) * dcost + w_cut * (1.0 - p_cons)
                            accept_tau = self.gate_tau + (0.03 if p_cons >= 0.65 else 0.015)
                            multi_agree_flags[(ri, ci)] = True
                        elif n_agree == 1 and p_cons >= 0.35:
                            if p3c is not None and p3c > self.gate_tau:
                                continue
                            eff_cost = (1.0 - 0.35 * w_cut) * dcost + (0.35 * w_cut) * (1.0 - p_cons)
                            accept_tau = self.gate_tau
                        else:
                            if p3c is not None and p3c > self.gate_tau:
                                continue
                            eff_cost = dcost + (0.01 * w_cut if dcost > 0.16 else 0.0)
                            accept_tau = self.gate_tau

                        if eff_cost <= accept_tau:
                            hint = det.get("topology_gid")
                            final_c = eff_cost - (0.02 if hint == cand_gid else 0.0)
                            pass2_cost[ri, ci] = final_c
                            row_accepted_p2.append((float(final_c), ci, strong_witness))

                    if self.lowe_margin > 0.0 and row_accepted_p2 and len(row_dcosts_p2) >= 2:
                        row_dcosts_p2.sort()
                        if (row_dcosts_p2[1] - row_dcosts_p2[0]) < self.lowe_margin:
                            row_accepted_p2.sort(key=lambda t: t[0])
                            best_eff, _, best_sw = row_accepted_p2[0]
                            other_sw = any(sw for _, _, sw in row_accepted_p2[1:])
                            eff_margin_ok = (
                                len(row_accepted_p2) < 2
                                or (row_accepted_p2[1][0] - best_eff) >= self.lowe_margin
                            )
                            if not (best_sw and (not other_sw or eff_margin_ok)):
                                pass2_cost[ri, :] = 1e6

                pass2_abstain = self.gate_tau + 0.03 + 1e-6
                dummy2 = np.full((len(rem_rows), len(rem_rows)), pass2_abstain)
                r2_ind, c2_ind = linear_sum_assignment(np.column_stack((pass2_cost, dummy2)))
                for ri, ci in zip(r2_ind, c2_ind):
                    if ci < len(rem_cols) and pass2_cost[ri, ci] < pass2_abstain:
                        orig_r = rem_rows[ri]
                        orig_c = rem_cols[ci]
                        gid = entry_items[orig_c][0]
                        orig_idx = unmapped_det_indices[orig_r]
                        det = detections[orig_idx]
                        assigned[orig_idx] = gid
                        claimed_gids.add(gid)
                        matched_count += 1
                        if multi_agree_flags.get((ri, ci), False):
                            self.witness_graph.multi_agree_accepts += 1
                        previous = self.cut_snapshot.pop(gid)
                        self.gallery.pop(gid, None)
                        self.tracker_id_map[det["tracker_id"]] = gid
                        self.tracker_last_seen[det["tracker_id"]] = frame_idx
                        self._update_entry(
                            gid, det, frame_idx, camera_velocity, frame_for_reid, scale_x, scale_y,
                            force_visual=True, previous_identity=previous,
                        )
        else:
            cost_matrix = np.full((len(unmapped_det_indices), len(entry_items)), 1e6, dtype=np.float32)
            for i, features in enumerate(unmapped_features):
                row_dcosts_s: List[float] = []
                row_has_valid_s = False
                for j, (cand_gid, entry) in enumerate(entry_items):
                    dcost, p3c = _direct_pair_scores(features, entry)
                    if dcost is None:
                        continue
                    row_dcosts_s.append(float(dcost))
                    if p3c is not None and p3c > self.gate_tau:
                        continue
                    if dcost <= self.gate_tau:
                        hint = detections[unmapped_det_indices[i]].get("topology_gid")
                        cost_matrix[i, j] = dcost - (0.02 if hint == cand_gid else 0.0)
                        row_has_valid_s = True
                if self.lowe_margin > 0.0 and row_has_valid_s and len(row_dcosts_s) >= 2:
                    row_dcosts_s.sort()
                    if (row_dcosts_s[1] - row_dcosts_s[0]) < self.lowe_margin:
                        cost_matrix[i, :] = 1e6

            dummy = np.full((len(unmapped_det_indices), len(unmapped_det_indices)),
                            self.gate_tau + 1e-6)
            row_ind, col_ind = linear_sum_assignment(np.column_stack((cost_matrix, dummy)))
            for r, c in zip(row_ind, col_ind):
                if c < len(entry_items):
                    gid = entry_items[c][0]
                    orig_idx = unmapped_det_indices[r]
                    det = detections[orig_idx]
                    assigned[orig_idx] = gid
                    claimed_gids.add(gid)
                    matched_count += 1
                    previous = self.cut_snapshot.pop(gid)
                    self.gallery.pop(gid, None)
                    self.tracker_id_map[det["tracker_id"]] = gid
                    self.tracker_last_seen[det["tracker_id"]] = frame_idx
                    self._update_entry(
                        gid, det, frame_idx, camera_velocity, frame_for_reid, scale_x, scale_y,
                        force_visual=True, previous_identity=previous,
                    )

        # Pass 2B: Scale- & tint-invariant multi-object constellation rescue (on >= 3-object cuts)
        if self.constellation_cut_rescue_enabled:
            matched_count += self._constellation_cut_rescue(
                detections=detections,
                assigned=assigned,
                claimed_gids=claimed_gids,
                frame_idx=frame_idx,
                camera_velocity=camera_velocity,
                frame_for_reid=frame_for_reid,
                scale_x=scale_x,
                scale_y=scale_y,
            )

        for idx in unmapped_det_indices:
            if assigned[idx] is None:
                det = detections[idx]
                native_id = det["tracker_id"]
                new_gid = self._allocate_id()
                assigned[idx] = new_gid
                self.tracker_id_map[native_id] = new_gid
                self.tracker_last_seen[native_id] = frame_idx
                self._update_entry(
                    new_gid, det, frame_idx, camera_velocity, frame_for_reid, scale_x, scale_y, force_visual=True
                )

        return [int(g) for g in assigned], matched_count

    def _update_lost_states(self, frame_idx: int) -> None:
        for gid, entry in list(self.track_bank.items()):
            age = frame_idx - entry["last_seen"]
            entry["lost_frames"] = age
            entry["state"] = "lost" if age else "active"
            if age >= self.intra_reentry_max_age:
                self._remember(gid, entry)
                del self.track_bank[gid]
        for tid, last_seen in list(self.tracker_last_seen.items()):
            if frame_idx - last_seen >= self.tracker_map_max_age:
                self.tracker_last_seen.pop(tid)
                self.tracker_id_map.pop(tid, None)

    def apply_island_mappings(self, proposals, visible_ids, frame_idx):
        accepted = dict(proposals)
        seen_gids = set()
        for t in list(accepted.keys()):
            g = accepted[t]
            if g in seen_gids:
                del accepted[t]
            else:
                seen_gids.add(g)
        while accepted:
            reserved = {self.tracker_id_map[t] for t in visible_ids - accepted.keys()
                        if t in self.tracker_id_map}
            conflicts = [t for t, gid in accepted.items() if gid in reserved]
            if not conflicts:
                break
            for t in conflicts:
                del accepted[t]
        claimed = set(accepted.values())
        for tid, gid in list(self.tracker_id_map.items()):
            if gid in claimed and tid not in accepted:
                del self.tracker_id_map[tid]
                self.tracker_last_seen.pop(tid, None)
        self.tracker_id_map.update(accepted)
        self.tracker_last_seen.update(dict.fromkeys(accepted, frame_idx))
        return accepted

    def process_detections(
        self,
        detections: List[Dict[str, object]],
        frame_idx: int,
        camera_velocity: Tuple[float, float],
        frame_for_reid: Optional[np.ndarray],
        scale_x: float,
        scale_y: float,
        cut_active: bool,
        already_claimed_gids: Optional[set] = None,
        extra_active_witnesses: Optional[List[Dict[str, object]]] = None,
    ) -> Tuple[List[int], int, int]:
        if not detections:
            return [], 0, 0

        if cut_active:
            assigned_ids, matched = self._match_on_cut(
                detections, frame_idx, camera_velocity, frame_for_reid, scale_x, scale_y
            )
            unmatched = len(detections) - matched
            return assigned_ids, matched, unmatched

        assigned: List[Optional[int]] = [None] * len(detections)
        claimed_gids: set = set(already_claimed_gids) if already_claimed_gids else set()
        active_witnesses: List[Dict[str, object]] = list(extra_active_witnesses) if extra_active_witnesses else []
        new_det_indices: List[int] = []

        for idx, det in enumerate(detections):
            tracker_id = det["tracker_id"]
            existing_gid = self.tracker_id_map.get(tracker_id)
            if existing_gid is not None and existing_gid not in claimed_gids:
                assigned[idx] = existing_gid
                claimed_gids.add(existing_gid)
                self.tracker_last_seen[tracker_id] = frame_idx
                self._update_entry(
                    existing_gid, det, frame_idx, camera_velocity, frame_for_reid, scale_x, scale_y, force_visual=False
                )
                active_witnesses.append({
                    "gid": int(existing_gid),
                    "bbox": det["bbox"],
                    "center": det["center"],
                    "class_name": det["class_name"],
                })
            else:
                new_det_indices.append(idx)

        matched_reentry = 0
        if new_det_indices and self.intra_shot_reentry_enabled:
            lost_candidates: List[Tuple[int, Dict[str, object], int]] = []
            for gid_c, ent_c in self.track_bank.items():
                if gid_c in claimed_gids:
                    continue
                age_c = frame_idx - int(ent_c.get("last_seen", frame_idx))
                if age_c < 4 or age_c > self.intra_reentry_max_age:
                    continue
                if int(ent_c.get("observations", 0)) < 2:
                    continue
                if int(ent_c.get("shot", self.shot)) != self.shot:
                    continue
                lost_candidates.append((gid_c, ent_c, age_c))

            if lost_candidates:
                new_features = []
                for orig_idx in new_det_indices:
                    det = detections[orig_idx]
                    feats, _ = self._build_det_features(det, frame_idx, camera_velocity, frame_for_reid, scale_x, scale_y)
                    feats["aspect_ratio"] = det.get("aspect_ratio", 1.0)
                    new_features.append(feats)

                n_new = len(new_det_indices)
                n_lost = len(lost_candidates)
                cost_mat = np.full((n_new, n_lost), 1e6, dtype=np.float32)
                multi_agree_flags: Dict[Tuple[int, int], bool] = {}
                w_cut = self.witness_cut_weight

                for ri, orig_idx in enumerate(new_det_indices):
                    det = detections[orig_idx]
                    feat_r = new_features[ri]
                    det_cx, det_cy = float(det["center"][0]), float(det["center"][1])
                    det_cls = str(det.get("class_name", ""))
                    det_for_vouch = {
                        "bbox": det["bbox"],
                        "class_name": det_cls,
                        "p3": feat_r.get("p3") if feat_r.get("p3") is not None else det.get("p3"),
                        "hsv_hist": feat_r.get("hsv_hist") if feat_r.get("hsv_hist") is not None else det.get("hsv_hist"),
                    }
                    row_dcosts_re: List[float] = []
                    row_accepted_re: List[Tuple[float, int, bool]] = []

                    for ci, (lost_gid, entry, age_c) in enumerate(lost_candidates):
                        ent_cls = str(entry.get("class_name", ""))
                        if det_cls and ent_cls and det_cls != ent_cls:
                            continue

                        lx, ly = float(entry["last_center"][0]), float(entry["last_center"][1])
                        ev = entry.get("ema_v")
                        if ev is not None:
                            dt_damp = 0.5 * min(float(age_c), 6.0)
                            pred_x = lx + float(ev[0]) * dt_damp
                            pred_y = ly + float(ev[1]) * dt_damp
                            disp = min(math.hypot(det_cx - pred_x, det_cy - pred_y), math.hypot(det_cx - lx, det_cy - ly))
                        else:
                            disp = math.hypot(det_cx - lx, det_cy - ly)
                        max_spatial_gate = min(450.0, 100.0 + 18.0 * float(age_c))
                        if disp > max_spatial_gate:
                            continue

                        dcost, p3c = self._direct_pair_scores(feat_r, entry)
                        if dcost is None:
                            continue

                        p_cons = 0.0
                        n_agree = 0
                        if self.witness_graph is not None:
                            p_cons, n_agree, _ = self.witness_graph.compute_consensus_vouch(
                                det=det_for_vouch,
                                active_witnesses=active_witnesses,
                                candidate_gid=lost_gid,
                                active_frame_gids=claimed_gids,
                            )
                            if p_cons < 0.0:
                                continue

                        row_dcosts_re.append(float(dcost))
                        strong_witness = (self.witness_graph is not None and n_agree >= 2 and p_cons >= 0.55)

                        if self.witness_graph is not None and n_agree >= 2 and p_cons >= 0.45:
                            if p3c is not None and p3c > (self.gate_tau + 0.05):
                                continue
                            eff_cost = (1.0 - w_cut) * dcost + w_cut * (1.0 - p_cons)
                            if eff_cost <= (self.gate_tau + 0.025):
                                cost_mat[ri, ci] = eff_cost
                                multi_agree_flags[(ri, ci)] = True
                                row_accepted_re.append((float(eff_cost), ci, strong_witness))
                        else:
                            if p3c is not None:
                                if p3c > self.gate_tau or dcost > self.gate_tau:
                                    continue
                            else:
                                if dcost > min(0.20, self.gate_tau):
                                    continue
                            cost_mat[ri, ci] = dcost
                            row_accepted_re.append((float(dcost), ci, strong_witness))

                    if self.lowe_margin > 0.0 and row_accepted_re and len(row_dcosts_re) >= 2:
                        row_dcosts_re.sort()
                        if (row_dcosts_re[1] - row_dcosts_re[0]) < self.lowe_margin:
                            row_accepted_re.sort(key=lambda t: t[0])
                            best_eff, _, best_sw = row_accepted_re[0]
                            other_sw = any(sw for _, _, sw in row_accepted_re[1:])
                            eff_margin_ok = (
                                len(row_accepted_re) < 2
                                or (row_accepted_re[1][0] - best_eff) >= self.lowe_margin
                            )
                            if not (best_sw and (not other_sw or eff_margin_ok)):
                                cost_mat[ri, :] = 1e6

                abstain_cost = self.gate_tau + 0.025 + 1e-6
                dummy = np.full((n_new, n_new), abstain_cost, dtype=np.float32)
                r_ind, c_ind = linear_sum_assignment(np.column_stack((cost_mat, dummy)))
                for ri, ci in zip(r_ind, c_ind):
                    if ci < n_lost and cost_mat[ri, ci] < abstain_cost:
                        orig_idx = new_det_indices[ri]
                        lost_gid = lost_candidates[ci][0]
                        det = detections[orig_idx]
                        tid = det["tracker_id"]
                        for old_tid, old_gid in list(self.tracker_id_map.items()):
                            if old_gid == lost_gid and old_tid != tid:
                                self.tracker_id_map.pop(old_tid, None)
                                self.tracker_last_seen.pop(old_tid, None)
                        self.tracker_id_map[tid] = lost_gid
                        self.tracker_last_seen[tid] = frame_idx
                        assigned[orig_idx] = lost_gid
                        claimed_gids.add(lost_gid)
                        self._update_entry(
                            lost_gid, det, frame_idx, camera_velocity, frame_for_reid, scale_x, scale_y, force_visual=True
                        )
                        matched_reentry += 1
                        self.intra_shot_reentry_matches += 1
                        if multi_agree_flags.get((ri, ci), False) and self.witness_graph is not None:
                            self.witness_graph.multi_agree_accepts += 1

        for idx in new_det_indices:
            if assigned[idx] is None:
                det = detections[idx]
                tracker_id = det["tracker_id"]
                gid = self._allocate_id()
                self.tracker_id_map[tracker_id] = gid
                self.tracker_last_seen[tracker_id] = frame_idx
                assigned[idx] = gid
                claimed_gids.add(gid)
                self._update_entry(
                    gid, det, frame_idx, camera_velocity, frame_for_reid, scale_x, scale_y, force_visual=False
                )

        return [int(g) for g in assigned], matched_reentry, len(new_det_indices) - matched_reentry


# --- UGW Topology & QUBO Island Solvers ---
class UnbalancedGromovWassersteinManager:
    """Scale- and rotation-invariant FGW topology matcher for hard cuts."""

    def __init__(
        self,
        reg: float = 0.01,
        reg_m: float = 0.1,
        loss_type: str = 'square_loss',
        confidence_threshold_factor: float = 1.5,
        max_iter: int = 200
    ):
        self.reg = max(1e-6, float(reg))
        self.reg_m = max(1e-6, float(reg_m))
        self.loss_type = loss_type
        self.confidence_threshold_factor = max(0.0, float(confidence_threshold_factor))
        self.max_iter = max(10, int(max_iter))
        self.waiting_for_topology = False
        self.wait_frames_elapsed = 0
        self.max_wait_frames = 10
        self.pending_snapshot = None

    def start_wait(self, snapshot: Dict):
        self.waiting_for_topology = True
        self.wait_frames_elapsed = 0
        self.pending_snapshot = snapshot

    def cancel_wait(self):
        self.waiting_for_topology = False
        self.wait_frames_elapsed = 0
        self.pending_snapshot = None

    def solve(
        self,
        active_tracks: Dict[int, Dict],
        new_detections: List[Dict],
        use_entropy_gate: bool = False
    ) -> Dict[int, int]:
        if not POT_AVAILABLE or pot_lib is None:
            return {}

        track_ids = []
        track_centers = []
        track_aspect_ratios = []
        track_hsv_hists = []
        track_classes = []
        for gid, entry in active_tracks.items():
            center = entry.get('last_center', entry.get('center'))
            if center is not None:
                if self.wait_frames_elapsed > 0:
                    ema_v = entry.get('ema_v')
                    if ema_v is not None:
                        center = (center[0] + ema_v[0] * self.wait_frames_elapsed,
                                  center[1] + ema_v[1] * self.wait_frames_elapsed)

                track_ids.append(gid)
                track_centers.append(center)
                track_aspect_ratios.append(entry.get('aspect_ratio', 1.0))
                track_hsv_hists.append(entry.get('hsv_hist'))
                track_classes.append(entry.get('class_name', ''))

        det_centers = []
        det_aspect_ratios = []
        det_hsv_hists = []
        det_classes = []
        for det in new_detections:
            c = det.get('center')
            if c is not None:
                det_centers.append(c)
                bbox = det.get('bbox')
                if bbox is not None:
                    x1b, y1b, x2b, y2b = bbox
                    w = max(1.0, float(x2b - x1b))
                    h = max(1.0, float(y2b - y1b))
                    det_aspect_ratios.append(w / h)
                else:
                    det_aspect_ratios.append(det.get('aspect_ratio', 1.0))
                det_hsv_hists.append(det.get('hsv_hist'))
                det_classes.append(det.get('class_name', ''))

        n_tracks = len(track_centers)
        n_dets = len(det_centers)

        if n_tracks < 2 or n_dets < 2:
            print(f"🧨 UGW GUARD: Insufficient points to form topology (tracks={n_tracks}, dets={n_dets})")
            return {}

        delta = abs(n_tracks - n_dets)
        horizon_penalty = 0.02 * (self.wait_frames_elapsed / 15.0) if self.wait_frames_elapsed > 0 else 0.0
        dynamic_reg_m = self.reg_m + (0.05 * delta) + horizon_penalty

        C1 = scipy_cdist(
            np.array(track_centers, dtype=np.float64),
            np.array(track_centers, dtype=np.float64),
            metric='euclidean'
        )
        C2 = scipy_cdist(
            np.array(det_centers, dtype=np.float64),
            np.array(det_centers, dtype=np.float64),
            metric='euclidean'
        )

        c1_max = float(np.max(C1))
        c2_max = float(np.max(C2))
        if c1_max > 1e-8:
            C1 = C1 / c1_max
        if c2_max > 1e-8:
            C2 = C2 / c2_max

        C1 = np.ascontiguousarray(C1, dtype=np.float64)
        C2 = np.ascontiguousarray(C2, dtype=np.float64)

        track_ar = np.array(track_aspect_ratios, dtype=np.float64).reshape(-1, 1)
        det_ar = np.array(det_aspect_ratios, dtype=np.float64).reshape(1, -1)
        M_ar = np.abs(track_ar - det_ar)
        m_ar_max = float(np.max(M_ar))
        if m_ar_max > 1e-8:
            M_ar = M_ar / m_ar_max

        M_hsv = np.zeros((n_tracks, n_dets), dtype=np.float64)
        has_hsv = False
        for i in range(n_tracks):
            for j in range(n_dets):
                h_t = track_hsv_hists[i]
                h_d = det_hsv_hists[j]
                if h_t is not None and h_d is not None:
                    M_hsv[i, j] = float(cv2.compareHist(
                        h_t.astype(np.float32).reshape(-1, 1),
                        h_d.astype(np.float32).reshape(-1, 1),
                        cv2.HISTCMP_BHATTACHARYYA))
                    has_hsv = True
                else:
                    M_hsv[i, j] = 0.5

        if has_hsv:
            M_raw = 0.25 * M_ar + 0.75 * M_hsv
        else:
            M_raw = M_ar.copy()
        for i in range(n_tracks):
            tc_name = track_classes[i]
            if not tc_name:
                continue
            for j in range(n_dets):
                dc_name = det_classes[j]
                if dc_name and tc_name != dc_name:
                    M_raw[i, j] = 10.0

        M = np.minimum(M_raw, 1.0)
        m_max = float(np.max(M))
        if m_max > 1e-8:
            M = M / m_max
        M = np.ascontiguousarray(M, dtype=np.float64)

        p = np.ones(n_tracks, dtype=np.float64) / n_tracks
        q = np.ones(n_dets, dtype=np.float64) / n_dets

        T = self._run_gw_solver(C1, C2, p, q, dynamic_reg_m, M)
        if T is None:
            return {}

        mapping = self._parse_coupling(T, track_ids, n_tracks, n_dets, use_entropy_gate=use_entropy_gate, M_raw=M_raw)
        return mapping

    def _run_gw_solver(
        self,
        C1: np.ndarray,
        C2: np.ndarray,
        p: np.ndarray,
        q: np.ndarray,
        dynamic_reg_m: float,
        M: Optional[np.ndarray] = None
    ) -> Optional[np.ndarray]:
        T = None
        alpha = 0.15 if M is not None else 0.0

        try:
            res = pot_lib.gromov.fused_unbalanced_gromov_wasserstein(
                C1, C2, p, q,
                reg_marginals=dynamic_reg_m,
                epsilon=self.reg,
                alpha=alpha,
                M=M,
                max_iter=self.max_iter,
                log=False
            )
            T = res[0]
            if T is not None and np.isnan(T).any():
                T = None
        except Exception:
            T = None

        if T is None:
            try:
                T = pot_lib.gromov.gromov_wasserstein(
                    C1, C2, p, q,
                    loss_fun=self.loss_type,
                    log=False
                )
                if T is not None and np.isnan(T).any():
                    T = None
            except Exception:
                T = None

        return T

    def _parse_coupling(
        self,
        T: np.ndarray,
        track_ids: List[int],
        n_tracks: int,
        n_dets: int,
        use_entropy_gate: bool = False,
        M_raw: Optional[np.ndarray] = None,
    ) -> Dict[int, int]:
        mapping: Dict[int, int] = {}

        if T.shape[0] != n_tracks or T.shape[1] != n_dets:
            return mapping

        max_entropy = np.log2(max(n_tracks, 2))
        entropy_threshold = 0.70 * max_entropy
        min_coupling = 0.35 / float(max(n_tracks, n_dets, 1))

        used_tracks: set = set()
        det_order = np.argsort(-np.max(T, axis=0))

        for det_idx in det_order:
            det_idx = int(det_idx)
            if det_idx >= n_dets:
                continue

            col = T[:, det_idx].copy()
            for used in used_tracks:
                col[used] = -1.0

            best_track_row = int(np.argmax(col))
            coupling_strength = float(col[best_track_row])

            if coupling_strength >= min_coupling and best_track_row < n_tracks:
                if M_raw is not None and float(M_raw[best_track_row, det_idx]) > 0.48:
                    continue
                if use_entropy_gate:
                    raw_col = np.maximum(T[:, det_idx].copy(), 1e-12)
                    col_sum = float(np.sum(raw_col))
                    if col_sum > 1e-8:
                        probs = raw_col / col_sum
                        entropy = -float(np.sum(probs * np.log2(probs + 1e-12)))
                        if entropy > entropy_threshold:
                            continue

                mapping[det_idx] = track_ids[best_track_row]
                used_tracks.add(best_track_row)

        return mapping

class QUBOIslandSolver:
    """Exact/SA classical QUBO solver for crowded collision islands."""

    def solve(
        self,
        track_centers: List[Tuple[float, float]],
        det_centers: List[Tuple[float, float]],
        track_aspect_ratios: List[float],
        det_aspect_ratios: List[float],
        track_hsv_hists: List[Optional[np.ndarray]],
        det_hsv_hists: List[Optional[np.ndarray]],
        track_ids: List[int],
        lambda_gw: float = 0.5,
        prior_det_gids: Optional[List[Optional[int]]] = None,
        track_velocities: Optional[List[Optional[Tuple[float, float]]]] = None,
        det_velocities: Optional[List[Optional[Tuple[float, float]]]] = None,
        track_classes: Optional[List[str]] = None,
        det_classes: Optional[List[str]] = None,
        inertia_weight: float = 0.35,
        velocity_weight: float = 0.15,
        track_embeddings: Optional[List[Optional[np.ndarray]]] = None,
        det_embeddings: Optional[List[Optional[np.ndarray]]] = None,
        witness_graph: Optional[WitnessGossipGraph] = None,
        witness_qubo_weight: float = 0.30,
        det_heights: Optional[List[float]] = None,
        external_witnesses: Optional[List[Dict[str, object]]] = None,
        active_frame_gids: Optional[set] = None,
        track_ages: Optional[List[int]] = None,
        track_proto_mats: Optional[List[Optional[np.ndarray]]] = None,
    ) -> Dict[int, int]:

        n = len(track_centers)
        m = len(det_centers)

        if n == 0 or m == 0:
            return {}

        tc = np.array(track_centers, dtype=np.float64)
        dc = np.array(det_centers, dtype=np.float64)

        # Absolute gates must not change when another candidate enters an island.
        base_displacement = 96.0
        if track_ages is not None and len(track_ages) == n:
            max_disp_vec = np.array(
                [min(128.0, base_displacement * (1.0 + 0.16 * max(0, int(age) - 1))) for age in track_ages],
                dtype=np.float64,
            )[:, None]
        else:
            max_disp_vec = np.full((n, 1), base_displacement, dtype=np.float64)
        distance = scipy_cdist(tc, dc)
        eligible = distance <= max_disp_vec
        C_motion = (distance / max_disp_vec) ** 2
        t_ar = np.array(track_aspect_ratios)[:, None]
        d_ar = np.array(det_aspect_ratios)[None, :]
        C_ar = abs(t_ar - d_ar) / np.maximum(np.maximum(t_ar, d_ar), 1e-6)

        C_base = 0.65 * C_motion + 0.35 * C_ar
        for i in range(n):
            age_i = int(track_ages[i]) if (track_ages is not None and i < len(track_ages)) else 1
            t_vec = track_embeddings[i] if track_embeddings is not None else None
            t_mat = track_proto_mats[i] if (track_proto_mats is not None and i < len(track_proto_mats)) else None
            for j in range(m):
                h_t, h_d = track_hsv_hists[i], det_hsv_hists[j]
                hsv_cost = None
                if h_t is not None and h_d is not None and h_t.shape == h_d.shape:
                    hsv_cost = cv2.compareHist(
                        h_t.astype(np.float32).reshape(-1, 1),
                        h_d.astype(np.float32).reshape(-1, 1),
                        cv2.HISTCMP_BHATTACHARYYA,
                    )
                    C_base[i, j] = 0.45 * C_motion[i, j] + 0.20 * C_ar[i, j] + 0.35 * hsv_cost

                d_vec = det_embeddings[j] if det_embeddings is not None else None
                if t_vec is not None and d_vec is not None and t_vec.shape == d_vec.shape:
                    ema_sim = float(np.dot(t_vec, d_vec))
                    if t_mat is not None and t_mat.size > 0:
                        p3_sim = 0.65 * float(np.max(t_mat @ d_vec)) + 0.35 * ema_sim
                    else:
                        p3_sim = ema_sim
                    p3_cost = 1.0 - float(np.clip(p3_sim, -1.0, 1.0))
                    pgid_j = prior_det_gids[j] if (prior_det_gids is not None and j < len(prior_det_gids)) else None
                    p3_max = 0.28 if (age_i > 1 or (prior_det_gids is not None and pgid_j is None)) else 0.35
                    eligible[i, j] &= p3_cost <= p3_max
                    C_base[i, j] = 0.5 * (C_base[i, j] + p3_cost)
                elif hsv_cost is not None:
                    eligible[i, j] &= hsv_cost <= 0.55
        eligible &= C_base <= 0.45

        w_in = max(0.0, float(inertia_weight))
        C_inertia = np.full((n, m), 0.30, dtype=np.float64)
        has_inertia = False
        if prior_det_gids is not None and w_in > 0.0:
            island_gid_set = set(track_ids)
            for j in range(min(m, len(prior_det_gids))):
                pgid = prior_det_gids[j]
                if pgid is not None and pgid in island_gid_set:
                    has_inertia = True
                    for i in range(n):
                        C_inertia[i, j] = 0.0 if track_ids[i] == pgid else 1.0

        w_vel = max(0.0, float(velocity_weight))
        C_vel = np.full((n, m), 0.50, dtype=np.float64)
        has_vel = False
        if track_velocities is not None and det_velocities is not None and w_vel > 0.0:
            for i in range(min(n, len(track_velocities))):
                tv = track_velocities[i]
                if tv is None:
                    continue
                tv_norm = math.hypot(float(tv[0]), float(tv[1]))
                if tv_norm < 1.5:
                    continue
                for j in range(min(m, len(det_velocities))):
                    dv = det_velocities[j]
                    if dv is None:
                        continue
                    dv_norm = math.hypot(float(dv[0]), float(dv[1]))
                    if dv_norm < 1.5:
                        continue
                    cos_sim = (float(tv[0]) * float(dv[0]) + float(tv[1]) * float(dv[1])) / (tv_norm * dv_norm + 1e-8)
                    C_vel[i, j] = 0.5 * (1.0 - max(-1.0, min(1.0, cos_sim)))
                    has_vel = True

        total_w = 1.0
        C = C_base.copy()
        if has_inertia:
            C = C + w_in * C_inertia
            total_w += w_in
        if has_vel:
            C = C + w_vel * C_vel
            total_w += w_vel
        C /= total_w

        if track_classes is not None and det_classes is not None:
            for i in range(min(n, len(track_classes))):
                tc_name = track_classes[i]
                if not tc_name:
                    continue
                for j in range(min(m, len(det_classes))):
                    dc_name = det_classes[j]
                    if dc_name and tc_name != dc_name:
                        eligible[i, j] = False

        w_vouch = max(0.0, float(witness_qubo_weight)) if witness_graph is not None else 0.0
        det_vouch_records: List[Dict[str, object]] = []
        if witness_graph is not None:
            for j in range(m):
                det_vouch_records.append({
                    "class_name": det_classes[j] if (det_classes is not None and j < len(det_classes)) else "",
                    "p3": det_embeddings[j] if (det_embeddings is not None and j < len(det_embeddings)) else None,
                    "hsv_hist": det_hsv_hists[j] if j < len(det_hsv_hists) else None,
                    "height": float(det_heights[j]) if (det_heights is not None and j < len(det_heights)) else 100.0,
                })
            ext_w = external_witnesses or []
            for i in range(n):
                cand_gid = track_ids[i]
                for j in range(m):
                    if not eligible[i, j]:
                        continue
                    p_cons, n_agree, n_queried = witness_graph.compute_consensus_vouch(
                        det=det_vouch_records[j],
                        active_witnesses=ext_w,
                        candidate_gid=cand_gid,
                        active_frame_gids=active_frame_gids,
                        prior_gid=None,
                    )
                    if p_cons < 0.0:
                        eligible[i, j] = False
                        continue
                    if n_queried > 0 and w_vouch > 0.0 and n_agree > 0 and p_cons >= 0.35:
                        C[i, j] = max(0.0, C[i, j] - 0.12 * w_vouch * p_cons)

        if not eligible.any():
            return {}

        penalty = 0.25

        vouch_mat: Optional[np.ndarray] = None
        if witness_graph is not None and w_vouch > 0.0 and n >= 2 and m >= 2:
            elig_cols = [np.flatnonzero(eligible[r]) for r in range(n)]
            det_h_arr = np.array([float(r["height"]) for r in det_vouch_records], dtype=np.float64)
            has_any_vouch = False
            v_mat = np.zeros((n * m, n * m), dtype=np.float64)
            for i in range(n):
                elig_i = elig_cols[i]
                if len(elig_i) == 0:
                    continue
                gi = track_ids[i]
                mem_i = witness_graph.memory.get(gi)
                for k in range(i + 1, n):
                    elig_k = elig_cols[k]
                    if len(elig_k) == 0:
                        continue
                    gk = track_ids[k]
                    mem_k = witness_graph.memory.get(gk)
                    rec_ik = mem_i.get(gk) if mem_i else None
                    rec_ki = mem_k.get(gi) if mem_k else None
                    if rec_ik is None and rec_ki is None:
                        continue

                    sim_ik: Dict[int, float] = {}
                    if rec_ik is not None:
                        for l_np in elig_k:
                            l_int = int(l_np)
                            d_l = det_vouch_records[l_int]
                            t_cls = str(d_l.get("class_name", ""))
                            if t_cls and rec_ik.class_name and t_cls != rec_ik.class_name:
                                continue
                            a_sim = witness_graph._appearance_similarity(d_l["p3"], rec_ik.emb, d_l["hsv_hist"], rec_ik.hsv_hist)
                            if a_sim > 0.0:
                                sim_ik[l_int] = a_sim

                    sim_ki: Dict[int, float] = {}
                    if rec_ki is not None:
                        for j_np in elig_i:
                            j_int = int(j_np)
                            d_j = det_vouch_records[j_int]
                            t_cls = str(d_j.get("class_name", ""))
                            if t_cls and rec_ki.class_name and t_cls != rec_ki.class_name:
                                continue
                            a_sim = witness_graph._appearance_similarity(d_j["p3"], rec_ki.emb, d_j["hsv_hist"], rec_ki.hsv_hist)
                            if a_sim > 0.0:
                                sim_ki[j_int] = a_sim

                    if not sim_ik and not sim_ki:
                        continue

                    for j_np in elig_i:
                        j_int = int(j_np)
                        hj = det_h_arr[j_int]
                        a_ki = sim_ki.get(j_int)
                        e_ij = i * m + j_int
                        for l_np in elig_k:
                            l_int = int(l_np)
                            if j_int == l_int:
                                continue
                            hl = det_h_arr[l_int]
                            a_ik = sim_ik.get(l_int)
                            if a_ik is None and a_ki is None:
                                continue
                            v_ik = 0.0
                            if a_ik is not None:
                                sc_ik = witness_graph._scale_similarity(hl / max(1.0, hj), rec_ik.rel_height_ratio)
                                if sc_ik >= 0.50:
                                    v_ik = max(0.0, min(1.0, rec_ik.trust * (0.75 * a_ik + 0.25 * sc_ik)))
                            v_ki = 0.0
                            if a_ki is not None:
                                sc_ki = witness_graph._scale_similarity(hj / max(1.0, hl), rec_ki.rel_height_ratio)
                                if sc_ki >= 0.50:
                                    v_ki = max(0.0, min(1.0, rec_ki.trust * (0.75 * a_ki + 0.25 * sc_ki)))
                            v_sym = 0.5 * (v_ik + v_ki)
                            if v_sym > 1e-4:
                                e_kl = k * m + l_int
                                v_mat[e_ij, e_kl] = v_sym
                                v_mat[e_kl, e_ij] = v_sym
                                has_any_vouch = True
            if has_any_vouch:
                vouch_mat = v_mat

        D_T = scipy_cdist(tc, tc, metric='euclidean')
        dt_max = float(np.max(D_T))
        if dt_max > 1e-8:
            D_T /= dt_max

        D_D = scipy_cdist(dc, dc, metric='euclidean')
        dd_max = float(np.max(D_D))
        if dd_max > 1e-8:
            D_D /= dd_max


        def energy(pairs):
            return self._evaluate_energy(
                pairs, C, D_T, D_D, lambda_gw, penalty, n, m,
                vouch_mat=vouch_mat,
                lambda_vouch=w_vouch,
            )

        if n * m <= 16:
            best = {}
            best_energy = energy(best)

            def search(row, pairs, used):
                nonlocal best, best_energy
                if row == n:
                    score = energy(pairs)
                    if score < best_energy:
                        best, best_energy = pairs.copy(), score
                    return
                search(row + 1, pairs, used)
                for col in np.flatnonzero(eligible[row]):
                    if col not in used:
                        pairs[row] = col
                        search(row + 1, pairs, used | {col})
                        del pairs[row]

            search(0, {}, set())
        else:
            vouch_adj: Optional[Dict[Tuple[int, int], List[Tuple[int, int, float]]]] = None
            if vouch_mat is not None and w_vouch > 0.0:
                vouch_adj = {}
                nz_a, nz_b = np.nonzero(vouch_mat > 1e-4)
                for ea_np, eb_np in zip(nz_a, nz_b):
                    ea, eb = int(ea_np), int(eb_np)
                    ra, ca = divmod(ea, m)
                    rb, cb = divmod(eb, m)
                    vouch_adj.setdefault((ra, ca), []).append((rb, cb, float(vouch_mat[ea, eb])))

            best = self._solve_sa(
                C, eligible, D_T, D_D, lambda_gw, penalty,
                vouch_adj=vouch_adj, lambda_vouch=w_vouch,
            )

        if witness_graph is not None and vouch_mat is not None and len(best) >= 2:
            b_items = list(best.items())
            for a_idx in range(len(b_items)):
                ri, cj = b_items[a_idx]
                ea = int(ri) * m + int(cj)
                for b_idx in range(a_idx + 1, len(b_items)):
                    rk, cl = b_items[b_idx]
                    if vouch_mat[ea, int(rk) * m + int(cl)] > 1e-4:
                        witness_graph.bidirectional_qubo_hits += 1

        return {col: track_ids[row] for row, col in best.items()}

    def _evaluate_energy(
        self,
        assignment: Dict[int, int],
        C: np.ndarray,
        D_T: np.ndarray,
        D_D: np.ndarray,
        lambda_gw: float,
        penalty: float,
        n: int,
        m: int,
        vouch_mat: Optional[np.ndarray] = None,
        lambda_vouch: float = 0.0,
    ) -> float:
        t_rows = list(assignment.keys())
        d_cols = list(assignment.values())
        k_assigned = len(t_rows)
        e_local = float(np.sum(C[t_rows, d_cols])) if k_assigned > 0 else 0.0
        if k_assigned >= 2:
            diff_mat = D_T[np.ix_(t_rows, t_rows)] - D_D[np.ix_(d_cols, d_cols)]
            e_gw = (lambda_gw * float(np.sum(diff_mat * diff_mat))) / float(max(1, k_assigned - 1))
        else:
            e_gw = 0.0
        e_vouch = 0.0
        if vouch_mat is not None and lambda_vouch > 0.0 and k_assigned >= 2:
            e_idx = [int(r) * m + int(c) for r, c in zip(t_rows, d_cols)]
            v_sum = float(vouch_mat[np.ix_(e_idx, e_idx)].sum())
            e_vouch = -(lambda_vouch * v_sum) / float(max(1, k_assigned - 1))
        e_track = penalty * (n - k_assigned)
        e_det = penalty * (m - k_assigned)
        return e_local + e_gw + e_vouch + e_track + e_det

    def _solve_sa(
        self,
        costs: np.ndarray,
        eligible: np.ndarray,
        D_T: np.ndarray,
        D_D: np.ndarray,
        lambda_gw: float,
        penalty: float,
        vouch_adj: Optional[Dict[Tuple[int, int], List[Tuple[int, int, float]]]] = None,
        lambda_vouch: float = 0.0,
    ) -> Dict[int, int]:
        import random

        rng = random.Random(0)
        n, m = costs.shape
        edges = [(int(r), int(c)) for r, c in zip(*np.nonzero(eligible))]
        if not edges:
            return {}
        rows, cols = linear_sum_assignment(np.column_stack((
            np.where(eligible, costs, 1e6), np.full((n, n), 2 * penalty)
        )))
        current: Dict[int, int] = {int(r): int(c) for r, c in zip(rows, cols) if c < m}

        C_list = costs.tolist()
        DT_list = D_T.tolist()
        DD_list = D_D.tolist()
        elig_list = eligible.tolist()
        use_vouch = bool(vouch_adj) and lambda_vouch > 0.0
        nm_pen = penalty * float(n + m)
        two_pen = 2.0 * penalty

        def _gw_contrib(state: Dict[int, int], r: int, c: int) -> float:
            dt_r = DT_list[r]
            dd_c = DD_list[c]
            s = 0.0
            for rb, cb in state.items():
                diff = dt_r[rb] - dd_c[cb]
                s += diff * diff
            return 2.0 * s

        def _vouch_contrib(state: Dict[int, int], r: int, c: int) -> float:
            nbrs = vouch_adj.get((r, c))
            if not nbrs:
                return 0.0
            s = 0.0
            for rb, cb, vv in nbrs:
                if state.get(rb) == cb:
                    s += vv
            return 2.0 * s

        cur_local = 0.0
        cur_gw_sum = 0.0
        cur_v_sum = 0.0
        cur_items = list(current.items())
        for idx_a, (ra, ca) in enumerate(cur_items):
            cur_local += C_list[ra][ca]
            dt_ra = DT_list[ra]
            dd_ca = DD_list[ca]
            for idx_b in range(idx_a + 1, len(cur_items)):
                rb, cb = cur_items[idx_b]
                diff = dt_ra[rb] - dd_ca[cb]
                cur_gw_sum += 2.0 * diff * diff
            if use_vouch:
                nbrs = vouch_adj.get((ra, ca))
                if nbrs:
                    for rb, cb, vv in nbrs:
                        if current.get(rb) == cb:
                            cur_v_sum += vv

        def _total_score(k_len: int, loc_sum: float, gw_sum: float, v_sum: float) -> float:
            sc = loc_sum + nm_pen - two_pen * k_len
            if k_len >= 2:
                inv_km1 = 1.0 / float(k_len - 1)
                sc += (lambda_gw * gw_sum) * inv_km1
                if use_vouch and v_sum > 0.0:
                    sc -= (lambda_vouch * v_sum) * inv_km1
            return sc

        score = _total_score(len(current), cur_local, cur_gw_sum, cur_v_sum)
        best: Dict[int, int] = {}
        best_score = nm_pen
        if score < best_score:
            best, best_score = current.copy(), score

        steps = min(400, max(120, 20 * n * m))
        num_edges = len(edges)
        for step in range(steps):
            candidate = current.copy()
            cand_local = cur_local
            cand_gw_sum = cur_gw_sum
            cand_v_sum = cur_v_sum

            row, col = edges[rng.randrange(num_edges)]
            old_col = candidate.pop(row, None)
            if old_col is not None:
                cand_local -= C_list[row][old_col]
                cand_gw_sum -= _gw_contrib(candidate, row, old_col)
                if use_vouch:
                    cand_v_sum -= _vouch_contrib(candidate, row, old_col)
            if old_col != col:
                owner = None
                for r_k, c_k in candidate.items():
                    if c_k == col:
                        owner = r_k
                        break
                if owner is not None:
                    del candidate[owner]
                    cand_local -= C_list[owner][col]
                    cand_gw_sum -= _gw_contrib(candidate, owner, col)
                    if use_vouch:
                        cand_v_sum -= _vouch_contrib(candidate, owner, col)
                    if old_col is not None and elig_list[owner][old_col]:
                        cand_local += C_list[owner][old_col]
                        cand_gw_sum += _gw_contrib(candidate, owner, old_col)
                        if use_vouch:
                            cand_v_sum += _vouch_contrib(candidate, owner, old_col)
                        candidate[owner] = old_col
                cand_local += C_list[row][col]
                cand_gw_sum += _gw_contrib(candidate, row, col)
                if use_vouch:
                    cand_v_sum += _vouch_contrib(candidate, row, col)
                candidate[row] = col

            new_score = _total_score(len(candidate), cand_local, cand_gw_sum, cand_v_sum)
            temperature = 0.5 * (0.02 ** (step / steps))
            if new_score <= score or rng.random() < math.exp((score - new_score) / temperature):
                current = candidate
                cur_local = cand_local
                cur_gw_sum = cand_gw_sum
                cur_v_sum = cand_v_sum
                score = new_score
                if score < best_score:
                    best, best_score = current.copy(), score
        return best

def apply_tai_suppression(
    raw_detections: List[Dict[str, object]],
    tracker_id_map: Dict[int, int],
    track_bank: Dict[int, Dict[str, object]],
    conf_thresh: float = 0.50,
    iou_thresh: float = 0.60,
    min_confirmed_obs: int = 3,
) -> Tuple[List[Dict[str, object]], int]:
    if not raw_detections or not tracker_id_map:
        return raw_detections, 0

    confirmed: List[Tuple[str, Tuple[float, float, float, float]]] = []
    for det in raw_detections:
        tid = det.get("tracker_id")
        gid = tracker_id_map.get(tid)
        if gid is None:
            continue
        ent = track_bank.get(gid)
        if ent is not None and int(ent.get("observations", 0)) >= min_confirmed_obs:
            confirmed.append((str(det.get("class_name", "")), det["bbox"]))

    if not confirmed:
        return raw_detections, 0

    kept: List[Dict[str, object]] = []
    suppressed = 0
    for det in raw_detections:
        tid = det.get("tracker_id")
        if tid not in tracker_id_map and float(det.get("conf", 0.0)) < conf_thresh:
            d_cls = str(det.get("class_name", ""))
            d_box = det["bbox"]
            is_dup = False
            for c_cls, c_box in confirmed:
                if d_cls and c_cls and d_cls != c_cls:
                    continue
                if _bbox_iou_xyxy(d_box, c_box) >= iou_thresh:
                    is_dup = True
                    break
            if is_dup:
                suppressed += 1
                continue
        kept.append(det)
    return kept, suppressed


# --- 2-Pass Metadata Tracklet Stitcher ---
class TrackletGraphStitcher:
    """Metadata-only 2-pass global tracklet stitcher (zero raw frames buffered)."""

    def __init__(
        self,
        max_gap: int = 60,
        intra_tau: float = 0.18,
        cross_tau: float = 0.16,
        lowe_margin: float = 0.015,
        cross_max_gap: int = 45,
    ):
        self.max_gap = max(1, int(max_gap))
        self.intra_tau = max(0.01, float(intra_tau))
        self.cross_tau = max(0.01, float(cross_tau))
        self.lowe_margin = max(0.0, float(lowe_margin))
        self.cross_max_gap = min(self.max_gap, max(1, int(cross_max_gap)))

    @staticmethod
    def _median_velocity(frames_boxes: Dict[int, Tuple[float, float, float, float]], frames_sorted: List[int], from_start: bool) -> Tuple[float, float]:
        if len(frames_sorted) < 2:
            return (0.0, 0.0)
        subset = frames_sorted[:5] if from_start else frames_sorted[-5:]
        vxs, vys = [], []
        for idx in range(len(subset) - 1):
            fa, fb = subset[idx], subset[idx + 1]
            dt = max(1, fb - fa)
            xa, ya, wa, ha = frames_boxes[fa]
            xb, yb, wb, hb = frames_boxes[fb]
            cxa, cya = xa + 0.5 * wa, ya + 0.5 * ha
            cxb, cyb = xb + 0.5 * wb, yb + 0.5 * hb
            vxs.append((cxb - cxa) / float(dt))
            vys.append((cyb - cya) / float(dt))
        if not vxs:
            return (0.0, 0.0)
        return (float(np.median(vxs)), float(np.median(vys)))

    @classmethod
    def build_summaries_from_buffer(
        cls,
        mot_trajectory_buffer: Dict[int, Dict[str, object]],
        maturation_frames: int = 3,
    ) -> Dict[int, Dict[str, object]]:
        summaries: Dict[int, Dict[str, object]] = {}
        for tid, info in mot_trajectory_buffer.items():
            rows = info.get("rows") or {}
            n_obs = len(rows)
            if not (info.get("confirmed") or n_obs >= maturation_frames):
                continue
            frames_sorted = sorted(rows.keys())
            if not frames_sorted:
                continue
            t_boxes = info.get("track_boxes") or {f: r[:4] for f, r in rows.items()}
            start_f, end_f = frames_sorted[0], frames_sorted[-1]
            start_box = t_boxes.get(start_f, rows[start_f][:4])
            end_box = t_boxes.get(end_f, rows[end_f][:4])
            start_vel = cls._median_velocity(t_boxes, frames_sorted, from_start=True)
            end_vel = cls._median_velocity(t_boxes, frames_sorted, from_start=False)

            emb_sum = info.get("emb_sum")
            emb_cnt = int(info.get("emb_cnt", 0))
            mean_emb = _safe_normalize((emb_sum / float(emb_cnt)).astype(np.float32)) if (emb_sum is not None and emb_cnt > 0) else None

            hsv_sum = info.get("hsv_sum")
            hsv_cnt = int(info.get("hsv_cnt", 0))
            mean_hsv = None
            if hsv_sum is not None and hsv_cnt > 0:
                hv = (hsv_sum / float(hsv_cnt)).astype(np.float32)
                hn = float(np.linalg.norm(hv))
                mean_hsv = (hv / hn) if hn > 1e-8 else None

            proto_mat = info.get("proto_bank_mat")
            if proto_mat is None and mean_emb is not None:
                proto_mat = mean_emb[None, :]

            w_ratios_raw = info.get("witness_ratios") or {}
            w_neighbors = {
                int(nbr): float(s_val / max(1, c_val))
                for nbr, (s_val, c_val) in w_ratios_raw.items()
                if c_val > 0
            }

            summaries[int(tid)] = {
                "tid": int(tid),
                "class_name": str(info.get("class_name", "")),
                "start_frame": int(start_f),
                "end_frame": int(end_f),
                "shot_start": int(info.get("shot_start", 0)),
                "shot_end": int(info.get("shot_end", 0)),
                "frame_set": set(frames_sorted),
                "start_box": tuple(float(v) for v in start_box),
                "end_box": tuple(float(v) for v in end_box),
                "start_vel": start_vel,
                "end_vel": end_vel,
                "clean_proto_bank": proto_mat,
                "mean_emb": mean_emb,
                "mean_hsv": mean_hsv,
                "cooccurring_gids": set(info.get("cooccurring_gids") or ()),
                "witness_neighbors": w_neighbors,
            }
        return summaries

    @staticmethod
    def _pair_appearance_cost(ta: Dict[str, object], tb: Dict[str, object]) -> Optional[float]:
        ba = ta.get("clean_proto_bank")
        bb = tb.get("clean_proto_bank")
        ma = ta.get("mean_emb")
        mb = tb.get("mean_emb")
        ha = ta.get("mean_hsv")
        hb = tb.get("mean_hsv")

        hsv_sim: Optional[float] = None
        if ha is not None and hb is not None and ha.shape == hb.shape:
            try:
                bhatt = float(cv2.compareHist(
                    ha.astype(np.float32).reshape(-1, 1),
                    hb.astype(np.float32).reshape(-1, 1),
                    cv2.HISTCMP_BHATTACHARYYA,
                ))
                hsv_sim = max(0.0, min(1.0, 1.0 - bhatt))
            except Exception:
                hsv_sim = None

        emb_sim: Optional[float] = None
        if ma is not None and mb is not None and ma.shape == mb.shape:
            mean_sim = float(np.dot(ma, mb))
            if ba is not None and bb is not None and ba.ndim == 2 and bb.ndim == 2 and ba.shape[1] == bb.shape[1]:
                bank_sim = float(np.max(ba @ bb.T))
                emb_sim = 0.65 * bank_sim + 0.35 * mean_sim
            else:
                emb_sim = mean_sim

        if emb_sim is not None and hsv_sim is not None:
            sim_app = 0.85 * emb_sim + 0.15 * hsv_sim
        elif emb_sim is not None:
            sim_app = emb_sim
        elif hsv_sim is not None:
            sim_app = hsv_sim
        else:
            return None
        return 1.0 - float(np.clip(sim_app, -1.0, 1.0))

    @staticmethod
    def _common_witness_agreement(ta: Dict[str, object], tb: Dict[str, object]) -> int:
        wa = ta.get("witness_neighbors") or {}
        wb = tb.get("witness_neighbors") or {}
        if not wa or not wb:
            return 0
        agree = 0
        for nbr in wa.keys() & wb.keys():
            ra = max(0.05, float(wa[nbr]))
            rb = max(0.05, float(wb[nbr]))
            scale_sim = math.exp(-abs(math.log(ra / rb)) / 0.45)
            if scale_sim >= 0.65:
                agree += 1
        return agree

    @staticmethod
    def _mutual_scale_agreement(a1: Dict[str, object], a2: Dict[str, object], b1: Dict[str, object], b2: Dict[str, object]) -> float:
        r_a = (a1.get("witness_neighbors") or {}).get(a2["tid"])
        r_b = (b1.get("witness_neighbors") or {}).get(b2["tid"])
        if r_a is None or r_b is None:
            return 0.0
        scale_sim = math.exp(-abs(math.log(max(0.05, float(r_a)) / max(0.05, float(r_b)))) / 0.45)
        return float(scale_sim) if scale_sim >= 0.65 else 0.0

    def stitch(self, tracklets: Dict[int, Dict[str, object]]) -> Tuple[Dict[int, int], Dict[str, object]]:
        t0 = time.perf_counter()
        if len(tracklets) < 2:
            return {tid: tid for tid in tracklets}, {
                "tracklet_stitches_intra": 0,
                "tracklet_stitches_cross": 0,
                "tracklet_stitch_total_ms": 0.0,
            }

        tids_sorted = sorted(tracklets.keys(), key=lambda k: (tracklets[k]["start_frame"], tracklets[k]["end_frame"], k))

        eligible_edges: Dict[Tuple[int, int], Dict[str, object]] = {}
        cross_raw_by_a: Dict[int, List[Tuple[float, int, int]]] = {}
        cross_raw_by_b: Dict[int, List[Tuple[float, int, int]]] = {}
        cross_candidates: List[Tuple[int, int, float, int, int]] = []

        for tid_a in tids_sorted:
            ta = tracklets[tid_a]
            if len(ta["frame_set"]) < 2:
                continue
            cls_a = ta["class_name"]
            end_a = int(ta["end_frame"])
            shot_end_a = int(ta["shot_end"])
            co_a = ta["cooccurring_gids"]
            xa, ya, wa, ha = ta["end_box"]
            cxa, cya = xa + 0.5 * wa, ya + 0.5 * ha
            vxa, vya = ta["end_vel"]

            for tid_b in tids_sorted:
                if tid_b == tid_a:
                    continue
                tb = tracklets[tid_b]
                start_b = int(tb["start_frame"])
                gap = start_b - end_a
                if gap < 1 or gap > self.max_gap:
                    continue
                if len(tb["frame_set"]) < 2:
                    continue
                if cls_a and tb["class_name"] and cls_a != tb["class_name"]:
                    continue
                if tid_b in co_a or tid_a in tb["cooccurring_gids"]:
                    continue
                if not ta["frame_set"].isdisjoint(tb["frame_set"]):
                    continue

                shot_start_b = int(tb["shot_start"])
                is_intra = (shot_end_a == shot_start_b)

                if is_intra:
                    xb, yb, wb, hb = tb["start_box"]
                    cxb, cyb = xb + 0.5 * wb, yb + 0.5 * hb
                    vxb, vyb = tb["start_vel"]
                    h_ratio = max(ha, hb) / max(1.0, min(ha, hb))
                    if h_ratio > 1.8:
                        continue
                    dt_proj = min(float(gap), 10.0)
                    d_fwd = math.hypot((cxa + vxa * dt_proj) - cxb, (cya + vya * dt_proj) - cyb)
                    d_bwd = math.hypot((cxb - vxb * dt_proj) - cxa, (cyb - vyb * dt_proj) - cya)
                    d_raw = math.hypot(cxa - cxb, cya - cyb)
                    d_kin = min(d_fwd, d_bwd, d_raw)
                    max_disp = min(420.0, 90.0 + 14.0 * float(gap))
                    if d_kin > max_disp:
                        continue

                    app_cost = self._pair_appearance_cost(ta, tb)
                    if app_cost is None:
                        continue
                    n_wit = self._common_witness_agreement(ta, tb)
                    eff_tau = self.intra_tau + (0.03 if n_wit >= 2 else 0.0)
                    if app_cost <= eff_tau:
                        cost = max(0.0, app_cost - (0.03 if n_wit >= 2 else 0.0) + 0.02 * (d_kin / max(1.0, max_disp)))
                        eligible_edges[(tid_a, tid_b)] = {
                            "cost": float(cost),
                            "app_cost": float(app_cost),
                            "gap": int(gap),
                            "is_intra": True,
                            "n_wit": int(n_wit),
                        }
                else:
                    shot_diff = shot_start_b - shot_end_a
                    if shot_diff < 1 or shot_diff > 3 or gap > self.cross_max_gap:
                        continue
                    if len(ta["frame_set"]) < 3 or len(tb["frame_set"]) < 3:
                        continue
                    app_cost = self._pair_appearance_cost(ta, tb)
                    if app_cost is None:
                        continue
                    n_wit = self._common_witness_agreement(ta, tb)
                    cross_raw_by_a.setdefault(tid_a, []).append((float(app_cost), tid_b, n_wit))
                    cross_raw_by_b.setdefault(tid_b, []).append((float(app_cost), tid_a, n_wit))
                    eff_tau = self.cross_tau + (0.02 if n_wit >= 2 else 0.0)
                    if app_cost <= eff_tau:
                        cross_candidates.append((tid_a, tid_b, float(app_cost), int(gap), int(n_wit)))

        for tid_a, tid_b, app_cost, gap, n_wit in cross_candidates:
            strong_w = (n_wit >= 2)
            reject = False
            if self.lowe_margin > 0.0:
                out_list = sorted(cross_raw_by_a.get(tid_a, []), key=lambda t: t[0])
                if len(out_list) >= 2 and (out_list[1][0] - out_list[0][0]) < self.lowe_margin:
                    runner_w = any(w >= 2 for _, tb_o, w in out_list if tb_o != tid_b)
                    if not (strong_w and not runner_w):
                        reject = True
                if not reject:
                    in_list = sorted(cross_raw_by_b.get(tid_b, []), key=lambda t: t[0])
                    if len(in_list) >= 2 and (in_list[1][0] - in_list[0][0]) < self.lowe_margin:
                        runner_w = any(w >= 2 for _, ta_o, w in in_list if ta_o != tid_a)
                        if not (strong_w and not runner_w):
                            reject = True
            if not reject:
                cost = max(0.0, app_cost - (0.02 if strong_w else 0.0))
                eligible_edges[(tid_a, tid_b)] = {
                    "cost": float(cost),
                    "app_cost": float(app_cost),
                    "gap": int(gap),
                    "is_intra": False,
                    "n_wit": int(n_wit),
                }

        if not eligible_edges:
            elapsed_ms = (time.perf_counter() - t0) * 1000.0
            return {tid: tid for tid in tracklets}, {
                "tracklet_stitches_intra": 0,
                "tracklet_stitches_cross": 0,
                "tracklet_stitch_total_ms": round(elapsed_ms, 4),
            }

        preds_all = sorted({a for a, _ in eligible_edges})
        succs_all = sorted({b for _, b in eligible_edges})
        adj_p: Dict[int, List[int]] = {}
        adj_s: Dict[int, List[int]] = {}
        for a, b in eligible_edges:
            adj_p.setdefault(a, []).append(b)
            adj_s.setdefault(b, []).append(a)

        visited_p: set = set()
        selected_pairs: List[Tuple[int, int, Dict[str, object]]] = []
        abstain_cost = max(self.intra_tau + 0.03, self.cross_tau + 0.02) + 0.05

        for p0 in preds_all:
            if p0 in visited_p:
                continue
            comp_p: List[int] = []
            comp_s: List[int] = []
            seen_s: set = set()
            stack_p = [p0]
            visited_p.add(p0)
            while stack_p:
                cur_p = stack_p.pop()
                comp_p.append(cur_p)
                for nb_s in adj_p.get(cur_p, []):
                    if nb_s not in seen_s:
                        seen_s.add(nb_s)
                        comp_s.append(nb_s)
                        for nb_p in adj_s.get(nb_s, []):
                            if nb_p not in visited_p:
                                visited_p.add(nb_p)
                                stack_p.append(nb_p)

            np_len, ns_len = len(comp_p), len(comp_s)
            cost_mat = np.full((np_len, ns_len), 1e6, dtype=np.float64)
            elig_mat = np.zeros((np_len, ns_len), dtype=bool)
            for ri, pa in enumerate(comp_p):
                for ci, sb in enumerate(comp_s):
                    e_info = eligible_edges.get((pa, sb))
                    if e_info is not None:
                        cost_mat[ri, ci] = e_info["cost"]
                        elig_mat[ri, ci] = True

            solved_pairs: Dict[int, int] = {}
            used_qubo = False
            if np_len >= 2 and ns_len >= 2 and np_len * ns_len <= 16:
                pair_bonus: Dict[Tuple[int, int, int, int], float] = {}
                for r1 in range(np_len):
                    for r2 in range(r1 + 1, np_len):
                        ta1, ta2 = tracklets[comp_p[r1]], tracklets[comp_p[r2]]
                        for c1 in np.flatnonzero(elig_mat[r1]):
                            c1i = int(c1)
                            tb1 = tracklets[comp_s[c1i]]
                            for c2 in np.flatnonzero(elig_mat[r2]):
                                c2i = int(c2)
                                if c1i == c2i:
                                    continue
                                tb2 = tracklets[comp_s[c2i]]
                                m_ag = self._mutual_scale_agreement(ta1, ta2, tb1, tb2)
                                if m_ag > 0.0:
                                    pair_bonus[(r1, c1i, r2, c2i)] = 0.04 * m_ag
                if pair_bonus:
                    used_qubo = True
                    best_assign: Dict[int, int] = {}
                    best_e = float(np_len) * abstain_cost

                    def _eval_q(assign: Dict[int, int]) -> float:
                        items = list(assign.items())
                        k = len(items)
                        e_val = sum(cost_mat[r, c] for r, c in items) + abstain_cost * float(np_len - k)
                        for ia in range(k):
                            ra, ca = items[ia]
                            for ib in range(ia + 1, k):
                                rb, cb = items[ib]
                                key = (ra, ca, rb, cb) if ra < rb else (rb, cb, ra, ca)
                                e_val -= pair_bonus.get(key, 0.0)
                        return e_val

                    def _search(row_i: int, cur_a: Dict[int, int], used_c: set) -> None:
                        nonlocal best_assign, best_e
                        if row_i == np_len:
                            sc = _eval_q(cur_a)
                            if sc < best_e:
                                best_e = sc
                                best_assign = cur_a.copy()
                            return
                        _search(row_i + 1, cur_a, used_c)
                        for c_np in np.flatnonzero(elig_mat[row_i]):
                            ci_v = int(c_np)
                            if ci_v not in used_c:
                                cur_a[row_i] = ci_v
                                _search(row_i + 1, cur_a, used_c | {ci_v})
                                del cur_a[row_i]

                    _search(0, {}, set())
                    solved_pairs = best_assign

            if not used_qubo:
                dummy = np.full((np_len, np_len), abstain_cost, dtype=np.float64)
                r_ind, c_ind = linear_sum_assignment(np.column_stack((cost_mat, dummy)))
                for ri, ci in zip(r_ind, c_ind):
                    if ci < ns_len and elig_mat[ri, ci] and cost_mat[ri, ci] < abstain_cost:
                        solved_pairs[int(ri)] = int(ci)

            for ri, ci in solved_pairs.items():
                pa, sb = comp_p[ri], comp_s[ci]
                selected_pairs.append((pa, sb, eligible_edges[(pa, sb)]))

        selected_pairs.sort(key=lambda item: (item[2]["gap"], item[2]["cost"]))
        parent: Dict[int, int] = {tid: tid for tid in tracklets}
        root_frames: Dict[int, set] = {tid: set(t["frame_set"]) for tid, t in tracklets.items()}
        root_cooccur: Dict[int, set] = {tid: set(t["cooccurring_gids"]) for tid, t in tracklets.items()}
        root_members: Dict[int, set] = {tid: {tid} for tid in tracklets}

        def _find(x: int) -> int:
            while parent[x] != x:
                parent[x] = parent[parent[x]]
                x = parent[x]
            return x

        stitches_intra = 0
        stitches_cross = 0
        for tid_a, tid_b, e_info in selected_pairs:
            ra, rb = _find(tid_a), _find(tid_b)
            if ra == rb:
                continue
            if not root_frames[ra].isdisjoint(root_frames[rb]):
                continue
            if not root_cooccur[ra].isdisjoint(root_members[rb]) or not root_cooccur[rb].isdisjoint(root_members[ra]):
                continue
            if min(root_frames[rb]) < min(root_frames[ra]):
                ra, rb = rb, ra
            parent[rb] = ra
            root_frames[ra].update(root_frames[rb])
            root_cooccur[ra].update(root_cooccur[rb])
            root_members[ra].update(root_members[rb])
            if e_info["is_intra"]:
                stitches_intra += 1
            else:
                stitches_cross += 1

        id_remap = {tid: _find(tid) for tid in tracklets}
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        return id_remap, {
            "tracklet_stitches_intra": stitches_intra,
            "tracklet_stitches_cross": stitches_cross,
            "tracklet_stitch_total_ms": round(elapsed_ms, 4),
        }


PURGATORY_CONFIRM_CONF = 0.45


@dataclass
class TrackOutput:

    x1: float
    y1: float
    x2: float
    y2: float
    track_id: int
    class_id: int
    class_name: str
    conf: float

@dataclass

# --- Engine Profiles & Production Orchestrator ---
class V5ProfileConfig:
    """Configuration profile for GlyphMotion v5.0 / v4.5 / v4.0 engine modes."""

    name: str
    tracker: str = "botsort.yaml"
    v5_enabled: bool = True
    shared_gmc: bool = True
    witness_gossip: bool = True
    witness_max_hops: int = 2
    witness_hop_decay: float = 0.65
    witness_radius: float = 450.0
    witness_qubo_weight: float = 0.30
    witness_cut_weight: float = 0.35
    occlusion_freeze_iou: float = 0.25
    lowe_margin: float = 0.015
    tai_conf_thresh: float = 0.50
    tai_iou_thresh: float = 0.60
    constellation_cut_rescue: bool = True
    intra_shot_reentry: bool = True
    intra_reentry_max_age: int = 35
    tracker_map_max_age: int = 45
    lambda_gw: float = 0.5
    inertia_weight: float = 0.35
    velocity_weight: float = 0.15
    collision_iou_thresh: float = 0.45
    island_radius: float = 150.0
    tracklet_stitch: bool = True
    stitch_max_gap: int = 60
    stitch_intra_tau: float = 0.18
    stitch_cross_tau: float = 0.16
    maturation_frames: int = 3
    purgatory_mode: str = "mature_flush"
    infer_batch_size: Optional[int] = None
    use_fp16: bool = True


V5_PROFILES: Dict[str, V5ProfileConfig] = {
    "flagship": V5ProfileConfig(
        name="flagship",
        tracker="botsort.yaml",
        shared_gmc=True,
        collision_iou_thresh=0.45,
        tracklet_stitch=True,
        intra_shot_reentry=False,
    ),
    "fast": V5ProfileConfig(
        name="fast",
        tracker="bytetrack.yaml",
        shared_gmc=False,
        collision_iou_thresh=0.25,
        tracklet_stitch=True,
    ),
    "online": V5ProfileConfig(
        name="online",
        tracker="botsort.yaml",
        shared_gmc=True,
        collision_iou_thresh=0.45,
        tracklet_stitch=False,
        purgatory_mode="bypass",
    ),
    "legacy_v45": V5ProfileConfig(
        name="legacy_v45",
        tracker="tracktrack_fast",
        v5_enabled=False,
        shared_gmc=False,
        witness_gossip=False,
        constellation_cut_rescue=False,
        intra_shot_reentry=False,
        tracklet_stitch=False,
        purgatory_mode="bypass",
    ),
    "legacy_v40": V5ProfileConfig(
        name="legacy_v40",
        tracker="botsort.yaml",
        v5_enabled=False,
        shared_gmc=False,
        witness_gossip=False,
        constellation_cut_rescue=False,
        intra_shot_reentry=False,
        tracklet_stitch=False,
        purgatory_mode="bypass",
        infer_batch_size=1,
        use_fp16=False,
    ),
}


# Build cached no-GMC tracker YAML copies in the temp folder for fast profiles
def resolve_tracker_config(tracker_spec: str) -> str:
    spec = (tracker_spec or "botsort.yaml").strip()
    if spec not in ("tracktrack_fast", "botsort_fast"):
        return spec
    base_name = "tracktrack.yaml" if spec == "tracktrack_fast" else "botsort.yaml"
    try:
        import ultralytics

        src_yaml = pathlib.Path(ultralytics.__file__).parent / "cfg" / "trackers" / base_name
        if src_yaml.is_file():
            cache_dir = os.path.join(tempfile.gettempdir(), "glyphmotion_tracker_cfg")
            os.makedirs(cache_dir, exist_ok=True)
            fast_yaml = os.path.join(cache_dir, f"{spec}.yaml")
            text = src_yaml.read_text(encoding="utf-8")
            updated = re.sub(r"^(gmc_method:\s*).*$", r"\1none", text, flags=re.MULTILINE)
            fast_path = pathlib.Path(fast_yaml)
            if not fast_path.exists() or fast_path.read_text(encoding="utf-8") != updated:
                fast_path.write_text(updated, encoding="utf-8")
            return fast_yaml
        # Fall back to botsort_fast if this Ultralytics install does not bundle tracktrack.yaml
        if spec == "tracktrack_fast":
            print(f"⚠️ [WARNING] {base_name} not found in installed ultralytics; falling back to botsort_fast.")
            return resolve_tracker_config("botsort_fast")
    except Exception:
        pass
    return base_name


def build_tracker_instance(tracker_path: str, device_to_use: str, frame_rate: float = 30.0, frame_w: int = 1920):
    from ultralytics.trackers.track import TRACKER_MAP
    from ultralytics.utils import IterableSimpleNamespace, YAML
    from ultralytics.utils.checks import check_yaml

    cfg_path = check_yaml(tracker_path)
    cfg = IterableSimpleNamespace(**YAML.load(cfg_path))
    cfg.device = device_to_use
    tracker_cls: Any = TRACKER_MAP[cfg.tracker_type]
    sig_params = inspect.signature(tracker_cls.__init__).parameters
    tracker_kwargs: Dict[str, Any] = {"args": cfg}
    if "frame_rate" in sig_params:
        tracker_kwargs["frame_rate"] = int(round(frame_rate))
    tracker_inst: Any = tracker_cls(**tracker_kwargs)

    use_gmc_img = str(getattr(cfg, "gmc_method", "none")).lower() != "none"
    tracker_inst._last_gmc_warp = None
    if use_gmc_img and hasattr(tracker_inst, "gmc") and hasattr(tracker_inst.gmc, "apply"):
        _gmc_obj = tracker_inst.gmc
        _orig_gmc_apply = _gmc_obj.apply
        _env_ds = os.getenv("OT_GMC_DOWNSCALE", "").strip()
        if _env_ds.isdigit() and int(_env_ds) >= 1:
            _fast_ds = int(_env_ds)
        else:
            _fast_ds = max(2, int(round(max(1, int(frame_w)) / 480.0))) if int(frame_w) >= 1280 else int(getattr(_gmc_obj, "downscale", 2) or 2)
        _use_fast_pre_resize = (
            str(getattr(_gmc_obj, "method", "")).lower() == "sparseoptflow"
            and _fast_ds >= 2
        )
        if _use_fast_pre_resize:
            _gmc_obj.downscale = 1

        def _wrapped_gmc_apply(raw_frame, *gmc_args, _orig=_orig_gmc_apply, _inst=tracker_inst, _ds=_fast_ds, _fast=_use_fast_pre_resize, **gmc_kwargs):
            if _fast and raw_frame is not None and isinstance(raw_frame, np.ndarray) and raw_frame.ndim == 3:
                fh, fw = raw_frame.shape[:2]
                sw = max(64, fw // _ds)
                sh = max(64, fh // _ds)
                # Resize BGR BEFORE grayscale conversion (16x fewer pixels converted at 1080p)
                small_bgr = cv2.resize(raw_frame, (sw, sh), interpolation=cv2.INTER_LINEAR)
                warp = _orig(small_bgr, *gmc_args, **gmc_kwargs)
                if warp is not None:
                    try:
                        arr = np.asarray(warp, dtype=np.float64).copy()
                        if arr.shape == (2, 3):
                            arr[0, 2] *= _ds
                            arr[1, 2] *= _ds
                            _inst._last_gmc_warp = arr.copy()
                            return arr.astype(np.float32, copy=False)
                    except Exception:
                        _inst._last_gmc_warp = None
                return warp

            warp = _orig(raw_frame, *gmc_args, **gmc_kwargs)
            if warp is not None:
                try:
                    arr = np.asarray(warp, dtype=np.float64)
                    if arr.shape == (2, 3):
                        _inst._last_gmc_warp = arr.copy()
                except Exception:
                    _inst._last_gmc_warp = None
            return warp

        _gmc_obj.apply = _wrapped_gmc_apply
        if hasattr(tracker_inst, "reset"):
            _orig_reset = tracker_inst.reset

            def _wrapped_reset(*r_args, _orig=_orig_reset, _inst=tracker_inst, **r_kwargs):
                _inst._last_gmc_warp = None
                return _orig(*r_args, **r_kwargs)

            tracker_inst.reset = _wrapped_reset
    return tracker_inst, use_gmc_img


def _is_box_in_roi(box_coords: Tuple[float, float, float, float], roi_coords: Optional[dict], frame_w: int, frame_h: int) -> bool:
    if roi_coords is None:
        return True
    x1, y1, x2, y2 = box_coords
    cx = 0.5 * (x1 + x2)
    cy = 0.5 * (y1 + y2)
    rx1 = roi_coords["x"] * frame_w
    ry1 = roi_coords["y"] * frame_h
    rx2 = (roi_coords["x"] + roi_coords["width"]) * frame_w
    ry2 = (roi_coords["y"] + roi_coords["height"]) * frame_h
    return (rx1 <= cx <= rx2) and (ry1 <= cy <= ry2)


class GlyphMotionV5Engine:
    """Production stateful tracking engine supporting v5.0, v4.5, and v4.0 profiles."""

    def __init__(
        self,
        profile: str = "flagship",
        model: Any = None,
        device: str = "cuda",
        frame_w: int = 1920,
        frame_h: int = 1080,
        fps: float = 30.0,
        allowed_classes: Optional[Iterable[str]] = None,
        all_classes: bool = False,
        roi_coords: Optional[dict] = None,
        names_map: Optional[Dict[int, str]] = None,
        **overrides: Any,
    ):
        _ensure_runtime_imports(silent=True)
        prof_key = (profile or "flagship").strip().lower()
        if prof_key not in V5_PROFILES:
            raise ValueError(f"Unknown v5 profile '{profile}'. Valid profiles: {sorted(V5_PROFILES.keys())}")
        base_cfg = replace(V5_PROFILES[prof_key])
        for k, v in overrides.items():
            if v is not None and hasattr(base_cfg, k):
                setattr(base_cfg, k, v)
        self.config: V5ProfileConfig = base_cfg

        self.device = device
        self.frame_w = max(2, int(frame_w))
        self.frame_h = max(2, int(frame_h))
        self.fps = float(fps) if (fps and fps > 0) else 30.0
        self.all_classes = bool(all_classes) or (allowed_classes is None)
        self.allowed_classes_set = set(allowed_classes) if allowed_classes is not None else set()
        self.roi_coords = roi_coords
        self.names_map: Dict[int, str] = dict(names_map) if names_map is not None else {}

        self.appearance: Optional[P3Appearance] = None
        if model is not None:
            self.attach_model(model)

        self._init_components()

    def attach_model(self, model: Any) -> None:
        self.close()
        if hasattr(model, "names") and isinstance(model.names, dict) and model.names:
            self.names_map = dict(model.names)
        if self.config.v5_enabled:
            self.appearance = P3Appearance(model)

    def _init_components(self) -> None:
        cfg = self.config
        self.resolved_tracker = resolve_tracker_config(cfg.tracker)
        self.tracker_inst, self.tracker_uses_gmc_img = build_tracker_instance(
            self.resolved_tracker, self.device, frame_rate=self.fps, frame_w=self.frame_w
        )

        self.witness_graph: Optional[WitnessGossipGraph] = None
        self.scene_cut_detector: Optional[SceneCutDetector] = None
        self.ego_motion: Optional[EgoMotionEstimator] = None
        self.reid_manager: Optional[SemanticReIDManager] = None
        self.transition_classifier: Optional[TransitionClassifier] = None
        self.ugw_manager: Optional[UnbalancedGromovWassersteinManager] = None
        self.qubo_solver: Optional[QUBOIslandSolver] = None

        if cfg.v5_enabled:
            if cfg.witness_gossip:
                self.witness_graph = WitnessGossipGraph(
                    max_hops=cfg.witness_max_hops,
                    hop_decay=cfg.witness_hop_decay,
                    radius=cfg.witness_radius,
                    occlusion_freeze_iou=cfg.occlusion_freeze_iou,
                )
            self.scene_cut_detector = SceneCutDetector(
                hist_bins=32,
                diff_threshold=SEMANTIC_REID_HIST_DIFF_THRESHOLD,
                hist_corr_threshold=SEMANTIC_REID_HIST_CORR_THRESHOLD,
                min_gap=5,
            )
            self.ego_motion = EgoMotionEstimator(update_interval=SEMANTIC_REID_EGO_INTERVAL)
            self.reid_manager = SemanticReIDManager(
                gate_tau=SEMANTIC_REID_GATE_TAU,
                cut_window=SEMANTIC_REID_CUT_WINDOW,
                max_age=SEMANTIC_REID_MAX_AGE,
                ema_window=SEMANTIC_REID_EMA_WINDOW,
                visual_update_interval=SEMANTIC_REID_VISUAL_UPDATE_INTERVAL,
                min_conf=SEMANTIC_REID_MIN_CONF,
                lost_max_frames=SEMANTIC_REID_LOST_MAX_FRAMES,
                frame_w=self.frame_w,
                frame_h=self.frame_h,
                witness_graph=self.witness_graph,
                witness_cut_weight=cfg.witness_cut_weight,
                tracker_map_max_age=cfg.tracker_map_max_age,
                intra_reentry_max_age=cfg.intra_reentry_max_age,
                intra_shot_reentry_enabled=cfg.intra_shot_reentry,
                occlusion_freeze_iou=cfg.occlusion_freeze_iou,
                lowe_margin=cfg.lowe_margin,
                constellation_cut_rescue_enabled=cfg.constellation_cut_rescue,
            )
            self.transition_classifier = TransitionClassifier(history_size=15)
            if POT_AVAILABLE:
                self.ugw_manager = UnbalancedGromovWassersteinManager(
                    reg=0.01, reg_m=0.1, confidence_threshold_factor=1.5
                )
            self.qubo_solver = QUBOIslandSolver()

        self._reset_runtime_state()

    def _reset_runtime_state(self) -> None:
        self._prev_det_bboxes_for_gmc: Optional[List[Tuple[float, float, float, float]]] = None
        self._prev_tracker_centers: Dict[int, Tuple[float, float]] = {}
        self._last_hard_cut_frame: int = -1000
        self._unique_ids_online: set = set()
        self._scene_cuts: int = 0
        self._tai_suppressed_spawns: int = 0
        self._stitch_telemetry: Dict[str, Any] = {
            "tracklet_stitches_intra": 0,
            "tracklet_stitches_cross": 0,
            "tracklet_stitch_total_ms": 0.0,
        }
        self._trajectory_buffer: Dict[int, Dict[str, Any]] = {}

    def close(self) -> None:
        if self.appearance is not None:
            self.appearance.close()
            self.appearance = None

    def extract_embeddings(self, results_list: List[Any], batch_imgs: List[np.ndarray]) -> List[Optional[np.ndarray]]:
        if self.appearance is None or not self.appearance.enabled:
            return [None] * len(batch_imgs)
        out: List[Optional[np.ndarray]] = []
        for i, res in enumerate(results_list):
            if res is not None and getattr(res, "boxes", None) is not None:
                out.append(self.appearance.embeddings(i, res.boxes.xyxy, batch_imgs[i]))
            else:
                out.append(None)
        self.appearance.features = None
        return out

    @staticmethod
    def _unpack_boxes(yolo_results: Any):
        if yolo_results is None:
            return None, None
        if hasattr(yolo_results, "boxes"):
            boxes = yolo_results.boxes
            names = getattr(yolo_results, "names", None)
            if boxes is None:
                return None, names
            if hasattr(boxes, "cpu"):
                return boxes.cpu().numpy(), names
            return boxes, names
        return yolo_results, None

    def update(
        self,
        frame_bgr: np.ndarray,
        yolo_results: Any,
        frame_idx: int,
        embeddings: Optional[np.ndarray] = None,
        original_frame: Optional[np.ndarray] = None,
    ) -> List[TrackOutput]:
        frame_h, frame_w = frame_bgr.shape[:2]
        self.frame_w = frame_w
        self.frame_h = frame_h
        if self.reid_manager is not None:
            self.reid_manager.frame_w = frame_w
            self.reid_manager.frame_h = frame_h

        if embeddings is None and self.appearance is not None and self.appearance.enabled:
            if yolo_results is not None and hasattr(yolo_results, "boxes") and yolo_results.boxes is not None:
                embeddings = self.appearance.embeddings(0, yolo_results.boxes.xyxy, frame_bgr)

        det_boxes_np, res_names = self._unpack_boxes(yolo_results)
        if res_names and not self.names_map:
            self.names_map = dict(res_names)

        cfg = self.config

        curr_gray = None
        try:
            curr_gray = cv2.cvtColor(
                cv2.resize(frame_bgr, (320, 180), interpolation=cv2.INTER_LINEAR),
                cv2.COLOR_BGR2GRAY,
            )
        except Exception:
            pass

        if not cfg.v5_enabled:
            outputs: List[TrackOutput] = []
            if det_boxes_np is not None:
                tracks = self.tracker_inst.update(det_boxes_np, frame_bgr if self.tracker_uses_gmc_img else None)
                if len(tracks) > 0:
                    for row in tracks:
                        cls_id = int(row[6])
                        class_name = self.names_map.get(cls_id, str(cls_id))
                        if not self.all_classes and class_name not in self.allowed_classes_set:
                            continue
                        x1, y1, x2, y2 = float(row[0]), float(row[1]), float(row[2]), float(row[3])
                        if self.roi_coords is not None and not _is_box_in_roi((x1, y1, x2, y2), self.roi_coords, frame_w, frame_h):
                            continue
                        tid = int(row[4])
                        conf = float(row[5])
                        self._unique_ids_online.add(tid)
                        outputs.append(TrackOutput(x1, y1, x2, y2, tid, cls_id, class_name, conf))
            return outputs

        reid_manager = self.reid_manager
        witness_graph = self.witness_graph
        ugw_manager = self.ugw_manager
        qubo_solver = self.qubo_solver
        ego_motion = self.ego_motion

        transition_state = "CONTINUOUS"
        pre_inference_intensity = 0.0
        if self.transition_classifier is not None:
            try:
                transition_state, pre_inference_intensity = self.transition_classifier.update_and_classify(frame_bgr)
            except Exception:
                transition_state = "CONTINUOUS"

        scene_cut = False
        if self.scene_cut_detector is not None and curr_gray is not None:
            approx_objs = int(len(det_boxes_np)) if det_boxes_np is not None else 0
            scene_cut = self.scene_cut_detector.update(curr_gray, approx_objs, frame_idx)

        hard_cut_now = bool(scene_cut or (transition_state == "HARD_CUT" and (frame_idx - self._last_hard_cut_frame) >= 3))

        # Multi-object spatial-continuity veto against false hard-cut resets
        if (
            hard_cut_now
            and self._prev_det_bboxes_for_gmc is not None
            and len(self._prev_det_bboxes_for_gmc) >= 3
            and det_boxes_np is not None
            and len(det_boxes_np) >= 3
        ):
            curr_xyxy = det_boxes_np.xyxy
            n_prev_b = len(self._prev_det_bboxes_for_gmc)
            n_curr_b = len(curr_xyxy)
            cand_pairs = []
            for ip in range(n_prev_b):
                pb = self._prev_det_bboxes_for_gmc[ip]
                for ic in range(n_curr_b):
                    cb = (float(curr_xyxy[ic][0]), float(curr_xyxy[ic][1]), float(curr_xyxy[ic][2]), float(curr_xyxy[ic][3]))
                    iou_v = _bbox_iou_xyxy(pb, cb)
                    if iou_v >= 0.55:
                        cand_pairs.append((iou_v, ip, ic))
            if len(cand_pairs) >= 3:
                cand_pairs.sort(key=lambda t: t[0], reverse=True)
                used_p, used_c = set(), set()
                matched_high_iou = 0
                for _, ip, ic in cand_pairs:
                    if ip not in used_p and ic not in used_c:
                        used_p.add(ip)
                        used_c.add(ic)
                        matched_high_iou += 1
                if matched_high_iou >= 3 and (matched_high_iou / float(min(n_prev_b, n_curr_b))) >= 0.60:
                    hard_cut_now = False
                    transition_state = "CONTINUOUS"

        if hard_cut_now and reid_manager is not None:
            self._last_hard_cut_frame = frame_idx
            reid_manager.start_cut(frame_idx)
            self.tracker_inst.reset()
            self._scene_cuts += 1
            transition_state = "HARD_CUT"
            self._prev_tracker_centers.clear()

        raw_detections: List[Dict[str, Any]] = []
        track_ids_raw: set = set()
        self.tracker_inst._last_gmc_warp = None
        if det_boxes_np is not None:
            tracks = self.tracker_inst.update(det_boxes_np, frame_bgr if self.tracker_uses_gmc_img else None)
            if len(tracks) > 0:
                for row in tracks:
                    cls_id = int(row[6])
                    class_name = self.names_map.get(cls_id, str(cls_id))
                    if not self.all_classes and class_name not in self.allowed_classes_set:
                        continue
                    x1, y1, x2, y2 = float(row[0]), float(row[1]), float(row[2]), float(row[3])
                    if self.roi_coords is not None and not _is_box_in_roi((x1, y1, x2, y2), self.roi_coords, frame_w, frame_h):
                        continue
                    track_id = int(row[4])
                    conf = float(row[5])
                    w = max(1.0, x2 - x1)
                    h = max(1.0, y2 - y1)
                    cx, cy = x1 + w / 2.0, y1 + h / 2.0

                    screen_velocity = None
                    if track_id in self._prev_tracker_centers:
                        px, py = self._prev_tracker_centers[track_id]
                        screen_velocity = (cx - px, cy - py)

                    det_hsv = _extract_crop_hsv_hist(frame_bgr, (x1, y1, x2, y2))
                    p3_vec = None
                    if embeddings is not None and len(row) > 7:
                        det_row_idx = int(row[-1])
                        if 0 <= det_row_idx < len(embeddings):
                            p3_vec = embeddings[det_row_idx]
                    raw_detections.append({
                        "tracker_id": track_id,
                        "p3": p3_vec,
                        "class_id": cls_id,
                        "class_name": class_name,
                        "cls": cls_id,
                        "conf": conf,
                        "bbox": (x1, y1, x2, y2),
                        "center": (cx, cy),
                        "aspect_ratio": w / h,
                        "hsv_hist": det_hsv,
                        "screen_velocity": screen_velocity,
                    })
                    track_ids_raw.add(track_id)

        if reid_manager is not None and raw_detections:
            raw_detections, tai_sup_cnt = apply_tai_suppression(
                raw_detections,
                reid_manager.tracker_id_map,
                reid_manager.track_bank,
                conf_thresh=cfg.tai_conf_thresh,
                iou_thresh=cfg.tai_iou_thresh,
            )
            if tai_sup_cnt > 0:
                self._tai_suppressed_spawns += tai_sup_cnt
                track_ids_raw = {d["tracker_id"] for d in raw_detections}

        if raw_detections:
            n_rd = len(raw_detections)
            max_ious = [0.0] * n_rd
            for ia in range(n_rd):
                ba = raw_detections[ia]["bbox"]
                for ib in range(ia + 1, n_rd):
                    iou_ab = _bbox_iou_xyxy(ba, raw_detections[ib]["bbox"])
                    if iou_ab > max_ious[ia]:
                        max_ious[ia] = iou_ab
                    if iou_ab > max_ious[ib]:
                        max_ious[ib] = iou_ab
            for idx_rd, det in enumerate(raw_detections):
                det["max_other_iou"] = max_ious[idx_rd]

        cam_velocity = (0.0, 0.0)
        if ego_motion is not None and curr_gray is not None:
            if hard_cut_now:
                ego_motion.prev_gray = curr_gray
                ego_motion.prev_pts = None
                ego_motion._last_affine = None
            elif (
                cfg.shared_gmc
                and self.tracker_uses_gmc_img
                and getattr(self.tracker_inst, "_last_gmc_warp", None) is not None
            ):
                shared_H = self.tracker_inst._last_gmc_warp
                ego_motion._last_affine = shared_H
                cam_velocity = (float(shared_H[0, 2]), float(shared_H[1, 2]))
                ego_motion.last_velocity = cam_velocity
            else:
                gmc_sx = frame_w / max(1, curr_gray.shape[1])
                gmc_sy = frame_h / max(1, curr_gray.shape[0])
                cam_velocity = ego_motion.update(
                    curr_gray,
                    scale_x=gmc_sx,
                    scale_y=gmc_sy,
                    detection_bboxes=self._prev_det_bboxes_for_gmc,
                )
        self._prev_det_bboxes_for_gmc = [det["bbox"] for det in raw_detections] if raw_detections else None

        ugw_delayed_mappings: Dict[int, int] = {}
        high_conf_detections: List[Dict[str, Any]] = []
        low_conf_detections: List[Dict[str, Any]] = []

        if reid_manager is not None and self.transition_classifier is not None:
            if ugw_manager is not None:
                if hard_cut_now:
                    ugw_manager.start_wait({
                        gid: entry for gid, entry in reid_manager.cut_snapshot.items()
                        if entry["last_seen"] == frame_idx - 1
                    })
                if not reid_manager.is_cut_active(frame_idx):
                    ugw_manager.cancel_wait()

                if ugw_manager.waiting_for_topology:
                    already_claimed = {
                        reid_manager.tracker_id_map[d["tracker_id"]]
                        for d in raw_detections
                        if d["tracker_id"] in reid_manager.tracker_id_map
                    }
                    unmapped_dets_idx = [
                        idx_u for idx_u, d in enumerate(raw_detections)
                        if d["tracker_id"] not in reid_manager.tracker_id_map
                    ]
                    unclaimed_snap = {
                        gid_u: ent_u for gid_u, ent_u in (ugw_manager.pending_snapshot or {}).items()
                        if gid_u not in already_claimed
                    }
                    ugw_matched_any = False
                    if len(unmapped_dets_idx) >= 2 and len(unclaimed_snap) >= 2:
                        det_classes_u = set(raw_detections[i]["class_name"] for i in unmapped_dets_idx)
                        for cls_u in det_classes_u:
                            cls_det_indices = [i for i in unmapped_dets_idx if raw_detections[i]["class_name"] == cls_u]
                            cls_snap = {g: e for g, e in unclaimed_snap.items() if e.get("class_name") == cls_u}
                            if len(cls_det_indices) < 2 or len(cls_snap) < 2:
                                continue
                            cls_dets = [raw_detections[i] for i in cls_det_indices]
                            ugw_mapping = ugw_manager.solve(cls_snap, cls_dets, use_entropy_gate=True)
                            for local_idx, global_id in ugw_mapping.items():
                                if 0 <= local_idx < len(cls_det_indices):
                                    raw_detections[cls_det_indices[local_idx]]["topology_gid"] = global_id
                                    ugw_matched_any = True
                    if ugw_matched_any or not unmapped_dets_idx:
                        ugw_manager.cancel_wait()
                    else:
                        ugw_manager.wait_frames_elapsed += 1
                        if ugw_manager.wait_frames_elapsed >= ugw_manager.max_wait_frames:
                            ugw_manager.cancel_wait()

            if reid_manager.is_cut_active(frame_idx) or transition_state == "HARD_CUT":
                filtered_for_reid = [d for d in raw_detections if d["conf"] >= 0.25]
            elif transition_state == "SOFT_CUT":
                filtered_for_reid = reid_manager.filter_detections_v7_gradient(raw_detections, pre_inference_intensity)
            else:
                if qubo_solver is not None:
                    _track_bank = reid_manager.track_bank
                    _known_map = reid_manager.tracker_id_map
                    active_tracks = {}
                    track_points = []
                    track_keys = []
                    track_ages = []

                    H_affine = ego_motion.get_affine_matrix() if ego_motion is not None else None
                    for gid, entry in _track_bank.items():
                        frames_since = frame_idx - entry["last_seen"]
                        if frames_since > min(3, reid_manager.lost_max_frames):
                            continue
                        px, py = entry["last_center"]
                        if H_affine is not None:
                            px, py = H_affine @ np.array([px, py, 1.0])
                        ev = entry.get("ema_v")
                        if ev is not None and frames_since >= 1:
                            dt_scale = 1.0 if frames_since == 1 else (0.75 * float(min(frames_since, 3)))
                            px = float(px) + float(ev[0]) * dt_scale
                            py = float(py) + float(ev[1]) * dt_scale
                        active_tracks[gid] = entry
                        track_keys.append(gid)
                        track_points.append([float(px), float(py)])
                        track_ages.append(frames_since)

                    det_points = [[det["center"][0], det["center"][1]] for det in raw_detections]
                    all_points = (
                        np.array(track_points + det_points, dtype=np.float32)
                        if (track_points or det_points)
                        else np.empty((0, 2), dtype=np.float32)
                    )
                    num_tracks = len(track_points)

                    if len(all_points) >= 2:
                        dist_square = _dist.squareform(_dist.pdist(all_points, metric="euclidean"))
                        node_classes = [active_tracks[g].get("class_name", "") for g in track_keys] + [
                            d.get("class_name", "") for d in raw_detections
                        ]
                        same_class_mask = np.array(
                            [
                                [
                                    1 if (not node_classes[a] or not node_classes[b] or node_classes[a] == node_classes[b]) else 0
                                    for b in range(len(node_classes))
                                ]
                                for a in range(len(node_classes))
                            ],
                            dtype=int,
                        )
                        adj_matrix = ((dist_square < cfg.island_radius).astype(int)) * same_class_mask
                        n_components, labels = _csgraph.connected_components(
                            csgraph=csr_matrix(adj_matrix), directed=False, return_labels=True
                        )
                        islands = {i: {"tracks": [], "dets": []} for i in range(n_components)}
                        for idx_c, lbl in enumerate(labels):
                            if idx_c < num_tracks:
                                islands[lbl]["tracks"].append(idx_c)
                            else:
                                islands[lbl]["dets"].append(idx_c - num_tracks)

                        for _, island_data in islands.items():
                            t_indices = island_data["tracks"]
                            d_indices = island_data["dets"]
                            if (len(t_indices) <= 1 and len(d_indices) <= 1) or len(d_indices) == 0 or len(t_indices) < 2:
                                continue

                            subgraph_dets = [raw_detections[i] for i in d_indices]
                            has_unmapped_det = any(d["tracker_id"] not in _known_map for d in subgraph_dets)
                            has_lost_track = any(track_ages[ti] > 1 for ti in t_indices)
                            max_island_iou = 0.0
                            for ia in range(len(subgraph_dets)):
                                for ib in range(ia + 1, len(subgraph_dets)):
                                    iou_v = _bbox_iou_xyxy(subgraph_dets[ia]["bbox"], subgraph_dets[ib]["bbox"])
                                    if iou_v > max_island_iou:
                                        max_island_iou = iou_v
                            if not (has_unmapped_det or has_lost_track or max_island_iou >= cfg.collision_iou_thresh):
                                continue

                            _q_t_centers, _q_t_ids, _q_t_ars, _q_t_hsvs, _q_t_vels, _q_t_classes = [], [], [], [], [], []
                            for ti in t_indices:
                                gid = track_keys[ti]
                                entry_t = active_tracks[gid]
                                _q_t_centers.append((track_points[ti][0], track_points[ti][1]))
                                _q_t_ids.append(gid)
                                _q_t_ars.append(entry_t.get("aspect_ratio", 1.0))
                                _q_t_hsvs.append(entry_t.get("hsv_hist"))
                                ev = entry_t.get("ema_v")
                                _q_t_vels.append((float(ev[0]), float(ev[1])) if ev is not None else None)
                                _q_t_classes.append(entry_t.get("class_name", ""))

                            _q_d_centers = [d["center"] for d in subgraph_dets]
                            _q_d_ars = [d.get("aspect_ratio", 1.0) for d in subgraph_dets]
                            _q_d_hsvs = [d.get("hsv_hist") for d in subgraph_dets]
                            _q_prior = [_known_map.get(d["tracker_id"]) for d in subgraph_dets]
                            _q_d_vels = [d.get("screen_velocity") for d in subgraph_dets]
                            _q_d_classes = [d.get("class_name", "") for d in subgraph_dets]
                            _q_d_heights = [max(1.0, float(d["bbox"][3] - d["bbox"][1])) for d in subgraph_dets]

                            _ext_witnesses = None
                            _ext_active_gids = None
                            if witness_graph is not None:
                                island_det_set = set(d_indices)
                                _ext_witnesses = []
                                _ext_active_gids = set()
                                for d_all_idx, d_all in enumerate(raw_detections):
                                    if d_all_idx in island_det_set:
                                        continue
                                    ext_gid = _known_map.get(d_all["tracker_id"])
                                    if ext_gid is not None:
                                        _ext_active_gids.add(int(ext_gid))
                                        _ext_witnesses.append({
                                            "gid": int(ext_gid),
                                            "bbox": d_all["bbox"],
                                            "center": d_all["center"],
                                            "class_name": d_all["class_name"],
                                        })

                            _q_t_proto_mats = [reid_manager._get_proto_mat(active_tracks[g_q]) for g_q in _q_t_ids]

                            qubo_mapping = qubo_solver.solve(
                                track_centers=_q_t_centers,
                                det_centers=_q_d_centers,
                                track_aspect_ratios=_q_t_ars,
                                det_aspect_ratios=_q_d_ars,
                                track_hsv_hists=_q_t_hsvs,
                                det_hsv_hists=_q_d_hsvs,
                                track_ids=_q_t_ids,
                                lambda_gw=cfg.lambda_gw,
                                prior_det_gids=_q_prior,
                                track_velocities=_q_t_vels,
                                det_velocities=_q_d_vels,
                                track_classes=_q_t_classes,
                                det_classes=_q_d_classes,
                                inertia_weight=cfg.inertia_weight,
                                velocity_weight=cfg.velocity_weight,
                                track_embeddings=[active_tracks[g].get("p3") for g in _q_t_ids],
                                det_embeddings=[d.get("p3") for d in subgraph_dets],
                                witness_graph=witness_graph,
                                witness_qubo_weight=cfg.witness_qubo_weight,
                                det_heights=_q_d_heights,
                                external_witnesses=_ext_witnesses,
                                active_frame_gids=_ext_active_gids,
                                track_ages=[track_ages[ti] for ti in t_indices],
                                track_proto_mats=_q_t_proto_mats,
                            )
                            for local_idx, gid in qubo_mapping.items():
                                ugw_delayed_mappings[subgraph_dets[local_idx]["tracker_id"]] = gid

                filtered_for_reid = reid_manager.filter_detections_normal(raw_detections)

            ugw_delayed_mappings = reid_manager.apply_island_mappings(ugw_delayed_mappings, track_ids_raw, frame_idx)
            high_conf_detections = [det for det in filtered_for_reid if det["tracker_id"] not in ugw_delayed_mappings]
            handled = {d["tracker_id"] for d in high_conf_detections} | ugw_delayed_mappings.keys()
            low_conf_detections = [d for d in raw_detections if d["tracker_id"] not in handled]
        else:
            high_conf_detections = list(raw_detections)
            low_conf_detections = []

        assigned_ids = [det["tracker_id"] for det in raw_detections]
        if reid_manager is not None:
            reid_frame = frame_bgr
            r_sx, r_sy = 1.0, 1.0
            cut_active = reid_manager.is_cut_active(frame_idx)

            stable_id_map: Dict[int, int] = dict(ugw_delayed_mappings)
            extra_active_witnesses: List[Dict[str, object]] = []
            for det in raw_detections:
                tid_u = det["tracker_id"]
                if tid_u in ugw_delayed_mappings:
                    gid_u = ugw_delayed_mappings[tid_u]
                    reid_manager._update_entry(
                        gid_u, det, frame_idx, cam_velocity, reid_frame, r_sx, r_sy, force_visual=hard_cut_now
                    )
                    extra_active_witnesses.append({
                        "gid": int(gid_u),
                        "bbox": det["bbox"],
                        "center": det["center"],
                        "class_name": det["class_name"],
                    })

            already_claimed_gids = set(ugw_delayed_mappings.values())
            for det_lc in low_conf_detections:
                gid_lc = reid_manager.tracker_id_map.get(det_lc["tracker_id"])
                if gid_lc is not None:
                    already_claimed_gids.add(gid_lc)

            if high_conf_detections:
                assigned_high, _, _ = reid_manager.process_detections(
                    high_conf_detections,
                    frame_idx,
                    cam_velocity,
                    reid_frame,
                    r_sx,
                    r_sy,
                    cut_active,
                    already_claimed_gids=already_claimed_gids,
                    extra_active_witnesses=extra_active_witnesses,
                )
                for det, gid in zip(high_conf_detections, assigned_high):
                    stable_id_map[det["tracker_id"]] = gid

            for det in low_conf_detections:
                tid_l = int(det["tracker_id"])
                gid_l = stable_id_map.get(tid_l)
                if gid_l is None:
                    gid_l = reid_manager.tracker_id_map.get(tid_l)
                if gid_l is None:
                    gid_l = reid_manager._allocate_id()
                    reid_manager.tracker_id_map[tid_l] = gid_l
                reid_manager.tracker_last_seen[tid_l] = frame_idx
                stable_id_map[tid_l] = gid_l
                reid_manager._update_entry(gid_l, det, frame_idx, cam_velocity, reid_frame, r_sx, r_sy, force_visual=False)

            # Bijective 1-to-1 per-frame ID guard
            used_gids_frame: set = set()
            order_by_conf = sorted(range(len(raw_detections)), key=lambda k: raw_detections[k]["conf"], reverse=True)
            resolved_ids = [0] * len(raw_detections)
            for idx_d in order_by_conf:
                det_d = raw_detections[idx_d]
                tid_d = det_d["tracker_id"]
                cand_gid = int(stable_id_map.get(tid_d, tid_d))
                if cand_gid in used_gids_frame:
                    cand_gid = reid_manager._allocate_id()
                    reid_manager.tracker_id_map[tid_d] = cand_gid
                used_gids_frame.add(cand_gid)
                resolved_ids[idx_d] = cand_gid
            assigned_ids = resolved_ids
            reid_manager._update_lost_states(frame_idx)

            if witness_graph is not None and len(raw_detections) >= 2:
                active_witness_obs = []
                for det_w, gid_w in zip(raw_detections, assigned_ids):
                    tb_w = reid_manager.track_bank.get(gid_w)
                    obs_cnt = tb_w.get("observations", 1) if tb_w else 1
                    if obs_cnt >= 2 or det_w["conf"] >= 0.40:
                        bx1, by1, bx2, by2 = det_w["bbox"]
                        active_witness_obs.append({
                            "gid": int(gid_w),
                            "class_name": det_w["class_name"],
                            "center": det_w["center"],
                            "height": max(1.0, float(by2 - by1)),
                            "emb": (tb_w.get("p3") if tb_w and tb_w.get("p3") is not None else det_w.get("p3")),
                            "hsv_hist": (tb_w.get("hsv_hist") if tb_w and tb_w.get("hsv_hist") is not None else det_w.get("hsv_hist")),
                            "max_other_iou": float(det_w.get("max_other_iou", 0.0)),
                        })
                if len(active_witness_obs) >= 2:
                    witness_graph.observe_frame(active_witness_obs, frame_idx, radius=cfg.witness_radius)


        cur_shot_idx = reid_manager.shot if reid_manager is not None else 0
        record_for_stitch = bool(cfg.tracklet_stitch or cfg.purgatory_mode == "mature_flush")
        frame_sid_heights: List[Tuple[int, float]] = []
        outputs: List[TrackOutput] = []

        for det, stable_id in zip(raw_detections, assigned_ids):
            x1, y1, x2, y2 = det["bbox"]
            w, h = x2 - x1, y2 - y1
            conf = float(det["conf"])
            cls_id = int(det["class_id"])
            class_name = str(det["class_name"])
            sid = int(stable_id)
            self._unique_ids_online.add(sid)
            outputs.append(TrackOutput(x1, y1, x2, y2, sid, cls_id, class_name, conf))

            if record_for_stitch:
                traj_entry = self._trajectory_buffer.setdefault(
                    sid,
                    {
                        "rows": {},
                        "meta_rows": {},
                        "max_conf": 0.0,
                        "confirmed": False,
                        "class_name": class_name,
                        "class_id": cls_id,
                        "shot_start": cur_shot_idx,
                        "shot_end": cur_shot_idx,
                        "track_boxes": {},
                        "emb_sum": None,
                        "emb_cnt": 0,
                        "hsv_sum": None,
                        "hsv_cnt": 0,
                        "proto_bank": [],
                        "proto_bank_mat": None,
                        "cooccurring_gids": set(),
                        "witness_ratios": {},
                    },
                )
                prev_row = traj_entry["rows"].get(frame_idx)
                if prev_row is None or conf > prev_row[4]:
                    traj_entry["rows"][frame_idx] = (x1, y1, w, h, conf)
                    traj_entry["meta_rows"][frame_idx] = (x1, y1, x2, y2, cls_id, class_name, conf)
                    traj_entry["track_boxes"][frame_idx] = (x1, y1, w, h)
                traj_entry["shot_end"] = cur_shot_idx
                if class_name:
                    traj_entry["class_name"] = class_name
                    traj_entry["class_id"] = cls_id
                if conf >= PURGATORY_CONFIRM_CONF:
                    traj_entry["confirmed"] = True
                traj_entry["max_conf"] = max(traj_entry["max_conf"], conf)

                if cfg.tracklet_stitch:
                    is_clean_obs = (
                        cfg.occlusion_freeze_iou <= 0.0
                        or float(det.get("max_other_iou", 0.0)) < cfg.occlusion_freeze_iou
                        or traj_entry["emb_cnt"] == 0
                    )
                    p3_v = det.get("p3")
                    if p3_v is not None and is_clean_obs:
                        v64 = p3_v.astype(np.float64)
                        if traj_entry["emb_sum"] is None:
                            traj_entry["emb_sum"] = v64.copy()
                        else:
                            traj_entry["emb_sum"] += v64
                        traj_entry["emb_cnt"] += 1
                        t_bank = traj_entry["proto_bank"]
                        t_mat = traj_entry["proto_bank_mat"]
                        if not t_bank:
                            e_c = p3_v.astype(np.float32, copy=True)
                            t_bank.append(e_c)
                            traj_entry["proto_bank_mat"] = e_c[None, :]
                        else:
                            sims = t_mat @ p3_v
                            b_idx = int(np.argmax(sims))
                            if float(sims[b_idx]) < 0.90 and len(t_bank) < 5:
                                e_c = p3_v.astype(np.float32, copy=True)
                                t_bank.append(e_c)
                                traj_entry["proto_bank_mat"] = np.vstack([t_mat, e_c[None, :]])
                            else:
                                upd = _safe_normalize(0.80 * t_bank[b_idx] + 0.20 * p3_v).astype(np.float32)
                                t_bank[b_idx] = upd
                                t_mat[b_idx] = upd
                    hsv_v = det.get("hsv_hist")
                    if hsv_v is not None and (is_clean_obs or traj_entry["hsv_cnt"] == 0):
                        h64 = hsv_v.astype(np.float64)
                        if traj_entry["hsv_sum"] is None:
                            traj_entry["hsv_sum"] = h64.copy()
                        else:
                            traj_entry["hsv_sum"] += h64
                        traj_entry["hsv_cnt"] += 1
                    frame_sid_heights.append((sid, max(1.0, float(h))))

        if cfg.tracklet_stitch and record_for_stitch and len(frame_sid_heights) >= 2:
            n_fsh = len(frame_sid_heights)
            for ia in range(n_fsh):
                ga, ha_f = frame_sid_heights[ia]
                ta_buf = self._trajectory_buffer[ga]
                co_a_set = ta_buf["cooccurring_gids"]
                wr_a = ta_buf["witness_ratios"]
                for ib in range(ia + 1, n_fsh):
                    gb, hb_f = frame_sid_heights[ib]
                    if ga == gb:
                        continue
                    tb_buf = self._trajectory_buffer[gb]
                    co_a_set.add(gb)
                    tb_buf["cooccurring_gids"].add(ga)
                    s_ab, c_ab = wr_a.get(gb, (0.0, 0))
                    wr_a[gb] = (s_ab + (ha_f / hb_f), c_ab + 1)
                    wr_b = tb_buf["witness_ratios"]
                    s_ba, c_ba = wr_b.get(ga, (0.0, 0))
                    wr_b[ga] = (s_ba + (hb_f / ha_f), c_ba + 1)

        self._prev_tracker_centers = {det["tracker_id"]: det["center"] for det in raw_detections}
        return outputs

    def finalize_stitches(self) -> Tuple[Dict[int, List[TrackOutput]], Dict[int, int], Dict[str, Any]]:
        cfg = self.config
        id_remap: Dict[int, int] = {}
        if cfg.v5_enabled and cfg.tracklet_stitch and self._trajectory_buffer:
            stitcher = TrackletGraphStitcher(
                max_gap=cfg.stitch_max_gap,
                intra_tau=cfg.stitch_intra_tau,
                cross_tau=cfg.stitch_cross_tau,
                lowe_margin=cfg.lowe_margin,
            )
            t_summaries = TrackletGraphStitcher.build_summaries_from_buffer(
                self._trajectory_buffer, maturation_frames=cfg.maturation_frames
            )
            id_remap, st_res = stitcher.stitch(t_summaries)
            self._stitch_telemetry = {
                "tracklet_stitches_intra": int(st_res["tracklet_stitches_intra"]),
                "tracklet_stitches_cross": int(st_res["tracklet_stitches_cross"]),
                "tracklet_stitch_total_ms": float(st_res["tracklet_stitch_total_ms"]),
            }

        stitched_by_key: Dict[Tuple[int, int], Tuple[float, float, float, float, int, str, float]] = {}
        for sid_m, t_info in self._trajectory_buffer.items():
            rows_dict = t_info["rows"]
            n_obs = len(rows_dict)
            if cfg.purgatory_mode == "mature_flush":
                is_mature = bool(t_info["confirmed"] or n_obs >= cfg.maturation_frames)
                if not is_mature:
                    continue
            canon_sid = int(id_remap.get(sid_m, sid_m))
            for f_idx_m, meta_vals in t_info["meta_rows"].items():
                key_fs = (f_idx_m, canon_sid)
                prev_v = stitched_by_key.get(key_fs)
                if prev_v is None or meta_vals[6] > prev_v[6]:
                    stitched_by_key[key_fs] = meta_vals

        frame_map: Dict[int, List[TrackOutput]] = {}
        for (f_idx_m, canon_sid), (x1, y1, x2, y2, cls_id, cls_name, conf) in sorted(stitched_by_key.items()):
            frame_map.setdefault(f_idx_m, []).append(
                TrackOutput(x1, y1, x2, y2, canon_sid, cls_id, cls_name, conf)
            )
        return frame_map, id_remap, dict(self._stitch_telemetry)

    def get_telemetry(self) -> Dict[str, Any]:
        wg_telem = self.witness_graph.get_telemetry() if self.witness_graph is not None else {"witness_multi_agree_accepts": 0, "witness_bidirectional_qubo_hits": 0}
        return {
            "v5_profile": self.config.name,
            "base_tracker": os.path.basename(self.resolved_tracker),
            "unique_ids_online": len(self._unique_ids_online),
            "reid_scene_cuts": self._scene_cuts,
            "constellation_cut_rescues": self.reid_manager.constellation_cut_rescues if self.reid_manager is not None else 0,
            "intra_shot_reentry_matches": self.reid_manager.intra_shot_reentry_matches if self.reid_manager is not None else 0,
            "tai_suppressed_spawns": self._tai_suppressed_spawns,
            **self._stitch_telemetry,
            **wg_telem,
        }


__version__ = GLYPHMOTION_VERSION

# --- Pipeline Config, FFmpeg I/O & Adaptive HFDR ---
DEFAULT_MODEL_PATH = "yolov8m.pt"
DEFAULT_OUTPUT_VIDEO_PATH_MARKER = "auto"
DEFAULT_ALLOWED_CLASSES = [
    "person", "car", "truck", "bus", "motorcycle", "bicycle", "airplane", "bird", "cat", "dog", "sheep",
    "train", "boat", "bench", "backpack", "umbrella", "handbag", "suitcase", "sports ball",
    "bottle", "wine glass", "cup", "fork", "knife", "spoon", "bowl",
    "chair", "couch", "potted plant", "bed", "dining table",
    "tv", "laptop", "mouse", "remote", "keyboard", "cell phone",
    "microwave", "refrigerator", "book", "clock", "vase", "scissors"
]
DEFAULT_CONFIDENCE_THRESHOLD = 0.25
DEFAULT_V5_PROFILE = (os.getenv("OT_V5_PROFILE", "flagship") or "flagship").strip().lower()
DEFAULT_TRACKER_CONFIG = os.getenv("OT_TRACKER", None)
INFER_BATCH_SIZE = max(1, int(os.getenv("OT_BATCH_SIZE", "8")))
PIPE_PIX_FMT = (os.getenv("OT_PIPE_PIX_FMT", "bgr24") or "bgr24").strip().lower()
NVENC_PRESET = (os.getenv("OT_NVENC_PRESET", "p4") or "p4").strip()
TEMP_VIDEO_BASENAME = "temp_video_processed_silent.mp4"
OUTPUT_SUBDIRECTORY = "output"
FRAME_QUEUE_SIZE = max(16, INFER_BATCH_SIZE * 2)
RENDER_QUEUE_SIZE = max(16, INFER_BATCH_SIZE * 2)
OUTPUT_QUEUE_SIZE = 12
ENCODER_STALL_TIMEOUT = 120.0
MAX_RAM_USAGE_PERCENT = 88

USE_GPU_IN_SCRIPT = True

TARGET_PROCESSING_WIDTH = 1920

FFMPEG_CRF_VALUE = 24
FFMPEG_VIDEO_CODEC = "libx264"
FFMPEG_PRESET = "ultrafast"

USE_NVENC = True
NVENC_AVAILABLE = False
_HW_NVENC_AVAILABLE: Optional[bool] = None
_SYSTEM_CHECK_DONE = False

ENABLE_WATERMARK = False
WATERMARK_TEXT = "Processed by projectglyphmotion.studio"
WATERMARK_FONT_DIVISOR = 40
WATERMARK_OPACITY = 0.7
WATERMARK_MARGIN_FRACTION = 0.02

DEFAULT_ROI_SHOW_OVERLAY = False
DEFAULT_ROI_OVERLAY_OPACITY = 30
ROI_OVERLAY_COLOR = (20, 20, 30)

ADAPTIVE_HFDR_ENABLED = False
ADAPTIVE_TARGET_FPS = 20.0
ADAPTIVE_INITIAL_ALPHA = 0.30
ADAPTIVE_HFDR_SIGMA = 2.0
ADAPTIVE_HFDR_CACHE_INTERVAL = 3
ADAPTIVE_TEMPORAL_THRESHOLD = 0.003
ADAPTIVE_TEMPORAL_KEYFRAME_INTERVAL = 30
ADAPTIVE_TEMPORAL_BLEND_ALPHA = 0.85
ADAPTIVE_MOTION_GATE_THRESHOLD = 0.025
ADAPTIVE_ROI_MARGIN_PX = 24
ADAPTIVE_UNIFIED_MOTION_THRESHOLD = 0.02
ADAPTIVE_UNIFIED_OBJECT_THRESHOLD = 3
ADAPTIVE_UNIFIED_HYSTERESIS = 5
ADAPTIVE_ROI_MIN_CACHE = 1
ADAPTIVE_ROI_MAX_CACHE = 8
ADAPTIVE_ROI_MOTION_HIGH = 0.025
ADAPTIVE_ROI_MOTION_LOW = 0.005
ADAPTIVE_FFMPEG_UNSHARP_ENABLED = False
ADAPTIVE_FFMPEG_UNSHARP_AMOUNT = 1.5
ADAPTIVE_FFMPEG_UNSHARP_MSIZE = 5


# Check whether this FFmpeg build includes the drawtext filter for watermarking
def _ffmpeg_supports_drawtext() -> bool:
    try:
        res = subprocess.run(
            ["ffmpeg", "-nostdin", "-hide_banner", "-filters"],
            stdin=subprocess.DEVNULL,
            capture_output=True,
            text=True,
            timeout=5,
            creationflags=_SUBPROC_FLAGS,
        )
        return res.returncode == 0 and (" drawtext " in (res.stdout or ""))
    except Exception:
        return False


# OpenCV watermark fallback used when FFmpeg or its drawtext filter is unavailable
def draw_opencv_watermark(frame: np.ndarray) -> np.ndarray:
    if frame is None:
        return frame
    h, w = frame.shape[:2]
    font_scale = max(0.35, min(w, h) / 1000.0 * 0.8)
    thickness = max(1, int(font_scale * 1.5))
    (text_w, _text_h), _ = cv2.getTextSize(WATERMARK_TEXT, cv2.FONT_HERSHEY_SIMPLEX, font_scale, thickness)
    margin_x = int(w * WATERMARK_MARGIN_FRACTION)
    margin_y = int(h * WATERMARK_MARGIN_FRACTION)
    x_pos = max(4, w - text_w - margin_x)
    y_pos = max(16, h - margin_y)
    cv2.putText(frame, WATERMARK_TEXT, (x_pos + 1, y_pos + 1), cv2.FONT_HERSHEY_SIMPLEX, font_scale, (0, 0, 0), thickness + 1, cv2.LINE_AA)
    cv2.putText(frame, WATERMARK_TEXT, (x_pos, y_pos), cv2.FONT_HERSHEY_SIMPLEX, font_scale, (255, 255, 255), thickness, cv2.LINE_AA)
    return frame


# Build an FFmpeg drawtext filter string with smaller sizing on portrait videos
def get_watermark_filter():
    if not ENABLE_WATERMARK:
        return ""
    if not _ffmpeg_supports_drawtext():
        print("[INFO] FFmpeg drawtext filter unavailable — using OpenCV watermark fallback.")
        return ""

    escaped_text = WATERMARK_TEXT.replace("\\", "\\\\").replace(":", "\\:")

    portrait_divisor = WATERMARK_FONT_DIVISOR * 1.5
    landscape_divisor = WATERMARK_FONT_DIVISOR

    watermark_filter = (
        f"drawtext="
        f"text='{escaped_text}':"
        f"fontsize=if(gt(h\\,w)\\,min(w\\,h)/{portrait_divisor}\\,h/{landscape_divisor}):"
        f"fontcolor=white@{WATERMARK_OPACITY}:"
        f"x=w-tw-(h*{WATERMARK_MARGIN_FRACTION}):"
        f"y=h-th-(h*{WATERMARK_MARGIN_FRACTION}):"
        f"box=1:"
        f"boxcolor=black@{WATERMARK_OPACITY * 0.5}:"
        f"boxborderw=if(gt(h\\,w)\\,min(w\\,h)/{portrait_divisor}/4\\,h/{landscape_divisor}/4)"
    )

    print(f"[INFO] Watermark ENABLED: \"{WATERMARK_TEXT}\"")
    print(f"[INFO] Watermark sizing: Landscape={landscape_divisor}, Portrait={portrait_divisor} (smaller)")
    return watermark_filter


# Compute even tracking dimensions scaled down to max_dim when needed
def compute_processing_dimensions(original_width, original_height, max_dim=None):
    if max_dim and max_dim > 0 and max(original_width, original_height) > max_dim:
        scale = max_dim / float(max(original_width, original_height))
        proc_w = max(2, int(round(original_width * scale)) & ~1)
        proc_h = max(2, int(round(original_height * scale)) & ~1)
        return proc_w, proc_h, True

    proc_w = original_width - (original_width % 2) if original_width > 1 else 2
    proc_h = original_height - (original_height % 2) if original_height > 1 else 2
    return proc_w, proc_h, False


# Decode, rotate, and resize frames on a background thread ahead of inference
def frame_reader_thread_func(cap, frame_input_queue, stop_event, original_width, original_height, target_processing_width=None, pass_original=False, rotation_angle=0):
    count = 0
    high_ram = False
    last_ram_check = 0.0
    last_ram_warn = None
    current_ram_usage = 0.0

    def enqueue(item):
        while not stop_event.is_set():
            try:
                frame_input_queue.put(item, timeout=0.2)
                return True
            except queue.Full:
                continue
        return False

    processing_width, processing_height, do_resize_for_processing = compute_processing_dimensions(
        original_width, original_height, target_processing_width
    )

    while not stop_event.is_set() and cap.isOpened():
        if PSUTIL_AVAILABLE and MAX_RAM_USAGE_PERCENT < 100 and (count % 30 == 0 or high_ram):
            now_ram = time.monotonic()
            if (count % 30 == 0) or (now_ram - last_ram_check >= 1.0):
                current_ram_usage = psutil.virtual_memory().percent
                high_ram = current_ram_usage > MAX_RAM_USAGE_PERCENT
                last_ram_check = now_ram
            # When host RAM is high, cap read-ahead to one queued frame instead of stalling completely
            while high_ram and not frame_input_queue.empty() and not stop_event.is_set():
                now_ram = time.monotonic()
                if last_ram_warn is None or (now_ram - last_ram_warn >= 15.0):
                    print(f"⚠️ [WARNING] [FRAME_READER] High system RAM usage: {current_ram_usage:.1f}%. Limiting frame prefetch buffer...")
                    last_ram_warn = now_ram
                time.sleep(0.005)
                if now_ram - last_ram_check >= 1.0:
                    current_ram_usage = psutil.virtual_memory().percent
                    high_ram = current_ram_usage > MAX_RAM_USAGE_PERCENT
                    last_ram_check = now_ram
            if stop_event.is_set():
                try:
                    frame_input_queue.put_nowait((False, None, None))
                except queue.Full:
                    pass
                return

        ret, frame = cap.read()
        if not ret:
            enqueue((False, None, None))
            break

        if rotation_angle:
            frame = apply_frame_rotation(frame, rotation_angle)

        if do_resize_for_processing:
            try:
                processed_frame = cv2.resize(frame, (processing_width, processing_height), interpolation=cv2.INTER_LINEAR)
            except Exception as e:
                print(f"❌ [ERROR] [FRAME_READER] Failed to resize frame for processing: {e}. Using original frame.")
                processed_frame = frame
        else:
            processed_frame = frame

        original_to_pass = frame if pass_original else None
        if not enqueue((True, processed_frame, original_to_pass)):
            break
        count += 1

    if not stop_event.is_set() and not frame_input_queue.full():
        frame_input_queue.put((False, None, None))


# Stream rendered frames to FFmpeg stdin or the OpenCV fallback writer
def frame_writer_thread_func(ffmpeg_stdin_pipe, frame_output_queue, stop_event, writer_state=None, pipe_pix_fmt="bgr24", video_writer=None):
    count = 0
    convert_i420 = (pipe_pix_fmt == "yuv420p")
    if writer_state is None:
        writer_state = {}
    try:
        while True:
            try:
                ret, frame_to_write = frame_output_queue.get(timeout=0.1)
                if not ret:
                    frame_output_queue.task_done()
                    break

                if frame_to_write is not None:
                    if video_writer is not None:
                        video_writer.write(frame_to_write)
                    else:
                        out_buf = cv2.cvtColor(frame_to_write, cv2.COLOR_BGR2YUV_I420) if convert_i420 else frame_to_write
                        # Write directly via zero-copy memoryview to avoid per-frame 25MB .tobytes() copies
                        ffmpeg_stdin_pipe.write(memoryview(np.ascontiguousarray(out_buf)))
                    count += 1
                    writer_state["written"] = count
                    writer_state["last_write"] = time.monotonic()
                frame_output_queue.task_done()
            except queue.Empty:
                if stop_event.is_set() and frame_output_queue.empty():
                    break
                continue
            except BrokenPipeError:
                writer_state["error"] = "FFmpeg closed its input pipe unexpectedly"
                stop_event.set()
                print("❌ [ERROR] [FRAME_WRITER] Broken pipe to FFmpeg. FFmpeg likely exited unexpectedly.")
                break
            except Exception as e:
                writer_state["error"] = f"Error writing to FFmpeg: {e}"
                stop_event.set()
                print(f"❌ [ERROR] [FRAME_WRITER] Error writing frame to FFmpeg pipe: {e}")
                break
    finally:
        # Crucially, close the pipe to signal FFmpeg that no more frames are coming
        if video_writer is not None:
            try:
                video_writer.release()
            except Exception as e:
                print(f"⚠️ [WARNING] Error releasing video writer: {e}")
        if ffmpeg_stdin_pipe:
            try:
                ffmpeg_stdin_pipe.close()
            except Exception as e:
                print(f"⚠️ [WARNING] Error closing FFmpeg stdin pipe: {e}")

        while not frame_output_queue.empty():
            try:
                frame_output_queue.get_nowait()
                frame_output_queue.task_done()
            except queue.Empty:
                break


def drain_ffmpeg_stderr(stream, chunks):
    try:
        while True:
            data = os.read(stream.fileno(), 4096)
            if not data:
                break
            chunks.append(data)
    except (OSError, ValueError):
        pass


def draw_roi_overlay(frame, roi_coords, opacity):
    if roi_coords is None or opacity <= 0:
        return frame

    h, w = frame.shape[:2]

    roi_x1 = int(roi_coords['x'] * w)
    roi_y1 = int(roi_coords['y'] * h)
    roi_x2 = int((roi_coords['x'] + roi_coords['width']) * w)
    roi_y2 = int((roi_coords['y'] + roi_coords['height']) * h)

    roi_x1 = max(0, min(roi_x1, w))
    roi_y1 = max(0, min(roi_y1, h))
    roi_x2 = max(0, min(roi_x2, w))
    roi_y2 = max(0, min(roi_y2, h))

    overlay = frame.copy()
    alpha = opacity / 100.0

    if roi_y1 > 0:
        cv2.rectangle(overlay, (0, 0), (w, roi_y1), ROI_OVERLAY_COLOR, -1)
    if roi_y2 < h:
        cv2.rectangle(overlay, (0, roi_y2), (w, h), ROI_OVERLAY_COLOR, -1)
    if roi_x1 > 0:
        cv2.rectangle(overlay, (0, roi_y1), (roi_x1, roi_y2), ROI_OVERLAY_COLOR, -1)
    if roi_x2 < w:
        cv2.rectangle(overlay, (roi_x2, roi_y1), (w, roi_y2), ROI_OVERLAY_COLOR, -1)

    border_color = (54, 161, 253)
    cv2.rectangle(overlay, (roi_x1, roi_y1), (roi_x2, roi_y2), border_color, 2)

    cv2.addWeighted(overlay, alpha, frame, 1 - alpha, 0, frame)

    return frame


class PipelineController:
    """PID controller adapting filter strength and HFDR alpha to target FPS."""
    def __init__(self, target_fps=20.0, initial_filter_strength=2.0, initial_alpha=0.3):
        self.target_fps = target_fps
        self.filter_strength = initial_filter_strength
        self.hfdr_alpha = initial_alpha
        self._fps_window = []
        self._window_size = 10

    def update(self, current_fps, motion_score, queue_depth, tracking_confidence):
        self._fps_window.append(current_fps)
        if len(self._fps_window) > self._window_size:
            self._fps_window.pop(0)

        avg_fps = sum(self._fps_window) / len(self._fps_window)
        fps_error = avg_fps - self.target_fps

        if fps_error < -3:
            self.filter_strength = max(0.5, self.filter_strength - 0.3)
            self.hfdr_alpha = max(0.1, self.hfdr_alpha - 0.05)
        elif fps_error < -1:
            self.filter_strength = max(0.8, self.filter_strength - 0.1)
            self.hfdr_alpha = max(0.15, self.hfdr_alpha - 0.02)
        elif fps_error > 5:
            self.filter_strength = min(3.0, self.filter_strength + 0.2)
            self.hfdr_alpha = min(0.5, self.hfdr_alpha + 0.03)
        elif fps_error > 2:
            self.filter_strength = min(2.5, self.filter_strength + 0.1)
            self.hfdr_alpha = min(0.4, self.hfdr_alpha + 0.01)

        if motion_score > 0.05:
            self.filter_strength = max(self.filter_strength, 1.5)

        queue_ratio = queue_depth / max(1, FRAME_QUEUE_SIZE)
        if queue_ratio > 0.8:
            self.filter_strength = max(0.5, self.filter_strength - 0.2)
            self.hfdr_alpha = max(0.1, self.hfdr_alpha - 0.05)

        if tracking_confidence < 0.4 and tracking_confidence > 0:
            self.hfdr_alpha = min(0.5, self.hfdr_alpha + 0.1)

        return self.filter_strength, self.hfdr_alpha

    def compute_roi_refresh_interval(self, motion_score):
        if motion_score >= ADAPTIVE_ROI_MOTION_HIGH:
            return ADAPTIVE_ROI_MIN_CACHE
        elif motion_score <= ADAPTIVE_ROI_MOTION_LOW:
            return ADAPTIVE_ROI_MAX_CACHE
        else:
            ratio = (motion_score - ADAPTIVE_ROI_MOTION_LOW) / max(0.001, (ADAPTIVE_ROI_MOTION_HIGH - ADAPTIVE_ROI_MOTION_LOW))
            interval = ADAPTIVE_ROI_MAX_CACHE - ratio * (ADAPTIVE_ROI_MAX_CACHE - ADAPTIVE_ROI_MIN_CACHE)
            return max(ADAPTIVE_ROI_MIN_CACHE, int(round(interval)))


class UnifiedModeController:
    def __init__(self, motion_threshold=0.02, object_threshold=3, hysteresis=5):
        self.motion_threshold = motion_threshold
        self.object_threshold = object_threshold
        self.hysteresis = hysteresis
        self.current_mode = "A"
        self._hold_counter = 0

    def decide_mode(self, motion_score, object_count, avg_confidence=0.5):
        wants_mode_b = (motion_score > self.motion_threshold or
                        object_count >= self.object_threshold or
                        avg_confidence < 0.4)
        desired_mode = "B" if wants_mode_b else "A"

        if desired_mode != self.current_mode:
            self._hold_counter += 1
            if self._hold_counter >= self.hysteresis:
                self.current_mode = desired_mode
                self._hold_counter = 0
        else:
            self._hold_counter = 0

        return self.current_mode

def should_reuse_frame(current_gray, reference_gray, threshold=0.003):
    if reference_gray is None:
        return False, 1.0, False
    diff = cv2.absdiff(current_gray, reference_gray)
    diff_ratio = float(np.mean(diff)) / 255.0
    skip_hfdr = diff_ratio < threshold * 0.3
    should_blend = diff_ratio < threshold and not skip_hfdr
    return skip_hfdr, diff_ratio, should_blend


def extract_hf_detail_only(frame, alpha=0.3, sigma=2.0):
    k = max(3, int(round(sigma * 4.5)) | 1)
    blurred = cv2.GaussianBlur(frame, (k, k), sigmaX=sigma, sigmaY=sigma)
    return cv2.addWeighted(frame, alpha, blurred, -alpha, 128.0)


def apply_hf_detail(frame, hf_detail):
    return cv2.addWeighted(frame, 1.0, hf_detail, 1.0, -128.0)


def build_roi_mask(frame_shape, detections, margin=24):
    h, w = frame_shape[:2]
    mask = np.zeros((h, w), dtype=np.uint8)
    for det in detections:
        x1 = max(0, int(det[0]) - margin)
        y1 = max(0, int(det[1]) - margin)
        x2 = min(w, int(det[2]) + margin)
        y2 = min(h, int(det[3]) + margin)
        mask[y1:y2, x1:x2] = 255
    return mask


def apply_roi_hfdr(frame, hf_detail, roi_mask):
    rx, ry, rw, rh = cv2.boundingRect(roi_mask)
    if rw <= 0 or rh <= 0:
        return frame
    f_roi = frame[ry:ry + rh, rx:rx + rw]
    h_roi = hf_detail[ry:ry + rh, rx:rx + rw]
    m_roi = roi_mask[ry:ry + rh, rx:rx + rw]
    blended_roi = cv2.addWeighted(f_roi, 1.0, h_roi, 1.0, -128.0)
    cv2.copyTo(blended_roi, m_roi, f_roi)
    return frame


def get_audio_codec_name(video_path: str) -> str:
    try:
        res = subprocess.run(
            ["ffprobe", "-v", "error", "-select_streams", "a:0", "-show_entries", "stream=codec_name", "-of", "csv=p=0", video_path],
            stdin=subprocess.DEVNULL, capture_output=True, text=True, timeout=8, creationflags=_SUBPROC_FLAGS,
        )
        if res.returncode == 0:
            return (res.stdout or "").strip().splitlines()[0].strip().lower() if (res.stdout or "").strip() else ""
        return ""
    except Exception:
        return ""


# Spawn FFmpeg to encode raw piped frames and mux the original audio track inline
def start_ffmpeg_video_encoder(output_path, width, height, fps, vf_filter_string="", audio_source_path=None, pipe_pix_fmt="bgr24", engine_tag=None, v5_profile=None):
    in_pix_fmt = pipe_pix_fmt if pipe_pix_fmt in ("bgr24", "yuv420p") else "bgr24"
    ffmpeg_cmd = [
        "ffmpeg",
        "-y",
        "-hide_banner",
        "-loglevel", "error",
        "-nostats",
        "-thread_queue_size", "4",
        "-f", "rawvideo",
        "-pix_fmt", in_pix_fmt,
        "-s", f"{width}x{height}",
        "-r", str(fps),
        "-i", "-",
    ]

    audio_codec_in = get_audio_codec_name(audio_source_path) if audio_source_path else ""
    mux_audio_inline = bool(audio_source_path and audio_codec_in)
    if mux_audio_inline:
        ffmpeg_cmd.extend(["-vn", "-i", audio_source_path])

    filter_threads = str(max(2, min(8, os.cpu_count() or 4)))
    if vf_filter_string:
        ffmpeg_cmd.extend(["-filter_threads", filter_threads])
        if mux_audio_inline:
            ffmpeg_cmd.extend(["-filter:v:0", vf_filter_string])
        else:
            ffmpeg_cmd.extend(["-vf", vf_filter_string])

    if mux_audio_inline:
        ffmpeg_cmd.extend(["-map", "0:v:0", "-map", "1:a:0"])

    if NVENC_AVAILABLE:
        ffmpeg_cmd.extend([
            "-c:v", "hevc_nvenc",
            "-preset", NVENC_PRESET,
            "-rc", "vbr",
            "-cq", str(FFMPEG_CRF_VALUE),
            "-b:v", "0",
            "-pix_fmt", "yuv420p",
        ])
    else:
        ffmpeg_cmd.extend([
            "-c:v", FFMPEG_VIDEO_CODEC,
            "-preset", FFMPEG_PRESET,
            "-crf", str(FFMPEG_CRF_VALUE),
            "-pix_fmt", "yuv420p",
        ])

    # Stream-copy MP4-compatible audio codecs; re-encode other formats to AAC
    if mux_audio_inline:
        if audio_codec_in in ("aac", "mp3", "ac3", "eac3", "alac"):
            ffmpeg_cmd.extend(["-c:a", "copy", "-shortest"])
        else:
            ffmpeg_cmd.extend(["-c:a", "aac", "-b:a", "192k", "-shortest", "-shortest_buf_duration", "1"])

    ffmpeg_cmd.extend([
        "-metadata", "major_brand=mp42",
        "-metadata", "compatible_brands=isomiso2avc1mp41",
    ])
    if engine_tag:
        comment_val = f"GlyphMotion {engine_tag}" + (f" ({v5_profile})" if v5_profile else "")
        ffmpeg_cmd.extend(["-metadata", f"comment={comment_val}"])
    ffmpeg_cmd.append(output_path)

    process = subprocess.Popen(ffmpeg_cmd, stdin=subprocess.PIPE, stderr=subprocess.PIPE, creationflags=_SUBPROC_FLAGS)
    return process


# Thread-safe stdout wrapper that forwards complete lines to the GUI console callback
class _CallbackWriter:
    encoding = "utf-8"

    def __init__(self, callback):
        self._callback = callback
        self._lock = threading.Lock()
        self._buf = ""

    def write(self, data):
        if not data:
            return 0
        text = str(data).replace("\r\n", "\n").replace("\r", "\n")
        with self._lock:
            self._buf += text
            lines = self._buf.split("\n")
            self._buf = lines.pop()
        for line in lines:
            self._callback(line)
        return len(data)

    def flush(self):
        with self._lock:
            rem = self._buf
            self._buf = ""
        if rem:
            self._callback(rem)

    def isatty(self):
        return False


def _resize_preview(frame, max_w: int = 960):
    if frame is None:
        return None
    h, w = frame.shape[:2]
    if w > max_w:
        nh = max(1, int(round(h * (max_w / float(w)))))
        return cv2.resize(frame, (max_w, nh), interpolation=cv2.INTER_AREA)
    return frame.copy()


# Resolve relative model filenames against the project and models directories
def _resolve_model_path(model_spec: str) -> str:
    if not model_spec or os.path.isfile(model_spec):
        return model_spec
    script_dir = os.path.dirname(os.path.abspath(__file__))
    candidates = [os.path.join(script_dir, model_spec)]
    if not os.path.dirname(model_spec):
        candidates.append(os.path.join(script_dir, "models", model_spec))
        candidates.append(os.path.join(os.path.dirname(script_dir), "models", model_spec))
        candidates.append(os.path.join(os.path.dirname(script_dir), model_spec))
    for cand in candidates:
        if os.path.isfile(cand):
            return cand
    return model_spec


def _probe_cmd(cmd: List[str], timeout_s: int = 8) -> Tuple[bool, str]:
    try:
        res = subprocess.run(cmd, stdin=subprocess.DEVNULL, capture_output=True, text=True, timeout=timeout_s, creationflags=_SUBPROC_FLAGS)
        if res.returncode == 0:
            return True, ""
        reason = next((ln.strip() for ln in (res.stderr or res.stdout or "").splitlines() if ln.strip()), f"exit {res.returncode}")
        return False, reason
    except Exception as exc:
        return False, str(exc)


def _probe_gpu() -> Tuple[Optional[str], List[str]]:
    gpu_name_local = None
    warn_msgs: List[str] = []
    if PYNVML_AVAILABLE and pynvml is not None and _PYNVML_HANDLE is not None:
        try:
            raw_name = pynvml.nvmlDeviceGetName(_PYNVML_HANDLE)
            gpu_name_local = raw_name.decode("utf-8", errors="ignore") if isinstance(raw_name, bytes) else str(raw_name)
        except Exception:
            gpu_name_local = None
    if not gpu_name_local:
        try:
            res = subprocess.run(
                ["nvidia-smi", "--query-gpu=name", "--format=csv,noheader"],
                stdin=subprocess.DEVNULL, capture_output=True, text=True, timeout=3, creationflags=_SUBPROC_FLAGS,
            )
            if res.returncode == 0 and res.stdout.strip():
                gpu_name_local = res.stdout.strip().splitlines()[0].strip()
        except Exception:
            pass
    if not gpu_name_local and torch is not None:
        try:
            if torch.cuda.is_available():
                gpu_name_local = torch.cuda.get_device_name(0)
            else:
                warn_msgs.append("PyTorch CUDA unavailable; tracking will run on CPU")
        except Exception as exc:
            warn_msgs.append(f"CUDA GPU check failed ({exc})")
    return gpu_name_local, warn_msgs


# Run package, GPU, FFmpeg, and NVENC checks in parallel at startup
def _run_system_probes(engine_tag: str, profile_name: str, model_spec: str, check_nvenc: bool, load_imports: bool, on_stage) -> Dict[str, Any]:
    global FFMPEG_AVAILABLE, NVENC_AVAILABLE, _HW_NVENC_AVAILABLE, _SYSTEM_CHECK_DONE
    import concurrent.futures
    import importlib.util

    t0 = time.perf_counter()
    warnings_list: List[str] = []
    try:
        _init_lightweight_telemetry()
        req_mods = [
            ("torch", "torch"),
            ("torchvision", "torchvision"),
            ("ultralytics", "ultralytics"),
            ("cv2", "opencv-python"),
            ("numpy", "numpy"),
            ("scipy", "scipy"),
        ]
        pkg_t0 = time.perf_counter()
        missing_pkgs = [pkg for mod, pkg in req_mods if importlib.util.find_spec(mod) is None]
        pkg_ms = (time.perf_counter() - pkg_t0) * 1000.0
        if missing_pkgs:
            warnings_list.append(f"Missing Python packages: {', '.join(missing_pkgs)}")
            on_stage("packages", "warn", f"{len(req_mods) - len(missing_pkgs)}/{len(req_mods)} pkgs ({pkg_ms:.0f}ms)")
        else:
            on_stage("packages", "ok", f"{len(req_mods)}/{len(req_mods)} pkgs verified ({pkg_ms:.1f}ms)")

        resolved_model = _resolve_model_path(model_spec)
        model_label = os.path.basename(resolved_model)

        with concurrent.futures.ThreadPoolExecutor(max_workers=6) as pool:
            fut_imports = pool.submit(_ensure_runtime_imports, True) if load_imports else None
            fut_gpu = pool.submit(_probe_gpu)
            fut_ffmpeg = pool.submit(_probe_cmd, ["ffmpeg", "-nostdin", "-version"], 5)
            fut_ffprobe = pool.submit(_probe_cmd, ["ffprobe", "-version"], 5)
            fut_hevc = (
                pool.submit(
                    _probe_cmd,
                    ["ffmpeg", "-nostdin", "-hide_banner", "-loglevel", "error", "-f", "lavfi", "-i", "color=size=256x256:rate=1", "-frames:v", "1", "-c:v", "hevc_nvenc", "-f", "null", "-"],
                    10,
                )
                if check_nvenc else None
            )
            fut_h264 = (
                pool.submit(
                    _probe_cmd,
                    ["ffmpeg", "-nostdin", "-hide_banner", "-loglevel", "error", "-f", "lavfi", "-i", "color=size=256x256:rate=1", "-frames:v", "1", "-c:v", "h264_nvenc", "-f", "null", "-"],
                    10,
                )
                if check_nvenc else None
            )

            gpu_name, gpu_warnings = fut_gpu.result()
            warnings_list.extend(gpu_warnings)
            if gpu_name and not any("CUDA" in w for w in gpu_warnings):
                on_stage("gpu", "ok", gpu_name)
            else:
                on_stage("gpu", "warn", gpu_name or "CPU fallback")

            ffmpeg_ok, ffmpeg_err = fut_ffmpeg.result()
            ffprobe_ok, ffprobe_err = fut_ffprobe.result()
            FFMPEG_AVAILABLE = bool(ffmpeg_ok)
            if not ffmpeg_ok:
                warnings_list.append(f"ffmpeg unavailable ({ffmpeg_err})")
            if not ffprobe_ok:
                warnings_list.append(f"ffprobe unavailable ({ffprobe_err})")
            if ffmpeg_ok and ffprobe_ok:
                on_stage("ffmpeg", "ok", "ffmpeg + ffprobe ready")
            else:
                on_stage("ffmpeg", "warn", "ffmpeg/ffprobe issue")

            if not check_nvenc:
                NVENC_AVAILABLE = False
                on_stage("nvenc", "ok", f"disabled (-> {FFMPEG_VIDEO_CODEC})")
            elif not ffmpeg_ok:
                _HW_NVENC_AVAILABLE = False
                NVENC_AVAILABLE = False
                on_stage("nvenc", "warn", "skipped (no ffmpeg)")
            else:
                hevc_ok, hevc_err = fut_hevc.result() if fut_hevc is not None else (False, "disabled")
                h264_ok, _ = fut_h264.result() if fut_h264 is not None else (False, "disabled")
                _HW_NVENC_AVAILABLE = bool(hevc_ok)
                NVENC_AVAILABLE = bool(USE_NVENC and hevc_ok)
                if hevc_ok and h264_ok:
                    on_stage("nvenc", "ok", "H.264 + HEVC NVENC ready")
                elif hevc_ok:
                    on_stage("nvenc", "ok", "HEVC NVENC ready")
                else:
                    warnings_list.append(f"NVENC unavailable ({hevc_err}) — falling back to {FFMPEG_VIDEO_CODEC}")
                    on_stage("nvenc", "warn", f"CPU {FFMPEG_VIDEO_CODEC} fallback")

            if fut_imports is not None:
                fut_imports.result()

        if os.path.isfile(resolved_model):
            on_stage("engine", "ok", f"{engine_tag} ({profile_name}) · {model_label}")
        else:
            on_stage("engine", "ok", f"{engine_tag} ({profile_name}) · {model_label} (auto-fetch)")

        if not gpu_name and torch is not None:
            try:
                if torch.cuda.is_available():
                    on_stage("gpu", "ok", torch.cuda.get_device_name(0))
                else:
                    warnings_list.append("PyTorch CUDA unavailable; tracking will run on CPU")
            except Exception:
                pass

        if PSUTIL_AVAILABLE:
            try:
                psutil.cpu_percent()
            except Exception:
                pass

        _SYSTEM_CHECK_DONE = True
        return {"ok": len(warnings_list) == 0, "warnings": warnings_list, "elapsed_ms": (time.perf_counter() - t0) * 1000.0}
    except Exception as exc:
        return {"ok": False, "warnings": [f"Startup check error: {exc}"], "elapsed_ms": (time.perf_counter() - t0) * 1000.0}


def probe_system(engine_tag: str = "v5.0", profile_name: str = "flagship", model_spec: str = DEFAULT_MODEL_PATH, use_nvenc: bool = True, load_imports: bool = False, log_cb=None) -> Dict[str, Any]:
    stages = [
        ("packages", "Python Packages"),
        ("gpu",      "CUDA / NVIDIA GPU"),
        ("ffmpeg",   "FFmpeg & FFprobe"),
        ("nvenc",    "NVENC Encoders"),
        ("engine",   "Engine & Weights"),
    ]
    states: Dict[str, Tuple[str, str]] = {}
    res = _run_system_probes(engine_tag, profile_name, model_spec, use_nvenc, load_imports, lambda k, s, d: states.__setitem__(k, (s, d)))
    if log_cb is not None:
        log_cb(f" PROJECT GLYPHMOTION {engine_tag} (v{GLYPHMOTION_VERSION}) ")
        for key, label in stages:
            st, detail = states.get(key, ("warn", "unknown"))
            badge = "OK" if st == "ok" else "WARN"
            log_cb(f"  [{badge}] {label:<18} {detail}")
        log_cb(f" Checks completed in {res['elapsed_ms']:.0f} ms ")
        for item in res["warnings"]:
            log_cb(f"⚠️ [WARNING] {item}")
    return {**res, "ffmpeg": FFMPEG_AVAILABLE, "nvenc": bool(_HW_NVENC_AVAILABLE), "stages": states}


def normalize_input_video_path(raw_path: Optional[str]) -> str:
    """Normalize terminal drag-and-drop paths (file:// URIs, percent-encoding, quotes, shell escapes, bracketed paste)."""
    import shlex
    from urllib.parse import unquote

    if not raw_path:
        return ""

    text = str(raw_path)
    text = re.sub(r"\x1b\[(?:200|201)~", "", text)
    text = re.sub(r"\x1b\[[0-9;?]*[ -/]*[@-~]", "", text)
    lines = [ln.strip() for ln in text.replace("\x00", "").splitlines() if ln.strip()]
    if not lines:
        return ""
    text = lines[0]

    if text.startswith("& ") and len(text) > 2:
        text = text[2:].strip()

    def _decode_uri(candidate: str) -> str:
        low = candidate.lower()
        decoded = candidate
        if low.startswith("file://localhost/"):
            decoded = unquote(candidate[len("file://localhost"):])
        elif low.startswith("file:///"):
            decoded = unquote(candidate[len("file://"):])
        elif low.startswith("file://"):
            decoded = unquote(candidate[len("file://"):])
        # Strip the leading slash Windows file:///C:/ URIs leave before the drive letter
        if os.name == "nt" and re.match(r"^/[A-Za-z]:[/\\]", decoded):
            decoded = decoded[1:]
        return decoded

    candidates: List[str] = []

    def _add_candidate(val: str):
        v = os.path.expanduser(val.strip())
        if v and v not in candidates:
            candidates.append(v)

    unquoted = text
    if len(unquoted) >= 2 and unquoted[0] == unquoted[-1] and unquoted[0] in ("'", '"'):
        unquoted = unquoted[1:-1].strip()
    _add_candidate(_decode_uri(unquoted))
    _add_candidate(unquoted)

    try:
        parts = shlex.split(text, posix=(os.name != "nt"))
        if parts:
            _add_candidate(_decode_uri(parts[0]))
            if len(parts) > 1:
                _add_candidate(_decode_uri(" ".join(parts)))
    except ValueError:
        pass

    _add_candidate(_decode_uri(re.sub(r"\\(.)", r"\1", unquoted)))

    for cand in candidates:
        if os.path.exists(cand):
            return cand
    return candidates[0] if candidates else ""


# Entry point called by GUI.py; redirects stdout to log_cb for the duration of the run
def run_pipeline(
    args,
    stop_event=None,
    log_cb=None,
    progress_cb=None,
    frame_cb=None,
    want_preview=None,
    skip_startup_check: bool = False,
    adaptive_hfdr: Optional[bool] = None,
    adaptive_unsharp: Optional[bool] = None,
    use_gpu: Optional[bool] = None,
    all_classes: bool = False,
):
    writer = _CallbackWriter(log_cb) if log_cb is not None else None
    cm = contextlib.redirect_stdout(writer) if writer is not None else contextlib.nullcontext()
    with cm:
        try:
            return _run_pipeline_impl(
                args=args,
                ext_stop_event=stop_event,
                progress_cb=progress_cb,
                frame_cb=frame_cb,
                want_preview=want_preview,
                skip_startup_check=skip_startup_check,
                adaptive_hfdr=adaptive_hfdr,
                adaptive_unsharp=adaptive_unsharp,
                use_gpu_override=use_gpu,
                all_classes=all_classes,
            )
        finally:
            if writer is not None:
                writer.flush()


def _run_pipeline_impl(
    args,
    ext_stop_event=None,
    progress_cb=None,
    frame_cb=None,
    want_preview=None,
    skip_startup_check: bool = False,
    adaptive_hfdr: Optional[bool] = None,
    adaptive_unsharp: Optional[bool] = None,
    use_gpu_override: Optional[bool] = None,
    all_classes: bool = False,
):
    global FFMPEG_VIDEO_CODEC, FFMPEG_PRESET, FFMPEG_CRF_VALUE, USE_NVENC, NVENC_AVAILABLE
    global ENABLE_WATERMARK, ADAPTIVE_HFDR_ENABLED, ADAPTIVE_FFMPEG_UNSHARP_ENABLED, USE_GPU_IN_SCRIPT
    start_time_total = time.time()

    def _cancelled() -> bool:
        return bool(ext_stop_event is not None and ext_stop_event.is_set())

    processing_loop_active = True
    frame_count = 0
    original_width = 0
    original_height = 0
    fps = 0.0
    total_frames = 0
    model = None
    tracking_stats = {
        "unique_ids": set(),
        "id_appearances": {},
        "track_first_seen": {},
        "track_last_seen": {},
    }
    pass1_elapsed_s = 0.0
    pass2_elapsed_s = 0.0

    USE_NVENC = not bool(args.no_nvenc)
    ENABLE_WATERMARK = bool(args.watermark)
    if adaptive_hfdr is not None:
        ADAPTIVE_HFDR_ENABLED = bool(adaptive_hfdr)
    if adaptive_unsharp is not None:
        ADAPTIVE_FFMPEG_UNSHARP_ENABLED = bool(adaptive_unsharp)
    if use_gpu_override is not None:
        USE_GPU_IN_SCRIPT = bool(use_gpu_override)

    FFMPEG_VIDEO_CODEC = str(args.codec or "libx264").strip() or "libx264"
    FFMPEG_PRESET = str(args.preset or "ultrafast").strip() or "ultrafast"
    try:
        FFMPEG_CRF_VALUE = max(0, min(51, int(args.crf)))
    except Exception:
        FFMPEG_CRF_VALUE = 24

    if args.legacy_v40 or args.engine in ("v4.0", "4.0"):
        effective_v5_profile = "legacy_v40"
    elif args.legacy_v45 or args.engine in ("v4.5", "4.5"):
        effective_v5_profile = "legacy_v45"
    elif args.engine in ("v5.0", "5.0"):
        effective_v5_profile = args.v5_profile if args.v5_profile in ("flagship", "fast", "online") else "flagship"
    else:
        effective_v5_profile = args.v5_profile
    startup_engine_tag = detect_engine_version_tag(v5_profile=effective_v5_profile)

    if not skip_startup_check or not _SYSTEM_CHECK_DONE or (USE_NVENC and _HW_NVENC_AVAILABLE is None):
        probe_system(startup_engine_tag, effective_v5_profile, args.model, use_nvenc=USE_NVENC, load_imports=True, log_cb=print)
    else:
        NVENC_AVAILABLE = bool(USE_NVENC and _HW_NVENC_AVAILABLE)
        _ensure_runtime_imports(silent=False)
    if _cancelled():
        return False

    try:
        cpu_cores = os.cpu_count()
        if cpu_cores and torch is not None:
            torch.set_num_threads(max(1, cpu_cores // 2))
    except Exception:
        pass

    try:
        rgb_parts = [int(c.strip()) for c in str(args.box_color).split(",")]
        if len(rgb_parts) != 3 or not all(0 <= c <= 255 for c in rgb_parts):
            raise ValueError
        box_color = (rgb_parts[2], rgb_parts[1], rgb_parts[0])
    except Exception:
        print("⚠️ [WARNING] Invalid box color format. Use R,G,B (0-255). Defaulting to green.")
        box_color = (0, 255, 0)

    current_input_video = normalize_input_video_path(args.input_video)

    roi_enabled = args.roi_enabled.lower() == 'true'
    roi_coords = None
    roi_show_overlay = args.roi_show_overlay.lower() == 'true'
    roi_overlay_opacity = max(0, min(100, args.roi_overlay_opacity))

    if roi_enabled:
        roi_coords = {
            'x': max(0.0, min(1.0, args.roi_x)),
            'y': max(0.0, min(1.0, args.roi_y)),
            'width': max(0.0, min(1.0, args.roi_width)),
            'height': max(0.0, min(1.0, args.roi_height))
        }
        if roi_coords['width'] <= 0 or roi_coords['height'] <= 0:
            print("⚠️ [WARNING] Invalid ROI dimensions. Disabling ROI.")
            roi_enabled = False
            roi_coords = None
        else:
            roi_pct_x = roi_coords['x'] * 100
            roi_pct_y = roi_coords['y'] * 100
            roi_pct_w = roi_coords['width'] * 100
            roi_pct_h = roi_coords['height'] * 100
            print(f"[INFO] ROI ENABLED: Position ({roi_pct_x:.1f}%, {roi_pct_y:.1f}%) Size ({roi_pct_w:.1f}% x {roi_pct_h:.1f}%)")
            if roi_show_overlay:
                print(f"[INFO] ROI overlay enabled with {roi_overlay_opacity}% opacity")
            else:
                print("[INFO] ROI overlay disabled")
    else:
        print("[INFO] ROI disabled - tracking entire frame")

    if not os.path.exists(current_input_video) and not os.path.isabs(current_input_video):
        potential_input_path = os.path.join("input", current_input_video)
        if os.path.exists(potential_input_path) and os.path.isfile(potential_input_path):
            current_input_video = potential_input_path
            print(f"[INFO] Input path adjusted to: {current_input_video}")

    if not current_input_video:
        print("❌ [ERROR] No input video path provided. Exiting."); return False
    if not os.path.exists(current_input_video) or not os.path.isfile(current_input_video):
        print(f"❌ [ERROR] Input video file not found or is not a file: {current_input_video}"); return False

    use_gpu = USE_GPU_IN_SCRIPT

    final_output_video_path = args.output_video
    if args.output_video == DEFAULT_OUTPUT_VIDEO_PATH_MARKER:
        input_basename_only = os.path.basename(current_input_video)
        name, ext = os.path.splitext(input_basename_only)
        base_name = f"{name}_processed.mp4"
        final_output_video_path = os.path.join(OUTPUT_SUBDIRECTORY, base_name)
    else:
        if not os.path.isabs(args.output_video):
            final_output_video_path = os.path.join(OUTPUT_SUBDIRECTORY, os.path.basename(args.output_video))
        if not final_output_video_path.lower().endswith('.mp4'):
            final_output_video_path = os.path.splitext(final_output_video_path)[0] + '.mp4'
    final_output_dir = os.path.dirname(os.path.abspath(final_output_video_path))
    os.makedirs(final_output_dir, exist_ok=True)
    temp_silent_video_abs_path = os.path.join(final_output_dir, TEMP_VIDEO_BASENAME)

    print(f"[INFO] Final output video will be saved as: {final_output_video_path}")

    device_to_use = "cpu"
    if use_gpu and torch.cuda.is_available():
        device_to_use = "cuda"
        gpu_name = torch.cuda.get_device_name(0)
        gpu_mem_total = torch.cuda.get_device_properties(0).total_memory / (1024**2)
        print(f"✅ [SUCCESS] CUDA GPU available: {gpu_name} ({gpu_mem_total:.0f}MB VRAM)")
        print(f"   PyTorch CUDA: {torch.version.cuda}")
    elif use_gpu:
        print("⚠️ [WARNING] CUDA GPU not found. Falling back to CPU.")
        print(f"   torch.cuda.is_available() = False | PyTorch build: {torch.__version__}")
    else:
        print("ℹ️ [INFO] Using CPU.")

    model_path = _resolve_model_path(args.model)

    print(f"[INFO] Loading model: {model_path} on {device_to_use}")
    try:
        model = YOLO(model_path)
        model.to(device_to_use)
        print(f"✅ [SUCCESS] Model loaded.")
    except Exception as e:
        print(f"❌ [ERROR] Failed to load model: {e}")
        return False

    print(f"[INFO] Tracking classes: {args.allowed_classes}")

    if _cancelled():
        return False

    cap = open_video_capture(current_input_video)
    if not cap.isOpened():
        print(f"❌ [ERROR] Failed to open input video file: {current_input_video}")
        return False

    original_width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    original_height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    fps = cap.get(cv2.CAP_PROP_FPS)
    if fps == 0.0 or fps is None:
        fps = 30.0; print(f"⚠️ [WARNING] FPS not readable, defaulting to {fps} FPS.")
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))

    vf_filter = ""
    reader_rotation = resolve_video_rotation(cap, current_input_video)
    if reader_rotation in (90, 270):
        original_width, original_height = original_height, original_width
    if reader_rotation:
        print(f"[INFO] Rotating decoded frames by {reader_rotation} degrees. Dimensions: {original_width}x{original_height}.")
    ffmpeg_output_width = original_width
    ffmpeg_output_height = original_height

    # Crop off a single trailing pixel when dimensions are odd so yuv420p codecs accept the stream
    odd_crop_needed = (ffmpeg_output_width % 2 != 0) or (ffmpeg_output_height % 2 != 0)
    if ffmpeg_output_width % 2 != 0:
        ffmpeg_output_width -= 1
        print(f"⚠️ [WARNING] Adjusted final output width to {ffmpeg_output_width} for FFmpeg codec compatibility (even dimension).")
    if ffmpeg_output_height % 2 != 0:
        ffmpeg_output_height -= 1
        print(f"⚠️ [WARNING] Adjusted final output height to {ffmpeg_output_height} for FFmpeg codec compatibility (even dimension).")
    if odd_crop_needed and FFMPEG_AVAILABLE:
        crop_filter = f"crop={ffmpeg_output_width}:{ffmpeg_output_height}:0:0"
        vf_filter = f"{vf_filter},{crop_filter}" if vf_filter else crop_filter

    watermark_filter = get_watermark_filter() if FFMPEG_AVAILABLE else ""
    use_opencv_watermark = bool(ENABLE_WATERMARK and not watermark_filter)
    if watermark_filter:
        if vf_filter:
            vf_filter = f"{vf_filter},{watermark_filter}"
        else:
            vf_filter = watermark_filter
        print(f"[INFO] Final FFmpeg filter chain: {vf_filter[:80]}..." if len(vf_filter) > 80 else f"[INFO] Final FFmpeg filter chain: {vf_filter}")
    elif use_opencv_watermark:
        print(f"[INFO] Watermark ENABLED (OpenCV fallback): \"{WATERMARK_TEXT}\"")
    else:
        print("[INFO] Watermark DISABLED.")

    if ADAPTIVE_FFMPEG_UNSHARP_ENABLED:
        unsharp_filter = f"unsharp={ADAPTIVE_FFMPEG_UNSHARP_MSIZE}:{ADAPTIVE_FFMPEG_UNSHARP_MSIZE}:{ADAPTIVE_FFMPEG_UNSHARP_AMOUNT}:{ADAPTIVE_FFMPEG_UNSHARP_MSIZE}:{ADAPTIVE_FFMPEG_UNSHARP_MSIZE}:0"
        vf_filter = f"{vf_filter},{unsharp_filter}" if vf_filter else unsharp_filter
        print(f"[INFO] Adaptive FFmpeg hybrid unsharp enabled: {ADAPTIVE_FFMPEG_UNSHARP_AMOUNT}")

    effective_tracking_width, effective_tracking_height, needs_resize = compute_processing_dimensions(
        original_width, original_height, TARGET_PROCESSING_WIDTH
    )
    target_width_for_reader = TARGET_PROCESSING_WIDTH if needs_resize else None
    if needs_resize:
        print(f"[INFO] Internal object tracking will be performed on frames resized to {effective_tracking_width}x{effective_tracking_height}.")
    else:
        print(f"[INFO] Internal object tracking will be performed on frames at raw original resolution: {effective_tracking_width}x{effective_tracking_height}.")

    print(f"[INFO] Final output video will be {ffmpeg_output_width}x{ffmpeg_output_height} at {fps:.2f} FPS (after rotation correction).")
    if not FFMPEG_AVAILABLE:
        print("[INFO] FFmpeg unavailable; encoding silent video with OpenCV mp4v.")
    elif NVENC_AVAILABLE:
        print(f"[INFO] FFmpeg encoding with codec: hevc_nvenc, CQ: {FFMPEG_CRF_VALUE}, Preset: {NVENC_PRESET}.")
    else:
        print(f"[INFO] FFmpeg encoding with codec: {FFMPEG_VIDEO_CODEC}, CRF: {FFMPEG_CRF_VALUE}, Preset: {FFMPEG_PRESET}.")

    v5_overrides = {}
    if args.tracker:
        v5_overrides["tracker"] = args.tracker
    if args.v5_tracklet_stitch == "true":
        v5_overrides["tracklet_stitch"] = True
    elif args.v5_tracklet_stitch == "false":
        v5_overrides["tracklet_stitch"] = False
    if effective_v5_profile not in ("legacy_v45", "legacy_v40"):
        v5_overrides["witness_gossip"] = (args.v5_witness_gossip == "true")
        v5_overrides["constellation_cut_rescue"] = (args.v5_constellation_cut_rescue == "true")

    if device_to_use == "cuda" and torch.cuda.is_available():
        try:
            torch.cuda.reset_peak_memory_stats()
        except Exception:
            pass

    v5_engine = GlyphMotionV5Engine(
        profile=effective_v5_profile,
        model=model,
        device=device_to_use,
        frame_w=effective_tracking_width,
        frame_h=effective_tracking_height,
        fps=fps,
        allowed_classes=args.allowed_classes,
        all_classes=bool(all_classes or (args.allowed_classes and list(args.allowed_classes) == ["*"])),
        roi_coords=roi_coords if roi_enabled else None,
        **v5_overrides,
    )
    use_two_pass_stitch = bool(v5_engine.config.v5_enabled and v5_engine.config.tracklet_stitch)
    engine_tag = detect_engine_version_tag(
        v5_profile=v5_engine.config.name,
        v5_enabled=v5_engine.config.v5_enabled,
    )
    use_fp16_infer = bool(device_to_use == "cuda" and v5_engine.config.use_fp16)
    if device_to_use == "cuda":
        batch_infer_size = int(v5_engine.config.infer_batch_size) if v5_engine.config.infer_batch_size is not None else INFER_BATCH_SIZE
    else:
        batch_infer_size = 1
    print(
        f"🚀 Project GlyphMotion {engine_tag} (build v{GLYPHMOTION_VERSION}) | profile={v5_engine.config.name} | "
        f"tracker={os.path.basename(v5_engine.resolved_tracker)} | stitch_2pass={use_two_pass_stitch} | "
        f"gossip={v5_engine.config.witness_gossip} | const_cut={v5_engine.config.constellation_cut_rescue} | "
        f"batch={batch_infer_size} | fp16={use_fp16_infer}"
    )

    adaptive_controller = PipelineController(
        target_fps=ADAPTIVE_TARGET_FPS,
        initial_filter_strength=ADAPTIVE_FFMPEG_UNSHARP_AMOUNT,
        initial_alpha=ADAPTIVE_INITIAL_ALPHA
    )
    unified_controller = UnifiedModeController(
        motion_threshold=ADAPTIVE_UNIFIED_MOTION_THRESHOLD,
        object_threshold=ADAPTIVE_UNIFIED_OBJECT_THRESHOLD,
        hysteresis=ADAPTIVE_UNIFIED_HYSTERESIS
    )
    total_detections = 0
    sum_confidence = 0.0
    prev_loop_time = time.perf_counter()
    processing_error = None
    stitched_frames_map = None

    def _accumulate_track_stats(frame_tracks, frame_idx: int = 0):
        nonlocal total_detections, sum_confidence
        frame_dets_render = []
        for tr in frame_tracks:
            tid = int(tr.track_id)
            x1i, y1i, x2i, y2i = int(round(tr.x1)), int(round(tr.y1)), int(round(tr.x2)), int(round(tr.y2))
            conf_f = float(tr.conf)
            total_detections += 1
            sum_confidence += conf_f
            tracking_stats["unique_ids"].add(tid)
            tracking_stats["id_appearances"][tid] = tracking_stats["id_appearances"].get(tid, 0) + 1
            if frame_idx > 0:
                if tid not in tracking_stats["track_first_seen"]:
                    tracking_stats["track_first_seen"][tid] = (frame_idx, (x1i, y1i, x2i, y2i))
                tracking_stats["track_last_seen"][tid] = (frame_idx, (x1i, y1i, x2i, y2i))
            frame_dets_render.append((x1i, y1i, x2i, y2i, tid, tr.class_name, conf_f))
        return frame_dets_render

    # Pass 1: metadata-only tracking (0 raw 4K frames buffered in RAM)
    if use_two_pass_stitch:
        print(f"[INFO] [v5.0 Pass 1/2] Metadata-only tracking pass (0 raw 4K frames buffered)...")
        p1_start_perf = time.perf_counter()
        p1_stop = threading.Event()
        p1_q_depth = max(32, batch_infer_size * 4)
        p1_in_q = queue.Queue(maxsize=p1_q_depth)
        p1_trk_q = queue.Queue(maxsize=p1_q_depth)
        p1_trk_state = {"tracked": 0, "error": None}
        p1_reader = threading.Thread(
            target=frame_reader_thread_func,
            args=(cap, p1_in_q, p1_stop, original_width, original_height, target_width_for_reader, False, reader_rotation),
            daemon=True,
        )
        p1_reader.start()

        def _p1_tracker_worker():
            try:
                while True:
                    if p1_stop.is_set() or _cancelled():
                        break
                    try:
                        ok_p, pkt_p = p1_trk_q.get(timeout=0.2)
                    except queue.Empty:
                        continue
                    if not ok_p:
                        p1_trk_q.task_done()
                        break
                    try:
                        f_idx_p, fp_p, det_np_p, emb_p = pkt_p
                        tracks_p = v5_engine.update(fp_p, det_np_p, f_idx_p, embeddings=emb_p)
                        p1_trk_state["tracked"] += 1
                        if frame_cb is not None and (want_preview is None or want_preview()):
                            raw_p = _resize_preview(fp_p)
                            ann_p = fp_p.copy()
                            for tr_p in tracks_p:
                                px1, py1, px2, py2 = int(round(tr_p.x1)), int(round(tr_p.y1)), int(round(tr_p.x2)), int(round(tr_p.y2))
                                lbl_p = f"ID:{int(tr_p.track_id)} {tr_p.class_name} {float(tr_p.conf):.2f}"
                                cv2.rectangle(ann_p, (px1, py1), (px2, py2), box_color, 2)
                                (tw_p, th_p), _ = cv2.getTextSize(lbl_p, cv2.FONT_HERSHEY_SIMPLEX, 0.5, 1)
                                cv2.rectangle(ann_p, (px1, py1 - th_p - 10), (px1 + tw_p, py1 - 5), box_color, -1)
                                cv2.putText(ann_p, lbl_p, (px1, py1 - 5), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 0), 1)
                            if roi_enabled and roi_coords and roi_show_overlay:
                                ann_p = draw_roi_overlay(ann_p, roi_coords, roi_overlay_opacity)
                            frame_cb(raw_p, _resize_preview(ann_p))
                    finally:
                        p1_trk_q.task_done()
            except KeyboardInterrupt:
                pass
            except Exception as err_p1:
                p1_trk_state["error"] = str(err_p1)
                p1_stop.set()

        p1_tracker = threading.Thread(target=_p1_tracker_worker, daemon=True)
        p1_tracker.start()
        p1_frames = 0
        try:
            p1_active = True
            while p1_active:
                if _cancelled():
                    raise KeyboardInterrupt
                batch_p1 = []
                hit_eof_p1 = False
                try:
                    ret0, fp0, _ = p1_in_q.get(timeout=0.2)
                    p1_in_q.task_done()
                    if not ret0:
                        p1_active = False
                        break
                    batch_p1.append(fp0)
                except queue.Empty:
                    if not p1_reader.is_alive() and p1_in_q.empty():
                        raise RuntimeError("Frame reader stopped before reaching the end of the video (Pass 1)")
                    continue
                while len(batch_p1) < batch_infer_size:
                    try:
                        retn, fpn, _ = p1_in_q.get(timeout=0.025)
                        p1_in_q.task_done()
                        if not retn:
                            hit_eof_p1 = True
                            break
                        batch_p1.append(fpn)
                    except queue.Empty:
                        break

                bc = len(batch_p1)
                if use_fp16_infer:
                    with torch.amp.autocast("cuda", dtype=torch.float16):
                        res_list = model.predict(batch_p1, verbose=False, conf=args.confidence_threshold, batch=bc)
                else:
                    res_list = model.predict(batch_p1, verbose=False, conf=args.confidence_threshold, batch=bc)
                embs_list = v5_engine.extract_embeddings(res_list, batch_p1)

                for idx_b, fp_item in enumerate(batch_p1):
                    p1_frames += 1
                    ro = res_list[idx_b] if idx_b < len(res_list) else None
                    dnp = ro.boxes.cpu().numpy() if (ro is not None and ro.boxes is not None) else None
                    while not p1_stop.is_set():
                        if _cancelled():
                            raise KeyboardInterrupt
                        if p1_trk_state["error"]:
                            raise RuntimeError(p1_trk_state["error"])
                        try:
                            p1_trk_q.put((True, (p1_frames, fp_item, dnp, embs_list[idx_b])), timeout=0.2)
                            break
                        except queue.Full:
                            continue
                del res_list
                if progress_cb is not None:
                    progress_cb("Pass 1/2 Track", p1_frames, total_frames, "", True)
                if hit_eof_p1:
                    p1_active = False
                    break
        except KeyboardInterrupt:
            processing_error = "Processing interrupted"
            p1_stop.set()
        except Exception as e_p1:
            processing_error = str(e_p1)
            p1_stop.set()
            print(f"❌ [ERROR] Pass 1 tracking failed: {e_p1}")
        finally:
            if p1_reader.is_alive():
                p1_reader.join(timeout=5.0)
            if processing_error is None and p1_tracker.is_alive():
                while p1_tracker.is_alive() and not p1_stop.is_set() and not _cancelled():
                    try:
                        p1_trk_q.put((False, None), timeout=0.2)
                        break
                    except queue.Full:
                        continue
            p1_join_deadline = time.monotonic() + 30.0
            while p1_tracker.is_alive():
                p1_tracker.join(timeout=0.5)
                if p1_tracker.is_alive() and (_cancelled() or p1_stop.is_set() or time.monotonic() > p1_join_deadline):
                    p1_stop.set()
                    p1_tracker.join(timeout=5.0)
                    break
            if p1_trk_state["error"] and processing_error is None:
                processing_error = p1_trk_state["error"]
            v5_engine.close()
            if cap.isOpened():
                cap.release()

        if processing_error is not None or _cancelled():
            return False

        stitched_frames_map, _id_remap, _st_telem = v5_engine.finalize_stitches()
        # Free model weights and trajectory buffers before opening Pass 2 at full resolution
        v5_engine._trajectory_buffer.clear()
        model = None
        if device_to_use == "cuda" and torch.cuda.is_available():
            try:
                torch.cuda.empty_cache()
            except Exception:
                pass
        import gc
        gc.collect()
        pass1_elapsed_s = max(0.001, time.perf_counter() - p1_start_perf)
        print(
            f"✅ [v5.0 Pass 1/2] Tracked {p1_frames} frames & finalized tracklet graph "
            f"(intra={_st_telem['tracklet_stitches_intra']}, cross={_st_telem['tracklet_stitches_cross']}, "
            f"stitch_time={_st_telem['tracklet_stitch_total_ms']:.2f} ms)."
        )
        # Reopen video cleanly for Pass 2 full-4K async render + NVENC encode
        if _cancelled():
            return False
        cap = open_video_capture(current_input_video)
        if not cap.isOpened():
            print(f"❌ [ERROR] Failed to reopen input video for Pass 2 render: {current_input_video}")
            return False
        prev_loop_time = time.perf_counter()
    p2_start_perf = time.perf_counter()

    inline_audio_mux = bool(FFMPEG_AVAILABLE)
    encoder_output_path = final_output_video_path if inline_audio_mux else temp_silent_video_abs_path
    audio_src_for_encoder = current_input_video if inline_audio_mux else None
    active_pipe_pix_fmt = PIPE_PIX_FMT if (original_width % 2 == 0 and original_height % 2 == 0) else "bgr24"
    ffmpeg_process = None
    cv_video_writer = None
    ffmpeg_errors = deque(maxlen=16)
    stderr_thread = None
    # Use FFmpeg when available; otherwise fall back to OpenCV's silent mp4v writer
    if FFMPEG_AVAILABLE:
        try:
            ffmpeg_process = start_ffmpeg_video_encoder(
                encoder_output_path,
                original_width,
                original_height,
                fps,
                vf_filter_string=vf_filter,
                audio_source_path=audio_src_for_encoder,
                pipe_pix_fmt=active_pipe_pix_fmt,
                engine_tag=engine_tag,
                v5_profile=v5_engine.config.name,
            )
        except (OSError, ValueError) as exc:
            print(f"❌ [ERROR] Failed to start FFmpeg video encoder: {exc}")
            v5_engine.close()
            cap.release()
            return False
        if not ffmpeg_process:
            print("❌ [ERROR] Failed to start FFmpeg video encoder. Exiting.")
            v5_engine.close()
            cap.release()
            return False
        stderr_thread = threading.Thread(target=drain_ffmpeg_stderr, args=(ffmpeg_process.stderr, ffmpeg_errors), daemon=True)
        stderr_thread.start()
    else:
        cv_video_writer = cv2.VideoWriter(
            encoder_output_path,
            cv2.VideoWriter_fourcc(*"mp4v"),
            fps,
            (original_width, original_height),
        )
        if not cv_video_writer.isOpened():
            print(f"❌ [ERROR] Could not open OpenCV video writer for '{encoder_output_path}'.")
            v5_engine.close()
            cap.release()
            return False

    # Keep pipeline queues shallow for 4K footage so full-resolution frames do not spike RAM
    is_high_res_4k = (original_width * original_height) >= 3_600_000
    p2_frame_q_size = 4 if is_high_res_4k else FRAME_QUEUE_SIZE
    p2_render_q_size = 4 if is_high_res_4k else RENDER_QUEUE_SIZE
    p2_output_q_size = 4 if is_high_res_4k else OUTPUT_QUEUE_SIZE
    stop_event = threading.Event()
    frame_input_queue = queue.Queue(maxsize=p2_frame_q_size)
    track_input_queue = queue.Queue(maxsize=p2_render_q_size)
    render_input_queue = queue.Queue(maxsize=p2_render_q_size)
    frame_output_queue = queue.Queue(maxsize=p2_output_q_size)
    writer_state = {"written": 0, "last_write": time.monotonic(), "error": None}
    render_state = {"rendered": 0, "error": None, "adaptive": ""}
    tracker_state = {"tracked": 0, "error": None}

    p2_reader_resize_w = None if use_two_pass_stitch else target_width_for_reader
    reader_thread = threading.Thread(
        target=frame_reader_thread_func,
        args=(cap, frame_input_queue, stop_event, original_width, original_height, p2_reader_resize_w, True, reader_rotation)
    )
    reader_thread.daemon = True
    reader_thread.start()

    writer_thread = threading.Thread(
        target=frame_writer_thread_func,
        args=(ffmpeg_process.stdin if ffmpeg_process is not None else None, frame_output_queue, stop_event, writer_state, active_pipe_pix_fmt, cv_video_writer)
    )
    writer_thread.daemon = True
    writer_thread.start()

    def enqueue_output(item):
        while True:
            if _cancelled() or stop_event.is_set():
                raise KeyboardInterrupt
            if writer_state["error"]:
                raise RuntimeError(writer_state["error"])
            if not writer_thread.is_alive():
                raise RuntimeError("Frame writer stopped before processing finished")
            if ffmpeg_process is not None:
                return_code = ffmpeg_process.poll()
                if return_code is not None:
                    raise RuntimeError(f"FFmpeg encoder exited unexpectedly (code {return_code})")
            try:
                frame_output_queue.put(item, timeout=0.2)
                return
            except queue.Full:
                if time.monotonic() - writer_state["last_write"] > ENCODER_STALL_TIMEOUT:
                    raise RuntimeError(f"FFmpeg encoder has not written a frame for {ENCODER_STALL_TIMEOUT:.0f} seconds")

    def enqueue_track(item):
        while True:
            if _cancelled() or stop_event.is_set():
                raise KeyboardInterrupt
            if tracker_state["error"]:
                raise RuntimeError(tracker_state["error"])
            if not tracker_thread.is_alive():
                raise RuntimeError("Tracker worker stopped before processing finished")
            if render_state["error"]:
                raise RuntimeError(render_state["error"])
            if writer_state["error"]:
                raise RuntimeError(writer_state["error"])
            try:
                track_input_queue.put(item, timeout=0.2)
                return
            except queue.Full:
                if time.monotonic() - writer_state["last_write"] > ENCODER_STALL_TIMEOUT:
                    raise RuntimeError(f"FFmpeg encoder has not written a frame for {ENCODER_STALL_TIMEOUT:.0f} seconds")

    def enqueue_render(item):
        while True:
            if _cancelled() or stop_event.is_set():
                raise KeyboardInterrupt
            if render_state["error"]:
                raise RuntimeError(render_state["error"])
            if not render_thread.is_alive():
                raise RuntimeError("Render worker stopped before processing finished")
            if writer_state["error"]:
                raise RuntimeError(writer_state["error"])
            try:
                render_input_queue.put(item, timeout=0.2)
                return
            except queue.Full:
                if time.monotonic() - writer_state["last_write"] > ENCODER_STALL_TIMEOUT:
                    raise RuntimeError(f"FFmpeg encoder has not written a frame for {ENCODER_STALL_TIMEOUT:.0f} seconds")

    def tracker_thread_func():
        prev_gray_for_motion = None
        try:
            while True:
                if stop_event.is_set() or _cancelled():
                    break
                try:
                    ok_pkt, pkt = track_input_queue.get(timeout=0.2)
                except queue.Empty:
                    continue
                if not ok_pkt:
                    track_input_queue.task_done()
                    enqueue_render((False, None))
                    break

                try:
                    (
                        cur_frame_idx,
                        original_frame,
                        frame_to_process,
                        det_boxes_np,
                        frame_emb,
                        frame_w,
                        frame_h,
                        instant_fps,
                    ) = pkt

                    motion_score = 1.0
                    current_gray = None
                    try:
                        resize_interp = cv2.INTER_NEAREST if use_two_pass_stitch else cv2.INTER_LINEAR
                        current_gray = cv2.cvtColor(cv2.resize(frame_to_process, (320, 180), interpolation=resize_interp), cv2.COLOR_BGR2GRAY)
                        if prev_gray_for_motion is not None:
                            motion_score = float(np.mean(cv2.absdiff(current_gray, prev_gray_for_motion))) / 255.0
                        prev_gray_for_motion = current_gray
                    except Exception:
                        pass

                    if use_two_pass_stitch:
                        tracks_out = stitched_frames_map.get(cur_frame_idx, []) if stitched_frames_map is not None else []
                    else:
                        tracks_out = v5_engine.update(
                            frame_to_process,
                            det_boxes_np,
                            cur_frame_idx,
                            embeddings=frame_emb,
                            original_frame=original_frame,
                        )

                    frame_detections = _accumulate_track_stats(tracks_out, frame_idx=cur_frame_idx)
                    detections_in_frame = len(frame_detections)

                    avg_conf_for_mode = (sum_confidence / max(1, total_detections)) if total_detections > 0 else 0.5
                    active_mode = unified_controller.decide_mode(motion_score, detections_in_frame, avg_conf_for_mode)

                    _filter_strength, pid_alpha = adaptive_controller.update(
                        instant_fps,
                        motion_score,
                        frame_output_queue.qsize(),
                        avg_conf_for_mode,
                    )

                    enqueue_render((True, (
                        cur_frame_idx,
                        original_frame,
                        frame_to_process,
                        frame_detections,
                        frame_w,
                        frame_h,
                        motion_score,
                        current_gray,
                        active_mode,
                        pid_alpha,
                        instant_fps,
                        detections_in_frame,
                    )))
                    tracker_state["tracked"] += 1
                finally:
                    track_input_queue.task_done()
        except KeyboardInterrupt:
            pass
        except Exception as t_err:
            tracker_state["error"] = str(t_err)

    def render_thread_func():
        prev_gray_for_temporal = None
        cached_hf_detail = None
        cached_hf_frame_index = -9999
        cached_roi_mask = None
        roi_mask_last_rebuild = -9999
        prev_output_frame = None
        try:
            while True:
                if stop_event.is_set():
                    break
                try:
                    ok_pkt, pkt = render_input_queue.get(timeout=0.2)
                except queue.Empty:
                    continue
                if not ok_pkt:
                    render_input_queue.task_done()
                    enqueue_output((False, None))
                    break

                try:
                    (
                        cur_frame_idx,
                        original_frame,
                        frame_to_process,
                        frame_detections,
                        frame_w,
                        frame_h,
                        motion_score,
                        current_gray,
                        active_mode,
                        pid_alpha,
                        instant_fps,
                        detections_in_frame,
                    ) = pkt

                    hfdr_state = "NONE"
                    skip_temporal = False
                    temporal_blended = False
                    should_gate = motion_score >= ADAPTIVE_MOTION_GATE_THRESHOLD
                    if not ADAPTIVE_HFDR_ENABLED:
                        hfdr_state = "OFF"
                    elif should_gate:
                        hfdr_state = "GATED"
                    else:
                        if current_gray is not None and (cur_frame_idx % ADAPTIVE_TEMPORAL_KEYFRAME_INTERVAL != 0):
                            skip_temporal, _, temporal_blended = should_reuse_frame(current_gray, prev_gray_for_temporal, ADAPTIVE_TEMPORAL_THRESHOLD)
                        if current_gray is not None:
                            prev_gray_for_temporal = current_gray

                        need_recompute_hf = True
                        if skip_temporal and cached_hf_detail is not None:
                            need_recompute_hf = False
                        elif cached_hf_detail is not None and (cur_frame_idx - cached_hf_frame_index) < max(1, ADAPTIVE_HFDR_CACHE_INTERVAL):
                            need_recompute_hf = False

                        if original_frame is not None:
                            try:
                                if original_frame.shape[1] != original_width or original_frame.shape[0] != original_height:
                                    original_for_hf = cv2.resize(original_frame, (original_width, original_height), interpolation=cv2.INTER_AREA)
                                else:
                                    original_for_hf = original_frame

                                if need_recompute_hf:
                                    cached_hf_detail = extract_hf_detail_only(original_for_hf, alpha=pid_alpha, sigma=ADAPTIVE_HFDR_SIGMA)
                                    cached_hf_frame_index = cur_frame_idx
                                    hfdr_state = "FRESH"
                                else:
                                    hfdr_state = "CACHED"
                            except Exception as hfdr_error:
                                if cur_frame_idx <= 5:
                                    print(f"⚠️ [WARNING] HFDR extraction failed on frame {cur_frame_idx}: {hfdr_error}")

                    if original_frame is not None and original_frame.shape[1] == original_width and original_frame.shape[0] == original_height:
                        annotated_frame_for_output = original_frame
                    elif frame_to_process.shape[1] != original_width or frame_to_process.shape[0] != original_height:
                        annotated_frame_for_output = cv2.resize(
                            frame_to_process,
                            (original_width, original_height),
                            interpolation=cv2.INTER_CUBIC,
                        )
                    else:
                        annotated_frame_for_output = frame_to_process.copy()

                    do_gui_preview = frame_cb is not None and (want_preview is None or want_preview())
                    raw_preview_frame = _resize_preview(annotated_frame_for_output) if do_gui_preview else None

                    out_h, out_w = annotated_frame_for_output.shape[:2]
                    sx = out_w / float(max(1, frame_w))
                    sy = out_h / float(max(1, frame_h))
                    draw_scale = max(1.0, out_w / 1920.0)
                    box_thickness = max(2, int(round(2 * draw_scale)))
                    font_scale = 0.5 * draw_scale
                    font_thickness = max(1, int(round(1 * draw_scale)))
                    pad_y = max(5, int(round(5 * draw_scale)))
                    pad_top = max(10, int(round(10 * draw_scale)))

                    scaled_roi_detections = []
                    for x1, y1, x2, y2, track_id, class_name, conf_float in frame_detections:
                        ox1 = int(round(x1 * sx))
                        oy1 = int(round(y1 * sy))
                        ox2 = int(round(x2 * sx))
                        oy2 = int(round(y2 * sy))
                        scaled_roi_detections.append((ox1, oy1, ox2, oy2, class_name, conf_float))

                        label = f"ID:{track_id} {class_name} {conf_float:.2f}"
                        cv2.rectangle(annotated_frame_for_output, (ox1, oy1), (ox2, oy2), box_color, box_thickness)
                        (tw, th), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, font_scale, font_thickness)
                        cv2.rectangle(annotated_frame_for_output, (ox1, oy1 - th - pad_top), (ox1 + tw, oy1 - pad_y), box_color, -1)
                        cv2.putText(annotated_frame_for_output, label, (ox1, oy1 - pad_y), cv2.FONT_HERSHEY_SIMPLEX, font_scale, (0, 0, 0), font_thickness)

                    if roi_enabled and roi_coords and roi_show_overlay:
                        annotated_frame_for_output = draw_roi_overlay(annotated_frame_for_output, roi_coords, roi_overlay_opacity)

                    if ADAPTIVE_HFDR_ENABLED and not should_gate and original_frame is not None and cached_hf_detail is not None:
                        try:
                            if active_mode == "B" and len(scaled_roi_detections) > 0:
                                roi_refresh_interval = adaptive_controller.compute_roi_refresh_interval(motion_score)
                                if cached_roi_mask is None or (cur_frame_idx - roi_mask_last_rebuild) >= roi_refresh_interval:
                                    cached_roi_mask = build_roi_mask(annotated_frame_for_output.shape, scaled_roi_detections, margin=ADAPTIVE_ROI_MARGIN_PX)
                                    roi_mask_last_rebuild = cur_frame_idx
                                annotated_frame_for_output = apply_roi_hfdr(annotated_frame_for_output, cached_hf_detail, cached_roi_mask)
                            else:
                                annotated_frame_for_output = apply_hf_detail(annotated_frame_for_output, cached_hf_detail)
                        except Exception as hfdr_error:
                            if cur_frame_idx <= 5:
                                print(f"⚠️ [WARNING] HFDR application failed on frame {cur_frame_idx}: {hfdr_error}")

                    if ADAPTIVE_HFDR_ENABLED and temporal_blended and prev_output_frame is not None:
                        try:
                            if prev_output_frame.shape == annotated_frame_for_output.shape:
                                annotated_frame_for_output = cv2.addWeighted(
                                    annotated_frame_for_output, ADAPTIVE_TEMPORAL_BLEND_ALPHA,
                                    prev_output_frame, 1.0 - ADAPTIVE_TEMPORAL_BLEND_ALPHA, 0
                                )
                        except Exception:
                            pass

                    if use_opencv_watermark:
                        annotated_frame_for_output = draw_opencv_watermark(annotated_frame_for_output)

                    if do_gui_preview:
                        frame_cb(raw_preview_frame, _resize_preview(annotated_frame_for_output))

                    prev_output_frame = annotated_frame_for_output
                    render_state["adaptive"] = f"Mode:{active_mode} | HFDR:{hfdr_state} | Det:{detections_in_frame}"
                    enqueue_output((True, annotated_frame_for_output))
                    render_state["rendered"] += 1
                finally:
                    render_input_queue.task_done()
        except KeyboardInterrupt:
            pass
        except Exception as r_err:
            render_state["error"] = str(r_err)
        finally:
            prev_output_frame = None
            cached_hf_detail = None

    tracker_thread = threading.Thread(target=tracker_thread_func, daemon=True)
    tracker_thread.start()
    render_thread = threading.Thread(target=render_thread_func, daemon=True)
    render_thread.start()

    try:
        while processing_loop_active:
            if _cancelled():
                raise KeyboardInterrupt
            batch_items = []
            hit_eof = False
            try:
                ret0, fp0, orig0 = frame_input_queue.get(timeout=0.2)
                frame_input_queue.task_done()
                if not ret0:
                    processing_loop_active = False
                    break
                batch_items.append((fp0, orig0))
            except queue.Empty:
                if not reader_thread.is_alive() and frame_input_queue.empty():
                    raise RuntimeError("Frame reader stopped before reaching the end of the video")
                continue

            while len(batch_items) < batch_infer_size:
                try:
                    if use_two_pass_stitch:
                        ret_n, fp_n, orig_n = frame_input_queue.get_nowait()
                    else:
                        ret_n, fp_n, orig_n = frame_input_queue.get(timeout=0.025)
                    frame_input_queue.task_done()
                    if not ret_n:
                        hit_eof = True
                        break
                    batch_items.append((fp_n, orig_n))
                except queue.Empty:
                    break

            batch_count = len(batch_items)

            now_loop_time = time.perf_counter()
            batch_instant_fps = batch_count / max(0.001, (now_loop_time - prev_loop_time))
            prev_loop_time = now_loop_time

            if use_two_pass_stitch:
                results_list = [None] * batch_count
                frame_embeddings = [None] * batch_count
            else:
                batch_imgs = [item[0] for item in batch_items]
                if use_fp16_infer:
                    with torch.amp.autocast("cuda", dtype=torch.float16):
                        results_list = model.predict(
                            batch_imgs,
                            verbose=False,
                            conf=args.confidence_threshold,
                            batch=batch_count,
                        )
                else:
                    results_list = model.predict(
                        batch_imgs,
                        verbose=False,
                        conf=args.confidence_threshold,
                        batch=batch_count,
                    )
                frame_embeddings = v5_engine.extract_embeddings(results_list, batch_imgs)

            for idx_item, (frame_to_process, original_frame) in enumerate(batch_items):
                frame_count += 1
                res_obj = results_list[idx_item] if idx_item < len(results_list) else None
                det_boxes_np = res_obj.boxes.cpu().numpy() if (res_obj is not None and res_obj.boxes is not None) else None
                if use_two_pass_stitch:
                    frame_w, frame_h = effective_tracking_width, effective_tracking_height
                else:
                    frame_h, frame_w = frame_to_process.shape[:2]
                enqueue_track((True, (
                    frame_count,
                    original_frame,
                    frame_to_process,
                    det_boxes_np,
                    frame_embeddings[idx_item],
                    frame_w,
                    frame_h,
                    batch_instant_fps,
                )))

            del results_list
            if progress_cb is not None:
                progress_cb("Pass 2/2 Render" if use_two_pass_stitch else "Processing", frame_count, total_frames, render_state.get("adaptive") or "", use_two_pass_stitch)
            if hit_eof:
                processing_loop_active = False
                break

    except KeyboardInterrupt:
        processing_error = "Processing interrupted"
        processing_loop_active = False
    except Exception as e:
        processing_loop_active = False
        processing_error = str(e)
        print(f"❌ [ERROR] An unexpected error occurred in main processing loop: {e}")
    finally:
        if processing_error is not None:
            stop_event.set()

        if reader_thread is not None and reader_thread.is_alive():
            reader_thread.join(timeout=5.0)
            if reader_thread.is_alive():
                print("⚠️ [WARNING] Frame reader didn't finish in time.")

        if processing_error is None and tracker_thread.is_alive():
            try:
                enqueue_track((False, None))
            except (Exception, KeyboardInterrupt) as e:
                processing_error = str(e) or "Processing interrupted"
                print(f"❌ [ERROR] Could not finish tracker stage: {processing_error}")
                stop_event.set()

        if tracker_thread is not None and tracker_thread.is_alive():
            while tracker_thread.is_alive():
                tracker_thread.join(timeout=1.0)
                if tracker_thread.is_alive() and (processing_error or _cancelled() or time.monotonic() - writer_state["last_write"] > ENCODER_STALL_TIMEOUT):
                    processing_error = processing_error or ("Processing interrupted" if _cancelled() else f"FFmpeg encoder has not written a frame for {ENCODER_STALL_TIMEOUT:.0f} seconds")
                    stop_event.set()
                    break

        if tracker_state["error"] and processing_error is None:
            processing_error = tracker_state["error"]

        if render_thread is not None and render_thread.is_alive():
            while render_thread.is_alive():
                render_thread.join(timeout=1.0)
                if render_thread.is_alive() and (processing_error or _cancelled() or time.monotonic() - writer_state["last_write"] > ENCODER_STALL_TIMEOUT):
                    processing_error = processing_error or ("Processing interrupted" if _cancelled() else f"FFmpeg encoder has not written a frame for {ENCODER_STALL_TIMEOUT:.0f} seconds")
                    stop_event.set()
                    break

        if render_state["error"] and processing_error is None:
            processing_error = render_state["error"]

        if processing_error and ffmpeg_process is not None and ffmpeg_process.poll() is None:
            stop_event.set()
            ffmpeg_process.terminate()

        if writer_thread is not None and writer_thread.is_alive():
            while writer_thread.is_alive():
                writer_thread.join(timeout=1.0)
                if writer_thread.is_alive() and (processing_error or _cancelled() or time.monotonic() - writer_state["last_write"] > ENCODER_STALL_TIMEOUT):
                    processing_error = processing_error or ("Processing interrupted" if _cancelled() else "FFmpeg encoder stalled while finishing output")
                    stop_event.set()
                    if ffmpeg_process is not None and ffmpeg_process.poll() is None:
                        ffmpeg_process.kill()
                    writer_thread.join(timeout=5.0)
                    break

        stop_event.set()
        v5_engine.close()
        if cap.isOpened(): cap.release()

        ffmpeg_return_code = 0
        ffmpeg_stderr_output = ""
        if ffmpeg_process is not None:
            try:
                if ffmpeg_process.stdin:
                    ffmpeg_process.stdin.close()
            except Exception as e:
                print(f"⚠️ [WARNING] Error closing ffmpeg_process stdin in finally block: {e}")

            try:
                ffmpeg_return_code = ffmpeg_process.wait(timeout=ENCODER_STALL_TIMEOUT)
            except subprocess.TimeoutExpired:
                processing_error = processing_error or "FFmpeg encoder timed out while finalizing output"
                ffmpeg_process.kill()
                ffmpeg_return_code = ffmpeg_process.wait()
            if stderr_thread is not None:
                stderr_thread.join(timeout=5.0)
            ffmpeg_stderr_output = b''.join(ffmpeg_errors).decode('utf-8', errors='replace').strip()
        if writer_state["error"] and processing_error is None:
            processing_error = writer_state["error"]
        if writer_state["written"] != frame_count and processing_error is None:
            processing_error = f"Only {writer_state['written']} of {frame_count} processed frames were encoded"

        if processing_error == "Processing interrupted" or _cancelled():
            if os.path.exists(encoder_output_path):
                try:
                    os.remove(encoder_output_path)
                except OSError:
                    pass
            return False

        if ffmpeg_return_code == 0 and processing_error is None:
            pass2_elapsed_s = max(0.001, time.perf_counter() - p2_start_perf)
            print(f"✅ [SUCCESS] FFmpeg video encoding completed to '{encoder_output_path}'.")
        else:
            print(f"❌ [ERROR] FFmpeg video encoding failed with exit code {ffmpeg_return_code}.")
            if processing_error:
                print(f"❌ [ERROR] {processing_error}")
            if ffmpeg_stderr_output:
                for line in ffmpeg_stderr_output.splitlines():
                    print(f"❌ [ERROR] FFmpeg: {line}")
            if os.path.exists(encoder_output_path):
                try:
                    os.remove(encoder_output_path)
                    print(f"[CLEANUP] Removed incomplete encoded video '{encoder_output_path}'.")
                except OSError as e:
                    print(f"⚠️ [WARNING] Error deleting incomplete video '{encoder_output_path}': {e}")
            return False

    print(f"✅ [SUCCESS] Video frame processing complete. Encoded video at: '{encoder_output_path}'.")
    print(f"[INFO] Total frames processed: {frame_count}")

    audio_processing_was_successful = False
    if inline_audio_mux and os.path.isfile(final_output_video_path):
        audio_processing_was_successful = True
        print(f"✅ [SUCCESS] Audio already muxed inline during encode: '{final_output_video_path}'.")
    else:
        if os.path.exists(temp_silent_video_abs_path):
            try:
                if os.path.exists(final_output_video_path):
                    os.remove(final_output_video_path)
                os.rename(temp_silent_video_abs_path, final_output_video_path)
                print(f"✅ [SUCCESS] Silent video saved as '{final_output_video_path}'.")
                audio_processing_was_successful = True
            except OSError as e:
                print(f"❌ [ERROR] Could not rename temp silent file to final path: {e}.")

    if os.path.exists(temp_silent_video_abs_path):
        if audio_processing_was_successful and os.path.abspath(temp_silent_video_abs_path) != os.path.abspath(final_output_video_path):
            try:
                os.remove(temp_silent_video_abs_path)
                print(f"[CLEANUP] Temp silent video '{temp_silent_video_abs_path}' deleted.")
            except OSError as e:
                print(f"⚠️ [WARNING] Error deleting temporary file '{temp_silent_video_abs_path}': {e}")
        elif not audio_processing_was_successful and os.path.abspath(temp_silent_video_abs_path) == os.path.abspath(final_output_video_path):
            print(f"[INFO] Audio processing failed/skipped. Output is the processed silent video: '{final_output_video_path}'.")
        elif not audio_processing_was_successful:
             print(f"[INFO] Audio processing failed/skipped. Temporary file '{temp_silent_video_abs_path}' is kept for inspection.")

    if not audio_processing_was_successful or not os.path.isfile(final_output_video_path):
        print("❌ [ERROR] Final video could not be created; processing failed.")
        return False

    end_time_total = time.time()
    total_processing_time = end_time_total - start_time_total
    minutes = int(total_processing_time // 60)
    seconds = int(total_processing_time % 60)

    combined_loop_elapsed_s = pass1_elapsed_s + pass2_elapsed_s
    avg_fps = (frame_count / combined_loop_elapsed_s) if (combined_loop_elapsed_s > 0.0 and frame_count > 0) else 0.0
    pass1_tracking_fps = (frame_count / pass1_elapsed_s) if (use_two_pass_stitch and pass1_elapsed_s > 0.0 and frame_count > 0) else 0.0
    pass2_render_fps = (frame_count / pass2_elapsed_s) if (pass2_elapsed_s > 0.0 and frame_count > 0) else avg_fps

    unique_ids_count = len(tracking_stats["unique_ids"])
    track_lengths = sorted(tracking_stats["id_appearances"].values())
    mean_track_len = (sum(track_lengths) / max(1, len(track_lengths))) if track_lengths else 0.0
    if track_lengths:
        mid = len(track_lengths) // 2
        median_track_len = float(track_lengths[mid]) if len(track_lengths) % 2 == 1 else (track_lengths[mid - 1] + track_lengths[mid]) / 2.0
    else:
        median_track_len = 0.0

    observed_id_switches = 0
    last_seen_items = list(tracking_stats["track_last_seen"].items())
    first_seen_by_frame = {}
    for tid_new, (f_start, box_new) in tracking_stats["track_first_seen"].items():
        first_seen_by_frame.setdefault(f_start, []).append((tid_new, box_new))
    used_new_tids = set()
    for tid_old, (f_end, box_old) in last_seen_items:
        matched_handoff = False
        for gap in (1, 2, 3):
            for tid_new, box_new in first_seen_by_frame.get(f_end + gap, ()):
                if tid_new == tid_old or tid_new in used_new_tids:
                    continue
                if _bbox_iou_xyxy(box_old, box_new) >= 0.35:
                    observed_id_switches += 1
                    used_new_tids.add(tid_new)
                    matched_handoff = True
                    break
            if matched_handoff:
                break

    v5_sum = v5_engine.get_telemetry()
    torch_alloc_s = (
        f"{torch.cuda.max_memory_allocated() / (1024 ** 2):.1f}/{torch.cuda.max_memory_reserved() / (1024 ** 2):.1f} MB"
        if (device_to_use == "cuda" and torch.cuda.is_available())
        else "CPU"
    )
    ids_consolidated = max(0, int(v5_sum["unique_ids_online"]) - unique_ids_count)
    print(f"\n================ GLYPHMOTION {engine_tag.upper()} SUMMARY ================")
    print(f"  Engine Tag / Ver  : {engine_tag} (build v{GLYPHMOTION_VERSION} | profile={v5_sum['v5_profile']} | base={v5_sum['base_tracker']} | 2-pass_stitch={use_two_pass_stitch})")
    print(f"  Frames / Speed    : {frame_count} frames | {avg_fps:.2f} FPS (P1={pass1_tracking_fps:.1f}, P2={pass2_render_fps:.1f}) | {minutes}m {seconds}s")
    print(f"  Identities        : {unique_ids_count} final IDs (online={v5_sum['unique_ids_online']}, consolidated={ids_consolidated}, obs_breaks={observed_id_switches}, mean_len={mean_track_len:.1f}f, med_len={median_track_len:.1f}f)")
    print(f"  Cuts / Rescues    : {v5_sum['reid_scene_cuts']} cuts | {v5_sum['constellation_cut_rescues']} constellation rescues | {v5_sum['intra_shot_reentry_matches']} re-entries")
    print(f"  Gossip / QUBO     : {v5_sum['witness_multi_agree_accepts']} witness accepts | {v5_sum['witness_bidirectional_qubo_hits']} bidir QUBO hits | {v5_sum['tai_suppressed_spawns']} TAI suppresses")
    print(f"  Tracklet Stitches : intra={v5_sum['tracklet_stitches_intra']} | cross={v5_sum['tracklet_stitches_cross']} ({v5_sum['tracklet_stitch_total_ms']:.2f} ms)")
    print(f"  Resources         : PyTorch VRAM={torch_alloc_s}")
    print("=====================================================================")
    print(f"\n[DONE] Total execution time: {minutes} minute(s) and {seconds} second(s).")
    print(f"[INFO] Final output video is at: {final_output_video_path}")
    return bool(audio_processing_was_successful and os.path.isfile(final_output_video_path))
