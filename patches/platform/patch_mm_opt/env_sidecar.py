"""Centralized environment variables for patch_mm_opt (B1 Qwen4 V2 Sidecar).

All configuration is controlled strictly via environment variables so that
no edits outside `vllm_ascend/patch/` are required.
"""
from __future__ import annotations

import os

# Master switches
_ENABLE_MM_OPT = os.environ.get("ENABLE_API_SERVER_MM_OPT", "0") == "1"
_SIDECAR_ENABLED = os.environ.get("VLLM_ASCEND_MM_SIDECAR_ENABLED", "0") == "1"

# Logging
_DEBUG = os.environ.get("PHASE3_DEBUG", "0") == "1"
_PERF_LOG = os.environ.get("PHASE3_PERF_LOG", "0") == "1"

# Precision-neutral defaults (lossy resize / IDAR strictly OFF)
_RESIZE_SCALE_STR = os.environ.get("PHASE3_IMAGE_SCALE", "1.0")
_RESIZE_SCALE = float(_RESIZE_SCALE_STR)
_IMAGE_MAX_WIDTH = int(os.environ.get("VLLM_IMAGE_MAX_WIDTH", "0"))
_IMAGE_MAX_HEIGHT = int(os.environ.get("VLLM_IMAGE_MAX_HEIGHT", "0"))

# V9 mode: "lazy-p1" (API server pushes URL only; sidecar downloads + decodes + writes /dev/shm)
_V9_MODE = os.environ.get("VLLM_ASCEND_MM_SIDECAR_V9_MODE", "lazy-p1")
_V9_IS_LAZY = _V9_MODE == "lazy-p1"

# ZMQ IPC endpoint base (container-local Unix sockets -> zero port conflict)
_ZMQ_ENDPOINT = os.environ.get("VLLM_SIDECAR_ZMQ_ENDPOINT", "ipc:///tmp/sidecar_zmq")

# Sidecar worker pool & CPU pinning
_P6_NUM_PROCESSES = int(os.environ.get("VLLM_ASCEND_MM_SIDECAR_P6_NUM_PROCESSES", "24"))
_P6_CPU_SET = os.environ.get("VLLM_ASCEND_MM_SIDECAR_P6_CPU_SET", "")
_HTTP_POOL_MAXSIZE = int(os.environ.get("VLLM_ASCEND_MM_SIDECAR_HTTP_POOL_MAXSIZE", "32"))
_HTTP_TIMEOUT_S = float(os.environ.get("VLLM_ASCEND_MM_SIDECAR_HTTP_TIMEOUT_S", "15.0"))

# Shared-memory temp directory for .pv.npy + .pv.meta.json
_HTTP_TEMP_DIR = os.environ.get("VLLM_HTTP_TEMP_DIR", "/dev/shm/vllm_http_temp")
_JPEG_TEMP_DIR = os.environ.get("VLLM_JPEG_TEMP_DIR", "/tmp/vllm_http_temp")
_TEMP_FILE_TTL = int(os.environ.get("VLLM_TEMP_FILE_TTL", "90"))
_TEMP_SCAN_INTERVAL = int(os.environ.get("VLLM_TEMP_SCAN_INTERVAL", "30"))

# Model weights path (for reading preprocessor_config.json patch_size / merge_size / size)
_MODEL_PATH = os.environ.get("MODEL_PATH", os.environ.get("VLLM_SIDECAR_MODEL_PATH", "/weights"))

# Timeouts (ms)
_V9_ZMQ_TIMEOUT_MS = int(os.environ.get("VLLM_ASCEND_MM_SIDECAR_V9_ZMQ_TIMEOUT_MS", "5000"))
_V9_LAZY_POLL_TIMEOUT_MS = int(os.environ.get("VLLM_ASCEND_MM_SIDECAR_V9_LAZY_POLL_MS", "2000"))
_V9_LAZY_POLL_INTERVAL_MS = int(os.environ.get("VLLM_ASCEND_MM_SIDECAR_V9_LAZY_POLL_INTERVAL_MS", "2"))

# Worker-side .pv.npy load settings
_WORKER_LOAD_THREADS = int(os.environ.get("VLLM_ASCEND_MM_SIDECAR_WORKER_THREADS", "8"))
_WORKER_POLL_TIMEOUT_MS = int(os.environ.get("VLLM_ASCEND_MM_SIDECAR_WORKER_POLL_MS", "2000"))

# Fixed-width ASCII path encoding in MultiModalKwargsItem
_PATH_BYTES_WIDTH = 160

# Optional D-side (kv_consumer) header-only mode: parses image (W,H) + EXIF orientation
# without decoding pixels or writing .pv.npy (cuts D-side 16-img overhead from ~332ms -> <5ms).
# Safe: if D ever falls back to running execute_mm_encoder, phase2 decodes lazily on demand.
_SKIP_NPY_WRITE = os.environ.get("VLLM_ASCEND_MM_SIDECAR_SKIP_NPY", "0") == "1"
_HEADER_ONLY = os.environ.get("VLLM_ASCEND_MM_SIDECAR_HEADER_ONLY", "0") == "1"

# Optional cv2.imdecode fast path (default OFF for 100% PIL bit-exactness)
_USE_CV2_DECODE = os.environ.get("VLLM_ASCEND_MM_SIDECAR_USE_CV2", "0") == "1"
