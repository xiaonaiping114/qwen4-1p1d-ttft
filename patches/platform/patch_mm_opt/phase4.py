"""Phase 4: Background TTL cleanup for /dev/shm sidecar files (.pv.npy / .pv.meta.json).

Using TTL-based cleanup (instead of per-rank immediate deletion) guarantees zero race
conditions when multiple TP ranks read the same /dev/shm .pv.npy file in TP-weights mode.
"""
from __future__ import annotations

import logging
import os
import threading
import time

from . import env_sidecar

logger = logging.getLogger("patch_mm_opt.phase4")

_cleanup_started_pid: int = -1
_cleanup_lock = threading.Lock()


def _cleanup_loop() -> None:
    shm_dir = env_sidecar._HTTP_TEMP_DIR
    jpeg_dir = env_sidecar._JPEG_TEMP_DIR
    scan_interval = max(5, env_sidecar._TEMP_SCAN_INTERVAL)
    shm_ttl = max(15, env_sidecar._TEMP_FILE_TTL)
    jpeg_ttl = max(shm_ttl, 300)

    dirs: dict[str, int] = {}
    for d, ttl in ((shm_dir, shm_ttl), (jpeg_dir, jpeg_ttl)):
        if d:
            dirs[d] = max(dirs.get(d, 0), ttl)

    while True:
        time.sleep(scan_interval)
        now = time.time()
        for d, ttl in dirs.items():
            try:
                if not os.path.isdir(d):
                    continue
                with os.scandir(d) as it:
                    for entry in it:
                        try:
                            if not entry.is_file(follow_symlinks=False):
                                continue
                            age = now - entry.stat(follow_symlinks=False).st_mtime
                            if age > ttl:
                                os.unlink(entry.path)
                        except OSError:
                            pass
            except OSError:
                pass


def ensure_cleanup_thread() -> None:
    """Start the background TTL cleanup daemon once per API server process."""
    global _cleanup_started_pid
    cur_pid = os.getpid()
    if _cleanup_started_pid == cur_pid:
        return
    with _cleanup_lock:
        if _cleanup_started_pid == cur_pid:
            return
        os.makedirs(env_sidecar._HTTP_TEMP_DIR, exist_ok=True)
        os.makedirs(env_sidecar._JPEG_TEMP_DIR, exist_ok=True)
        t = threading.Thread(
            target=_cleanup_loop,
            name="mm-sidecar-shm-cleanup",
            daemon=True,
        )
        t.start()
        _cleanup_started_pid = cur_pid
        logger.info(
            "[patch_mm_opt.phase4] SHM cleanup daemon started (pid=%d dir=%s ttl=%ds scan=%ds)",
            cur_pid,
            env_sidecar._HTTP_TEMP_DIR,
            env_sidecar._TEMP_FILE_TTL,
            env_sidecar._TEMP_SCAN_INTERVAL,
        )
