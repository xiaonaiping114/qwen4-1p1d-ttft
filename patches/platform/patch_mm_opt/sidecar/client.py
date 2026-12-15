"""Thread-safe API Server ZMQ client for the multimodal Sidecar service."""
from __future__ import annotations

import logging
import os
import threading
import time
from typing import Any

import msgspec
import zmq

from .. import env_sidecar

logger = logging.getLogger("sidecar.client")

_encoder = msgspec.msgpack.Encoder()
_decoder = msgspec.msgpack.Decoder()


class SidecarClient:
    """Thread-safe PUSH/PULL ZMQ client using threading.Condition for C=16 multi-waiter wakeup."""

    def __init__(self, endpoint: str | None = None, model_name: str | None = None) -> None:
        self._zmq_endpoint = endpoint or env_sidecar._ZMQ_ENDPOINT
        self.model_name = model_name or env_sidecar._MODEL_PATH

        self._push_ctx: zmq.Context | None = None
        self._push_socket: zmq.Socket | None = None
        self._push_lock = threading.Lock()

        self._pull_ctx: zmq.Context | None = None
        self._pull_socket: zmq.Socket | None = None

        self._store_lock = threading.Lock()
        self._store_cond = threading.Condition(self._store_lock)
        self._result_store: dict[str, dict[str, Any]] = {}

        self._recv_thread: threading.Thread | None = None
        self._running = False
        self._alive = False

    def start(self) -> None:
        pull_ep = f"{self._zmq_endpoint}_pull"
        push_ep = f"{self._zmq_endpoint}_push"

        # Verify sidecar IPC socket exists before declaring alive
        if pull_ep.startswith("ipc://"):
            sock_path = pull_ep[len("ipc://"):]
            if not os.path.exists(sock_path):
                logger.warning("[SidecarClient] IPC socket %s does not exist; sidecar inactive", sock_path)
                self._alive = False
                return

        self._push_ctx = zmq.Context(io_threads=1)
        self._push_socket = self._push_ctx.socket(zmq.PUSH)
        self._push_socket.setsockopt(zmq.LINGER, 0)
        self._push_socket.setsockopt(zmq.SNDTIMEO, 5000)
        self._push_socket.setsockopt(zmq.SNDHWM, 2048)
        self._push_socket.connect(pull_ep)

        self._pull_ctx = zmq.Context(io_threads=1)
        self._pull_socket = self._pull_ctx.socket(zmq.PULL)
        self._pull_socket.setsockopt(zmq.LINGER, 0)
        self._pull_socket.setsockopt(zmq.RCVTIMEO, 500)
        self._pull_socket.setsockopt(zmq.RCVHWM, 2048)
        self._pull_socket.connect(push_ep)

        self._running = True
        self._recv_thread = threading.Thread(
            target=self._receiver_loop,
            name="sidecar-grid-thw-recv",
            daemon=True,
        )
        self._recv_thread.start()

        self._alive = True
        logger.info(
            "[SidecarClient] Connected pid=%d pull=%s push=%s",
            os.getpid(),
            pull_ep,
            push_ep,
        )

    def stop(self) -> None:
        self._alive = False
        self._running = False
        if self._recv_thread is not None:
            self._recv_thread.join(timeout=2.0)
            self._recv_thread = None
        with self._push_lock:
            if self._push_socket is not None:
                self._push_socket.close()
                self._push_socket = None
            if self._push_ctx is not None:
                self._push_ctx.term()
                self._push_ctx = None
        if self._pull_socket is not None:
            self._pull_socket.close()
            self._pull_socket = None
        if self._pull_ctx is not None:
            self._pull_ctx.term()
            self._pull_ctx = None

    def is_alive(self) -> bool:
        return self._alive

    def _receiver_loop(self) -> None:
        while self._running:
            try:
                if self._pull_socket is None:
                    break
                msg = self._pull_socket.recv()
                resp = _decoder.decode(msg)
                save_path = resp.get("save_path", "")
                if save_path:
                    with self._store_cond:
                        # Prevent unbounded growth if a caller timed out
                        if len(self._result_store) > 4096:
                            oldest = next(iter(self._result_store))
                            self._result_store.pop(oldest, None)
                        self._result_store[save_path] = resp
                        self._store_cond.notify_all()
            except zmq.Again:
                continue
            except Exception as e:
                if self._running:
                    logger.error("[SidecarClient] receiver error: %s: %s", type(e).__name__, e)

    def submit_v9_background(
        self,
        url: str | None = None,
        raw_bytes: bytes | None = None,
        image_mode: str | None = "RGB",
        save_path: str = "",
        skip_npy: bool | None = None,
    ) -> bool:
        if not self._alive or self._push_socket is None:
            return False

        req: dict[str, Any] = {
            "type": "v9_full",
            "image_mode": image_mode,
            "save_path": save_path,
        }
        if skip_npy is not None:
            req["skip_npy"] = skip_npy
        if raw_bytes is not None:
            req["raw_bytes"] = raw_bytes
        elif url is not None:
            req["url"] = url
        else:
            return False

        payload = _encoder.encode(req)
        try:
            with self._push_lock:
                if self._push_socket is None:
                    return False
                self._push_socket.send(payload)
            return True
        except Exception as e:
            logger.error("[SidecarClient] ZMQ push failed: %s: %s", type(e).__name__, e)
            return False

    def wait_for_results(
        self,
        save_paths: list[str],
        timeout_s: float = 5.0,
    ) -> dict[str, dict[str, Any]]:
        """Wait until all `save_paths` have responses in `_result_store` or timeout expires."""
        result: dict[str, dict[str, Any]] = {}
        if not save_paths:
            return result

        deadline = time.perf_counter() + timeout_s
        with self._store_cond:
            while True:
                for sp in save_paths:
                    if sp not in result and sp in self._result_store:
                        result[sp] = self._result_store.pop(sp)
                if len(result) == len(save_paths):
                    break
                remaining = deadline - time.perf_counter()
                if remaining <= 0:
                    break
                self._store_cond.wait(timeout=min(remaining, 0.1))

        return result


_init_lock = threading.Lock()
_global_client: SidecarClient | None = None
_client_pid: int = -1


def get_sidecar_client() -> SidecarClient | None:
    """Lazily initialize the process-local SidecarClient (fork-safe via PID check)."""
    global _global_client, _client_pid
    if not env_sidecar._SIDECAR_ENABLED:
        return None
    cur_pid = os.getpid()
    if _client_pid == cur_pid:
        return _global_client
    with _init_lock:
        if _client_pid == cur_pid:
            return _global_client
        client = SidecarClient()
        client.start()
        _global_client = client if client.is_alive() else None
        _client_pid = cur_pid
        return _global_client
