"""Independent Multi-Process ZMQ Sidecar Service (C++ zmq.proxy + N forked workers).

Architecture:
  API Server PUSH ---> {endpoint}_pull --[C++ zmq.proxy]--> internal_work ---> N Worker Procs
  API Server PULL <--- {endpoint}_push <--[C++ zmq.proxy]-- internal_res  <--- N Worker Procs

Zero Python GIL in routing, zero shared multiprocessing.Queue lock contention,
dedicated CPU affinity pinning to idle host cores via VLLM_ASCEND_MM_SIDECAR_P6_CPU_SET.
"""
from __future__ import annotations

import logging
import multiprocessing as mp
import os
import signal
import sys
import threading
import time

import msgspec
import zmq

from .. import env_sidecar
from .worker import SidecarWorker

logger = logging.getLogger("sidecar.service")


def _parse_cpu_set(spec: str) -> list[int]:
    cpus: list[int] = []
    if not spec:
        return cpus
    for part in spec.split(","):
        part = part.strip()
        if not part:
            continue
        if "-" in part:
            a, b = part.split("-", 1)
            cpus.extend(range(int(a), int(b) + 1))
        else:
            cpus.append(int(part))
    return sorted(set(cpus))


def _pin_worker_cpu(worker_id: int, cpu_list: list[int]) -> list[int] | None:
    if not cpu_list:
        return None
    # Pin each worker process to 1 dedicated idle core (or round-robin subset)
    target = [cpu_list[worker_id % len(cpu_list)]]
    try:
        os.sched_setaffinity(0, set(target))
        return target
    except Exception as e:
        logger.warning("[SidecarWorker-%d] sched_setaffinity(%s) failed: %s", worker_id, target, e)
        return None


def _worker_main(
    worker_id: int,
    work_endpoint: str,
    res_endpoint: str,
    model_path: str,
    cpu_list: list[int],
) -> None:
    signal.signal(signal.SIGINT, signal.SIG_IGN)
    pinned = _pin_worker_cpu(worker_id, cpu_list)

    encoder = msgspec.msgpack.Encoder()
    decoder = msgspec.msgpack.Decoder()

    worker = SidecarWorker(worker_id=worker_id, model_path=model_path)

    ctx = zmq.Context(io_threads=1)
    pull_sock = ctx.socket(zmq.PULL)
    pull_sock.setsockopt(zmq.LINGER, 0)
    pull_sock.setsockopt(zmq.RCVHWM, 64)
    pull_sock.connect(work_endpoint)

    push_sock = ctx.socket(zmq.PUSH)
    push_sock.setsockopt(zmq.LINGER, 0)
    push_sock.setsockopt(zmq.SNDHWM, 256)
    push_sock.connect(res_endpoint)

    if worker_id == 0:
        logger.info(
            "[SidecarWorker-0] started pid=%d pinned_cpu=%s factor=%d patch_size=%d merge_size=%d",
            os.getpid(),
            pinned,
            worker.cfg.factor,
            worker.cfg.patch_size,
            worker.cfg.merge_size,
        )

    running = True

    def _handle_term(_sig, _frame):
        nonlocal running
        running = False

    signal.signal(signal.SIGTERM, _handle_term)
    pull_sock.setsockopt(zmq.RCVTIMEO, 500)

    while running:
        try:
            raw_msg = pull_sock.recv()
        except zmq.Again:
            continue
        except zmq.ZMQError:
            break
        try:
            req = decoder.decode(raw_msg)
            if req.get("url") == "__no_reply__":
                worker.process_task(req, early_send_fn=None)
            else:
                sent_early = [False]

                def _send_early(early_resp: dict) -> None:
                    if not sent_early[0]:
                        sent_early[0] = True
                        push_sock.send(encoder.encode(early_resp))

                resp = worker.process_task(req, early_send_fn=_send_early)
                if not sent_early[0]:
                    push_sock.send(encoder.encode(resp))
        except Exception as e:
            logger.error("[SidecarWorker-%d] loop error: %s", worker_id, e)

    pull_sock.close()
    push_sock.close()
    ctx.term()


def _run_proxy(ctx: zmq.Context, in_sock: zmq.Socket, out_sock: zmq.Socket, name: str) -> None:
    try:
        zmq.proxy(in_sock, out_sock)
    except zmq.ContextTerminated:
        pass
    except Exception as e:
        logger.error("[SidecarService] proxy %s exited: %s", name, e)


def _setup_logging() -> None:
    log_file = os.environ.get("VLLM_SIDECAR_LOG_FILE", "")
    handlers: list[logging.Handler] = [logging.StreamHandler(sys.stdout)]
    if log_file:
        try:
            os.makedirs(os.path.dirname(log_file) or ".", exist_ok=True)
            handlers.append(logging.FileHandler(log_file, mode="a", encoding="utf-8"))
        except Exception:
            pass
    logging.basicConfig(
        level=logging.DEBUG if env_sidecar._DEBUG else logging.INFO,
        format="%(asctime)s [%(levelname)s] [%(name)s] %(message)s",
        handlers=handlers,
        force=True,
    )


def _unlink_ipc(endpoint: str) -> None:
    if endpoint.startswith("ipc://"):
        path = endpoint[len("ipc://"):]
        try:
            if os.path.exists(path):
                os.unlink(path)
        except OSError:
            pass


def main() -> None:
    _setup_logging()

    endpoint = env_sidecar._ZMQ_ENDPOINT
    num_workers = max(1, env_sidecar._P6_NUM_PROCESSES)
    model_path = env_sidecar._MODEL_PATH
    cpu_list = _parse_cpu_set(env_sidecar._P6_CPU_SET)

    os.makedirs(env_sidecar._HTTP_TEMP_DIR, exist_ok=True)
    os.makedirs(env_sidecar._JPEG_TEMP_DIR, exist_ok=True)

    pull_ep = f"{endpoint}_pull"
    push_ep = f"{endpoint}_push"
    work_ep = f"{endpoint}_work_{os.getpid()}"
    res_ep = f"{endpoint}_res_{os.getpid()}"

    for ep in (pull_ep, push_ep, work_ep, res_ep):
        _unlink_ipc(ep)

    # Fork worker processes BEFORE creating ZMQ context in parent (ZMQ contexts are not fork-safe!)
    ctx_mp = mp.get_context("fork")
    workers: list[mp.Process] = []
    for wid in range(num_workers):
        p = ctx_mp.Process(
            target=_worker_main,
            args=(wid, work_ep, res_ep, model_path, cpu_list),
            name=f"sidecar-worker-{wid}",
            daemon=True,
        )
        p.start()
        workers.append(p)

    # Create parent ZMQ context & C++ proxy threads
    zctx = zmq.Context(io_threads=2)

    frontend_pull = zctx.socket(zmq.PULL)
    frontend_pull.setsockopt(zmq.LINGER, 0)
    frontend_pull.setsockopt(zmq.RCVHWM, 2048)
    frontend_pull.bind(pull_ep)

    backend_push = zctx.socket(zmq.PUSH)
    backend_push.setsockopt(zmq.LINGER, 0)
    backend_push.setsockopt(zmq.SNDHWM, 2048)
    backend_push.bind(work_ep)

    res_pull = zctx.socket(zmq.PULL)
    res_pull.setsockopt(zmq.LINGER, 0)
    res_pull.setsockopt(zmq.RCVHWM, 2048)
    res_pull.bind(res_ep)

    client_push = zctx.socket(zmq.PUSH)
    client_push.setsockopt(zmq.LINGER, 0)
    client_push.setsockopt(zmq.SNDHWM, 2048)
    client_push.bind(push_ep)

    t_work = threading.Thread(
        target=_run_proxy, args=(zctx, frontend_pull, backend_push, "work"), daemon=True
    )
    t_res = threading.Thread(
        target=_run_proxy, args=(zctx, res_pull, client_push, "res"), daemon=True
    )
    t_work.start()
    t_res.start()

    stop_event = threading.Event()

    def _on_signal(_sig, _frame):
        stop_event.set()

    signal.signal(signal.SIGTERM, _on_signal)
    signal.signal(signal.SIGINT, _on_signal)

    logger.info(
        "[SidecarService] Sidecar service ready: pid=%d workers=%d cpus=%s pull=%s push=%s shm=%s",
        os.getpid(),
        num_workers,
        env_sidecar._P6_CPU_SET or "unbound",
        pull_ep,
        push_ep,
        env_sidecar._HTTP_TEMP_DIR,
    )

    while not stop_event.is_set():
        stop_event.wait(timeout=1.0)
        # Respawn any crashed worker
        for idx, p in enumerate(workers):
            if not p.is_alive():
                logger.warning("[SidecarService] worker-%d died (exit=%s), respawning...", idx, p.exitcode)
                np_proc = ctx_mp.Process(
                    target=_worker_main,
                    args=(idx, work_ep, res_ep, model_path, cpu_list),
                    name=f"sidecar-worker-{idx}",
                    daemon=True,
                )
                np_proc.start()
                workers[idx] = np_proc

    logger.info("[SidecarService] Shutting down...")
    for p in workers:
        if p.is_alive():
            p.terminate()
    for p in workers:
        p.join(timeout=3.0)
    zctx.term()
    for ep in (pull_ep, push_ep, work_ep, res_ep):
        _unlink_ipc(ep)


if __name__ == "__main__":
    main()
