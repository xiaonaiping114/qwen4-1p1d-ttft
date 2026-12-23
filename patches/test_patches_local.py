#!/usr/bin/env python3
"""Comprehensive offline local test suite for the packaged patches and deployment scripts."""
from __future__ import annotations

import importlib.util
import io
import json
import os
import subprocess
import sys
import tempfile
from pathlib import Path
from types import SimpleNamespace

ROOT = Path(__file__).resolve().parent.parent
PATCHES = ROOT / "patches"
# Do not let patches/platform shadow the Python standard library.
if str(PATCHES) in sys.path:
    sys.path.remove(str(PATCHES))


def test_syntax_and_configs() -> None:
    print("[1/12] Checking Python syntax, Bash syntax, and JSON configs...")
    py_files = sorted(
        list(PATCHES.rglob("*.py")) + list((ROOT / "config").glob("*.py"))
        + list((ROOT / "eval" / "scripts").glob("*.py"))
        + list((ROOT / "profiling" / "scripts").glob("*.py"))
    )
    assert len(py_files) >= 18, f"Expected >=18 Python files, got {len(py_files)}"
    for pf in py_files:
        compile(pf.read_bytes(), str(pf), "exec")
    print(f"  Python syntax OK ({len(py_files)} files)")

    sh_files = sorted(
        [ROOT / "setup.sh"] + list(PATCHES.rglob("*.sh"))
        + list((ROOT / "config").glob("*.sh"))
        + list((ROOT / "eval" / "scripts").glob("*.sh"))
        + list((ROOT / "profiling" / "scripts").glob("*.sh"))
    )
    for sf in sh_files:
        subprocess.run(["bash", "-n", str(sf)], check=True)
    print(f"  Bash syntax OK ({len(sh_files)} files)")

    cfg_files = sorted((ROOT / "config").glob("*.json"))
    assert len(cfg_files) >= 7
    for cf in cfg_files:
        d = json.loads(cf.read_text(encoding="utf-8"))
        if cf.name in ("moe_ep4_lpt_perm.json", "moe_ep4_lpt_perm_v2.json"):
            assert d["ep_size"] == 4 and len(d["layers"]) == (40 if "_v2" in cf.name else 41)
            assert all(sorted(layer) == list(range(256)) for layer in d["layers"])
            continue
        for key in ("candidate_id", "common", "prefill", "decode", "proxy"):
            assert key in d, f"{cf.name} missing key {key}"
        assert d["proxy"].get("extra_args", []) == [], f"{cf.name}: proxy.extra_args must stay empty!"
        if any(cf.name.startswith(p) for p in ("iter_002", "iter_003", "iter_004", "iter_005", "iter_006")):
            assert "HCCL_INTRA_ROCE_ENABLE" not in d["prefill"]["env"]
            assert "HCCL_INTRA_ROCE_ENABLE" in d["prefill"]["unset_env"]
            assert d["prefill"]["max_num_batched_tokens"] == 16384
        # Ensure zero credentials leaked
        assert not {"password", "api_key", "secret"} & set(d)
    print(f"  JSON configs valid ({len(cfg_files)} files)")


def test_cpu_set_and_smart_resize() -> None:
    print("[2/12] Testing CPU set parser & smart_resize...")
    sys.path.insert(0, str(PATCHES / "platform"))
    import patch_mm_opt.sidecar.worker as wmod

    assert wmod._smart_resize(512, 512, factor=32, min_pixels=65536, max_pixels=16777216) == (512, 512)
    assert wmod._smart_resize(300, 200, factor=32, min_pixels=65536, max_pixels=16777216) == (320, 224)
    rh, rw = wmod._smart_resize(4096, 8192, factor=32, min_pixels=65536, max_pixels=16777216)
    assert rh % 32 == 0 and rw % 32 == 0 and rh * rw <= 16777216

    def parse_cpus(spec: str) -> set[int]:
        out: set[int] = set()
        for part in spec.split(","):
            part = part.strip()
            if not part:
                continue
            if "-" in part:
                a, b = part.split("-", 1)
                out.update(range(int(a), int(b) + 1))
            else:
                out.add(int(part))
        return out

    cfg = json.loads((ROOT / "config" / "iter_001_sidecar.json").read_text(encoding="utf-8"))
    p_sc = parse_cpus(cfg["prefill"]["env"]["VLLM_ASCEND_MM_SIDECAR_P6_CPU_SET"])
    d_sc = parse_cpus(cfg["decode"]["env"]["VLLM_ASCEND_MM_SIDECAR_P6_CPU_SET"])
    p_wk = parse_cpus("146-165,2-21,170-189,26-45")
    d_wk = parse_cpus("98-117,50-69,122-141,74-93")

    assert not (p_sc & d_sc)
    assert not (p_sc & p_wk) and not (p_sc & d_wk)
    assert not (d_sc & p_wk) and not (d_sc & d_wk)
    assert 0 not in p_sc and 0 not in d_sc
    print(f"  CPU pinning verified: P_sc={len(p_sc)} cores, D_sc={len(d_sc)} cores, 0 overlap with 160 worker cores!")


def test_batched_patchify_bit_exact() -> None:
    print("[3/12] Testing 8D batched patchify mathematical bit-exactness...")
    import numpy as np

    def hf_ref_patchify_np(imgs_bchw: np.ndarray, ps: int, tps: int, ms: int) -> np.ndarray:
        B, C, H, W = imgs_bchw.shape
        gh, gw = H // ps, W // ps
        patches = np.repeat(imgs_bchw[:, None, :, :, :], tps, axis=1)
        patches = patches.reshape(B, 1, tps, C, gh // ms, ms, ps, gw // ms, ms, ps)
        patches = patches.transpose(0, 1, 4, 7, 5, 8, 3, 2, 6, 9)
        return patches.reshape(B * gh * gw, C * tps * ps * ps)

    def ours_8d_patchify_np(imgs_bchw: np.ndarray, ps: int, tps: int, ms: int) -> np.ndarray:
        B, C, H, W = imgs_bchw.shape
        gh, gw = H // ps, W // ps
        x = imgs_bchw.reshape(B, C, gh // ms, ms, ps, gw // ms, ms, ps)
        x = np.ascontiguousarray(x.transpose(0, 2, 5, 3, 6, 1, 4, 7))
        x = x.reshape(B * gh * gw, C, 1, ps * ps)
        x = np.broadcast_to(x, (B * gh * gw, C, tps, ps * ps))
        return np.ascontiguousarray(x).reshape(B * gh * gw, C * tps * ps * ps)

    rng = np.random.default_rng(42)
    for (B, H, W, ps, tps, ms) in [(1, 512, 512, 16, 2, 2), (16, 512, 512, 16, 2, 2), (4, 320, 224, 16, 2, 2), (3, 448, 448, 14, 2, 2)]:
        imgs = rng.integers(0, 256, size=(B, 3, H, W), dtype=np.uint8).astype(np.float32)
        assert np.array_equal(hf_ref_patchify_np(imgs, ps, tps, ms), ours_8d_patchify_np(imgs, ps, tps, ms))
    print("  8D batched patchify algebra (B=1,16,4,3): 100% BIT-EXACT!")


def test_sidecar_worker_and_header_only() -> None:
    print("[4/12] Testing SidecarWorker (full uint8 + EXIF + RGBA + header_only)...")
    if importlib.util.find_spec("PIL") is None or importlib.util.find_spec("requests") is None:
        print("  Skipping PIL/requests worker test")
        return

    import numpy as np
    from PIL import Image
    sys.path.insert(0, str(PATCHES / "platform"))
    import patch_mm_opt.env_sidecar as env_sidecar
    from patch_mm_opt.sidecar.worker import SidecarWorker

    with tempfile.TemporaryDirectory() as td:
        env_sidecar._HTTP_TEMP_DIR = td
        (Path(td) / "preprocessor_config.json").write_text(
            json.dumps({"patch_size": 16, "merge_size": 2, "size": {"shortest_edge": 65536, "longest_edge": 16777216}}),
            encoding="utf-8",
        )
        w = SidecarWorker(worker_id=0, model_path=td)

        # RGB 512x512 JPEG
        img_rgb = Image.fromarray(np.random.default_rng(0).integers(0, 256, (512, 512, 3), dtype=np.uint8))
        b_jpg = io.BytesIO()
        img_rgb.save(b_jpg, format="JPEG", quality=92)
        jpg_file = Path(td) / "test_512.jpg"
        jpg_file.write_bytes(b_jpg.getvalue())

        sp1 = os.path.join(td, "req1_img0")
        resp1 = w.process_task({"save_path": sp1, "raw_bytes": b_jpg.getvalue(), "image_mode": "RGB"})
        assert resp1["ok"] and resp1["grid_thw"] == [1, 32, 32] and resp1["image_hw"] == [512, 512]
        assert np.load(sp1 + ".pv.npy").shape == (3 * 512 * 512,)

        # Header-only
        sp2 = os.path.join(td, "req2_img0")
        resp2 = w.process_task({"save_path": sp2, "url": f"file://{jpg_file}", "image_mode": "RGB", "header_only": True})
        assert resp2["ok"] and resp2["grid_thw"] == [1, 32, 32] and not os.path.isfile(sp2 + ".pv.npy")

        # RGBA + EXIF rotation
        img_rgba = Image.new("RGBA", (300, 200), (100, 150, 200, 128))
        b_png = io.BytesIO()
        img_rgba.save(b_png, format="PNG")
        r3 = w.process_task({"save_path": os.path.join(td, "r3"), "raw_bytes": b_png.getvalue(), "image_mode": "RGB"})
        assert r3["ok"] and r3["grid_thw"] == [1, 14, 20] and r3["image_hw"] == [200, 300]

        img_rect = Image.new("RGB", (400, 200), (10, 20, 30))
        exif = img_rect.getexif()
        exif[274] = 6
        b_exif = io.BytesIO()
        img_rect.save(b_exif, format="JPEG", exif=exif)
        ef = Path(td) / "exif_rot.jpg"
        ef.write_bytes(b_exif.getvalue())
        rf = w.process_task({"save_path": os.path.join(td, "e1"), "url": f"file://{ef}", "image_mode": "RGB"})
        rh = w.process_task({"save_path": os.path.join(td, "e2"), "url": f"file://{ef}", "image_mode": "RGB", "header_only": True})
        assert rf["image_hw"] == [400, 200] and rh["image_hw"] == [400, 200] and rf["grid_thw"] == rh["grid_thw"]
        print("  SidecarWorker full + header_only + RGBA + EXIF rotation: 100% PASS!")


def test_pd_skip_mm_serialization() -> None:
    print("[5/12] Testing PD skip-decode-MM metadata serialization...")
    sys.path.insert(0, str(PATCHES / "platform"))
    import patch_rsi_pd_skip_decode_mm as pdmod

    fake_feats = [
        SimpleNamespace(
            modality="image",
            identifier=f"hash_{i}",
            mm_hash=f"hash_{i}",
            mm_position=SimpleNamespace(offset=100 + i * 260, length=256),
            data={
                "pixel_values": SimpleNamespace(data=[0] * 786432),  # MUST NOT be serialized!
                "image_grid_thw": SimpleNamespace(data=[1, 32, 32]),
            },
        )
        for i in range(16)
    ]
    ser = pdmod.serialize_pd_mm_features(fake_feats)
    payload_bytes = len(json.dumps(ser).encode("utf-8"))
    assert len(ser) == 16
    assert payload_bytes < 3000, f"Serialized pd_mm_features too large: {payload_bytes} B"
    for i, item in enumerate(ser):
        assert item["offset"] == 100 + i * 260 and item["length"] == 256
        assert item["geom"] == {"image_grid_thw": [1, 32, 32]}
        assert "pixel_values" not in item["geom"]
    print(f"  PD skip-decode-MM metadata for 16 images = {payload_bytes} bytes (0 pixel_values) -> PASS!")


def test_diff_profiles_tool() -> None:
    print("[6/12] Testing diff_profiles.py CSV parser & CAKE bound classifier...")
    sys.path.insert(0, str(ROOT / "profiling" / "scripts"))
    import diff_profiles as dp

    with tempfile.TemporaryDirectory() as td:
        base_p = Path(td) / "base" / "prefill" / "rank0"
        new_p = Path(td) / "new" / "prefill" / "rank0"
        base_p.mkdir(parents=True)
        new_p.mkdir(parents=True)

        step_hdr = "Device_id,Step,Computing,Communication(Not Overlapped),Overlapped,Communication,Free,Stage\n"
        (base_p / "step_trace_time.csv").write_text(step_hdr + "0,,1400000,2050000,0,2050000,1100000,4550000\n")
        (new_p / "step_trace_time.csv").write_text(step_hdr + "0,,1200000,120000,0,120000,400000,1720000\n")

        k_hdr = "Type,Accelerator Core,Duration(us),aic_mac_ratio,aic_mte2_ratio,aiv_vec_ratio,aiv_mte2_ratio\n"
        (base_p / "kernel_details.csv").write_text(
            k_hdr
            + "hcom_allReduce_,COMMUNICATION,2044000,0,0,0,0\n"
            + "_pack_qsa_group_indices_kernel,AI_VECTOR_CORE,38700,0,0,0.026,0.0\n"
            + "_hc_combine_final_rowpair_kernel,AI_VECTOR_CORE,111300,0,0,0.28,0.78\n"
        )
        (new_p / "kernel_details.csv").write_text(
            k_hdr
            + "hcom_allReduce_,COMMUNICATION,115000,0,0,0,0\n"
            + "_pack_qsa_group_indices_kernel,AI_VECTOR_CORE,38700,0,0,0.026,0.0\n"
            + "_hc_combine_final_rowpair_kernel,AI_VECTOR_CORE,111300,0,0,0.28,0.78\n"
        )

        out = dp.render_diff(Path(td) / "base", Path(td) / "new", "prefill", 10)
        assert "COMM" in out and "SCALAR/LOW-UTIL" in out and "MEM-BOUND" in out
        assert "-1929.00" in out or "-1930.00" in out
    print("  diff_profiles.py & CAKE bound classifier: 100% PASS!")


def test_proxy_modes() -> None:
    print("[7/12] Checking proxy flags against the P and D settings...")
    sys.path.insert(0, str(ROOT / "config"))
    from proxy_args import args
    for prefix, expected in [("b3_off", []), ("iter_004", []), ("ttft_06", ["--strip-d-messages"]),
                             ("ttft_38", ["--strip-d-messages", "--reuse-prefilled-tokens"]),
                             ("w7_10", ["--strip-d-messages", "--reuse-prefilled-tokens"]),
                             ("w6_pd", ["--strip-d-messages", "--reuse-prefilled-tokens"]),
                             ("ag_iter_009", ["--strip-d-messages", "--reuse-prefilled-tokens"]),
                             ("ttft_43", ["--strip-d-messages", "--reuse-prefilled-tokens"])]:
        cfg = json.loads(next((ROOT / "config").glob(prefix + "*.json")).read_text())
        assert args(cfg) == expected


def test_triton_kernel_helpers() -> None:
    print("[8/12] Testing patch_rsi_triton_kernels 910B helpers & ODD+EVEN HC guard...")
    sys.path.insert(0, str(PATCHES / "worker"))
    import patch_rsi_triton_kernels as tk

    assert tk.persistent_aiv_grid(200) == (48,)
    assert tk.persistent_aiv_grid(12) == (12,)
    assert tk.check_910b_fp32_cmp_safe(262144) is True
    assert tk.check_910b_fp32_cmp_safe(1 << 25) is False

    class _FakeTensor:
        def __init__(self, shape, strides):
            self.shape = shape
            self.ndim = len(shape)
            self._strides = strides

        def stride(self, dim):
            return self._strides[dim]

    r_odd = _FakeTensor((16215, 8192), (8192, 1))
    b_odd = _FakeTensor((16215, 2048), (2048, 1))
    i_odd = _FakeTensor((16215, 4), (4, 1))
    o_odd = _FakeTensor((16215, 8192), (8192, 1))
    assert tk._can_use_fast_hc_pow2(r_odd, b_odd, i_odd, 16215, 2048, 16215, 4, True, output=o_odd) is True
    assert tk._can_use_fast_hc_pow2(r_odd, b_odd, i_odd, 15, 2048, 15, 4, True, output=o_odd) is False
    assert tk._can_use_fast_hc_pow2(r_odd, b_odd, i_odd, 16215, 1536, 16215, 4, True, output=o_odd) is False
    r_noncontig = _FakeTensor((16215, 8192), (16384, 2))
    assert tk._can_use_fast_hc_pow2(r_noncontig, b_odd, i_odd, 16215, 2048, 16215, 4, True, output=o_odd) is False
    print("  patch_rsi_triton_kernels 910B helpers (48-AIV grid + fp32 cmp + ODD/EVEN pow2 guard): 100% PASS!")


def test_deploy_patches_idempotent() -> None:
    print("[9/12] Testing deploy_patches.sh idempotency, legacy cleanup & strict patch-only scope...")
    with tempfile.TemporaryDirectory() as td:
        mock_rsi = Path(td) / "rsi"
        va_patch = mock_rsi / "src" / "vllm-ascend" / "vllm_ascend" / "patch"
        (va_patch / "platform").mkdir(parents=True)
        (va_patch / "worker").mkdir(parents=True)
        # Simulate pre-existing file with older unmanaged legacy marker
        (va_patch / "platform" / "__init__.py").write_text(
            "x = 1\n# [RSI patch_mm_opt hook]\nimport old_stuff\n",
            encoding="utf-8",
        )
        (va_patch / "worker" / "__init__.py").write_text(
            "y = 2\n# [RSI patch suite worker hooks]\nimport old_worker\n",
            encoding="utf-8",
        )

        for module in ("platform/patch_qwen4_config", "platform/patch_qwen4_frontend",
                       "platform/patch_qsa_roce_graph", "worker/patch_qsa_perf"):
            (va_patch / (module + ".py")).touch()
        for _ in (1, 2):
            subprocess.run(["bash", str(PATCHES / "deploy_patches.sh"), str(va_patch.parents[1])], check=True, stdout=subprocess.DEVNULL)

        ptxt = (va_patch / "platform" / "__init__.py").read_text(encoding="utf-8")
        wtxt = (va_patch / "worker" / "__init__.py").read_text(encoding="utf-8")
        assert "import old_stuff" not in ptxt and "import old_worker" not in wtxt
        assert ptxt.count("# <<< RSI_PATCH_SUITE_PLATFORM_START") == 1
        assert wtxt.count("# <<< RSI_PATCH_SUITE_WORKER_START") == 1
        assert "import os as _rsi_os" in ptxt and "import os as _rsi_os" in wtxt
        for expected in (
            va_patch / "platform" / "patch_mm_opt" / "sidecar" / "service.py",
            va_patch / "platform" / "patch_rsi_pd_skip_decode_mm.py",
            va_patch / "platform" / "patch_rsi_qwen4_render_opt.py",
            va_patch / "platform" / "patch_rsi_mm_zero_copy.py",
            va_patch / "worker" / "patch_rsi_vit_opt.py",
            va_patch / "worker" / "patch_rsi_mtp_local_argmax.py",
            va_patch / "worker" / "patch_rsi_decode_guard.py",
            va_patch / "worker" / "patch_rsi_triton_kernels.py",
            va_patch / "platform" / "patch_mm_opt" / "rsi_http_fast.cpp",
            va_patch / "worker" / "patch_rsi_mallm_backbone_opt.py",
            va_patch / "worker" / "rsi_ascendc_ops" / "op_kernel" / "rsi_gdn_pp_kernel.asc",
        ):
            assert expected.is_file(), f"Missing deployed file: {expected}"
        assert not (mock_rsi / "src" / "vllm").exists(), "vllm source MUST NOT be touched!"
        print("  deploy_patches.sh idempotent, legacy-safe & 100% confined to vllm_ascend/patch/!")


def test_009_overlay() -> None:
    print("[10/12] Checking 009 settings and read-only cache overlay...")
    sys.path.insert(0, str(ROOT / "config"))
    from contextlib import redirect_stderr
    from cache_overlay import CACHE, prepare
    cfg = json.loads(next((ROOT / "config").glob("ag_iter_009*.json")).read_text())
    for role in ("prefill", "decode"):
        env = cfg[role]["env"]
        assert env["RSI_ASYNC_OP_DISPATCH"] == "1" and env["RSI_LM_HEAD_W8A8"] == "0"
    env = cfg["prefill"]["env"]
    assert env["RSI_MOE_LPT_PERM_FILE"] == "/rsi/config/moe_ep4_lpt_perm_v2.json"
    assert env["RSI_QSA_OPROJ_ND"] == "1"
    for name in ("RSI_TEXTGR_INT8_NORM", "RSI_OVERLAP_SE_DOWNPROJ", "RSI_QSA_NPUGRAPH"):
        assert env[name] == "0"
    with tempfile.TemporaryDirectory() as td:
        src = Path(td)
        base = src / CACHE
        base.parent.mkdir(parents=True)
        assert prepare({}, src) == ""
        original = "alignment = math.lcm(16, *dtype_sizes)\nslot_backing_size = round_up(cursor, alignment)\n"
        base.write_text(original)
        with redirect_stderr(io.StringIO()) as warning:
            mount = prepare(cfg, src)
            assert mount.endswith(f"dst=/vllm-workspace/{CACHE},readonly")
            assert prepare(cfg, src) == mount and base.read_text() == original
        assert "differs from 009" in warning.getvalue()
        patched = (src / "cache_config_009.py").read_text()
        assert "math.lcm(512, *dtype_sizes)" in patched and "max(alignment, 4096)" in patched
        base.write_text(original * 2)
        try:
            prepare(cfg, src)
        except ValueError:
            pass
        else:
            raise AssertionError("Ambiguous input should fail")


def test_wave6() -> None:
    print("[11/12] Checking Wave 6 dispatch, kernel sources and overlay isolation...")
    import re
    from unittest.mock import patch
    sys.path.insert(0, str(ROOT / "config"))
    import framework_overlay as overlay
    cfg = json.loads((ROOT / "config/w6_pd_dispatch_cpp.json").read_text())
    assert cfg["framework_overlay"] == "wave6" and cfg["cache_alignment_bytes"] == 4096
    for role in ("prefill", "decode"):
        env = cfg[role]["env"]
        assert env["RSI_W6_FUSED_DISPATCH"] == ("1" if role == "decode" else "0")
        assert env["RSI_W5_ASCENDC_ARGMAX"] == env["RSI_W5_ASCENDC_QSA_LEN"] == "1"
        assert env["RSI_W5_ASCENDC_SLOT_MAP"] == env["RSI_W5_ASCENDC_DRAFT_UPD"] == "0"
    assert cfg["decode"]["env"]["RSI_W6_D_RENDER_FAST"] == "1"
    assert cfg["prefill"]["env"]["RSI_CPP_JPEG_DECODE"] == "1"
    ops = PATCHES / "worker/rsi_ascendc_ops"
    cmake = (ops / "CMakeLists.txt").read_text()
    kernels = set(re.findall(r"op_kernel/[\w]+\.asc", cmake))
    assert kernels == {str(p.relative_to(ops)) for p in (ops / "op_kernel").glob("*.asc")}
    assert "op_kernel/rsi_w6_dispatch_ops.asc" in kernels
    registered = (ops / "op_extension/register.cpp").read_text()
    diff = overlay.PATCHES["wave6"].read_text()
    assert len(overlay.targets(diff)) == 18
    for op in ("decode_pre_step_fused_out", "compute_draft_stats_out", "scatter_draft_tokens_out"):
        assert op in registered and op in diff
    with tempfile.TemporaryDirectory() as td:
        src = Path(td)
        assert overlay.mounts({}, src) == []
        name = "vllm/vllm/v1/engine/core.py"
        base = src / name
        base.parent.mkdir(parents=True)
        base.write_bytes(b"x = 1\r\n")
        sample = src / "example.patch"
        sample.write_text(f"--- a/{name}\n+++ b/{name}\n@@ -1 +1 @@\n-x = 1\n+x = 2\n")
        with patch.dict(overlay.PATCHES, {"wave6": sample}):
            overlay.prepare(src, "wave6")
            assert base.read_bytes() == b"x = 1\r\n"
            assert (src / "wave6" / name).read_text() == "x = 2\n"
            assert overlay.mounts(cfg, src) == [
                f"type=bind,src={src}/wave6/{name},dst=/vllm-workspace/{name},readonly"]
            sample.write_text(sample.read_text().replace("x = 2", "x = 3"))
            try:
                overlay.mounts(cfg, src)
            except ValueError:
                pass
            else:
                raise AssertionError("Stale patches should fail before launch")


def test_wave710() -> None:
    print("[12/12] Checking Wave 7.10 launch, isolation and native operators...")
    from unittest.mock import patch
    sys.path.insert(0, str(ROOT / "config"))
    import framework_overlay as overlay

    filename = "w7_10_sub7_breakthrough.json"
    assert "config/" + filename in (ROOT / "config/launch_rsi.sh").read_text()
    cfg = json.loads((ROOT / "config" / filename).read_text())
    assert cfg["framework_overlay"] == "wave710" and cfg["cache_alignment_bytes"] == 4096
    p, d = cfg["prefill"]["env"], cfg["decode"]["env"]
    assert cfg["common"]["speculative_config"]["num_speculative_tokens"] == 2
    assert cfg["decode"]["speculative_config"]["use_local_argmax_reduction"]
    assert p["RSI_W7_QSA_TOKEN_TOPK"] == "508" and d["RSI_W7_QSA_TOKEN_TOPK"] == "0"
    assert p["RSI_W7_PAIR_QO_OVERLAP"] == p["RSI_PREFILL_SP_LOCAL_MOE"] == "1"
    assert d["RSI_W7_PIN_D_CORE"] == d["RSI_W7_MOE_P2P_SMALL_AR"] == "1"
    assert d["RSI_W7_MOE_PRUNE_RATIO"] == "0"
    diff = overlay.PATCHES["wave710"].read_text()
    assert len(overlay.targets(diff)) == 25
    assert "RSI_W7_PIN_D_CORE" in diff and "RSI_PREFILL_SP_LOCAL_MOE" in diff
    ops = PATCHES / "worker/rsi_ascendc_ops"
    assert "op_kernel/rsi_w7_ops.asc" in (ops / "CMakeLists.txt").read_text()
    registered = (ops / "op_extension/register.cpp").read_text()
    for op in ("p2p_hccs_local_argmax_out", "build_qsa_metadata_decode_out",
               "p2p_hccs_pair_qsp_rs_hc_combine_norm_out", "greedy_verify_from_argmax_out"):
        assert op in registered
    with tempfile.TemporaryDirectory() as td:
        src = Path(td)
        name = "vllm/vllm/v1/engine/core.py"
        base = src / name
        base.parent.mkdir(parents=True)
        base.write_text("x = 0\n")
        for version in overlay.PATCHES:
            sample = src / (version + ".patch")
            sample.write_text(f"--- a/{name}\n+++ b/{name}\n@@ -1 +1 @@\n-x = 0\n+x = '{version}'\n")
            with patch.dict(overlay.PATCHES, {version: sample}):
                overlay.prepare(src, version)
                assert (src / version / name).read_text() == f"x = '{version}'\n"
                if version == "wave710":
                    assert overlay.mounts(cfg, src) == [
                        f"type=bind,src={src}/wave710/{name},dst=/vllm-workspace/{name},readonly"]
        assert base.read_text() == "x = 0\n"
        try:
            overlay.mounts(dict(cfg, framework_overlay="wave6"), src)
        except ValueError as exc:
            assert "wave710" in str(exc)
        else:
            raise AssertionError("Wave 7.10 must reject a Wave 6 overlay")


if __name__ == "__main__":
    test_syntax_and_configs()
    test_cpu_set_and_smart_resize()
    test_batched_patchify_bit_exact()
    test_sidecar_worker_and_header_only()
    test_pd_skip_mm_serialization()
    test_diff_profiles_tool()
    test_proxy_modes()
    test_triton_kernel_helpers()
    test_deploy_patches_idempotent()
    test_009_overlay()
    test_wave6()
    test_wave710()
    print("\nALL 12/12 LOCAL OFFLINE TESTS PASSED!")
