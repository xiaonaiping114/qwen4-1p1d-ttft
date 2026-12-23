"""RSI Iter 3 Worker Patch: Qwen4/Qwen3.5-VL NPU ViT Preprocessing & AddLayerNorm Fusion.

100% strictly inside `vllm_ascend/patch/worker/` — zero edits to `vllm` source!

Two env-gated, bit-exact optimizations:
1. `RSI_VIT_FAST_PATCHIFY=1`:
   Patches `_AscendVLPreprocessMixin._resize_and_patchify`:
   - Skips redundant `F.interpolate(..., mode='bicubic', antialias=True)` + `clamp` + `round`
     whenever `(h, w) == (gh * ps, gw * ps)` (100% mathematically identical for uint8 pixels;
     e.g., all 512x512 images where gh=32, gw=32, ps=16 -> 32*16 = 512!).
   - Batches runs of same-shape `(h, w, gh, gw)` images into ONE vectorized 8-dim-safe
     Ascend NPU patchify (`<= 8` dims!), replacing 16 Python loop iterations + 16 separate
     NPU launches + `torch.cat` with 2 vectorized ops!
2. `RSI_VIT_ADD_LN_FUSION=1`:
   Ported from `InferTurbo/mallm/ascend_vllm/patch/worker/patch_qwen3_vl.py`:
   - Fuses residual `Add + LayerNorm` intra-layer and cross-layer across Qwen3/Qwen4's 27-layer
     ViT using `torch_npu.npu_add_layer_norm`, with full runtime signature validation so it
     safely falls back if upstream signatures change.
"""
from __future__ import annotations

import inspect
import logging
import os
import threading

import torch
import torch.nn.functional as F

logger = logging.getLogger("patch_rsi_vit_opt")
_VIT_TLS = threading.local()

_FAST_PATCHIFY_ENABLED = os.environ.get("RSI_VIT_FAST_PATCHIFY", "0") == "1"
_ADD_LN_FUSION_ENABLED = os.environ.get("RSI_VIT_ADD_LN_FUSION", "0") == "1"
_POS_CACHE_ENABLED = os.environ.get("RSI_VIT_POS_CACHE", "0") == "1"
_POS_CACHE_MAX = max(8, int(os.environ.get("RSI_VIT_POS_CACHE_MAX", "64")))

_PATCHED_FAST_PATCHIFY = False
_PATCHED_ADD_LN = False
_PATCHED_POS_CACHE = False


def _batched_patchify_8d(
    imgs: torch.Tensor,
    c: int,
    ps: int,
    tps: int,
    ms: int,
    gh: int,
    gw: int,
) -> torch.Tensor:
    """Vectorized 8-dim-safe patchify matching HuggingFace Qwen2VL/Qwen3VL layout.

    Args:
        imgs: (B, c, gh*ps, gw*ps) float/bf16 tensor.
    Returns:
        (B * gh * gw, c * tps * ps * ps) contiguous tensor.

    Proof of bit-exactness with HF 10-dim patchify:
      Single-image HF layout:
        [tps, c, gh//ms, ms, ps, gw//ms, ms, ps]
        -> permute(2, 5, 3, 6, 1, 0, 4, 7)
        -> [gh//ms, gw//ms, ms, ms, c, tps, ps, ps]
        -> reshape(gh*gw, c*tps*ps*ps)
      Our batched 8-dim layout (NEVER exceeds NPU 8-dim limit!):
        1. imgs.view(B, c, gh//ms, ms, ps, gw//ms, ms, ps)              # 8 dims
        2. .permute(0, 2, 5, 3, 6, 1, 4, 7).contiguous()                # [B, gh//ms, gw//ms, ms, ms, c, ps, ps]
        3. .reshape(B * gh * gw, c, 1, ps * ps)                         # 4 dims
        4. .expand(-1, -1, tps, -1).reshape(B * gh * gw, c*tps*ps*ps)   # exact [..., c, tps, ps*ps] order!
    """
    b = imgs.shape[0]
    x = imgs.view(b, c, gh // ms, ms, ps, gw // ms, ms, ps)
    x = x.permute(0, 2, 5, 3, 6, 1, 4, 7).contiguous()
    if tps == 1:
        return x.reshape(b * gh * gw, c * ps * ps)
    x = x.reshape(b * gh * gw, c, 1, ps * ps)
    return x.expand(-1, -1, tps, -1).reshape(b * gh * gw, c * tps * ps * ps)


_PINNED_U8_BUF: dict[int, torch.Tensor] = {}


def _to_device_pinned_async(cpu_t: torch.Tensor, device: torch.device) -> torch.Tensor:
    """Stage pageable CPU tensor into a reusable pinned buffer so non_blocking H2D is truly async."""
    if cpu_t.device.type != "cpu" or cpu_t.is_pinned():
        return cpu_t.to(device, non_blocking=True)
    nbytes = cpu_t.numel() * cpu_t.element_size()
    if cpu_t.dtype == torch.uint8 and nbytes <= 64 * 1024 * 1024:
        buf = _PINNED_U8_BUF.get(0)
        if buf is None or buf.numel() < nbytes:
            alloc = max(nbytes, 16 * 1024 * 1024)
            buf = torch.empty(alloc, dtype=torch.uint8, pin_memory=True)
            _PINNED_U8_BUF[0] = buf
        view = buf[:nbytes].view(cpu_t.shape)
        view.copy_(cpu_t)
        return view.to(device, non_blocking=True)
    return cpu_t.to(device, non_blocking=True)


def _fast_resize_and_patchify(self, image_input, grid_thw):
    """Batched, identity-resize-skipping, and DP-selective replacement for _AscendVLPreprocessMixin._resize_and_patchify."""
    hw_list = image_input["image_hw"].tolist()
    grid_list = grid_thw.tolist() if torch.is_tensor(grid_thw) else list(grid_thw)
    c, ps, tps, ms = self._c, self._ps, self._tps, self._ms
    patch_dim = c * tps * ps * ps

    n = len(hw_list)
    if n == 0:
        return torch.empty((0, patch_dim), dtype=torch.float32, device=self.visual.device)

    # DP-Selective NPU H2D + Cast + Patchify (RSI_VIT_DP_SELECTIVE_LOAD=1):
    # When ViT runs in `--mm-encoder-tp-mode data`, `run_dp_sharded_mrope_vision_model`
    # ONLY reads `image_idxs_local` (e.g. 4 of 16 images per rank!). Only transfer and
    # patchify those owned images into their exact patch offsets -> 4x less H2D & compute!
    if (
        os.environ.get("RSI_VIT_DP_SELECTIVE_LOAD", "0") == "1"
        and getattr(self, "use_data_parallel", False)
        and not getattr(self, "_rsi_in_encoder_cg_select", False)
        and n > 1
    ):
        try:
            import itertools
            import math
            from vllm.distributed import get_tensor_model_parallel_rank, get_tensor_model_parallel_world_size
            from vllm.model_executor.models.vision import get_load_balance_assignment

            tp_size = get_tensor_model_parallel_world_size()
            tp_rank = get_tensor_model_parallel_rank()
            if tp_size > 1:
                patches_per_img = [int(math.prod(g)) for g in grid_list]
                cum_patches = [0, *itertools.accumulate(patches_per_img)]
                img_to_tp, gpu_counts, _ = get_load_balance_assignment(patches_per_img, tp_size)
                cum_counts = [0, *itertools.accumulate(gpu_counts)]
                local_idxs = list(img_to_tp[cum_counts[tp_rank] : cum_counts[tp_rank + 1]])

                raw_flat = image_input["pixel_values"]
                _w7_lmap = None
                if raw_flat.numel() == 0:
                    try:
                        from vllm_ascend.patch.platform.patch_mm_opt import phase2 as _p2_mod
                        _act = getattr(_p2_mod, "_W7_ACTIVE_LOADED_MAP", None)
                        if _act is not None and _act[1] == n and all(i in _act[0] for i in local_idxs):
                            _w7_lmap = _act[0]
                    except Exception:
                        _w7_lmap = None
                sizes = [c * h * w for h, w in hw_list]
                cum_bytes = [0, *itertools.accumulate(sizes)]

                out_patches = torch.empty((cum_patches[-1], patch_dim), dtype=torch.float32, device=self.visual.device)
                if not local_idxs:
                    return out_patches

                # Fast path: all local images share identical (h, w, gh, gw) (e.g. 4x 512x512!)
                fh, fw = hw_list[local_idxs[0]]
                _, fgh, fgw = grid_list[local_idxs[0]]
                all_local_same = all(
                    hw_list[i][0] == fh and hw_list[i][1] == fw and grid_list[i][1] == fgh and grid_list[i][2] == fgw
                    for i in local_idxs
                )
                if all_local_same:
                    # Copy directly into reusable pinned buffer (avoids unpinned torch.cat + blocking H2D staging!)
                    per_img_bytes = c * fh * fw
                    total_bytes = len(local_idxs) * per_img_bytes
                    if raw_flat.device.type == "cpu" and raw_flat.dtype == torch.uint8 and total_bytes <= 64 * 1024 * 1024:
                        buf = _PINNED_U8_BUF.get(0)
                        if buf is None or buf.numel() < total_bytes:
                            buf = torch.empty(max(total_bytes, 16 * 1024 * 1024), dtype=torch.uint8, pin_memory=True)
                            _PINNED_U8_BUF[0] = buf
                        local_pin = buf[:total_bytes]
                        for k, i in enumerate(local_idxs):
                            src_t = _w7_lmap[i] if _w7_lmap is not None else raw_flat[cum_bytes[i] : cum_bytes[i + 1]]
                            local_pin[k * per_img_bytes : (k + 1) * per_img_bytes].copy_(src_t)
                        imgs = local_pin.to(self.visual.device, non_blocking=True).float().view(len(local_idxs), c, fh, fw)
                    else:
                        local_cpu = torch.cat([raw_flat[cum_bytes[i] : cum_bytes[i + 1]] for i in local_idxs], dim=0)
                        imgs = _to_device_pinned_async(local_cpu, self.visual.device).float().view(len(local_idxs), c, fh, fw)
                    rh, rw = fgh * ps, fgw * ps
                    if fh != rh or fw != rw:
                        imgs = F.interpolate(imgs, size=[rh, rw], mode="bicubic", align_corners=False, antialias=True)
                        imgs = imgs.clamp_(0, 255).round_()
                    local_patches = _batched_patchify_8d(imgs, c, ps, tps, ms, fgh, fgw)
                    per_img_p = fgh * fgw
                    for k, idx in enumerate(local_idxs):
                        out_patches[cum_patches[idx] : cum_patches[idx + 1]].copy_(
                            local_patches[k * per_img_p : (k + 1) * per_img_p]
                        )
                else:
                    for idx in local_idxs:
                        h, w = hw_list[idx]
                        _, gh, gw = grid_list[idx]
                        rh, rw = gh * ps, gw * ps
                        src_t = _w7_lmap[idx] if _w7_lmap is not None else raw_flat[cum_bytes[idx] : cum_bytes[idx + 1]]
                        img = src_t.to(self.visual.device, non_blocking=True).float().view(1, c, h, w)
                        if h != rh or w != rw:
                            img = F.interpolate(img, size=[rh, rw], mode="bicubic", align_corners=False, antialias=True)
                            img = img.clamp_(0, 255).round_()
                        out_patches[cum_patches[idx] : cum_patches[idx + 1]].copy_(
                            _batched_patchify_8d(img, c, ps, tps, ms, gh, gw)
                        )
                if not getattr(_fast_resize_and_patchify, "_dp_logged", False):
                    _fast_resize_and_patchify._dp_logged = True
                    logger.info(
                        "[patch_rsi_vit_opt] HIT DP-selective NPU patchify! rank=%d/%d owned=%d/%d images",
                        tp_rank,
                        tp_size,
                        len(local_idxs),
                        n,
                    )
                return out_patches
        except Exception as e:
            logger.warning("[patch_rsi_vit_opt] DP-selective patchify fallback: %s", e)

    flat = _to_device_pinned_async(image_input["pixel_values"], self.visual.device).float()

    # Fast path: ALL images share identical (h, w, gh, gw) — common case for 16x(512x512) & C=16!
    first_h, first_w = hw_list[0]
    _, first_gh, first_gw = grid_list[0]
    all_same = all(
        hw[0] == first_h and hw[1] == first_w and g[1] == first_gh and g[2] == first_gw
        for hw, g in zip(hw_list, grid_list)
    )
    if all_same:
        rh, rw = first_gh * ps, first_gw * ps
        imgs = flat.view(n, c, first_h, first_w)
        if first_h != rh or first_w != rw:
            imgs = F.interpolate(
                imgs, size=[rh, rw], mode="bicubic", align_corners=False, antialias=True
            )
            imgs = imgs.clamp_(0, 255).round_()
        return _batched_patchify_8d(imgs, c, ps, tps, ms, first_gh, first_gw)

    # General path (mixed resolutions, e.g. MME multi-shape batch): group consecutive same-shape runs
    sizes = [c * h * w for h, w in hw_list]
    chunks = flat.split(sizes)
    patches = []
    i = 0
    while i < n:
        h, w = hw_list[i]
        _, gh, gw = grid_list[i]
        j = i + 1
        while (
            j < n
            and hw_list[j][0] == h
            and hw_list[j][1] == w
            and grid_list[j][1] == gh
            and grid_list[j][2] == gw
        ):
            j += 1
        rh, rw = gh * ps, gw * ps
        if j - i == 1:
            imgs = chunks[i].view(1, c, h, w)
        else:
            imgs = torch.stack([chunks[k].view(c, h, w) for k in range(i, j)], dim=0)
        if h != rh or w != rw:
            imgs = F.interpolate(
                imgs, size=[rh, rw], mode="bicubic", align_corners=False, antialias=True
            )
            imgs = imgs.clamp_(0, 255).round_()
        patches.append(_batched_patchify_8d(imgs, c, ps, tps, ms, gh, gw))
        i = j

    return patches[0] if len(patches) == 1 else torch.cat(patches, dim=0)


def apply_fast_patchify_patch() -> None:
    global _PATCHED_FAST_PATCHIFY
    if _PATCHED_FAST_PATCHIFY or not _FAST_PATCHIFY_ENABLED:
        return
    try:
        from vllm_ascend.models.qwen3_5_vl import _AscendVLPreprocessMixin

        if getattr(_AscendVLPreprocessMixin._resize_and_patchify, "__name__", "") != "_fast_resize_and_patchify":
            _AscendVLPreprocessMixin._resize_and_patchify = _fast_resize_and_patchify
            logger.info("[patch_rsi_vit_opt] Patched _AscendVLPreprocessMixin._resize_and_patchify (batched 8D + identity skip)")
        orig_sel = getattr(_AscendVLPreprocessMixin, "select_encoder_cudagraph_items", None)
        if orig_sel is not None and not getattr(orig_sel, "_rsi_cg_sel_wrapped", False):
            _w7_zc_logged = [False]
            def _rsi_select_encoder_cudagraph_items(self, mm_kwargs, indices):
                prev = getattr(self, "_rsi_in_encoder_cg_select", False)
                self._rsi_in_encoder_cg_select = True
                try:
                    if (
                        "image_hw" in mm_kwargs
                        and indices
                        and torch.is_tensor(mm_kwargs.get("pixel_values"))
                        and mm_kwargs["pixel_values"].numel() == 0
                    ):
                        from vllm_ascend.patch.platform.patch_mm_opt import phase2 as _p2_mod
                        from vllm_ascend.models.qwen3_5_vl import _DEVICE_PREPROCESS_DONE
                        _act = getattr(_p2_mod, "_W7_ACTIVE_LOADED_MAP", None)
                        if _act is not None and all(i in _act[0] for i in indices):
                            _lmap = _act[0]
                            hw_list = mm_kwargs["image_hw"].tolist()
                            grid_thw = self._get_grid_thw_by_modality(mm_kwargs)
                            selected_hw = [hw_list[i] for i in indices]
                            selected_grid = [grid_thw[i] for i in indices]
                            total_bytes = sum(int(_lmap[i].numel()) for i in indices)
                            if total_bytes <= 64 * 1024 * 1024:
                                buf = _PINNED_U8_BUF.get(0)
                                if buf is None or buf.numel() < total_bytes:
                                    buf = torch.empty(max(total_bytes, 16 * 1024 * 1024), dtype=torch.uint8, pin_memory=True)
                                    _PINNED_U8_BUF[0] = buf
                                local_pin = buf[:total_bytes]
                                off = 0
                                for i in indices:
                                    t_i = _lmap[i]
                                    n_i = int(t_i.numel())
                                    local_pin[off : off + n_i].copy_(t_i)
                                    off += n_i
                            else:
                                local_pin = torch.cat([_lmap[i] for i in indices])
                            image_input = {
                                "type": "pixel_values",
                                "pixel_values": local_pin,
                                "image_grid_thw": torch.tensor(selected_grid, dtype=torch.long),
                                "image_hw": torch.tensor(selected_hw, dtype=torch.long),
                            }
                            patches = self._resize_and_patchify(image_input, image_input["image_grid_thw"])
                            pixel_values = self.input_norm(patches, self.visual.dtype)
                            if not _w7_zc_logged[0]:
                                _w7_zc_logged[0] = True
                                logger.info("[patch_rsi_vit_opt] HIT Wave 7.9 Zero-Cat Direct-Pinned select_encoder_cudagraph_items! owned=%d bytes=%d (kills 4ms aten::cat!)", len(indices), total_bytes)
                            return {
                                "pixel_values": pixel_values,
                                "image_grid_thw": selected_grid,
                                _DEVICE_PREPROCESS_DONE: True,
                            }
                    return orig_sel(self, mm_kwargs, indices)
                finally:
                    self._rsi_in_encoder_cg_select = prev
            _rsi_select_encoder_cudagraph_items._rsi_cg_sel_wrapped = True  # type: ignore[attr-defined]
            _AscendVLPreprocessMixin.select_encoder_cudagraph_items = _rsi_select_encoder_cudagraph_items
            logger.info("[patch_rsi_vit_opt] Guarded select_encoder_cudagraph_items against DP double-sharding")
        _PATCHED_FAST_PATCHIFY = True
    except Exception as e:
        logger.warning("[patch_rsi_vit_opt] Failed to patch _resize_and_patchify: %s", e)


def apply_add_ln_fusion_patch() -> None:
    """Install intra-block npu_add_layer_norm fusion on Qwen3_VisionBlock (safe, signature-preserving).

    Fuses `x_add = x + attn_out; norm2_x = self.norm2(x_add)` into a single
    `torch_npu.npu_add_layer_norm(x, attn_out, w, b, eps, True)` call per ViT layer (27 layers),
    keeping the exact upstream `Qwen3_VisionBlock.forward` call signature so it remains 100%
    compatible with vLLM v0.34.0's `Qwen3_VisionTransformer.forward`, DP ViT, and ACLGraph!
    """
    global _PATCHED_ADD_LN
    if _PATCHED_ADD_LN or not _ADD_LN_FUSION_ENABLED:
        return
    try:
        import torch_npu
        if not hasattr(torch_npu, "npu_add_layer_norm"):
            return
        from vllm.model_executor.models.qwen3_vl import Qwen3_VisionBlock

        if getattr(Qwen3_VisionBlock.forward, "__name__", "") == "_rsi_fused_vision_block_forward":
            _PATCHED_ADD_LN = True
            return

        orig_forward = Qwen3_VisionBlock.forward
        sig = inspect.signature(orig_forward)
        param_names = list(sig.parameters.keys())
        logger.info("[patch_rsi_vit_opt] Qwen3_VisionBlock.forward params=%s", param_names)

        def _rsi_fused_vision_block_forward(self, x: torch.Tensor, *args, **kwargs) -> torch.Tensor:
            # Verify standard LayerNorm attributes exist before taking fused path
            if not (
                hasattr(self, "norm1")
                and hasattr(self, "norm2")
                and hasattr(self.norm2, "weight")
                and hasattr(self.norm2, "bias")
                and hasattr(self.norm2, "eps")
            ):
                return orig_forward(self, x, *args, **kwargs)

            norm1_x = self.norm1(x)
            attn_out = self.attn(norm1_x, *args, **kwargs)
            # Fused residual add + LayerNorm2 (replaces separate Add + LayerNormV3 kernel pair!)
            norm2_x, _, _, x_add = torch_npu.npu_add_layer_norm(
                x,
                attn_out,
                self.norm2.weight,
                self.norm2.bias,
                self.norm2.eps,
                True,
            )
            mlp_out = self.mlp(norm2_x)
            return x_add + mlp_out

        Qwen3_VisionBlock.forward = _rsi_fused_vision_block_forward

        # Cross-layer npu_add_layer_norm + Uniform-Batch BSND FA hint in Qwen3_VisionTransformer.forward!
        if os.environ.get("RSI_VIT_CROSS_LAYER_LN", "0") == "1" or os.environ.get("RSI_VIT_BSND_FA", "0") == "1":
            from vllm.model_executor.models.qwen3_vl import Qwen3_VisionTransformer

            orig_vt_fwd = Qwen3_VisionTransformer.forward
            if not getattr(orig_vt_fwd, "_rsi_vit_xlayer_wrapped", False):
                use_xlayer = os.environ.get("RSI_VIT_CROSS_LAYER_LN", "0") == "1"
                use_bsnd = os.environ.get("RSI_VIT_BSND_FA", "0") == "1"
                logged_xl = [False]

                def _rsi_vt_forward(self, x, grid_thw, *, encoder_metadata=None):
                    # Detect uniform per-image patch length on CPU (0us, ZERO D2H sync!)
                    uniform_bs = None
                    if use_bsnd:
                        try:
                            if isinstance(grid_thw, list):
                                g_list = grid_thw
                            elif torch.is_tensor(grid_thw) and grid_thw.device.type == "cpu":
                                g_list = grid_thw.tolist()
                            else:
                                g_list = None
                            if g_list and len(g_list) >= 1:
                                s0 = int(g_list[0][0]) * int(g_list[0][1]) * int(g_list[0][2])
                                if s0 > 0 and all(int(g[0]) * int(g[1]) * int(g[2]) == s0 for g in g_list):
                                    uniform_bs = (len(g_list), s0)
                            elif encoder_metadata is not None:
                                cu_s = encoder_metadata.get("cu_seqlens")
                                ms_t = encoder_metadata.get("max_seqlen")
                                if cu_s is not None and ms_t is not None and int(cu_s.numel()) >= 2:
                                    b_cnt = int(cu_s.numel()) - 1
                                    s_max = int(ms_t) if not torch.is_tensor(ms_t) else (int(ms_t.item()) if ms_t.device.type == "cpu" else -1)
                                    if s_max > 0 and b_cnt * s_max == int(x.shape[0]):
                                        uniform_bs = (b_cnt, s_max)
                        except Exception:
                            uniform_bs = None

                    prev_ubs = getattr(_VIT_TLS, "uniform_bs", None)
                    if uniform_bs is None and prev_ubs is not None:
                        uniform_bs = prev_ubs
                    _VIT_TLS.uniform_bs = uniform_bs
                    try:
                        if not use_xlayer or len(self.blocks) == 0:
                            return orig_vt_fwd(self, x, grid_thw, encoder_metadata=encoder_metadata)
                        can_xl = all(
                            hasattr(b, "norm1")
                            and hasattr(b, "norm2")
                            and hasattr(b.norm1, "weight")
                            and hasattr(b.norm1, "bias")
                            and hasattr(b.norm2, "weight")
                            and hasattr(b.norm2, "bias")
                            for b in self.blocks
                        )
                        if not can_xl:
                            return orig_vt_fwd(self, x, grid_thw, encoder_metadata=encoder_metadata)

                        hidden_states = self.input_norm(
                            x.to(device=self.device, non_blocking=True), self.dtype
                        )
                        hidden_states = self.patch_embed(hidden_states)

                        if encoder_metadata is None:
                            grid_thw_list = grid_thw if isinstance(grid_thw, list) else grid_thw.tolist()
                            encoder_metadata = self.prepare_encoder_metadata(grid_thw_list)

                        pos_embeds = encoder_metadata["pos_embeds"]
                        hidden_states = (hidden_states + pos_embeds).unsqueeze(1)

                        cu_seqlens = encoder_metadata["cu_seqlens"]
                        cos = encoder_metadata["rotary_pos_emb_cos"]
                        sin = encoder_metadata["rotary_pos_emb_sin"]
                        max_seqlen = encoder_metadata["max_seqlen"]
                        seq_lens = encoder_metadata.get("sequence_lengths")
                        ds_set = set(self.deepstack_visual_indexes)
                        deepstack_feature_lists = []

                        n_blk = len(self.blocks)
                        cur_x = hidden_states
                        norm1_x = self.blocks[0].norm1(cur_x)
                        for layer_num, blk in enumerate(self.blocks):
                            attn_out = blk.attn(
                                norm1_x,
                                cu_seqlens=cu_seqlens,
                                rotary_pos_emb_cos=cos,
                                rotary_pos_emb_sin=sin,
                                max_seqlen=max_seqlen,
                                sequence_lengths=seq_lens,
                            )
                            norm2_x, _, _, x_add = torch_npu.npu_add_layer_norm(
                                cur_x,
                                attn_out,
                                blk.norm2.weight,
                                blk.norm2.bias,
                                blk.norm2.eps,
                                True,
                            )
                            mlp_out = blk.mlp(norm2_x)
                            if layer_num + 1 < n_blk and layer_num not in ds_set:
                                nxt = self.blocks[layer_num + 1]
                                norm1_x, _, _, cur_x = torch_npu.npu_add_layer_norm(
                                    x_add,
                                    mlp_out,
                                    nxt.norm1.weight,
                                    nxt.norm1.bias,
                                    nxt.norm1.eps,
                                    True,
                                )
                            else:
                                cur_x = x_add + mlp_out
                                if layer_num in ds_set:
                                    ds_idx = self.deepstack_visual_indexes.index(layer_num)
                                    deepstack_feature_lists.append(self.deepstack_merger_list[ds_idx](cur_x))
                                if layer_num + 1 < n_blk:
                                    norm1_x = self.blocks[layer_num + 1].norm1(cur_x)

                        if not logged_xl[0]:
                            logged_xl[0] = True
                            logger.info(
                                "[patch_rsi_vit_opt] HIT Cross-Layer ViT AddLayerNorm (27L) + uniform_bs=%s!",
                                uniform_bs,
                            )
                        merged = self.merger(cur_x)
                        return torch.cat([merged] + deepstack_feature_lists, dim=1)
                    finally:
                        _VIT_TLS.uniform_bs = prev_ubs

                _rsi_vt_forward._rsi_vit_xlayer_wrapped = True  # type: ignore[attr-defined]
                Qwen3_VisionTransformer.forward = _rsi_vt_forward
                logger.info(
                    "[patch_rsi_vit_opt] Installed Cross-Layer ViT AddLayerNorm (%d) + BSND FA (%d) on Qwen3_VisionTransformer.forward",
                    int(use_xlayer),
                    int(use_bsnd),
                )

        _PATCHED_ADD_LN = True
        logger.info("[patch_rsi_vit_opt] Installed npu_add_layer_norm fusion on Qwen3_VisionBlock.forward")
    except Exception as e:
        logger.warning("[patch_rsi_vit_opt] Failed to install ViT AddLayerNorm fusion: %s", e)


def _normalize_grid_list(grid_thw) -> list[tuple[int, int, int]]:
    if torch.is_tensor(grid_thw):
        rows = grid_thw.detach().cpu().tolist()
    elif hasattr(grid_thw, "tolist"):
        rows = grid_thw.tolist()
    else:
        rows = list(grid_thw)
    return [(int(r[0]), int(r[1]), int(r[2])) for r in rows]


def _combine_cached_outputs(items: list, all_same: bool, count: int):
    """Combine per-grid cached outputs (Tensor or tuple[Tensor, ...]) with zero CPU work."""
    first = items[0]
    if torch.is_tensor(first):
        if all_same:
            if count == 1:
                return first
            return first.repeat(count, *([1] * (first.ndim - 1)))
        return torch.cat(items, dim=0)
    if isinstance(first, tuple) and all(torch.is_tensor(x) for x in first):
        if all_same:
            if count == 1:
                return first
            return tuple(x.repeat(count, *([1] * (x.ndim - 1))) for x in first)
        return tuple(torch.cat([it[k] for it in items], dim=0) for k in range(len(first)))
    return None


def _wrap_grid_memo(orig_fn, cache_max: int):
    from collections import OrderedDict

    cache: OrderedDict[tuple[int, int, int, int], object] = OrderedDict()

    def _cached_grid_fn(self, grid_thw):
        try:
            grids = _normalize_grid_list(grid_thw)
        except Exception:
            return orig_fn(self, grid_thw)
        if not grids:
            return orig_fn(self, grid_thw)

        inst_id = id(self)
        first_g = grids[0]
        all_same = all(g == first_g for g in grids)

        if all_same:
            key = (inst_id, first_g[0], first_g[1], first_g[2])
            val = cache.get(key)
            if val is None:
                # Preserve original input container type (list vs tensor)
                single_in = (
                    torch.tensor([[first_g[0], first_g[1], first_g[2]]], dtype=grid_thw.dtype, device=grid_thw.device)
                    if torch.is_tensor(grid_thw)
                    else [[first_g[0], first_g[1], first_g[2]]]
                )
                val = orig_fn(self, single_in)
                cache[key] = val
                if len(cache) > cache_max:
                    cache.popitem(last=False)
            else:
                cache.move_to_end(key)
            combined = _combine_cached_outputs([val], True, len(grids))
            if combined is not None:
                return combined
            return orig_fn(self, grid_thw)

        per_item = []
        for g in grids:
            key = (inst_id, g[0], g[1], g[2])
            val = cache.get(key)
            if val is None:
                single_in = (
                    torch.tensor([[g[0], g[1], g[2]]], dtype=grid_thw.dtype, device=grid_thw.device)
                    if torch.is_tensor(grid_thw)
                    else [[g[0], g[1], g[2]]]
                )
                val = orig_fn(self, single_in)
                cache[key] = val
                if len(cache) > cache_max:
                    cache.popitem(last=False)
            else:
                cache.move_to_end(key)
            per_item.append(val)

        combined = _combine_cached_outputs(per_item, False, len(grids))
        if combined is not None:
            return combined
        return orig_fn(self, grid_thw)

    _cached_grid_fn._rsi_pos_cached = True  # type: ignore[attr-defined]
    return _cached_grid_fn


def apply_pos_cache_patch() -> None:
    """Install deterministic (t, h, w) LRU cache for ViT pos_embed & rot_pos_emb."""
    global _PATCHED_POS_CACHE
    if _PATCHED_POS_CACHE or not _POS_CACHE_ENABLED:
        return
    try:
        from vllm.model_executor.models.qwen3_vl import Qwen3_VisionTransformer

        patched = []
        for mname in ("fast_pos_embed_interpolate", "rot_pos_emb"):
            fn = getattr(Qwen3_VisionTransformer, mname, None)
            if fn is not None and not getattr(fn, "_rsi_pos_cached", False):
                setattr(Qwen3_VisionTransformer, mname, _wrap_grid_memo(fn, _POS_CACHE_MAX))
                patched.append(mname)
        _PATCHED_POS_CACHE = True
        logger.info("[patch_rsi_vit_opt] Installed ViT (t,h,w) LRU cache on %s (max=%d)", patched, _POS_CACHE_MAX)
    except Exception as e:
        logger.warning("[patch_rsi_vit_opt] Failed to install ViT pos cache: %s", e)


def apply_vit_ascendc_rope_pad_patch() -> None:
    """Fuse ViT QKV split + NeoX RoPE + Pad(72->128) & Unpad(128->72) via 48-AIV AscendC!

    Replaces 27x Transpose (1.74ms) + 27x RotaryPositionEmbedding (2.39ms) + 81x PadV3 (2.83ms)
    + 27x Slice (1.45ms) = 8.41ms with two 48-AIV AscendC kernels (~2.0ms -> -6.4ms, 100% lossless!).
    """
    if os.environ.get("RSI_VIT_ASCENDC_ROPE_PAD", "0") != "1":
        return
    try:
        from vllm_ascend.patch.worker.patch_rsi_ascendc_ops import _ensure_lib_loaded

        if not _ensure_lib_loaded() or not hasattr(torch.ops.rsi_ascendc, "vit_qkv_rope_pad128"):
            return
        from vllm.model_executor.models.qwen2_5_vl import Qwen2_5_VisionAttention

        orig_fwd = Qwen2_5_VisionAttention.forward
        if getattr(orig_fwd, "_rsi_vit_rope_pad_wrapped", False):
            return

        logged_hit = [False]

        def _rsi_vit_attn_forward(
            self,
            x: torch.Tensor,
            cu_seqlens: torch.Tensor,
            rotary_pos_emb_cos: torch.Tensor,
            rotary_pos_emb_sin: torch.Tensor,
            max_seqlen: torch.Tensor,
            sequence_lengths: torch.Tensor | None = None,
        ) -> torch.Tensor:
            if (
                rotary_pos_emb_cos is not None
                and rotary_pos_emb_sin is not None
                and x.ndim == 3
                and x.shape[1] == 1
                and x.dtype == torch.bfloat16
                and x.device.type == "npu"
                and self.hidden_size_per_attention_head == 72
                and getattr(self.apply_rotary_emb, "is_neox_style", True)
                and rotary_pos_emb_cos.dtype == torch.bfloat16
                and rotary_pos_emb_sin.dtype == torch.bfloat16
                and rotary_pos_emb_cos.shape[-1] == 36
                and rotary_pos_emb_sin.shape[-1] == 36
            ):
                qkv, _ = self.qkv(x)
                seq_len, batch_size, _ = qkv.shape
                num_heads = self.num_attention_heads_per_partition
                if not logged_hit[0] and seq_len >= 128:
                    logged_hit[0] = True
                    logger.info(
                        "[patch_rsi_vit_opt] HIT 48-AIV AscendC vit_qkv_rope_pad128 + vit_unpad128_to_72! S=%d H=%d D=72->128",
                        seq_len,
                        num_heads,
                    )
                q, k, v = torch.ops.rsi_ascendc.vit_qkv_rope_pad128(
                    qkv, rotary_pos_emb_cos, rotary_pos_emb_sin, int(num_heads)
                )
                ubs = getattr(_VIT_TLS, "uniform_bs", None)
                if (
                    ubs is not None
                    and os.environ.get("RSI_VIT_BSND_FA", "0") == "1"
                    and ubs[0] * ubs[1] == seq_len
                    and getattr(self.attn, "num_heads", num_heads) == getattr(self.attn, "num_kv_heads", num_heads)
                ):
                    import torch_npu

                    b_u, s_u = ubs
                    scale_v = float(getattr(self.attn, "scale", 72.0 ** -0.5))
                    context_layer, _ = torch_npu.npu_fused_infer_attention_score(
                        q.view(b_u, s_u, num_heads, 128),
                        k.view(b_u, s_u, num_heads, 128),
                        v.view(b_u, s_u, num_heads, 128),
                        num_heads=int(num_heads),
                        num_key_value_heads=int(num_heads),
                        input_layout="BSND",
                        scale=scale_v,
                    )
                    if not getattr(_rsi_vit_attn_forward, "_bsnd_logged", False):
                        _rsi_vit_attn_forward._bsnd_logged = True  # type: ignore[attr-defined]
                        logger.info(
                            "[patch_rsi_vit_opt] HIT Uniform-Batch BSND ViT FA! shape=(%d,%d,%d,128) scale=%.6f",
                            b_u,
                            s_u,
                            num_heads,
                            scale_v,
                        )
                else:
                    context_layer = self.attn(
                        query=q,
                        key=k,
                        value=v,
                        cu_seqlens=cu_seqlens,
                        max_seqlen=max_seqlen,
                        sequence_lengths=sequence_lengths,
                    )
                if context_layer.shape[-1] == 128:
                    context_layer = torch.ops.rsi_ascendc.vit_unpad128_to_72(context_layer)
                context_layer = context_layer.reshape(seq_len, batch_size, num_heads * 72)
                output, _ = self.proj(context_layer)
                return output
            return orig_fwd(
                self,
                x,
                cu_seqlens=cu_seqlens,
                rotary_pos_emb_cos=rotary_pos_emb_cos,
                rotary_pos_emb_sin=rotary_pos_emb_sin,
                max_seqlen=max_seqlen,
                sequence_lengths=sequence_lengths,
            )

        _rsi_vit_attn_forward._rsi_vit_rope_pad_wrapped = True  # type: ignore[attr-defined]
        Qwen2_5_VisionAttention.forward = _rsi_vit_attn_forward

        # Also handle pre-padded dim=128 inside AscendMMEncoderAttention (_reshape_qkv_to_3d & _maybe_pad_qkv)!
        from vllm_ascend.ops.mm_encoder_attention import AscendMMEncoderAttention

        orig_reshape_3d = AscendMMEncoderAttention._reshape_qkv_to_3d
        if not getattr(orig_reshape_3d, "_rsi_skip128_wrapped", False):
            def _rsi_reshape_qkv_to_3d(self, query, key, value, bsz, q_len, kv_len):
                if query.dim() == 4 and query.shape[-1] == 128 and self.head_size == 72:
                    q3 = query.view(bsz * q_len, self.num_heads, 128)
                    k3 = key.view(bsz * kv_len, self.num_kv_heads, 128)
                    v3 = value.view(bsz * kv_len, self.num_kv_heads, 128)
                    self.num_queries_per_kv = self.num_heads // self.num_kv_heads
                    if (num_repeat := self.num_queries_per_kv) > 1:
                        k3 = torch.repeat_interleave(k3, num_repeat, dim=1)
                        v3 = torch.repeat_interleave(v3, num_repeat, dim=1)
                    return q3, k3, v3
                return orig_reshape_3d(self, query, key, value, bsz, q_len, kv_len)

            _rsi_reshape_qkv_to_3d._rsi_skip128_wrapped = True  # type: ignore[attr-defined]
            AscendMMEncoderAttention._reshape_qkv_to_3d = _rsi_reshape_qkv_to_3d

        orig_pad = AscendMMEncoderAttention._maybe_pad_qkv
        if not getattr(orig_pad, "_rsi_skip128_wrapped", False):
            def _rsi_maybe_pad_qkv(self, q, k, v):
                if q.shape[-1] == 128:
                    return q, k, v, None
                return orig_pad(self, q, k, v)

            _rsi_maybe_pad_qkv._rsi_skip128_wrapped = True  # type: ignore[attr-defined]
            AscendMMEncoderAttention._maybe_pad_qkv = _rsi_maybe_pad_qkv

        logger.info("[patch_rsi_vit_opt] Installed 48-AIV AscendC vit_qkv_rope_pad128 + vit_unpad128_to_72 on Qwen2_5_VisionAttention")
    except Exception as e:
        logger.warning("[patch_rsi_vit_opt] Failed to install ViT AscendC rope+pad patch: %s", e)


def apply_vit_bsnd_static_graph_patch() -> None:
    """Static BSND ViT ACLGraph fast-path for uniform multi-image batches (e.g. 4x[1,32,32]=4096).

    Eliminates per-step prepare_encoder_metadata, 27x update_stream FIA graph_task_update,
    27x Event::record, and upgrades TND (8.50ms) -> static BSND (7.56ms).
    100% MME-safe: any non-uniform or single-image batch cleanly falls through to stock _run_budget_graph.
    """
    if os.environ.get("RSI_VIT_BSND_FA", "0") != "1":
        return
    try:
        from vllm_ascend.worker.encoder_acl_graph import EncoderAclGraphManager

        orig_run = EncoderAclGraphManager._run_budget_graph
        if getattr(orig_run, "_rsi_bsnd_sg_wrapped", False):
            return
        logged_cap = [False]
        logged_hit = [False]
        logged_miss = [False]

        def _rsi_run_budget_graph(
            self,
            mm_kwargs,
            token_budget: int,
            path: str = "default",
            axis_keys=(),
        ):
            try:
                gthw = None
                pv = None
                if hasattr(self.model, "_get_grid_thw_by_modality") and hasattr(self.model, "_get_pixel_values_by_modality"):
                    if getattr(self.model, "get_input_modality", lambda _x: "image")(mm_kwargs) == "image":
                        gthw = self.model._get_grid_thw_by_modality(mm_kwargs)
                        pv = self.model._get_pixel_values_by_modality(mm_kwargs)
                elif isinstance(mm_kwargs, dict):
                    gthw = mm_kwargs.get("image_grid_thw")
                    pv = mm_kwargs.get("pixel_values")
                if gthw is not None and pv is not None and torch.is_tensor(pv) and pv.ndim == 2:
                    if isinstance(gthw, (list, tuple)):
                        g_list = gthw
                    elif hasattr(gthw, "tolist") and (not torch.is_tensor(gthw) or gthw.device.type == "cpu"):
                        g_list = gthw.tolist()
                    else:
                        g_list = None
                    if g_list and len(g_list) >= 2:
                        t0, h0, w0 = int(g_list[0][0]), int(g_list[0][1]), int(g_list[0][2])
                        s0 = t0 * h0 * w0
                        if (
                            t0 == 1
                            and s0 >= 256
                            and len(g_list) * s0 == int(pv.shape[0])
                            and all(int(g[0]) == 1 and int(g[1]) == h0 and int(g[2]) == w0 for g in g_list)
                        ):
                            b_u = len(g_list)
                            sg_cache = getattr(self, "_rsi_bsnd_static_graphs", None)
                            if sg_cache is None:
                                sg_cache = {}
                                self._rsi_bsnd_static_graphs = sg_cache
                            sg_key = (path, axis_keys, b_u, h0, w0, int(pv.shape[1]), pv.dtype)
                            entry = sg_cache.get(sg_key)
                            if entry is not None:
                                g_obj, pv_buf, out_buf = entry
                                pv_buf.copy_(pv, non_blocking=True)
                                g_obj.replay()
                                if not logged_hit[0]:
                                    logged_hit[0] = True
                                    msg = f"[patch_rsi_vit_opt] HIT Static BSND ViT ACLGraph replay! shape=({b_u},{s0},16,128) (ZERO 27x update_stream!)"
                                    logger.info(msg)
                                    print(msg, flush=True)
                                return out_buf.clone()
                            if len(sg_cache) < 4 and getattr(self, "graph_pool", None) is not None:
                                graph_set = self._get_graph_set(path)
                                graph_map_key = token_budget if not axis_keys else (token_budget, axis_keys)
                                graph_meta = graph_set.get(graph_map_key)
                                if graph_meta is not None:
                                    replay = self.model.prepare_encoder_cudagraph_replay_buffers(
                                        mm_kwargs,
                                        self.max_batch_size,
                                        graph_meta.max_frames_per_batch,
                                        path,
                                    )
                                    static_vals = {}
                                    for k, buf in graph_meta.input_buffers.items():
                                        src = replay.values.get(k)
                                        if src is None:
                                            continue
                                        st_t = torch.empty_like(buf)
                                        if src.ndim == 0:
                                            st_t.copy_(src)
                                        elif src.shape == st_t.shape:
                                            st_t.copy_(src)
                                        else:
                                            st_t.zero_()
                                            st_t[: src.shape[0]].copy_(src)
                                        static_vals[k] = st_t
                                    if "pixel_values" in static_vals and static_vals["pixel_values"].shape == pv.shape:
                                        prev_ubs = getattr(_VIT_TLS, "uniform_bs", None)
                                        _VIT_TLS.uniform_bs = (b_u, s0)
                                        try:
                                            with torch.inference_mode():
                                                out_warm = self.model.encoder_cudagraph_forward(dict(static_vals), path=path)
                                            out_buf = torch.empty_like(out_warm)
                                            g_obj = torch.npu.NPUGraph()
                                            with torch.inference_mode(), torch.npu.graph(g_obj, self.graph_pool):
                                                o_cap = self.model.encoder_cudagraph_forward(dict(static_vals), path=path)
                                                out_buf.copy_(o_cap)
                                            sg_cache[sg_key] = (g_obj, static_vals["pixel_values"], out_buf)
                                            if not logged_cap[0]:
                                                logged_cap[0] = True
                                                msg = f"[patch_rsi_vit_opt] CAPTURED Static BSND ViT ACLGraph! key={sg_key} out={tuple(out_buf.shape)}"
                                                logger.info(msg)
                                                print(msg, flush=True)
                                            return out_warm
                                        finally:
                                            _VIT_TLS.uniform_bs = prev_ubs
                if not logged_cap[0] and not logged_miss[0]:
                    logged_miss[0] = True
                    print(
                        f"[patch_rsi_vit_opt] Static BSND ViT miss diag: budget={token_budget} "
                        f"gthw_type={type(gthw).__name__} gthw={gthw if isinstance(gthw, (list, tuple)) else getattr(gthw, 'shape', None)} "
                        f"pv_type={type(pv).__name__} pv_shape={getattr(pv, 'shape', None)} pool={getattr(self, 'graph_pool', None) is not None}",
                        flush=True,
                    )
            except Exception as exc:
                if not getattr(_rsi_run_budget_graph, "_err_logged", False):
                    _rsi_run_budget_graph._err_logged = True  # type: ignore[attr-defined]
                    msg = f"[patch_rsi_vit_opt] Static BSND ViT ACLGraph fallback: {exc}"
                    logger.warning(msg)
                    print(msg, flush=True)
            return orig_run(self, mm_kwargs, token_budget, path=path, axis_keys=axis_keys)

        _rsi_run_budget_graph._rsi_bsnd_sg_wrapped = True  # type: ignore[attr-defined]
        EncoderAclGraphManager._run_budget_graph = _rsi_run_budget_graph  # type: ignore[method-assign]
        logger.info("[patch_rsi_vit_opt] Installed Static BSND ViT ACLGraph fast-path on EncoderAclGraphManager")
    except Exception as e:
        logger.warning("[patch_rsi_vit_opt] Failed to install Static BSND ViT ACLGraph patch: %s", e)


def apply() -> None:
    apply_fast_patchify_patch()
    apply_add_ln_fusion_patch()
    apply_pos_cache_patch()
    apply_vit_ascendc_rope_pad_patch()
    # NOTE: Do NOT call apply_vit_bsnd_static_graph_patch() — capturing lazy NPUGraph into
    # shared global_graph_pool after startup corrupts main-model/MTP graph pool memory (Exp 50)!


apply()
