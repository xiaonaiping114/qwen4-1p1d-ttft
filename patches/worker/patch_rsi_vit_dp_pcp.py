"""RSI Worker Patch: Full-World (PCP x TP) ViT Data-Parallel Sharding.

Strictly inside `vllm_ascend/patch/worker/` (ZERO edits to `vllm` source).

Problem solved:
  When P runs with `PCP=2 x TP=2` (4 NPUs total), upstream vLLM's
  `run_dp_sharded_mrope_vision_model` shards images ONLY across `tp_size=2`
  (8 images/rank instead of 4 images/rank), causing a +125-130ms ViT regression
  on 16-image requests (measured in Exp 4).

Fix:
  When `RSI_VIT_DP_USE_EP_GROUP=1` and `pcp_size > 1` (so `ep_group` or
  `world_group` spans all `PCP * TP` ranks on the node, e.g. 4 ranks), shard
  images across ALL `group.world_size` ranks (4 images/rank!) and gather the
  compact output embeddings (`[4096, 2048]` BF16 = 16 MB, <0.5ms on HCCS) via
  `group.all_gather(..., dim=0)`.

Env var: `RSI_VIT_DP_USE_EP_GROUP=1`
"""
from __future__ import annotations

import itertools
import logging
import math
import os
from typing import Any, Literal

import torch

try:
    from vllm.logger import init_logger as _init_logger

    logger = _init_logger(__name__)
except Exception:
    logger = logging.getLogger(__name__)

_ENABLED = os.environ.get("RSI_VIT_DP_USE_EP_GROUP", "0") == "1"
_PATCHED = False


def _get_vit_dp_group() -> Any | None:
    """Return the full (PCP x TP) group when PCP > 1 and its world_size > tp_size."""
    try:
        from vllm.distributed import (
            get_pcp_group,
            get_tensor_model_parallel_world_size,
            get_world_group,
        )

        pcp_size = get_pcp_group().world_size
        tp_size = get_tensor_model_parallel_world_size()
        if pcp_size <= 1:
            return None
        # Prefer EP group if it matches pcp*tp (handles DP>1 safely); fall back to world_group when DP==1
        try:
            from vllm.distributed import get_ep_group

            ep_grp = get_ep_group()
            if ep_grp.world_size == pcp_size * tp_size:
                return ep_grp
        except Exception:
            pass
        wg = get_world_group()
        if wg.world_size == pcp_size * tp_size:
            return wg
    except Exception:
        pass
    return None


def apply() -> None:
    global _PATCHED
    if _PATCHED or not _ENABLED:
        return
    try:
        import vllm.model_executor.models.vision as _vision_mod

        orig_fn = getattr(_vision_mod, "run_dp_sharded_mrope_vision_model", None)
        get_lb = getattr(_vision_mod, "get_load_balance_assignment", None)
        if orig_fn is None or get_lb is None or getattr(orig_fn, "_rsi_vit_dp_pcp_patched", False):
            return

        logged_hit = [False]

        def _rsi_run_dp_sharded_mrope_vision_model(
            vision_model: torch.nn.Module,
            pixel_values: torch.Tensor,
            grid_thw_list: list[list[int]],
            *,
            rope_type: Literal["rope_3d", "rope_2d"],
        ) -> tuple[torch.Tensor, ...]:
            grp = _get_vit_dp_group()
            if grp is None:
                return orig_fn(vision_model, pixel_values, grid_thw_list, rope_type=rope_type)

            dp_size = grp.world_size
            dp_rank = grp.rank_in_group
            if not logged_hit[0]:
                logged_hit[0] = True
                logger.info(
                    "[patch_rsi_vit_dp_pcp] HIT full PCPxTP ViT DP sharding! group_world_size=%d rank=%d num_images=%d",
                    dp_size,
                    dp_rank,
                    len(grid_thw_list),
                )

            patches_per_image = [math.prod(grid_thw) for grid_thw in grid_thw_list]
            cum_patches_per_image = [0, *itertools.accumulate(patches_per_image)]
            image_to_rank, rank_sample_counts, _ = get_lb(patches_per_image, dp_size)
            cum_rank_sample_counts = [0, *itertools.accumulate(rank_sample_counts)]

            image_idxs_local = image_to_rank[
                cum_rank_sample_counts[dp_rank] : cum_rank_sample_counts[dp_rank + 1]
            ]

            if len(image_idxs_local) > 0:
                pixel_values_local = torch.cat(
                    [
                        pixel_values[cum_patches_per_image[i] : cum_patches_per_image[i + 1]]
                        for i in image_idxs_local
                    ]
                )
            else:
                pixel_values_local = torch.empty(
                    (0, pixel_values.shape[1]),
                    device=pixel_values.device,
                    dtype=pixel_values.dtype,
                )

            if rope_type == "rope_2d":
                embed_dim_reduction_factor = (
                    vision_model.merge_kernel_size[0] * vision_model.merge_kernel_size[1]
                )
                patches_per_output_image = [
                    math.prod(grid_thw[-2:]) // embed_dim_reduction_factor
                    for grid_thw in grid_thw_list
                ]
            else:
                embed_dim_reduction_factor = (
                    vision_model.spatial_merge_size * vision_model.spatial_merge_size
                )
                patches_per_output_image = [
                    patch_size // embed_dim_reduction_factor for patch_size in patches_per_image
                ]

            output_len_per_rank = [
                sum(
                    patches_per_output_image[i]
                    for i in image_to_rank[
                        cum_rank_sample_counts[r] : cum_rank_sample_counts[r + 1]
                    ]
                )
                for r in range(dp_size)
            ]
            max_len_per_rank = max(output_len_per_rank)
            local_grid_thw_list = [grid_thw_list[i] for i in image_idxs_local]
            embed_dtype = getattr(vision_model, "dtype", None) or next(vision_model.parameters()).dtype

            if rope_type == "rope_2d":
                if pixel_values_local.shape[0] > 0:
                    image_embeds_local = vision_model(
                        pixel_values_local, torch.tensor(local_grid_thw_list)
                    )
                    if isinstance(image_embeds_local, list):
                        image_embeds_local = torch.cat(image_embeds_local, dim=0)
                else:
                    out_dim = getattr(vision_model.config, "hidden_size", None)
                    image_embeds_local = torch.empty(
                        (0, embed_dim_reduction_factor, out_dim),
                        device=pixel_values.device,
                        dtype=embed_dtype,
                    )
            else:
                if pixel_values_local.shape[0] > 0:
                    image_embeds_local = vision_model(pixel_values_local, local_grid_thw_list)
                else:
                    image_embeds_local = torch.empty(
                        (0, vision_model.out_hidden_size),
                        device=pixel_values.device,
                        dtype=embed_dtype,
                    )

            current_len = image_embeds_local.shape[0]
            if current_len < max_len_per_rank:
                padding_size = max_len_per_rank - current_len
                if rope_type == "rope_2d":
                    padding = torch.empty(
                        (padding_size, image_embeds_local.shape[1], image_embeds_local.shape[2]),
                        dtype=image_embeds_local.dtype,
                        device=image_embeds_local.device,
                    )
                else:
                    padding = torch.empty(
                        (padding_size, image_embeds_local.shape[1]),
                        dtype=image_embeds_local.dtype,
                        device=image_embeds_local.device,
                    )
                image_embeds_local_padded = torch.cat([image_embeds_local, padding], dim=0)
            else:
                image_embeds_local_padded = image_embeds_local

            gathered_embeds = grp.all_gather(image_embeds_local_padded, dim=0)

            rank_embeddings: list[torch.Tensor] = []
            for r in range(dp_size):
                start_idx = r * max_len_per_rank
                end_idx = start_idx + output_len_per_rank[r]
                rank_embeddings.append(gathered_embeds[start_idx:end_idx])

            original_order_embeddings: list[Any] = [None] * len(grid_thw_list)
            current_idx = 0
            for r in range(dp_size):
                count = rank_sample_counts[r]
                if count > 0:
                    rank_images = image_to_rank[current_idx : current_idx + count]
                    rank_embed = rank_embeddings[r]
                    embed_start = 0
                    for img_idx in rank_images:
                        img_patches = patches_per_output_image[img_idx]
                        original_order_embeddings[img_idx] = rank_embed[
                            embed_start : embed_start + img_patches
                        ]
                        embed_start += img_patches
                    current_idx += count

            return tuple(original_order_embeddings)

        _rsi_run_dp_sharded_mrope_vision_model._rsi_vit_dp_pcp_patched = True  # type: ignore[attr-defined]
        _vision_mod.run_dp_sharded_mrope_vision_model = _rsi_run_dp_sharded_mrope_vision_model  # type: ignore[assignment]

        # Also patch already-imported module bindings (e.g., qwen3_vl / qwen4_exp)
        import sys

        for mod_name, mod in list(sys.modules.items()):
            if mod is None:
                continue
            if getattr(mod, "run_dp_sharded_mrope_vision_model", None) is orig_fn:
                setattr(mod, "run_dp_sharded_mrope_vision_model", _rsi_run_dp_sharded_mrope_vision_model)

        _PATCHED = True
        logger.info("[patch_rsi_vit_dp_pcp] Installed PCPxTP full-world ViT DP sharding patch")
    except Exception as e:
        logger.warning("[patch_rsi_vit_dp_pcp] Failed to install: %s", e)


apply()
