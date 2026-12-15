"""RSI Platform Patch: Allow Asymmetric P_TP < D_TP under MooncakeConnectorV2 (e.g. P=PCP2xTP2 -> D=TP4).

Strictly inside `vllm_ascend/patch/platform/` — ZERO edits to `vllm` or `vllm_ascend` core!

Background:
  `MooncakeConnectorV2` (`pull_worker.py`) natively supports asymmetric Prefill/Decode TP
  with Prefill Context Parallelism (`P: PCP=2 x TP=2 -> D: TP=4` and `P: PCP=4 x TP=1 -> D: TP=4`):
    - `_infer_total_num_kv_heads`: `assert max(self.tp_size, remote_tp_size) % min(self.tp_size, remote_tp_size) == 0`
    - `_get_mamba_remote_tp_rank_groups`: maps `pcp_size * tp_size` head shards 1:1.
  However, `vllm_ascend.ascend_config.AscendConfig.derive_and_validate` runs a legacy Mooncake v1
  check (`assert prefill_tp_size % decode_tp_size == 0`) to compute `pd_tp_ratio`/`pd_head_ratio`,
  which `MooncakeConnectorV2` never reads.

Fix (`RSI_ALLOW_ASYM_PD_TP=1`):
  Wraps `AscendConfig.derive_and_validate` so that when `kv_connector == "MooncakeConnectorV2"` and
  `prefill.tp_size < decode.tp_size` (with `decode.tp_size % prefill.tp_size == 0`), it
  temporarily aligns `prefill["tp_size"] = decode["tp_size"]` during `derive_and_validate`
  and immediately restores the real `prefill["tp_size"]` in a `finally:` block.
"""
from __future__ import annotations

import logging
import os

try:
    from vllm.logger import init_logger as _init_logger

    logger = _init_logger("patch_rsi_pcp_mooncake")
except Exception:
    logger = logging.getLogger("patch_rsi_pcp_mooncake")

_ENABLED = os.environ.get("RSI_ALLOW_ASYM_PD_TP", "0") == "1"
_PATCHED = False


def apply() -> None:
    global _PATCHED
    if _PATCHED or not _ENABLED:
        return
    try:
        import vllm_ascend.ascend_config as _ac_mod
    except Exception as e:
        logger.debug("[patch_rsi_pcp_mooncake] Skipping: %s", e)
        return

    AscendConfig = getattr(_ac_mod, "AscendConfig", None)
    if AscendConfig is None:
        return

    orig_derive = getattr(AscendConfig, "derive_and_validate", None)
    if orig_derive is None or getattr(orig_derive, "_rsi_pcp_mooncake_wrapped", False):
        _PATCHED = True
        return

    def _rsi_derive_and_validate(self, vllm_config, *args, **kwargs):
        kv_cfg = getattr(vllm_config, "kv_transfer_config", None)
        extra = getattr(kv_cfg, "kv_connector_extra_config", None) if kv_cfg is not None else None
        connector = getattr(kv_cfg, "kv_connector", "") if kv_cfg is not None else ""
        prefill_dict = extra.get("prefill") if isinstance(extra, dict) else None
        decode_dict = extra.get("decode") if isinstance(extra, dict) else None

        saved_p_tp = None
        if (
            connector == "MooncakeConnectorV2"
            and isinstance(prefill_dict, dict)
            and isinstance(decode_dict, dict)
            and "tp_size" in prefill_dict
            and "tp_size" in decode_dict
        ):
            p_tp = int(prefill_dict["tp_size"])
            d_tp = int(decode_dict["tp_size"])
            if p_tp > 0 and d_tp > p_tp and (d_tp % p_tp == 0):
                saved_p_tp = prefill_dict["tp_size"]
                prefill_dict["tp_size"] = d_tp
                logger.info(
                    "[patch_rsi_pcp_mooncake] Bypassing legacy v1 pd_tp_ratio assert for "
                    "MooncakeConnectorV2 (P tp=%d, pcp=%s -> D tp=%d)",
                    p_tp,
                    prefill_dict.get("pcp_size", 1),
                    d_tp,
                )
        try:
            return orig_derive(self, vllm_config, *args, **kwargs)
        finally:
            if saved_p_tp is not None and isinstance(prefill_dict, dict):
                prefill_dict["tp_size"] = saved_p_tp

    _rsi_derive_and_validate._rsi_pcp_mooncake_wrapped = True  # type: ignore[attr-defined]
    AscendConfig.derive_and_validate = _rsi_derive_and_validate  # type: ignore[method-assign]
    _PATCHED = True
    logger.info("[patch_rsi_pcp_mooncake] Active (MooncakeConnectorV2 asymmetric P_TP < D_TP enabled)")


apply()
