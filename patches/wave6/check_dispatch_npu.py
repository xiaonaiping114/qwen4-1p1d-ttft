"""Run explicitly inside a prepared Ascend container with one free NPU."""
from pathlib import Path
import torch
import torch_npu

library = Path("/vllm-workspace/vllm-ascend/vllm_ascend/patch/worker/rsi_ascendc_ops/build/librsi_ascendc_ops.so")
torch.ops.load_library(str(library))
dev = torch.device("npu:0")
torch.npu.set_device(dev)

# Reference matching vllm/v1/worker/gpu/input_batch.py EXACTLY
def ref_pre_step(idx_mapping, qsl, num_comp, last_samp, pref_len, req_drafts, cu_logits,
                 init_ids, max_seq, num_toks, num_toks_pad, total_logits, num_new, has_drafts):
    num_reqs = idx_mapping.shape[0]
    out_ids = init_ids.clone()
    out_pos = torch.zeros(num_toks_pad, dtype=torch.int64, device=dev)
    out_seq = torch.zeros(max_seq, dtype=torch.int32, device=dev)
    out_log = torch.empty(total_logits, dtype=torch.int64, device=dev)
    out_eidx = torch.zeros(total_logits, dtype=torch.int64, device=dev)
    out_elp = torch.zeros(total_logits, dtype=torch.int32, device=dev)
    out_pad = torch.zeros(num_toks_pad, dtype=torch.bool, device=dev)
    out_pad[num_toks:] = True
    out_ids[num_toks:num_toks_pad] = 0

    for r in range(num_reqs):
        ri = int(idx_mapping[r].item())
        qs, qe = int(qsl[r].item()), int(qsl[r + 1].item())
        ql = qe - qs
        cs, ce = int(cu_logits[r].item()), int(cu_logits[r + 1].item())
        nl = ce - cs
        nc = int(num_comp[ri].item())
        pl = int(pref_len[ri].item())
        sl = nc + ql
        out_seq[r] = sl
        for k in range(ql):
            out_pos[qs + k] = nc + k
        if has_drafts:
            for k in range(nl):
                out_eidx[cs + k] = ri
                out_elp[cs + k] = k
        ls = qe - nl
        for k in range(nl):
            out_log[cs + k] = ls + k
        if sl > pl:
            first_logit_seq_pos = sl - nl
            if num_new > 0 and nl > 0 and first_logit_seq_pos >= pl:
                out_ids[ls] = int(last_samp[ri, 0].item())
            nd = nl - num_new
            if nd > 0:
                ds = qe - nd
                for d in range(nd):
                    out_ids[ds + d] = int(req_drafts[ri, d].item())
    return out_ids, out_pos, out_seq, out_log, out_eidx, out_elp, out_pad

# Test 1: decode_pre_step_fused_out with REAL int64 dtypes + remote-prefill step-0 case!
for case_name, num_reqs, q_len, mode in [
    ("remote_prefill_step0_c1", 1, 4, "step0"),
    ("normal_decode_c1", 1, 4, "decode"),
    ("mixed_step0_and_decode_c16", 16, 4, "mixed"),
    ("pure_prefill_c1", 1, 4, "prefill"),
    ("no_drafts_c4", 4, 1, "decode"),
]:
    max_reqs, max_toks = 64, 512
    idx_mapping = torch.randperm(max_reqs, dtype=torch.int64, device=dev)[:num_reqs].contiguous()
    qsl = torch.arange(0, (num_reqs + 1) * q_len, q_len, dtype=torch.int32, device=dev)
    cu_logits = qsl.clone()
    num_toks = num_reqs * q_len
    num_toks_pad = max(num_toks, 16)
    total_logits = num_toks
    has_drafts = (q_len > 1)

    pref_len = torch.randint(40, 4200, (max_reqs,), dtype=torch.int32, device=dev)
    num_comp = torch.zeros(max_reqs, dtype=torch.int32, device=dev)
    for r in range(num_reqs):
        ri = int(idx_mapping[r].item())
        pl = int(pref_len[ri].item())
        if mode == "step0" or (mode == "mixed" and r % 2 == 0):
            num_comp[ri] = pl - 1  # remote prefill step 0: first_logit_seq_pos = pl - 1 < pl!
        elif mode == "prefill":
            num_comp[ri] = pl - q_len
        else:
            num_comp[ri] = pl + 17 + r  # steady decode
    last_samp = torch.randint(100, 150000, (max_reqs, 1), dtype=torch.int64, device=dev)
    req_drafts = torch.randint(100, 150000, (max_reqs, 3), dtype=torch.int64, device=dev)
    init_ids = torch.randint(100, 150000, (num_toks_pad,), dtype=torch.int32, device=dev)

    ref = ref_pre_step(idx_mapping, qsl, num_comp, last_samp, pref_len, req_drafts, cu_logits,
                       init_ids, max_reqs, num_toks, num_toks_pad, total_logits, 1, has_drafts)

    out_ids = init_ids.clone()
    out_pos = torch.full((num_toks_pad,), -999, dtype=torch.int64, device=dev)
    out_seq = torch.full((max_reqs,), -999, dtype=torch.int32, device=dev)
    out_log = torch.empty(total_logits, dtype=torch.int64, device=dev)
    out_eidx = torch.zeros(total_logits, dtype=torch.int64, device=dev)
    out_elp = torch.zeros(total_logits, dtype=torch.int32, device=dev)
    out_pad = torch.zeros(num_toks_pad, dtype=torch.bool, device=dev)

    torch.ops.rsi_ascendc.decode_pre_step_fused_out(
        idx_mapping, qsl, num_comp, last_samp, pref_len, req_drafts, cu_logits,
        out_ids, out_pos, out_seq, out_log, out_eidx, out_elp, out_pad,
        num_toks, num_toks_pad, total_logits, 1, has_drafts,
    )
    torch.npu.synchronize()
    names = ["input_ids", "positions", "seq_lens", "logits_indices", "exp_idx", "exp_lp", "is_padding"]
    outs = [out_ids, out_pos, out_seq, out_log, out_eidx, out_elp, out_pad]
    for nm, a, b in zip(names, outs, ref):
        assert torch.equal(a, b), f"MISMATCH {case_name}.{nm}: got={a[:8].tolist()} ref={b[:8].tolist()}"
    print(f"[PASS] decode_pre_step_fused_out ({case_name}): 100% BIT-EXACT (int64 positions/last_samp/drafts)!")

# Test 2 & 3: compute_draft_stats_out & scatter_draft_tokens_out (int64!)
for nr in [1, 16]:
    idx_m = torch.randperm(64, dtype=torch.int64, device=dev)[:nr].contiguous()
    req_dr = torch.randint(10, 150000, (64, 3), dtype=torch.int64, device=dev)
    req_dr[idx_m[0], 2] = -1
    if nr > 1:
        req_dr[idx_m[1], :] = -1
    cu_l = torch.zeros(nr + 1, dtype=torch.int32, device=dev)
    for r in range(nr):
        cu_l[r + 1] = cu_l[r] + (4 if r % 2 == 0 else 2)
    ref_dr = (req_dr[idx_m] != -1).sum(dim=-1)
    ref_ver = torch.minimum(cu_l.diff().to(torch.int64) - 1, ref_dr)
    o_dr = torch.empty(nr, dtype=torch.int64, device=dev)
    o_ver = torch.empty(nr, dtype=torch.int64, device=dev)
    torch.ops.rsi_ascendc.compute_draft_stats_out(req_dr, idx_m, cu_l, o_dr, o_ver, 1)
    torch.npu.synchronize()
    assert torch.equal(o_dr, ref_dr) and torch.equal(o_ver, ref_ver)
    print(f"[PASS] compute_draft_stats_out (reqs={nr}, int64): 100% BIT-EXACT!")

    for nspec in [3, 2, 0]:
        req_ref = req_dr.clone()
        req_out = req_dr.clone()
        src_ref = torch.randint(10, 150000, (nr, 3), dtype=torch.int64, device=dev)
        src_out = src_ref.clone()
        if nspec < 3:
            src_ref[:, nspec:] = -1
        req_ref[idx_m] = src_ref
        torch.ops.rsi_ascendc.scatter_draft_tokens_out(req_out, idx_m, src_out, nspec)
        torch.npu.synchronize()
        assert torch.equal(req_out, req_ref) and torch.equal(src_out, src_ref)
    print(f"[PASS] scatter_draft_tokens_out (reqs={nr}, nspec=3/2/0, int64): 100% BIT-EXACT!")

print("ALL W6 V2 INT64 TESTS PASSED 100% BIT-EXACT!")
