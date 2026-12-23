#include <torch/library.h>
#include "ops.h"

namespace {

at::Tensor qsa_pack_meta(
    const at::Tensor& block_indices,
    const at::Tensor& query_positions,
    const at::Tensor& sequence_lengths,
    const at::Tensor& token_to_req,
    int64_t block_topk,
    int64_t compress_ratio,
    int64_t output_width) {
    return at::empty({block_indices.size(0), output_width}, block_indices.options());
}

at::Tensor hc_combine_meta(
    const at::Tensor& residual,
    const at::Tensor& block_output,
    const at::Tensor& injection,
    int64_t hc_count) {
    return at::empty_like(residual);
}

at::Tensor antiquant_hc_combine_meta(
    const at::Tensor& residual,
    const at::Tensor& q_int8,
    const at::Tensor& scale_fp32,
    const at::Tensor& injection,
    int64_t hc_count) {
    return at::empty_like(residual);
}

at::Tensor pack_int8_scale_meta(
    const at::Tensor& q_int8,
    const at::Tensor& scale_fp32) {
    return at::empty({q_int8.size(0), q_int8.size(1) + 32}, q_int8.options());
}

at::Tensor dequant_packed_int8_scale_meta(
    const at::Tensor& packed_int8,
    int64_t hidden_size) {
    return at::empty({packed_int8.size(0), hidden_size}, packed_int8.options().dtype(at::kBFloat16));
}

at::Tensor dequant_per_row_meta(
    const at::Tensor& q_int8,
    const at::Tensor& scale_fp32) {
    return at::empty_like(q_int8, q_int8.options().dtype(at::kBFloat16));
}

at::Tensor pack_moe_sp_all_meta(
    const at::Tensor& q_int8,
    const at::Tensor& scale_fp32,
    const at::Tensor& topk_weights_fp32,
    const at::Tensor& topk_ids_int32) {
    int64_t k_bytes = topk_weights_fp32.size(1) * 4;
    return at::empty({q_int8.size(0), q_int8.size(1) + 32 + 2 * k_bytes}, q_int8.options());
}

std::tuple<at::Tensor, at::Tensor, at::Tensor, at::Tensor> unpack_moe_sp_all_meta(
    const at::Tensor& packed_int8,
    int64_t hidden_size,
    int64_t topk) {
    int64_t rows = packed_int8.size(0);
    auto q = at::empty({rows, hidden_size}, packed_int8.options().dtype(at::kChar));
    auto s = at::empty({rows}, packed_int8.options().dtype(at::kFloat));
    auto w = at::empty({rows, topk}, packed_int8.options().dtype(at::kFloat));
    auto ids = at::empty({rows, topk}, packed_int8.options().dtype(at::kInt));
    return {q, s, w, ids};
}

at::Tensor pack_moe_meta_meta(
    const at::Tensor& scale_fp32,
    const at::Tensor& topk_weights_fp32,
    const at::Tensor& topk_ids_int32) {
    c10::SymInt k_bytes = topk_weights_fp32.sym_size(1) * 4;
    return at::empty_symint({scale_fp32.sym_size(0), 32 + 2 * k_bytes}, scale_fp32.options().dtype(at::kChar));
}

std::tuple<at::Tensor, at::Tensor, at::Tensor> unpack_moe_meta_meta(
    const at::Tensor& packed_int8,
    int64_t topk) {
    c10::SymInt rows = packed_int8.sym_size(0);
    auto s = at::empty_symint({rows}, packed_int8.options().dtype(at::kFloat));
    auto w = at::empty_symint({rows, topk}, packed_int8.options().dtype(at::kFloat));
    auto ids = at::empty_symint({rows, topk}, packed_int8.options().dtype(at::kInt));
    return {s, w, ids};
}

at::Tensor qsa_gate_sigmoid_mul_meta(
    const at::Tensor& attn_out,
    const at::Tensor& gate) {
    return at::empty_like(attn_out);
}

void ple_conv_prefill_meta(
    const at::Tensor& inputs,
    const at::Tensor& conv_state,
    const at::Tensor& weights_by_tap,
    at::Tensor& residual,
    const at::Tensor& state_indices,
    const at::Tensor& query_start_loc,
    const at::Tensor& has_initial_states,
    int64_t null_state_id,
    int64_t dilation) {}

std::tuple<at::Tensor, at::Tensor> hc_combine_norm_meta(
    const at::Tensor& residual,
    const at::Tensor& block_output,
    const at::Tensor& injection,
    const at::Tensor& gamma_plus_1,
    double eps,
    int64_t hc_count,
    bool has_combine) {
    return {at::empty_like(residual), at::empty_like(residual)};
}

std::tuple<at::Tensor, at::Tensor> hc_down_silu_inject_meta(
    const at::Tensor& down,
    int64_t lowrank,
    int64_t hc_count,
    bool has_inject) {
    c10::SymInt rows = down.sym_size(0);
    return {at::empty_symint({rows, lowrank}, down.options()), at::empty_symint({rows, hc_count}, down.options())};
}

at::Tensor hc_gate_mix_int8_meta(
    const at::Tensor& norm_q, const at::Tensor& norm_scale, const at::Tensor& gate, int64_t hc_count) {
    return at::empty_symint({norm_q.sym_size(0), norm_q.sym_size(1) / hc_count}, gate.options());
}

void p2p_hccs_rs_hc_combine_norm_int8_out_meta(
    const at::Tensor&, const at::Tensor&, const at::Tensor&, const at::Tensor&, const at::Tensor&,
    at::Tensor&, at::Tensor&, at::Tensor&, double, int64_t, bool) {}

void p2p_hccs_hc_gate_mix_ag_from_int8_out_meta(
    const at::Tensor&, const at::Tensor&, const at::Tensor&, at::Tensor&, at::Tensor&, int64_t) {}

at::Tensor hc_gate_mix_meta(
    const at::Tensor& x,
    const at::Tensor& gate,
    int64_t hc_count) {
    return at::empty_symint({x.sym_size(0), x.sym_size(1) / hc_count}, x.options());
}

std::tuple<at::Tensor, at::Tensor, at::Tensor> hc_gate_mix_quant_meta(
    const at::Tensor& x,
    const at::Tensor& gate,
    int64_t hc_count,
    bool write_bf16) {
    int64_t rows = x.size(0);
    int64_t dim = x.size(1) / hc_count;
    auto bf = write_bf16 ? at::empty({rows, dim}, x.options()) : at::empty({0}, x.options());
    auto q = at::empty({rows, dim}, x.options().dtype(at::kChar));
    auto s = at::empty({rows}, x.options().dtype(at::kFloat));
    return {bf, q, s};
}

std::tuple<at::Tensor, at::Tensor> dequant_sum_hc_combine_norm_meta(
    const at::Tensor& residual,
    const at::Tensor& q_recv,
    const at::Tensor& s_recv,
    const at::Tensor& shared,
    const at::Tensor& shared_gate,
    const at::Tensor& injection,
    const at::Tensor& gamma_plus_1,
    double eps,
    int64_t hc_count,
    bool has_shared_gate) {
    return {at::empty_like(residual), at::empty_like(residual)};
}

at::Tensor quant_per_channel_int8_meta(
    const at::Tensor& x,
    const at::Tensor& scale_fp32) {
    return at::empty_like(x, x.options().dtype(at::kChar));
}

at::Tensor dequant_sum_4way_meta(
    const at::Tensor& q_recv,
    const at::Tensor& s_recv) {
    return at::empty_symint({q_recv.sym_size(1), q_recv.sym_size(2)}, q_recv.options().dtype(at::kBFloat16));
}

at::Tensor shared_expert_gate_add_meta(
    const at::Tensor& shared,
    const at::Tensor& gate,
    const at::Tensor& routed) {
    return at::empty_like(shared);
}

std::tuple<at::Tensor, at::Tensor, at::Tensor, at::Tensor> gdn_projection_prepare_meta(
    const at::Tensor& mixed_qkvz,
    const at::Tensor& mixed_ba,
    int64_t qkv_width,
    int64_t num_v_heads,
    int64_t head_v_dim) {
    int64_t rows = mixed_qkvz.size(0);
    return {
        at::empty({rows, qkv_width}, mixed_qkvz.options()),
        at::empty({rows, num_v_heads}, mixed_ba.options()),
        at::empty({rows, num_v_heads}, mixed_ba.options()),
        at::empty({rows, num_v_heads, head_v_dim}, mixed_qkvz.options()),
    };
}

std::tuple<at::Tensor, at::Tensor, at::Tensor> gdn_projection_prepare_inplace_meta(
    const at::Tensor& mixed_qkvz,
    const at::Tensor& mixed_ba,
    at::Tensor& core_attn_out,
    int64_t qkv_width,
    int64_t num_v_heads,
    int64_t head_v_dim) {
    c10::SymInt rows = mixed_qkvz.sym_size(0);
    return {
        at::empty_symint({rows, qkv_width}, mixed_qkvz.options()),
        at::empty_symint({rows, num_v_heads}, mixed_ba.options()),
        at::empty_symint({rows, num_v_heads}, mixed_ba.options()),
    };
}

at::Tensor gdn_gated_rmsnorm_meta(
    const at::Tensor& x,
    const at::Tensor& z,
    const at::Tensor& weight,
    double eps,
    int64_t act_id) {
    return at::empty({x.size(0), x.size(1), x.size(2)}, x.options());
}

at::Tensor moe_mask_weights_meta(
    const at::Tensor& topk_weights,
    const at::Tensor& topk_ids,
    int64_t first_expert,
    int64_t last_expert) {
    return at::empty_like(topk_weights);
}

at::Tensor qsa_rmsnorm_mrope_meta(
    const at::Tensor& x,
    const at::Tensor& weight,
    const at::Tensor& cos_sin,
    const at::Tensor& positions,
    double eps,
    int64_t rope_dim,
    int64_t mrope_h,
    int64_t mrope_w) {
    return at::empty_like(x);
}

void mrope_qk_inplace_meta(
    at::Tensor& q,
    at::Tensor& k,
    const at::Tensor& cos_sin_cache,
    const at::Tensor& positions,
    int64_t head_size,
    int64_t rotary_dim,
    int64_t mrope_t,
    int64_t mrope_h,
    int64_t mrope_w,
    bool is_interleaved) {}

void qsa_compress_norm_mrope_store_meta(
    const at::Tensor& raw_keys,
    const at::Tensor& raw_positions,
    const at::Tensor& state_cache,
    const at::Tensor& rope_cache,
    const at::Tensor& state_table,
    const at::Tensor& token_to_req,
    const at::Tensor& query_start_loc,
    const at::Tensor& logical_positions,
    const at::Tensor& compressed_slots,
    const at::Tensor& norm_weight,
    const at::Tensor& rotary_cache,
    at::Tensor& compressed_cache,
    bool load_rope_positions,
    double norm_eps) {}

std::tuple<at::Tensor, at::Tensor, at::Tensor> vit_qkv_rope_pad128_meta(
    const at::Tensor& qkv,
    const at::Tensor& cos,
    const at::Tensor& sin,
    int64_t num_heads) {
    int64_t seqLen = qkv.size(0);
    auto opts = qkv.options();
    return {
        at::empty({1, seqLen, num_heads, 128}, opts),
        at::empty({1, seqLen, num_heads, 128}, opts),
        at::empty({1, seqLen, num_heads, 128}, opts),
    };
}

at::Tensor vit_unpad128_to_72_meta(const at::Tensor& in_pad) {
    auto outSizes = in_pad.sizes().vec();
    outSizes.back() = 72;
    return at::empty(outSizes, in_pad.options());
}

void store_qsa_rows_i64_meta(at::Tensor&, const at::Tensor&, const at::Tensor&) {}

void store_qsa_rows_bf16_meta(
    at::Tensor& cache,
    const at::Tensor& slots,
    const at::Tensor& rows) {}

at::Tensor p2p_hccs_allgather_bytes_meta(const at::Tensor& src) {
    auto s = src.sym_sizes().vec();
    s[0] = s[0] * 4;
    return at::empty_symint(s, src.options());
}

at::Tensor p2p_hccs_allgather_int8_dequant_meta(const at::Tensor& x_bf16) {
    return at::empty_symint({x_bf16.sym_size(0) * 4, x_bf16.sym_size(1)}, x_bf16.options());
}

at::Tensor p2p_hccs_reducescatter_int8_meta(const at::Tensor& x_full_bf16) {
    return at::empty_symint({x_full_bf16.sym_size(0) / 4, x_full_bf16.sym_size(1)}, x_full_bf16.options());
}

std::tuple<at::Tensor, at::Tensor> p2p_hccs_rs_hc_combine_norm_meta(
    const at::Tensor& x_full_bf16,
    const at::Tensor& residual,
    const at::Tensor& injection,
    const at::Tensor& gamma_plus_1,
    double eps,
    int64_t hc_count) {
    return {at::empty_like(residual), at::empty_like(residual)};
}

std::tuple<at::Tensor, at::Tensor, at::Tensor, at::Tensor> p2p_hccs_moe_preag_meta(
    const at::Tensor& x_bf16,
    const at::Tensor& topk_weights,
    const at::Tensor& topk_ids) {
    c10::SymInt fr = x_bf16.sym_size(0) * 4;
    return {
        at::empty_symint({fr, x_bf16.sym_size(1)}, x_bf16.options().dtype(at::kChar)),
        at::empty_symint({fr}, x_bf16.options().dtype(at::kFloat)),
        at::empty_symint({fr, topk_weights.sym_size(1)}, x_bf16.options().dtype(at::kFloat)),
        at::empty_symint({fr, topk_ids.sym_size(1)}, x_bf16.options().dtype(at::kInt)),
    };
}

std::tuple<at::Tensor, at::Tensor> p2p_hccs_allgather_int8_quant_meta(const at::Tensor& x_bf16) {
    c10::SymInt fr = x_bf16.sym_size(0) * 4;
    return {
        at::empty_symint({fr, x_bf16.sym_size(1)}, x_bf16.options().dtype(at::kChar)),
        at::empty_symint({fr}, x_bf16.options().dtype(at::kFloat)),
    };
}

void p2p_hccs_allgather_int8_quant_out_meta(const at::Tensor&, at::Tensor&, at::Tensor&) {}
void p2p_hccs_reducescatter_int8_out_meta(const at::Tensor&, at::Tensor&) {}
void p2p_hccs_rs_hc_combine_norm_out_meta(
    const at::Tensor&, const at::Tensor&, const at::Tensor&, const at::Tensor&,
    at::Tensor&, at::Tensor&, double, int64_t) {}
void p2p_hccs_moe_preag_out_meta(
    const at::Tensor&, const at::Tensor&, const at::Tensor&,
    at::Tensor&, at::Tensor&, at::Tensor&, at::Tensor&) {}
at::Tensor p2p_hccs_pair_qsp_pre_meta(const at::Tensor& q_live, int64_t blk) {
    c10::SymInt half = (q_live.sym_size(0) + 1) / 2;
    return at::empty_symint({half, q_live.sym_size(1) * 2}, q_live.options());
}
void p2p_hccs_pair_qsp_post_out_meta(const at::Tensor&, at::Tensor&, int64_t) {}
void p2p_hccs_rs_add_hc_combine_norm_out_meta(
    const at::Tensor&, const at::Tensor&, const at::Tensor&, const at::Tensor&, const at::Tensor&,
    at::Tensor&, at::Tensor&, double, int64_t) {}
void p2p_hccs_hc_gate_mix_ag_int8_quant_out_meta(
    const at::Tensor&, const at::Tensor&, at::Tensor&, at::Tensor&, int64_t) {}
std::tuple<at::Tensor, at::Tensor, at::Tensor, at::Tensor, at::Tensor> gdn_bsnd_to_bnsd_5_meta(
    const at::Tensor& q, const at::Tensor& k, const at::Tensor& v, const at::Tensor& g, const at::Tensor& beta) {
    c10::SymInt T = q.sym_size(1);
    c10::SymInt Hk = q.sym_size(2);
    c10::SymInt Hv = v.sym_size(2);
    c10::SymInt D = q.sym_size(3);
    return {
        at::empty_symint({1, Hk, T, D}, q.options()),
        at::empty_symint({1, Hk, T, D}, k.options()),
        at::empty_symint({1, Hv, T, D}, v.options()),
        at::empty_symint({1, Hv, T}, q.options().dtype(at::kFloat)),
        at::empty_symint({1, Hv, T}, q.options()),
    };
}
std::tuple<at::Tensor, at::Tensor, at::Tensor, at::Tensor, at::Tensor> gdn_p2_pack_5_meta(
    const at::Tensor& qn, const at::Tensor& kn, const at::Tensor& ww, const at::Tensor& uu, const at::Tensor& gcs, int64_t t1) {
    c10::SymInt Hk = qn.sym_size(1);
    c10::SymInt T = qn.sym_size(2);
    c10::SymInt D = qn.sym_size(3);
    c10::SymInt Hv = ww.sym_size(1);
    c10::SymInt tOut = T + (T - t1);
    return {
        at::empty_symint({1, Hk, tOut, D}, qn.options()),
        at::empty_symint({1, Hk, tOut, D}, kn.options()),
        at::empty_symint({1, Hv, tOut, D}, ww.options()),
        at::empty_symint({1, Hv, tOut, D}, uu.options()),
        at::empty_symint({1, Hv, tOut}, gcs.options()),
    };
}
at::Tensor gdn_o_bnsd_to_bsnd_meta(const at::Tensor& o3, int64_t total_t) {
    return at::empty_symint({1, total_t, o3.sym_size(1), o3.sym_size(3)}, o3.options());
}
std::tuple<at::Tensor, at::Tensor, at::Tensor, at::Tensor, at::Tensor> gdn_proj_conv_silu_gating_bnsd_meta(
    const at::Tensor& packed_qkvzba,
    const at::Tensor& conv_w,
    const at::Tensor& conv_b,
    const at::Tensor& a_log,
    const at::Tensor& dt_bias,
    const at::Tensor& init_conv,
    int64_t qkvz_cols,
    int64_t hk,
    int64_t hv,
    int64_t d,
    bool has_bias,
    bool has_init) {
    c10::SymInt T = packed_qkvzba.sym_size(0);
    return {
        at::empty_symint({1, hk, T, d}, packed_qkvzba.options()),
        at::empty_symint({1, hk, T, d}, packed_qkvzba.options()),
        at::empty_symint({1, hv, T, d}, packed_qkvzba.options()),
        at::empty_symint({1, hv, T}, packed_qkvzba.options().dtype(at::kFloat)),
        at::empty_symint({1, hv, T}, packed_qkvzba.options()),
    };
}

void gdn_o_bnsd_gated_rmsnorm_quant_out_meta(
    const at::Tensor& ob,
    const at::Tensor& packed_qkvzba,
    const at::Tensor& weight,
    at::Tensor& out_q,
    at::Tensor& out_s,
    int64_t total_t,
    int64_t z_col_off,
    double eps,
    int64_t act_id) {}

void gdn_proj_conv_silu_gating_bnsd_out_meta(
    const at::Tensor& packed_qkvzba,
    const at::Tensor& conv_w,
    const at::Tensor& conv_b,
    const at::Tensor& a_log,
    const at::Tensor& dt_bias,
    const at::Tensor& init_conv,
    at::Tensor& q_out,
    at::Tensor& k_out,
    at::Tensor& v_out,
    at::Tensor& g_out,
    at::Tensor& b_out,
    int64_t qkvz_cols,
    int64_t hk,
    int64_t hv,
    int64_t d,
    bool has_bias,
    bool has_init) {}

void gdn_p2_pack_5_out_meta(
    const at::Tensor& qn,
    const at::Tensor& kn,
    const at::Tensor& ww,
    const at::Tensor& uu,
    const at::Tensor& gcs,
    at::Tensor& q_out,
    at::Tensor& k_out,
    at::Tensor& w_out,
    at::Tensor& u_out,
    at::Tensor& g_out,
    int64_t t1) {}

void p2p_hccs_allgather_i32_as_i16_zigzag_out_meta(
    const at::Tensor& local_compact,
    at::Tensor& out,
    const std::vector<int64_t>& seg1_starts,
    const std::vector<int64_t>& seg1_lens,
    const std::vector<int64_t>& seg2_starts,
    const std::vector<int64_t>& seg2_lens) {}

void p2p_hccs_allgather_i32_as_i16_zigzag_sub_out_meta(
    const at::Tensor& local_compact,
    at::Tensor& compact_sub,
    const std::vector<int64_t>& seg1_starts,
    const std::vector<int64_t>& seg1_lens,
    const std::vector<int64_t>& seg2_starts,
    const std::vector<int64_t>& seg2_lens,
    int64_t blk,
    int64_t total_rows) {}

void gdn_proj_conv_silu_gating_bnsd_dyn_out_meta(
    const at::Tensor& packed_qkvzba,
    const at::Tensor& conv_w,
    const at::Tensor& conv_b,
    const at::Tensor& a_log,
    const at::Tensor& dt_bias,
    const at::Tensor& dyn_meta,
    at::Tensor& conv_state,
    at::Tensor& q_out,
    at::Tensor& k_out,
    at::Tensor& v_out,
    at::Tensor& g_out,
    at::Tensor& b_out,
    int64_t qkvz_cols,
    int64_t hk,
    int64_t hv,
    int64_t d,
    bool has_bias) {}

void gdn_o_bnsd_gated_rmsnorm_quant_dyn_out_meta(
    const at::Tensor& ob,
    const at::Tensor& packed_qkvzba,
    const at::Tensor& weight,
    const at::Tensor& dyn_meta,
    const at::Tensor& final_state,
    at::Tensor& ssm_state,
    at::Tensor& out_q,
    at::Tensor& out_s,
    int64_t z_col_off,
    double eps,
    int64_t act_id) {}

std::tuple<at::Tensor, at::Tensor, at::Tensor> split_qkv_rmsnorm_mrope_gate_out_meta(
    const at::Tensor& qkv,
    const at::Tensor& q_weight,
    const at::Tensor& k_weight,
    const at::Tensor& cos_sin,
    const at::Tensor& positions,
    at::Tensor& gate_output,
    double eps,
    double weight_offset,
    int64_t sec_t,
    int64_t sec_h,
    int64_t sec_w,
    bool is_interleaved) {
    c10::SymInt n = qkv.sym_size(0);
    auto opts = qkv.options();
    return {
        at::empty_symint({n, 1024}, opts),
        at::empty_symint({n, 256}, opts),
        at::empty_symint({n, 256}, opts),
    };
}

void qsa_union_bitmap_out_meta(
    const at::Tensor&, const at::Tensor&, const at::Tensor&,
    at::Tensor&, at::Tensor&, at::Tensor&, bool) {}

std::tuple<at::Tensor, at::Tensor> p2p_hccs_get_zc_attn_views_meta(
    const at::Tensor& ref,
    c10::SymInt full_rows) {
    return {
        at::empty_symint({full_rows, 2048}, ref.options().dtype(at::kChar)),
        at::empty_symint({full_rows}, ref.options().dtype(at::kFloat)),
    };
}

std::tuple<at::Tensor, at::Tensor, at::Tensor, at::Tensor> p2p_hccs_get_zc_moe_views_meta(
    const at::Tensor& ref,
    c10::SymInt full_rows,
    int64_t topk) {
    return {
        at::empty_symint({full_rows, 2048}, ref.options().dtype(at::kChar)),
        at::empty_symint({full_rows}, ref.options().dtype(at::kFloat)),
        at::empty_symint({full_rows, topk}, ref.options().dtype(at::kFloat)),
        at::empty_symint({full_rows, topk}, ref.options().dtype(at::kInt)),
    };
}

void update_gdn_dyn_meta_4g_meta(
    const at::Tensor&, const at::Tensor&, const at::Tensor&, const at::Tensor&,
    const at::Tensor&, const at::Tensor&, const at::Tensor&, const at::Tensor&,
    const at::Tensor&, at::Tensor&, int64_t, int64_t) {}

std::tuple<at::Tensor, at::Tensor> se_swiglu_gate_split_meta(
    const at::Tensor& mg,
    int64_t inter_dim,
    int64_t router_dim,
    int64_t gate_col) {
    c10::SymInt M = mg.sym_size(0);
    auto ga = at::empty_symint({M, c10::SymInt(inter_dim)}, mg.options());
    auto rt = (router_dim > 0) ? at::empty_symint({M, c10::SymInt(router_dim)}, mg.options().dtype(at::kFloat))
                               : at::empty({0}, mg.options().dtype(at::kFloat));
    return {ga, rt};
}

void gdn_o_bnsd_p3_gated_rmsnorm_quant_dyn_out_meta(
    const at::Tensor&, const at::Tensor&, const at::Tensor&,
    const at::Tensor&, const at::Tensor&, const at::Tensor&,
    const at::Tensor&, at::Tensor&, at::Tensor&, at::Tensor&,
    int64_t, int64_t, int64_t, double, int64_t) {}

}  // namespace

static void p2p_hccs_allreduce_small_bf16_out_meta(const at::Tensor&, at::Tensor&, int64_t) {}
static std::tuple<at::Tensor, at::Tensor, at::Tensor> decode_textgr_fused_bf16_meta(
    const at::Tensor& residual,
    const at::Tensor&,
    const at::Tensor&,
    const at::Tensor&,
    const at::Tensor&,
    const at::Tensor&,
    const at::Tensor&,
    double,
    bool has_combine,
    bool has_inject) {
    int64_t rows = residual.size(0);
    at::Tensor comb = has_combine ? at::empty_like(residual) : residual;
    at::Tensor mixed = at::empty({rows, 2048}, residual.options());
    at::Tensor inj = has_inject ? at::empty({rows, 4}, residual.options()) : at::empty({1, 4}, residual.options());
    return {comb, mixed, inj};
}
static at::Tensor p2p_hccs_allreduce_small_bf16_meta(const at::Tensor& x, int64_t) { return at::empty_like(x); }


static void ngram_context_gather_meta(const at::Tensor&, const at::Tensor&, const at::Tensor&, const at::Tensor&, at::Tensor&, int64_t, int64_t, int64_t, bool) {}
static void mask_zero_eq_meta(at::Tensor&, const at::Tensor&, int64_t) {}
static at::Tensor searchsorted_right_clamp_meta(const at::Tensor&, const at::Tensor& t) { return at::empty(t.sizes(), t.options().dtype(at::kLong)); }
static void token_req_mapping_out_meta(const at::Tensor&, at::Tensor&, int64_t, int64_t) {}
static std::tuple<at::Tensor, at::Tensor> gather_draft_sampled_meta(const at::Tensor& i, const at::Tensor& p, const at::Tensor& li, const at::Tensor&, const at::Tensor&, const at::Tensor&) {
    return std::make_tuple(at::empty({li.size(0)}, i.options()), at::empty({li.size(0)}, p.options()));
}
static void prepare_rope_positions_meta(at::Tensor&, const at::Tensor&, const at::Tensor&, const at::Tensor&, const at::Tensor&, const at::Tensor&, const at::Tensor&, int64_t, int64_t) {}
static void decode_pre_step_fused_out_meta(const at::Tensor&, const at::Tensor&, const at::Tensor&, const at::Tensor&, const at::Tensor&, const at::Tensor&, const at::Tensor&, at::Tensor&, at::Tensor&, at::Tensor&, at::Tensor&, at::Tensor&, at::Tensor&, at::Tensor&, int64_t, int64_t, int64_t, int64_t, bool) {}
static void compute_draft_stats_out_meta(const at::Tensor&, const at::Tensor&, const at::Tensor&, at::Tensor&, at::Tensor&, int64_t) {}
static void scatter_draft_tokens_out_meta(at::Tensor&, const at::Tensor&, at::Tensor&, int64_t) {}
static void greedy_argmax_out_meta(const at::Tensor&, at::Tensor&, at::Tensor&, at::Tensor&) {}
static void compute_slot_mappings_out_meta(const at::Tensor&, const at::Tensor&, const at::Tensor&, const at::Tensor&, const at::Tensor&, const at::Tensor&, at::Tensor&, const at::Tensor&, int64_t, int64_t, bool) {}
static void prepare_qsa_lengths_out_meta(const at::Tensor&, const at::Tensor&, at::Tensor&, at::Tensor&, at::Tensor&, int64_t, int64_t, int64_t) {}
static void update_draft_inputs_out_meta(at::Tensor&, at::Tensor&, at::Tensor&, at::Tensor&, at::Tensor&, at::Tensor&, const at::Tensor&, const at::Tensor&, const at::Tensor&, const at::Tensor&, int64_t, int64_t, bool) {}
static void p2p_hccs_allreduce_hc_combine_norm_small_out_meta(const at::Tensor&, const at::Tensor&, const at::Tensor&, const at::Tensor&, at::Tensor&, at::Tensor&, double, int64_t, int64_t) {}
static void p2p_hccs_allreduce_add_hc_combine_norm_small_out_meta(const at::Tensor&, const at::Tensor&, const at::Tensor&, const at::Tensor&, const at::Tensor&, at::Tensor&, at::Tensor&, double, int64_t, int64_t) {}
static void p2p_hccs_pair_qsp_rs_hc_combine_norm_out_meta(const at::Tensor&, const at::Tensor&, const at::Tensor&, const at::Tensor&, at::Tensor&, at::Tensor&, double, int64_t, int64_t, int64_t) {}
static void greedy_finalize_meta(at::Tensor&, at::Tensor&, const at::Tensor&, const at::Tensor&, const at::Tensor&, const at::Tensor&, int64_t) {}


void hc_add_combine_norm_out_meta(
    const at::Tensor&, const at::Tensor&, const at::Tensor&, const at::Tensor&, const at::Tensor&,
    at::Tensor&, at::Tensor&, double, int64_t) {}

void build_qsa_metadata_decode_out_meta(
    const at::Tensor&, const at::Tensor&, const at::Tensor&, const at::Tensor&,
    at::Tensor&, at::Tensor&, at::Tensor&, at::Tensor&, at::Tensor&,
    int64_t, int64_t, int64_t, int64_t, int64_t, int64_t, int64_t, bool) {}

void p2p_hccs_local_argmax_out_meta(
    const at::Tensor&, at::Tensor&, int64_t, int64_t) {}
void greedy_verify_from_argmax_out_meta(
    const at::Tensor&, const at::Tensor&, const at::Tensor&, at::Tensor&, at::Tensor&) {}


void qsa_pack_out_meta(
    const at::Tensor&, const at::Tensor&, const at::Tensor&, const at::Tensor&,
    at::Tensor&, int64_t, int64_t, int64_t) {}

std::tuple<at::Tensor, at::Tensor> moe_mask_weights_prune_meta(
    const at::Tensor& topk_weights, const at::Tensor& topk_ids,
    int64_t, int64_t, double, int64_t, int64_t) {
    return std::make_tuple(at::empty_like(topk_weights), at::empty_like(topk_ids, topk_ids.options().dtype(at::kInt)));
}

TORCH_LIBRARY(rsi_ascendc, m) {
    m.def("qsa_pack(Tensor block_indices, Tensor query_positions, Tensor sequence_lengths, "
          "Tensor token_to_req, int block_topk, int compress_ratio, int output_width) -> Tensor");
    m.def("hc_combine(Tensor residual, Tensor block_output, Tensor injection, int hc_count) -> Tensor");
    m.def("antiquant_hc_combine(Tensor residual, Tensor q_int8, Tensor scale_fp32, "
          "Tensor injection, int hc_count) -> Tensor");
    m.def("pack_int8_scale(Tensor q_int8, Tensor scale_fp32) -> Tensor");
    m.def("dequant_packed_int8_scale(Tensor packed_int8, int hidden_size) -> Tensor");
    m.def("dequant_per_row(Tensor q_int8, Tensor scale_fp32) -> Tensor");
    m.def("pack_moe_sp_all(Tensor q_int8, Tensor scale_fp32, Tensor topk_weights_fp32, Tensor topk_ids_int32) -> Tensor");
    m.def("unpack_moe_sp_all(Tensor packed_int8, int hidden_size, int topk) -> (Tensor, Tensor, Tensor, Tensor)");
    m.def("pack_moe_meta(Tensor scale_fp32, Tensor topk_weights_fp32, Tensor topk_ids_int32) -> Tensor");
    m.def("unpack_moe_meta(Tensor packed_int8, int topk) -> (Tensor, Tensor, Tensor)");
    m.def("qsa_gate_sigmoid_mul(Tensor attn_out, Tensor gate) -> Tensor");
    m.def("ple_conv_prefill(Tensor inputs, Tensor conv_state, Tensor weights_by_tap, "
          "Tensor(a!) residual, Tensor state_indices, Tensor query_start_loc, "
          "Tensor has_initial_states, int null_state_id, int dilation) -> ()");
    m.def("hc_combine_norm(Tensor residual, Tensor block_output, Tensor injection, "
          "Tensor gamma_plus_1, float eps, int hc_count, bool has_combine) -> (Tensor, Tensor)");
    m.def("hc_down_silu_inject(Tensor down, int lowrank, int hc_count, bool has_inject) -> (Tensor, Tensor)");
    m.def("hc_gate_mix_int8(Tensor norm_q, Tensor norm_scale, Tensor gate, int hc_count) -> Tensor");
    m.def("p2p_hccs_rs_hc_combine_norm_int8_out(Tensor x_full_bf16, Tensor shared_add_bf16, Tensor residual, Tensor injection, Tensor gamma_plus_1, Tensor(a!) comb_out, Tensor(b!) norm_q_out, Tensor(c!) norm_scale_out, float eps, int hc_count, bool has_shared_add) -> ()");
    m.def("p2p_hccs_hc_gate_mix_ag_from_int8_out(Tensor norm_q, Tensor norm_scale, Tensor gate_bf16, Tensor(a!) out_q, Tensor(b!) out_scale, int hc_count) -> ()");
    m.def("hc_gate_mix(Tensor x, Tensor gate, int hc_count) -> Tensor");
    m.def("hc_gate_mix_quant(Tensor x, Tensor gate, int hc_count, bool write_bf16) -> (Tensor, Tensor, Tensor)");
    m.def("dequant_sum_hc_combine_norm(Tensor residual, Tensor q_recv, Tensor s_recv, "
          "Tensor shared, Tensor shared_gate, Tensor injection, Tensor gamma_plus_1, "
          "float eps, int hc_count, bool has_shared_gate) -> (Tensor, Tensor)");
    m.def("quant_per_channel_int8(Tensor x, Tensor scale_fp32) -> Tensor");
    m.def("dequant_sum_4way(Tensor q_recv, Tensor s_recv) -> Tensor");
    m.def("shared_expert_gate_add(Tensor shared, Tensor gate, Tensor routed) -> Tensor");
    m.def("gdn_projection_prepare(Tensor mixed_qkvz, Tensor mixed_ba, int qkv_width, int num_v_heads, int head_v_dim) -> (Tensor, Tensor, Tensor, Tensor)");
    m.def("gdn_projection_prepare_inplace(Tensor mixed_qkvz, Tensor mixed_ba, Tensor(a!) core_attn_out, int qkv_width, int num_v_heads, int head_v_dim) -> (Tensor, Tensor, Tensor)");
    m.def("gdn_gated_rmsnorm(Tensor x, Tensor z, Tensor weight, float eps, int act_id) -> Tensor");
    m.def("moe_mask_weights(Tensor topk_weights, Tensor topk_ids, int first_expert, int last_expert) -> Tensor");
    m.def("qsa_rmsnorm_mrope(Tensor x, Tensor weight, Tensor cos_sin, Tensor positions, float eps, int rope_dim, int mrope_h, int mrope_w) -> Tensor");
    m.def("mrope_qk_inplace(Tensor(a!) q, Tensor(b!) k, Tensor cos_sin_cache, Tensor positions, int head_size, int rotary_dim, int mrope_t, int mrope_h, int mrope_w, bool is_interleaved) -> ()");
    m.def("qsa_compress_norm_mrope_store(Tensor raw_keys, Tensor raw_positions, Tensor state_cache, Tensor rope_cache, Tensor state_table, Tensor token_to_req, Tensor query_start_loc, Tensor logical_positions, Tensor compressed_slots, Tensor norm_weight, Tensor rotary_cache, Tensor(a!) compressed_cache, bool load_rope_positions, float norm_eps) -> ()");
    m.def("vit_qkv_rope_pad128(Tensor qkv, Tensor cos, Tensor sin, int num_heads) -> (Tensor, Tensor, Tensor)");
    m.def("vit_unpad128_to_72(Tensor in_pad) -> Tensor");
    m.def("store_qsa_rows_i64(Tensor(a!) cache, Tensor slot_mapping, Tensor rows) -> ()");
    m.def("store_qsa_rows_bf16(Tensor(a!) cache, Tensor slots, Tensor rows) -> ()");
    m.def("p2p_hccs_init_local(int slot_bytes) -> str", &rsi_ascendc::p2p_hccs_init_local_torch);
    m.def("p2p_hccs_import_peers(str[] peer_keys, int my_rank) -> bool", &rsi_ascendc::p2p_hccs_import_peers_torch);
    m.def("p2p_hccs_allgather_bytes(Tensor src) -> Tensor");
    m.def("p2p_hccs_allgather_int8_dequant(Tensor x_bf16) -> Tensor");
    m.def("p2p_hccs_reducescatter_int8(Tensor x_full_bf16) -> Tensor");
    m.def("p2p_hccs_rs_hc_combine_norm(Tensor x_full_bf16, Tensor residual, Tensor injection, Tensor gamma_plus_1, float eps, int hc_count) -> (Tensor, Tensor)");
    m.def("p2p_hccs_moe_preag(Tensor x_bf16, Tensor topk_weights, Tensor topk_ids) -> (Tensor, Tensor, Tensor, Tensor)");
    m.def("p2p_hccs_allgather_int8_quant(Tensor x_bf16) -> (Tensor, Tensor)");
    m.def("p2p_hccs_allgather_int8_quant_out(Tensor x_bf16, Tensor(a!) out_q, Tensor(b!) out_scale) -> ()");
    m.def("p2p_hccs_reducescatter_int8_out(Tensor x_full_bf16, Tensor(a!) out_bf16) -> ()");
    m.def("p2p_hccs_rs_hc_combine_norm_out(Tensor x_full_bf16, Tensor residual, Tensor injection, Tensor gamma_plus_1, Tensor(a!) comb_out, Tensor(b!) norm_out, float eps, int hc_count) -> ()");
    m.def("p2p_hccs_moe_preag_out(Tensor x_bf16, Tensor topk_weights, Tensor topk_ids, Tensor(a!) out_q, Tensor(b!) out_scale, Tensor(c!) out_w, Tensor(d!) out_id) -> ()");
    m.def("p2p_hccs_pair_qsp_pre(Tensor q_live, int blk) -> Tensor");
    m.def("p2p_hccs_pair_qsp_post_out(Tensor out_local, Tensor(a!) out_global, int blk) -> ()");
    m.def("p2p_hccs_rs_add_hc_combine_norm_out(Tensor x_full_bf16, Tensor shared_add_bf16, Tensor residual, Tensor injection, Tensor gamma_plus_1, Tensor(a!) comb_out, Tensor(b!) norm_out, float eps, int hc_count) -> ()");
    m.def("p2p_hccs_hc_gate_mix_ag_int8_quant_out(Tensor norm_bf16, Tensor gate_bf16, Tensor(a!) out_q, Tensor(b!) out_scale, int hc_count) -> ()");
    m.def("gdn_bsnd_to_bnsd_5(Tensor q, Tensor k, Tensor v, Tensor g, Tensor beta) -> (Tensor, Tensor, Tensor, Tensor, Tensor)");
    m.def("gdn_p2_pack_5(Tensor qn, Tensor kn, Tensor ww, Tensor uu, Tensor gcs, int t1) -> (Tensor, Tensor, Tensor, Tensor, Tensor)");
    m.def("gdn_o_bnsd_to_bsnd(Tensor o3, int total_t) -> Tensor");
    m.def("gdn_proj_conv_silu_gating_bnsd(Tensor packed_qkvzba, Tensor conv_w, Tensor conv_b, Tensor a_log, Tensor dt_bias, Tensor init_conv, int qkvz_cols, int hk, int hv, int d, bool has_bias, bool has_init) -> (Tensor, Tensor, Tensor, Tensor, Tensor)");
    m.def("gdn_o_bnsd_gated_rmsnorm_quant_out(Tensor ob, Tensor packed_qkvzba, Tensor weight, Tensor(a!) out_q, Tensor(b!) out_s, int total_t, int z_col_off, float eps, int act_id) -> ()");
    m.def("gdn_proj_conv_silu_gating_bnsd_out(Tensor packed_qkvzba, Tensor conv_w, Tensor conv_b, Tensor a_log, Tensor dt_bias, Tensor init_conv, Tensor(a!) q_out, Tensor(b!) k_out, Tensor(c!) v_out, Tensor(d!) g_out, Tensor(e!) b_out, int qkvz_cols, int hk, int hv, int d, bool has_bias, bool has_init) -> ()");
    m.def("gdn_p2_pack_5_out(Tensor qn, Tensor kn, Tensor ww, Tensor uu, Tensor gcs, Tensor(a!) q_out, Tensor(b!) k_out, Tensor(c!) w_out, Tensor(d!) u_out, Tensor(e!) g_out, int t1) -> ()");
    m.def("p2p_hccs_allgather_i32_as_i16_zigzag_out(Tensor local_compact, Tensor(a!) out, int[] seg1_starts, int[] seg1_lens, int[] seg2_starts, int[] seg2_lens) -> ()");
    m.def("p2p_hccs_allgather_i32_as_i16_zigzag_sub_out(Tensor local_compact, Tensor(a!) compact_sub, int[] seg1_starts, int[] seg1_lens, int[] seg2_starts, int[] seg2_lens, int blk, int total_rows) -> ()");
    m.def("gdn_proj_conv_silu_gating_bnsd_dyn_out(Tensor packed_qkvzba, Tensor conv_w, Tensor conv_b, Tensor a_log, Tensor dt_bias, Tensor dyn_meta, Tensor(f!) conv_state, Tensor(a!) q_out, Tensor(b!) k_out, Tensor(c!) v_out, Tensor(d!) g_out, Tensor(e!) b_out, int qkvz_cols, int hk, int hv, int d, bool has_bias) -> ()");
    m.def("gdn_o_bnsd_gated_rmsnorm_quant_dyn_out(Tensor ob, Tensor packed_qkvzba, Tensor weight, Tensor dyn_meta, Tensor final_state, Tensor(c!) ssm_state, Tensor(a!) out_q, Tensor(b!) out_s, int z_col_off, float eps, int act_id) -> ()");
    m.def("split_qkv_rmsnorm_mrope_gate_out(Tensor qkv, Tensor q_weight, Tensor k_weight, Tensor cos_sin, Tensor positions, Tensor(a!) gate_output, float eps, float weight_offset, int sec_t, int sec_h, int sec_w, bool is_interleaved) -> (Tensor, Tensor, Tensor)");
    m.def("qsa_union_bitmap_out(Tensor compact_indices, Tensor visible_lengths, Tensor group_row_map, Tensor(a!) union_idx_out, Tensor(b!) union_count_out, Tensor(c!) exact_mask_out, bool fill_tail) -> ()");
    m.def("p2p_hccs_get_zc_attn_views(Tensor ref, SymInt full_rows) -> (Tensor, Tensor)");
    m.def("p2p_hccs_get_zc_moe_views(Tensor ref, SymInt full_rows, int topk) -> (Tensor, Tensor, Tensor, Tensor)");
    m.def("update_gdn_dyn_meta_4g(Tensor c0, Tensor c1, Tensor c2, Tensor c3, Tensor p0, Tensor p1, Tensor p2, Tensor p3, Tensor slot_grp_map, Tensor(a!) dyn_meta_tbl, int act_t, int n_slots) -> ()");
    m.def("se_swiglu_gate_split(Tensor mg, int inter_dim, int router_dim, int gate_col) -> (Tensor, Tensor)");
    m.def("p2p_hccs_allreduce_small_bf16(Tensor x_bf16, int block_dim=0) -> Tensor");
    m.def("p2p_hccs_allreduce_small_bf16_out(Tensor x_bf16, Tensor(a!) out_bf16, int block_dim=0) -> ()");
    m.def("ngram_context_gather(Tensor all_token_ids, Tensor idx_mapping, Tensor context_end, Tensor offsets, Tensor(a!) out_context, int num_reqs, int num_reqs_padded, int eos_token_id, bool end_by_req) -> ()");
    m.def("mask_zero_eq(Tensor(a!) offsets, Tensor state_indices, int null_val) -> ()");
    m.def("searchsorted_right_clamp(Tensor bounds, Tensor token_ids) -> Tensor");
    m.def("token_req_mapping_out(Tensor query_start_loc, Tensor(a!) out, int num_mapped, int num_tokens) -> ()");
    m.def("gather_draft_sampled(Tensor input_ids, Tensor positions, Tensor logits_indices, Tensor expanded_idx_mapping, Tensor expanded_local_pos, Tensor prefill_len) -> (Tensor, Tensor)");
    m.def("prepare_rope_positions(Tensor(a!) positions, Tensor prefill_positions, Tensor prefill_delta, Tensor idx_mapping, Tensor query_start_loc, Tensor prefill_lens, Tensor input_positions, int num_dims, int max_len) -> ()");
    m.def("decode_pre_step_fused_out(Tensor idx_mapping, Tensor query_start_loc, Tensor num_computed_tokens, Tensor last_sampled_tokens, Tensor prefill_len, Tensor req_draft_tokens, Tensor cu_num_logits, Tensor(a!) out_input_ids, Tensor(b!) out_positions, Tensor(c!) out_seq_lens, Tensor(d!) out_logits_indices, Tensor(e!) out_exp_idx_mapping, Tensor(f!) out_exp_local_pos, Tensor(g!) out_is_padding, int num_tokens, int num_tokens_padded, int total_num_logits, int num_new_sampled, bool has_drafts) -> ()");
    m.def("compute_draft_stats_out(Tensor req_draft_tokens, Tensor idx_mapping, Tensor cu_num_logits, Tensor(a!) out_drafted, Tensor(b!) out_verified, int num_bonus) -> ()");
    m.def("scatter_draft_tokens_out(Tensor(a!) req_draft_tokens, Tensor idx_mapping, Tensor(b!) draft_tokens, int num_spec) -> ()");
    m.def("greedy_argmax_out(Tensor logits, Tensor(a!) pv, Tensor(b!) pi, Tensor(c!) out) -> ()");
    m.def("compute_slot_mappings_out(Tensor idx_mapping, Tensor query_start_loc, Tensor pos, Tensor bt_ptrs, Tensor bt_strides, Tensor block_sizes, Tensor(a!) slot_mappings, Tensor enabled, int max_num_tokens, int pad_id, bool has_enabled) -> ()");
    m.def("prepare_qsa_lengths_out(Tensor lengths, Tensor query_start_loc, Tensor(a!) compressed_lengths, Tensor(b!) residual_lengths, Tensor(c!) cu_seqlens_q, int requests, int rows, int compress_ratio) -> ()");
    m.def("update_draft_inputs_out(Tensor(a!) output_draft_tokens, Tensor(b!) next_input_hidden_states, Tensor(c!) input_ids, Tensor(d!) positions, Tensor(e!) sample_src_positions, Tensor(f!) seq_lens, Tensor draft_tokens, Tensor current_draft_step, Tensor hidden_states, Tensor max_model_len, int num_reqs, int num_speculative_steps, bool advance_draft_positions) -> ()");
    m.def("p2p_hccs_allreduce_hc_combine_norm_small_out(Tensor blk_local, Tensor residual, Tensor injection, Tensor gamma_plus_1, Tensor(a!) comb_out, Tensor(b!) norm_out, float eps, int hc_count, int block_dim) -> ()");
    m.def("p2p_hccs_allreduce_add_hc_combine_norm_small_out(Tensor blk_local, Tensor shared_local, Tensor residual, Tensor injection, Tensor gamma_plus_1, Tensor(a!) comb_out, Tensor(b!) norm_out, float eps, int hc_count, int block_dim) -> ()");
    m.def("p2p_hccs_pair_qsp_rs_hc_combine_norm_out(Tensor owned_o_bf16, Tensor residual, Tensor injection, Tensor gamma_plus_1, Tensor(a!) comb_out, Tensor(b!) norm_out, float eps, int hc_count, int total_rows, int blk) -> ()");
    m.def("greedy_finalize(Tensor(a!) sampled, Tensor(b!) num_sampled, Tensor local_argmax, Tensor local_max, Tensor rejected_step, Tensor cu_num_logits, int num_blocks) -> ()");
    m.def("decode_textgr_fused_bf16(Tensor residual, Tensor block_output, Tensor prev_injection, Tensor gamma_plus_1, Tensor w_down, Tensor w_up_packed, Tensor workspace, float eps, bool has_combine, bool has_inject) -> (Tensor, Tensor, Tensor)");
    m.def("gdn_o_bnsd_p3_gated_rmsnorm_quant_dyn_out(Tensor ob, Tensor corr1, Tensor corr2, Tensor packed_qkvzba, Tensor weight, Tensor dyn_meta, Tensor final_state, Tensor(c!) ssm_state, Tensor(a!) out_q, Tensor(b!) out_s, int t1, int t2, int z_col_off, float eps, int act_id) -> ()");
    m.def("hc_add_combine_norm_out(Tensor residual, Tensor routed, Tensor shared, Tensor injection, Tensor gamma_plus_1, Tensor(a!) comb_out, Tensor(b!) norm_out, float eps, int hc_count) -> ()");
    m.def("build_qsa_metadata_decode_out(Tensor query_start_loc, Tensor seq_lens, Tensor common_slot_mapping, Tensor block_table, Tensor(a!) token_to_req, Tensor(b!) logical_positions, Tensor(c!) visible_blocks, Tensor(d!) slot_mapping, Tensor(e!) k_work_metadata, int num_reqs, int num_mapped_tokens, int num_tokens, int max_num_work, int storage_block_size, int compress_ratio, int circular_buffer_size, bool build_k_work) -> ()");
    m.def("p2p_hccs_local_argmax_out(Tensor logits, Tensor(a!) out, int vocab_start, int valid_local_vocab) -> ()");
    m.def("qsa_pack_out(Tensor block_indices, Tensor query_positions, Tensor sequence_lengths, Tensor token_to_req, Tensor(a!) out, int block_topk, int compress_ratio, int output_width) -> ()");
    m.def("moe_mask_weights_prune(Tensor topk_weights, Tensor topk_ids, int first_expert, int last_expert, float prune_ratio, int min_k, int drop_expert_id) -> (Tensor, Tensor)");
    m.def("greedy_verify_from_argmax_out(Tensor target_argmax, Tensor draft_sampled, Tensor cu_num_logits, Tensor(a!) sampled, Tensor(b!) num_sampled) -> ()");
}

TORCH_LIBRARY_IMPL(rsi_ascendc, PrivateUse1, m) {
    m.impl("qsa_pack", TORCH_FN(rsi_ascendc::qsa_pack_torch));
    m.impl("hc_combine", TORCH_FN(rsi_ascendc::hc_combine_torch));
    m.impl("antiquant_hc_combine", TORCH_FN(rsi_ascendc::antiquant_hc_combine_torch));
    m.impl("pack_int8_scale", TORCH_FN(rsi_ascendc::pack_int8_scale_torch));
    m.impl("dequant_packed_int8_scale", TORCH_FN(rsi_ascendc::dequant_packed_int8_scale_torch));
    m.impl("dequant_per_row", TORCH_FN(rsi_ascendc::dequant_per_row_torch));
    m.impl("pack_moe_sp_all", TORCH_FN(rsi_ascendc::pack_moe_sp_all_torch));
    m.impl("unpack_moe_sp_all", TORCH_FN(rsi_ascendc::unpack_moe_sp_all_torch));
    m.impl("pack_moe_meta", TORCH_FN(rsi_ascendc::pack_moe_meta_torch));
    m.impl("unpack_moe_meta", TORCH_FN(rsi_ascendc::unpack_moe_meta_torch));
    m.impl("qsa_gate_sigmoid_mul", TORCH_FN(rsi_ascendc::qsa_gate_sigmoid_mul_torch));
    m.impl("ple_conv_prefill", TORCH_FN(rsi_ascendc::ple_conv_prefill_torch));
    m.impl("hc_combine_norm", TORCH_FN(rsi_ascendc::hc_combine_norm_torch));
    m.impl("hc_down_silu_inject", TORCH_FN(rsi_ascendc::hc_down_silu_inject_torch));
    m.impl("hc_gate_mix_int8", TORCH_FN(rsi_ascendc::hc_gate_mix_int8_torch));
    m.impl("p2p_hccs_rs_hc_combine_norm_int8_out", TORCH_FN(rsi_ascendc::p2p_hccs_rs_hc_combine_norm_int8_out_torch));
    m.impl("p2p_hccs_hc_gate_mix_ag_from_int8_out", TORCH_FN(rsi_ascendc::p2p_hccs_hc_gate_mix_ag_from_int8_out_torch));
    m.impl("hc_gate_mix", TORCH_FN(rsi_ascendc::hc_gate_mix_torch));
    m.impl("hc_gate_mix_quant", TORCH_FN(rsi_ascendc::hc_gate_mix_quant_torch));
    m.impl("dequant_sum_hc_combine_norm", TORCH_FN(rsi_ascendc::dequant_sum_hc_combine_norm_torch));
    m.impl("quant_per_channel_int8", TORCH_FN(rsi_ascendc::quant_per_channel_int8_torch));
    m.impl("dequant_sum_4way", TORCH_FN(rsi_ascendc::dequant_sum_4way_torch));
    m.impl("shared_expert_gate_add", TORCH_FN(rsi_ascendc::shared_expert_gate_add_torch));
    m.impl("gdn_projection_prepare", TORCH_FN(rsi_ascendc::gdn_projection_prepare_torch));
    m.impl("gdn_projection_prepare_inplace", TORCH_FN(rsi_ascendc::gdn_projection_prepare_inplace_torch));
    m.impl("gdn_gated_rmsnorm", TORCH_FN(rsi_ascendc::gdn_gated_rmsnorm_torch));
    m.impl("moe_mask_weights", TORCH_FN(rsi_ascendc::moe_mask_weights_torch));
    m.impl("qsa_rmsnorm_mrope", TORCH_FN(rsi_ascendc::qsa_rmsnorm_mrope_torch));
    m.impl("mrope_qk_inplace", TORCH_FN(rsi_ascendc::mrope_qk_inplace_torch));
    m.impl("qsa_compress_norm_mrope_store", TORCH_FN(rsi_ascendc::qsa_compress_norm_mrope_store_torch));
    m.impl("vit_qkv_rope_pad128", TORCH_FN(rsi_ascendc::vit_qkv_rope_pad128_torch));
    m.impl("vit_unpad128_to_72", TORCH_FN(rsi_ascendc::vit_unpad128_to_72_torch));
    m.impl("store_qsa_rows_i64", TORCH_FN(rsi_ascendc::store_qsa_rows_i64_torch));
    m.impl("store_qsa_rows_bf16", TORCH_FN(rsi_ascendc::store_qsa_rows_bf16_torch));
    m.impl("p2p_hccs_allgather_bytes", TORCH_FN(rsi_ascendc::p2p_hccs_allgather_bytes_torch));
    m.impl("p2p_hccs_allgather_int8_dequant", TORCH_FN(rsi_ascendc::p2p_hccs_allgather_int8_dequant_torch));
    m.impl("p2p_hccs_reducescatter_int8", TORCH_FN(rsi_ascendc::p2p_hccs_reducescatter_int8_torch));
    m.impl("p2p_hccs_rs_hc_combine_norm", TORCH_FN(rsi_ascendc::p2p_hccs_rs_hc_combine_norm_torch));
    m.impl("p2p_hccs_moe_preag", TORCH_FN(rsi_ascendc::p2p_hccs_moe_preag_torch));
    m.impl("p2p_hccs_allgather_int8_quant", TORCH_FN(rsi_ascendc::p2p_hccs_allgather_int8_quant_torch));
    m.impl("p2p_hccs_allgather_int8_quant_out", TORCH_FN(rsi_ascendc::p2p_hccs_allgather_int8_quant_out_torch));
    m.impl("p2p_hccs_reducescatter_int8_out", TORCH_FN(rsi_ascendc::p2p_hccs_reducescatter_int8_out_torch));
    m.impl("p2p_hccs_rs_hc_combine_norm_out", TORCH_FN(rsi_ascendc::p2p_hccs_rs_hc_combine_norm_out_torch));
    m.impl("p2p_hccs_moe_preag_out", TORCH_FN(rsi_ascendc::p2p_hccs_moe_preag_out_torch));
    m.impl("p2p_hccs_pair_qsp_pre", TORCH_FN(rsi_ascendc::p2p_hccs_pair_qsp_pre_torch));
    m.impl("p2p_hccs_pair_qsp_post_out", TORCH_FN(rsi_ascendc::p2p_hccs_pair_qsp_post_out_torch));
    m.impl("p2p_hccs_rs_add_hc_combine_norm_out", TORCH_FN(rsi_ascendc::p2p_hccs_rs_add_hc_combine_norm_out_torch));
    m.impl("p2p_hccs_hc_gate_mix_ag_int8_quant_out", TORCH_FN(rsi_ascendc::p2p_hccs_hc_gate_mix_ag_int8_quant_out_torch));
    m.impl("gdn_bsnd_to_bnsd_5", TORCH_FN(rsi_ascendc::gdn_bsnd_to_bnsd_5_torch));
    m.impl("gdn_p2_pack_5", TORCH_FN(rsi_ascendc::gdn_p2_pack_5_torch));
    m.impl("gdn_o_bnsd_to_bsnd", TORCH_FN(rsi_ascendc::gdn_o_bnsd_to_bsnd_torch));
    m.impl("gdn_proj_conv_silu_gating_bnsd", TORCH_FN(rsi_ascendc::gdn_proj_conv_silu_gating_bnsd_torch));
    m.impl("gdn_o_bnsd_gated_rmsnorm_quant_out", TORCH_FN(rsi_ascendc::gdn_o_bnsd_gated_rmsnorm_quant_out_torch));
    m.impl("gdn_proj_conv_silu_gating_bnsd_out", TORCH_FN(rsi_ascendc::gdn_proj_conv_silu_gating_bnsd_out_torch));
    m.impl("gdn_p2_pack_5_out", TORCH_FN(rsi_ascendc::gdn_p2_pack_5_out_torch));
    m.impl("p2p_hccs_allgather_i32_as_i16_zigzag_out", TORCH_FN(rsi_ascendc::p2p_hccs_allgather_i32_as_i16_zigzag_out_torch));
    m.impl("p2p_hccs_allgather_i32_as_i16_zigzag_sub_out", TORCH_FN(rsi_ascendc::p2p_hccs_allgather_i32_as_i16_zigzag_sub_out_torch));
    m.impl("gdn_proj_conv_silu_gating_bnsd_dyn_out", TORCH_FN(rsi_ascendc::gdn_proj_conv_silu_gating_bnsd_dyn_out_torch));
    m.impl("gdn_o_bnsd_gated_rmsnorm_quant_dyn_out", TORCH_FN(rsi_ascendc::gdn_o_bnsd_gated_rmsnorm_quant_dyn_out_torch));
    m.impl("split_qkv_rmsnorm_mrope_gate_out", TORCH_FN(rsi_ascendc::split_qkv_rmsnorm_mrope_gate_out_torch));
    m.impl("qsa_union_bitmap_out", TORCH_FN(rsi_ascendc::qsa_union_bitmap_out_torch));
    m.impl("p2p_hccs_get_zc_attn_views", TORCH_FN(rsi_ascendc::p2p_hccs_get_zc_attn_views_torch));
    m.impl("p2p_hccs_get_zc_moe_views", TORCH_FN(rsi_ascendc::p2p_hccs_get_zc_moe_views_torch));
    m.impl("update_gdn_dyn_meta_4g", TORCH_FN(rsi_ascendc::update_gdn_dyn_meta_4g_torch));
    m.impl("se_swiglu_gate_split", TORCH_FN(rsi_ascendc::se_swiglu_gate_split_torch));
    m.impl("p2p_hccs_allreduce_small_bf16", TORCH_FN(rsi_ascendc::p2p_hccs_allreduce_small_bf16_torch));
    m.impl("p2p_hccs_allreduce_small_bf16_out", TORCH_FN(rsi_ascendc::p2p_hccs_allreduce_small_bf16_out_torch));
    m.impl("ngram_context_gather", TORCH_FN(rsi_ascendc::ngram_context_gather_torch));
    m.impl("mask_zero_eq", TORCH_FN(rsi_ascendc::mask_zero_eq_torch));
    m.impl("searchsorted_right_clamp", TORCH_FN(rsi_ascendc::searchsorted_right_clamp_torch));
    m.impl("token_req_mapping_out", TORCH_FN(rsi_ascendc::token_req_mapping_out_torch));
    m.impl("gather_draft_sampled", TORCH_FN(rsi_ascendc::gather_draft_sampled_torch));
    m.impl("prepare_rope_positions", TORCH_FN(rsi_ascendc::prepare_rope_positions_torch));
    m.impl("decode_pre_step_fused_out", TORCH_FN(rsi_ascendc::decode_pre_step_fused_out_torch));
    m.impl("compute_draft_stats_out", TORCH_FN(rsi_ascendc::compute_draft_stats_out_torch));
    m.impl("scatter_draft_tokens_out", TORCH_FN(rsi_ascendc::scatter_draft_tokens_out_torch));
    m.impl("greedy_argmax_out", TORCH_FN(rsi_ascendc::greedy_argmax_out_torch));
    m.impl("compute_slot_mappings_out", TORCH_FN(rsi_ascendc::compute_slot_mappings_out_torch));
    m.impl("prepare_qsa_lengths_out", TORCH_FN(rsi_ascendc::prepare_qsa_lengths_out_torch));
    m.impl("update_draft_inputs_out", TORCH_FN(rsi_ascendc::update_draft_inputs_out_torch));
    m.impl("p2p_hccs_allreduce_hc_combine_norm_small_out", TORCH_FN(rsi_ascendc::p2p_hccs_allreduce_hc_combine_norm_small_out_torch));
    m.impl("p2p_hccs_allreduce_add_hc_combine_norm_small_out", TORCH_FN(rsi_ascendc::p2p_hccs_allreduce_add_hc_combine_norm_small_out_torch));
    m.impl("p2p_hccs_pair_qsp_rs_hc_combine_norm_out", TORCH_FN(rsi_ascendc::p2p_hccs_pair_qsp_rs_hc_combine_norm_out_torch));
    m.impl("greedy_finalize", TORCH_FN(rsi_ascendc::greedy_finalize_torch));
    m.impl("decode_textgr_fused_bf16", TORCH_FN(rsi_ascendc::decode_textgr_fused_bf16_torch));
    m.impl("gdn_o_bnsd_p3_gated_rmsnorm_quant_dyn_out", TORCH_FN(rsi_ascendc::gdn_o_bnsd_p3_gated_rmsnorm_quant_dyn_out_torch));
    m.impl("hc_add_combine_norm_out", TORCH_FN(rsi_ascendc::hc_add_combine_norm_out_torch));
    m.impl("build_qsa_metadata_decode_out", TORCH_FN(rsi_ascendc::build_qsa_metadata_decode_out_torch));
    m.impl("p2p_hccs_local_argmax_out", TORCH_FN(rsi_ascendc::p2p_hccs_local_argmax_out_torch));
    m.impl("qsa_pack_out", TORCH_FN(rsi_ascendc::qsa_pack_out_torch));
    m.impl("moe_mask_weights_prune", TORCH_FN(rsi_ascendc::moe_mask_weights_prune_torch));
    m.impl("greedy_verify_from_argmax_out", TORCH_FN(rsi_ascendc::greedy_verify_from_argmax_out_torch));
}

TORCH_LIBRARY_IMPL(rsi_ascendc, Meta, m) {
    m.impl("qsa_pack", &qsa_pack_meta);
    m.impl("hc_combine", &hc_combine_meta);
    m.impl("antiquant_hc_combine", &antiquant_hc_combine_meta);
    m.impl("pack_int8_scale", &pack_int8_scale_meta);
    m.impl("dequant_packed_int8_scale", &dequant_packed_int8_scale_meta);
    m.impl("dequant_per_row", &dequant_per_row_meta);
    m.impl("pack_moe_sp_all", &pack_moe_sp_all_meta);
    m.impl("unpack_moe_sp_all", &unpack_moe_sp_all_meta);
    m.impl("pack_moe_meta", &pack_moe_meta_meta);
    m.impl("unpack_moe_meta", &unpack_moe_meta_meta);
    m.impl("qsa_gate_sigmoid_mul", &qsa_gate_sigmoid_mul_meta);
    m.impl("ple_conv_prefill", &ple_conv_prefill_meta);
    m.impl("hc_combine_norm", &hc_combine_norm_meta);
    m.impl("hc_down_silu_inject", &hc_down_silu_inject_meta);
    m.impl("hc_gate_mix_int8", &hc_gate_mix_int8_meta);
    m.impl("p2p_hccs_rs_hc_combine_norm_int8_out", &p2p_hccs_rs_hc_combine_norm_int8_out_meta);
    m.impl("p2p_hccs_hc_gate_mix_ag_from_int8_out", &p2p_hccs_hc_gate_mix_ag_from_int8_out_meta);
    m.impl("hc_gate_mix", &hc_gate_mix_meta);
    m.impl("hc_gate_mix_quant", &hc_gate_mix_quant_meta);
    m.impl("dequant_sum_hc_combine_norm", &dequant_sum_hc_combine_norm_meta);
    m.impl("quant_per_channel_int8", &quant_per_channel_int8_meta);
    m.impl("dequant_sum_4way", &dequant_sum_4way_meta);
    m.impl("shared_expert_gate_add", &shared_expert_gate_add_meta);
    m.impl("gdn_projection_prepare", &gdn_projection_prepare_meta);
    m.impl("gdn_projection_prepare_inplace", &gdn_projection_prepare_inplace_meta);
    m.impl("gdn_gated_rmsnorm", &gdn_gated_rmsnorm_meta);
    m.impl("moe_mask_weights", &moe_mask_weights_meta);
    m.impl("qsa_rmsnorm_mrope", &qsa_rmsnorm_mrope_meta);
    m.impl("mrope_qk_inplace", &mrope_qk_inplace_meta);
    m.impl("qsa_compress_norm_mrope_store", &qsa_compress_norm_mrope_store_meta);
    m.impl("vit_qkv_rope_pad128", &vit_qkv_rope_pad128_meta);
    m.impl("vit_unpad128_to_72", &vit_unpad128_to_72_meta);
    m.impl("store_qsa_rows_i64", &store_qsa_rows_i64_meta);
    m.impl("store_qsa_rows_bf16", &store_qsa_rows_bf16_meta);
    m.impl("p2p_hccs_allgather_bytes", &p2p_hccs_allgather_bytes_meta);
    m.impl("p2p_hccs_allgather_int8_dequant", &p2p_hccs_allgather_int8_dequant_meta);
    m.impl("p2p_hccs_reducescatter_int8", &p2p_hccs_reducescatter_int8_meta);
    m.impl("p2p_hccs_rs_hc_combine_norm", &p2p_hccs_rs_hc_combine_norm_meta);
    m.impl("p2p_hccs_moe_preag", &p2p_hccs_moe_preag_meta);
    m.impl("p2p_hccs_allgather_int8_quant", &p2p_hccs_allgather_int8_quant_meta);
    m.impl("p2p_hccs_allgather_int8_quant_out", &p2p_hccs_allgather_int8_quant_out_meta);
    m.impl("p2p_hccs_reducescatter_int8_out", &p2p_hccs_reducescatter_int8_out_meta);
    m.impl("p2p_hccs_rs_hc_combine_norm_out", &p2p_hccs_rs_hc_combine_norm_out_meta);
    m.impl("p2p_hccs_moe_preag_out", &p2p_hccs_moe_preag_out_meta);
    m.impl("p2p_hccs_pair_qsp_pre", &p2p_hccs_pair_qsp_pre_meta);
    m.impl("p2p_hccs_pair_qsp_post_out", &p2p_hccs_pair_qsp_post_out_meta);
    m.impl("p2p_hccs_rs_add_hc_combine_norm_out", &p2p_hccs_rs_add_hc_combine_norm_out_meta);
    m.impl("p2p_hccs_hc_gate_mix_ag_int8_quant_out", &p2p_hccs_hc_gate_mix_ag_int8_quant_out_meta);
    m.impl("gdn_bsnd_to_bnsd_5", &gdn_bsnd_to_bnsd_5_meta);
    m.impl("gdn_p2_pack_5", &gdn_p2_pack_5_meta);
    m.impl("gdn_o_bnsd_to_bsnd", &gdn_o_bnsd_to_bsnd_meta);
    m.impl("gdn_proj_conv_silu_gating_bnsd", &gdn_proj_conv_silu_gating_bnsd_meta);
    m.impl("gdn_o_bnsd_gated_rmsnorm_quant_out", &gdn_o_bnsd_gated_rmsnorm_quant_out_meta);
    m.impl("gdn_proj_conv_silu_gating_bnsd_out", &gdn_proj_conv_silu_gating_bnsd_out_meta);
    m.impl("gdn_p2_pack_5_out", &gdn_p2_pack_5_out_meta);
    m.impl("p2p_hccs_allgather_i32_as_i16_zigzag_out", &p2p_hccs_allgather_i32_as_i16_zigzag_out_meta);
    m.impl("p2p_hccs_allgather_i32_as_i16_zigzag_sub_out", &p2p_hccs_allgather_i32_as_i16_zigzag_sub_out_meta);
    m.impl("gdn_proj_conv_silu_gating_bnsd_dyn_out", &gdn_proj_conv_silu_gating_bnsd_dyn_out_meta);
    m.impl("gdn_o_bnsd_gated_rmsnorm_quant_dyn_out", &gdn_o_bnsd_gated_rmsnorm_quant_dyn_out_meta);
    m.impl("split_qkv_rmsnorm_mrope_gate_out", &split_qkv_rmsnorm_mrope_gate_out_meta);
    m.impl("qsa_union_bitmap_out", &qsa_union_bitmap_out_meta);
    m.impl("p2p_hccs_get_zc_attn_views", &p2p_hccs_get_zc_attn_views_meta);
    m.impl("p2p_hccs_get_zc_moe_views", &p2p_hccs_get_zc_moe_views_meta);
    m.impl("update_gdn_dyn_meta_4g", &update_gdn_dyn_meta_4g_meta);
    m.impl("se_swiglu_gate_split", &se_swiglu_gate_split_meta);
    m.impl("p2p_hccs_allreduce_small_bf16", &p2p_hccs_allreduce_small_bf16_meta);
    m.impl("p2p_hccs_allreduce_small_bf16_out", &p2p_hccs_allreduce_small_bf16_out_meta);
    m.impl("ngram_context_gather", &ngram_context_gather_meta);
    m.impl("mask_zero_eq", &mask_zero_eq_meta);
    m.impl("searchsorted_right_clamp", &searchsorted_right_clamp_meta);
    m.impl("token_req_mapping_out", &token_req_mapping_out_meta);
    m.impl("gather_draft_sampled", &gather_draft_sampled_meta);
    m.impl("prepare_rope_positions", &prepare_rope_positions_meta);
    m.impl("decode_pre_step_fused_out", &decode_pre_step_fused_out_meta);
    m.impl("compute_draft_stats_out", &compute_draft_stats_out_meta);
    m.impl("scatter_draft_tokens_out", &scatter_draft_tokens_out_meta);
    m.impl("greedy_argmax_out", &greedy_argmax_out_meta);
    m.impl("compute_slot_mappings_out", &compute_slot_mappings_out_meta);
    m.impl("prepare_qsa_lengths_out", &prepare_qsa_lengths_out_meta);
    m.impl("update_draft_inputs_out", &update_draft_inputs_out_meta);
    m.impl("p2p_hccs_allreduce_hc_combine_norm_small_out", &p2p_hccs_allreduce_hc_combine_norm_small_out_meta);
    m.impl("p2p_hccs_allreduce_add_hc_combine_norm_small_out", &p2p_hccs_allreduce_add_hc_combine_norm_small_out_meta);
    m.impl("p2p_hccs_pair_qsp_rs_hc_combine_norm_out", &p2p_hccs_pair_qsp_rs_hc_combine_norm_out_meta);
    m.impl("greedy_finalize", &greedy_finalize_meta);
    m.impl("decode_textgr_fused_bf16", &decode_textgr_fused_bf16_meta);
    m.impl("gdn_o_bnsd_p3_gated_rmsnorm_quant_dyn_out", &gdn_o_bnsd_p3_gated_rmsnorm_quant_dyn_out_meta);
    m.impl("hc_add_combine_norm_out", &hc_add_combine_norm_out_meta);
    m.impl("build_qsa_metadata_decode_out", &build_qsa_metadata_decode_out_meta);
    m.impl("p2p_hccs_local_argmax_out", &p2p_hccs_local_argmax_out_meta);
    m.impl("qsa_pack_out", &qsa_pack_out_meta);
    m.impl("moe_mask_weights_prune", &moe_mask_weights_prune_meta);
    m.impl("greedy_verify_from_argmax_out", &greedy_verify_from_argmax_out_meta);
}
