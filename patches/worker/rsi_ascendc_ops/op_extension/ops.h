#pragma once
#include <string>
#include <tuple>
#include <vector>
#include <torch/extension.h>

namespace rsi_ascendc {

at::Tensor qsa_pack_torch(
    const at::Tensor& block_indices,
    const at::Tensor& query_positions,
    const at::Tensor& sequence_lengths,
    const at::Tensor& token_to_req,
    int64_t block_topk,
    int64_t compress_ratio,
    int64_t output_width);

at::Tensor hc_combine_torch(
    const at::Tensor& residual,
    const at::Tensor& block_output,
    const at::Tensor& injection,
    int64_t hc_count);

at::Tensor antiquant_hc_combine_torch(
    const at::Tensor& residual,
    const at::Tensor& q_int8,
    const at::Tensor& scale_fp32,
    const at::Tensor& injection,
    int64_t hc_count);

at::Tensor pack_int8_scale_torch(
    const at::Tensor& q_int8,
    const at::Tensor& scale_fp32);

at::Tensor dequant_packed_int8_scale_torch(
    const at::Tensor& packed_int8,
    int64_t hidden_size);

at::Tensor dequant_per_row_torch(
    const at::Tensor& q_int8,
    const at::Tensor& scale_fp32);

at::Tensor pack_moe_sp_all_torch(
    const at::Tensor& q_int8,
    const at::Tensor& scale_fp32,
    const at::Tensor& topk_weights_fp32,
    const at::Tensor& topk_ids_int32);

std::tuple<at::Tensor, at::Tensor, at::Tensor, at::Tensor> unpack_moe_sp_all_torch(
    const at::Tensor& packed_int8,
    int64_t hidden_size,
    int64_t topk);

at::Tensor pack_moe_meta_torch(
    const at::Tensor& scale_fp32,
    const at::Tensor& topk_weights_fp32,
    const at::Tensor& topk_ids_int32);

std::tuple<at::Tensor, at::Tensor, at::Tensor> unpack_moe_meta_torch(
    const at::Tensor& packed_int8,
    int64_t topk);

at::Tensor qsa_gate_sigmoid_mul_torch(
    const at::Tensor& attn_out,
    const at::Tensor& gate);

void ple_conv_prefill_torch(
    const at::Tensor& inputs,
    const at::Tensor& conv_state,
    const at::Tensor& weights_by_tap,
    at::Tensor& residual,
    const at::Tensor& state_indices,
    const at::Tensor& query_start_loc,
    const at::Tensor& has_initial_states,
    int64_t null_state_id,
    int64_t dilation);

std::tuple<at::Tensor, at::Tensor> hc_combine_norm_torch(
    const at::Tensor& residual,
    const at::Tensor& block_output,
    const at::Tensor& injection,
    const at::Tensor& gamma_plus_1,
    double eps,
    int64_t hc_count,
    bool has_combine);

std::tuple<at::Tensor, at::Tensor> hc_down_silu_inject_torch(
    const at::Tensor& down,
    int64_t lowrank,
    int64_t hc_count,
    bool has_inject);

at::Tensor hc_gate_mix_int8_torch(
    const at::Tensor& norm_q,
    const at::Tensor& norm_scale,
    const at::Tensor& gate,
    int64_t hc_count);

void p2p_hccs_rs_hc_combine_norm_int8_out_torch(
    const at::Tensor& x_full_bf16,
    const at::Tensor& shared_add_bf16,
    const at::Tensor& residual,
    const at::Tensor& injection,
    const at::Tensor& gamma_plus_1,
    at::Tensor& comb_out,
    at::Tensor& norm_q_out,
    at::Tensor& norm_scale_out,
    double eps,
    int64_t hc_count,
    bool has_shared_add);

void p2p_hccs_hc_gate_mix_ag_from_int8_out_torch(
    const at::Tensor& norm_q,
    const at::Tensor& norm_scale,
    const at::Tensor& gate_bf16,
    at::Tensor& out_q,
    at::Tensor& out_scale,
    int64_t hc_count);

at::Tensor hc_gate_mix_torch(
    const at::Tensor& x,
    const at::Tensor& gate,
    int64_t hc_count);

std::tuple<at::Tensor, at::Tensor, at::Tensor> hc_gate_mix_quant_torch(
    const at::Tensor& x,
    const at::Tensor& gate,
    int64_t hc_count,
    bool write_bf16);

std::tuple<at::Tensor, at::Tensor> dequant_sum_hc_combine_norm_torch(
    const at::Tensor& residual,
    const at::Tensor& q_recv,
    const at::Tensor& s_recv,
    const at::Tensor& shared,
    const at::Tensor& shared_gate,
    const at::Tensor& injection,
    const at::Tensor& gamma_plus_1,
    double eps,
    int64_t hc_count,
    bool has_shared_gate);

at::Tensor quant_per_channel_int8_torch(
    const at::Tensor& x,
    const at::Tensor& scale_fp32);

at::Tensor dequant_sum_4way_torch(
    const at::Tensor& q_recv,
    const at::Tensor& s_recv);

at::Tensor shared_expert_gate_add_torch(
    const at::Tensor& shared,
    const at::Tensor& gate,
    const at::Tensor& routed);

std::tuple<at::Tensor, at::Tensor, at::Tensor, at::Tensor> gdn_projection_prepare_torch(
    const at::Tensor& mixed_qkvz,
    const at::Tensor& mixed_ba,
    int64_t qkv_width,
    int64_t num_v_heads,
    int64_t head_v_dim);

std::tuple<at::Tensor, at::Tensor, at::Tensor> gdn_projection_prepare_inplace_torch(
    const at::Tensor& mixed_qkvz,
    const at::Tensor& mixed_ba,
    at::Tensor& core_attn_out,
    int64_t qkv_width,
    int64_t num_v_heads,
    int64_t head_v_dim);

at::Tensor gdn_gated_rmsnorm_torch(
    const at::Tensor& x,
    const at::Tensor& z,
    const at::Tensor& weight,
    double eps,
    int64_t act_id);

at::Tensor moe_mask_weights_torch(
    const at::Tensor& topk_weights,
    const at::Tensor& topk_ids,
    int64_t first_expert,
    int64_t last_expert);

at::Tensor qsa_rmsnorm_mrope_torch(
    const at::Tensor& x,
    const at::Tensor& weight,
    const at::Tensor& cos_sin,
    const at::Tensor& positions,
    double eps,
    int64_t rope_dim,
    int64_t mrope_h,
    int64_t mrope_w);

void mrope_qk_inplace_torch(
    at::Tensor& q,
    at::Tensor& k,
    const at::Tensor& cos_sin_cache,
    const at::Tensor& positions,
    int64_t head_size,
    int64_t rotary_dim,
    int64_t mrope_t,
    int64_t mrope_h,
    int64_t mrope_w,
    bool is_interleaved);

void qsa_compress_norm_mrope_store_torch(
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
    double norm_eps);

std::tuple<at::Tensor, at::Tensor, at::Tensor> vit_qkv_rope_pad128_torch(
    const at::Tensor& qkv,
    const at::Tensor& cos,
    const at::Tensor& sin,
    int64_t num_heads);

at::Tensor vit_unpad128_to_72_torch(
    const at::Tensor& in_pad);

void store_qsa_rows_i64_torch(
    at::Tensor& cache,
    const at::Tensor& slot_mapping,
    const at::Tensor& rows);

void store_qsa_rows_bf16_torch(
    at::Tensor& cache,
    const at::Tensor& slots,
    const at::Tensor& rows);

std::string p2p_hccs_init_local_torch(int64_t slot_bytes);
bool p2p_hccs_import_peers_torch(const std::vector<std::string>& peer_keys, int64_t my_rank);
at::Tensor p2p_hccs_allgather_bytes_torch(const at::Tensor& src);
at::Tensor p2p_hccs_allgather_int8_dequant_torch(const at::Tensor& x_bf16);
at::Tensor p2p_hccs_reducescatter_int8_torch(const at::Tensor& x_full_bf16);
std::tuple<at::Tensor, at::Tensor> p2p_hccs_rs_hc_combine_norm_torch(
    const at::Tensor& x_full_bf16,
    const at::Tensor& residual,
    const at::Tensor& injection,
    const at::Tensor& gamma_plus_1,
    double eps,
    int64_t hc_count);
std::tuple<at::Tensor, at::Tensor, at::Tensor, at::Tensor> p2p_hccs_moe_preag_torch(
    const at::Tensor& x_bf16,
    const at::Tensor& topk_weights,
    const at::Tensor& topk_ids);
std::tuple<at::Tensor, at::Tensor> p2p_hccs_allgather_int8_quant_torch(const at::Tensor& x_bf16);
void p2p_hccs_allgather_int8_quant_out_torch(const at::Tensor& x_bf16, at::Tensor& out_q, at::Tensor& out_scale);
void p2p_hccs_reducescatter_int8_out_torch(const at::Tensor& x_full_bf16, at::Tensor& out_bf16);
void p2p_hccs_rs_hc_combine_norm_out_torch(
    const at::Tensor& x_full_bf16,
    const at::Tensor& residual,
    const at::Tensor& injection,
    const at::Tensor& gamma_plus_1,
    at::Tensor& comb_out,
    at::Tensor& norm_out,
    double eps,
    int64_t hc_count);
void p2p_hccs_moe_preag_out_torch(
    const at::Tensor& x_bf16,
    const at::Tensor& topk_weights,
    const at::Tensor& topk_ids,
    at::Tensor& out_q,
    at::Tensor& out_scale,
    at::Tensor& out_w,
    at::Tensor& out_id);
at::Tensor p2p_hccs_pair_qsp_pre_torch(const at::Tensor& q_live, int64_t blk);
void p2p_hccs_pair_qsp_post_out_torch(const at::Tensor& out_local, at::Tensor& out_global, int64_t blk);
void p2p_hccs_rs_add_hc_combine_norm_out_torch(
    const at::Tensor& x_full_bf16,
    const at::Tensor& shared_add_bf16,
    const at::Tensor& residual,
    const at::Tensor& injection,
    const at::Tensor& gamma_plus_1,
    at::Tensor& comb_out,
    at::Tensor& norm_out,
    double eps,
    int64_t hc_count);
void p2p_hccs_hc_gate_mix_ag_int8_quant_out_torch(
    const at::Tensor& norm_bf16,
    const at::Tensor& gate_bf16,
    at::Tensor& out_q,
    at::Tensor& out_scale,
    int64_t hc_count);
std::tuple<at::Tensor, at::Tensor, at::Tensor, at::Tensor, at::Tensor> gdn_bsnd_to_bnsd_5_torch(
    const at::Tensor& q,
    const at::Tensor& k,
    const at::Tensor& v,
    const at::Tensor& g,
    const at::Tensor& beta);
std::tuple<at::Tensor, at::Tensor, at::Tensor, at::Tensor, at::Tensor> gdn_p2_pack_5_torch(
    const at::Tensor& qn,
    const at::Tensor& kn,
    const at::Tensor& ww,
    const at::Tensor& uu,
    const at::Tensor& gcs,
    int64_t t1);
at::Tensor gdn_o_bnsd_to_bsnd_torch(const at::Tensor& o3, int64_t total_t);
std::tuple<at::Tensor, at::Tensor, at::Tensor, at::Tensor, at::Tensor> gdn_proj_conv_silu_gating_bnsd_torch(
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
    bool has_init);

void gdn_o_bnsd_gated_rmsnorm_quant_out_torch(
    const at::Tensor& ob,
    const at::Tensor& packed_qkvzba,
    const at::Tensor& weight,
    at::Tensor& out_q,
    at::Tensor& out_s,
    int64_t total_t,
    int64_t z_col_off,
    double eps,
    int64_t act_id);

void gdn_proj_conv_silu_gating_bnsd_out_torch(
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
    bool has_init);

void gdn_p2_pack_5_out_torch(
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
    int64_t t1);

void p2p_hccs_allgather_i32_as_i16_zigzag_out_torch(
    const at::Tensor& local_compact,
    at::Tensor& out,
    const std::vector<int64_t>& seg1_starts,
    const std::vector<int64_t>& seg1_lens,
    const std::vector<int64_t>& seg2_starts,
    const std::vector<int64_t>& seg2_lens);

void p2p_hccs_allgather_i32_as_i16_zigzag_sub_out_torch(
    const at::Tensor& local_compact,
    at::Tensor& compact_sub,
    const std::vector<int64_t>& seg1_starts,
    const std::vector<int64_t>& seg1_lens,
    const std::vector<int64_t>& seg2_starts,
    const std::vector<int64_t>& seg2_lens,
    int64_t blk,
    int64_t total_rows);

void gdn_proj_conv_silu_gating_bnsd_dyn_out_torch(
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
    bool has_bias);

void gdn_o_bnsd_gated_rmsnorm_quant_dyn_out_torch(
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
    int64_t act_id);

std::tuple<at::Tensor, at::Tensor, at::Tensor> split_qkv_rmsnorm_mrope_gate_out_torch(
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
    bool is_interleaved);

void qsa_union_bitmap_out_torch(
    const at::Tensor& compact_indices,
    const at::Tensor& visible_lengths,
    const at::Tensor& group_row_map,
    at::Tensor& union_idx_out,
    at::Tensor& union_count_out,
    at::Tensor& exact_mask_out,
    bool fill_tail);

std::tuple<at::Tensor, at::Tensor> p2p_hccs_get_zc_attn_views_torch(
    const at::Tensor& ref,
    int64_t full_rows);

std::tuple<at::Tensor, at::Tensor, at::Tensor, at::Tensor> p2p_hccs_get_zc_moe_views_torch(
    const at::Tensor& ref,
    int64_t full_rows,
    int64_t topk);

void update_gdn_dyn_meta_4g_torch(
    const at::Tensor& c0, const at::Tensor& c1, const at::Tensor& c2, const at::Tensor& c3,
    const at::Tensor& p0, const at::Tensor& p1, const at::Tensor& p2, const at::Tensor& p3,
    const at::Tensor& slot_grp_map,
    at::Tensor& dyn_meta_tbl,
    int64_t act_t,
    int64_t n_slots);

std::tuple<at::Tensor, at::Tensor> se_swiglu_gate_split_torch(
    const at::Tensor& mg,
    int64_t inter_dim,
    int64_t router_dim,
    int64_t gate_col);

void gdn_o_bnsd_p3_gated_rmsnorm_quant_dyn_out_torch(
    const at::Tensor& ob,
    const at::Tensor& corr1,
    const at::Tensor& corr2,
    const at::Tensor& packed_qkvzba,
    const at::Tensor& weight,
    const at::Tensor& dyn_meta,
    const at::Tensor& final_state,
    at::Tensor& ssm_state,
    at::Tensor& out_q,
    at::Tensor& out_s,
    int64_t t1,
    int64_t t2,
    int64_t z_col_off,
    double eps,
    int64_t act_id);

void p2p_hccs_allreduce_small_bf16_out_torch(const at::Tensor& x_bf16, at::Tensor& out_bf16, int64_t block_dim);
at::Tensor p2p_hccs_allreduce_small_bf16_torch(const at::Tensor& x_bf16, int64_t block_dim);


std::tuple<at::Tensor, at::Tensor, at::Tensor> decode_textgr_fused_bf16_torch(
    const at::Tensor& residual,
    const at::Tensor& block_output,
    const at::Tensor& prev_injection,
    const at::Tensor& gamma_plus_1,
    const at::Tensor& w_down,
    const at::Tensor& w_up_packed,
    const at::Tensor& workspace,
    double eps,
    bool has_combine,
    bool has_inject);


void ngram_context_gather_torch(
    const at::Tensor& all_token_ids,
    const at::Tensor& idx_mapping,
    const at::Tensor& context_end,
    const at::Tensor& offsets,
    at::Tensor& out_context,
    int64_t num_reqs,
    int64_t num_reqs_padded,
    int64_t eos_token_id,
    bool end_by_req);

void mask_zero_eq_torch(
    at::Tensor& offsets,
    const at::Tensor& state_indices,
    int64_t null_val);

at::Tensor searchsorted_right_clamp_torch(
    const at::Tensor& bounds,
    const at::Tensor& token_ids);

void token_req_mapping_out_torch(
    const at::Tensor& query_start_loc,
    at::Tensor& out,
    int64_t num_mapped,
    int64_t num_tokens);

std::tuple<at::Tensor, at::Tensor> gather_draft_sampled_torch(
    const at::Tensor& input_ids,
    const at::Tensor& positions,
    const at::Tensor& logits_indices,
    const at::Tensor& expanded_idx_mapping,
    const at::Tensor& expanded_local_pos,
    const at::Tensor& prefill_len);

void prepare_rope_positions_torch(
    at::Tensor& positions,
    const at::Tensor& prefill_positions,
    const at::Tensor& prefill_delta,
    const at::Tensor& idx_mapping,
    const at::Tensor& query_start_loc,
    const at::Tensor& prefill_lens,
    const at::Tensor& input_positions,
    int64_t num_dims,
    int64_t max_len);

void greedy_finalize_torch(
    at::Tensor& sampled,
    at::Tensor& num_sampled,
    const at::Tensor& local_argmax,
    const at::Tensor& local_max,
    const at::Tensor& rejected_step,
    const at::Tensor& cu_num_logits,
    int64_t num_blocks);


void greedy_argmax_out_torch(
    const at::Tensor& logits,
    at::Tensor& pv,
    at::Tensor& pi,
    at::Tensor& out);

void compute_slot_mappings_out_torch(
    const at::Tensor& idx_mapping,
    const at::Tensor& query_start_loc,
    const at::Tensor& pos,
    const at::Tensor& bt_ptrs,
    const at::Tensor& bt_strides,
    const at::Tensor& block_sizes,
    at::Tensor& slot_mappings,
    const at::Tensor& enabled,
    int64_t max_num_tokens,
    int64_t pad_id,
    bool has_enabled);

void prepare_qsa_lengths_out_torch(
    const at::Tensor& lengths,
    const at::Tensor& query_start_loc,
    at::Tensor& compressed_lengths,
    at::Tensor& residual_lengths,
    at::Tensor& cu_seqlens_q,
    int64_t requests,
    int64_t rows,
    int64_t compress_ratio);

void update_draft_inputs_out_torch(
    at::Tensor& output_draft_tokens,
    at::Tensor& next_input_hidden_states,
    at::Tensor& input_ids,
    at::Tensor& positions,
    at::Tensor& sample_src_positions,
    at::Tensor& seq_lens,
    const at::Tensor& draft_tokens,
    const at::Tensor& current_draft_step,
    const at::Tensor& hidden_states,
    const at::Tensor& max_model_len,
    int64_t num_reqs,
    int64_t num_speculative_steps,
    bool advance_draft_positions);

void p2p_hccs_allreduce_hc_combine_norm_small_out_torch(
    const at::Tensor& blk_local,
    const at::Tensor& residual,
    const at::Tensor& injection,
    const at::Tensor& gamma_plus_1,
    at::Tensor& comb_out,
    at::Tensor& norm_out,
    double eps,
    int64_t hc_count,
    int64_t block_dim);


void decode_pre_step_fused_out_torch(
    const at::Tensor& idx_mapping,
    const at::Tensor& query_start_loc,
    const at::Tensor& num_computed_tokens,
    const at::Tensor& last_sampled_tokens,
    const at::Tensor& prefill_len,
    const at::Tensor& req_draft_tokens,
    const at::Tensor& cu_num_logits,
    at::Tensor& out_input_ids,
    at::Tensor& out_positions,
    at::Tensor& out_seq_lens,
    at::Tensor& out_logits_indices,
    at::Tensor& out_exp_idx_mapping,
    at::Tensor& out_exp_local_pos,
    at::Tensor& out_is_padding,
    int64_t num_tokens,
    int64_t num_tokens_padded,
    int64_t total_num_logits,
    int64_t num_new_sampled,
    bool has_drafts);

void compute_draft_stats_out_torch(
    const at::Tensor& req_draft_tokens,
    const at::Tensor& idx_mapping,
    const at::Tensor& cu_num_logits,
    at::Tensor& out_drafted,
    at::Tensor& out_verified,
    int64_t num_bonus);

void scatter_draft_tokens_out_torch(
    at::Tensor& req_draft_tokens,
    const at::Tensor& idx_mapping,
    at::Tensor& draft_tokens,
    int64_t num_spec);


void hc_add_combine_norm_out_torch(
    const at::Tensor& residual,
    const at::Tensor& routed,
    const at::Tensor& shared,
    const at::Tensor& injection,
    const at::Tensor& gamma_plus_1,
    at::Tensor& comb_out,
    at::Tensor& norm_out,
    double eps,
    int64_t hc_count);

void build_qsa_metadata_decode_out_torch(
    const at::Tensor& query_start_loc,
    const at::Tensor& seq_lens,
    const at::Tensor& common_slot_mapping,
    const at::Tensor& block_table,
    at::Tensor& token_to_req,
    at::Tensor& logical_positions,
    at::Tensor& visible_blocks,
    at::Tensor& slot_mapping,
    at::Tensor& k_work_metadata,
    int64_t num_reqs,
    int64_t num_mapped_tokens,
    int64_t num_tokens,
    int64_t max_num_work,
    int64_t storage_block_size,
    int64_t compress_ratio,
    int64_t circular_buffer_size,
    bool build_k_work);

void p2p_hccs_local_argmax_out_torch(
    const at::Tensor& logits,
    at::Tensor& out,
    int64_t vocab_start,
    int64_t valid_local_vocab);

void greedy_verify_from_argmax_out_torch(
    const at::Tensor& target_argmax,
    const at::Tensor& draft_sampled,
    const at::Tensor& cu_num_logits,
    at::Tensor& sampled,
    at::Tensor& num_sampled);


void qsa_pack_out_torch(
    const at::Tensor& block_indices,
    const at::Tensor& query_positions,
    const at::Tensor& sequence_lengths,
    const at::Tensor& token_to_req,
    at::Tensor& out,
    int64_t block_topk,
    int64_t compress_ratio,
    int64_t output_width);

std::tuple<at::Tensor, at::Tensor> moe_mask_weights_prune_torch(
    const at::Tensor& topk_weights,
    const at::Tensor& topk_ids,
    int64_t first_expert,
    int64_t last_expert,
    double prune_ratio,
    int64_t min_k,
    int64_t drop_expert_id);


void p2p_hccs_allreduce_add_hc_combine_norm_small_out_torch(
    const at::Tensor& blk_local,
    const at::Tensor& shared_local,
    const at::Tensor& residual,
    const at::Tensor& injection,
    const at::Tensor& gamma_plus_1,
    at::Tensor& comb_out,
    at::Tensor& norm_out,
    double eps,
    int64_t hc_count,
    int64_t weight_shared);

void p2p_hccs_pair_qsp_rs_hc_combine_norm_out_torch(
    const at::Tensor& owned_o_bf16,
    const at::Tensor& residual,
    const at::Tensor& injection,
    const at::Tensor& gamma_plus_1,
    at::Tensor& comb_out,
    at::Tensor& norm_out,
    double eps,
    int64_t hc_count,
    int64_t total_rows,
    int64_t blk);

}  // namespace rsi_ascendc
