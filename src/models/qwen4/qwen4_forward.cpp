#include "models/qwen4/qwen4_internal.h"

#include "core/cuda/check.h"
#include "core/host/check.h"
#include "core/host/math.h"
#include "core/host/perf.h"
#include "kernels/attn/gqa_qsa.h"
#include "kernels/blas/blas.h"
#include "kernels/dense/dense.h"
#include "kernels/gdn/gdn.h"
#include "kernels/moe/moe.h"
#include "kernels/norm/norm.h"
#include "models/common/weight_helpers.h"
#include "nn/moe.h"
#include "kernels/rope/rope.h"
#include "models/common/suffix.h"
#include "models/qwen4/qwen4_kernels.h"

#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstring>
#include <initializer_list>
#include <optional>
#include <vector>

namespace seppia::models::qwen4 {
namespace {

bool prepare_shared_x(nn::Ctx& c, nn::Tensor<const __nv_bfloat16> x,
                      std::initializer_list<const weights::Dense*> ws) {
    if (c.is_measuring() || x.rows <= 0 || x.rows > kernels::dense::k_max_decode_m) return false;
    int n_dp4a = 0;
    bool needs_sum = false;
    for (const weights::Dense* w : ws) {
        if (w == nullptr || !kernels::dense::can_prepare_q8_1(*w, x.rows)) continue;
        ++n_dp4a;
        needs_sum = needs_sum || kernels::dense::q8_1_needs_sum(w->format);
    }
    if (n_dp4a < 2) return false;
    kernels::dense::prepare_q8_1(x.data, x.rows, x.cols, needs_sum, c.stream);
    return true;
}

bool any_dp4a_weight(int tokens, std::initializer_list<const weights::Dense*> ws) noexcept {
    if (tokens <= 0 || tokens > kernels::dense::k_max_decode_m) return false;
    for (const weights::Dense* w : ws) {
        if (w != nullptr && kernels::dense::can_prepare_q8_1(*w, tokens)) return true;
    }
    return false;
}

bool can_prefill_quant_dense(const weights::Dense& w, int m) noexcept {
    if (m < 64 || w.rows < 64 || w.cols < 256 || (w.cols % 16) != 0) {
        return false;
    }
    switch (w.format) {
        case weights::DenseFormat::q4_0:
        case weights::DenseFormat::q5_0:
        case weights::DenseFormat::q8_0:
        case weights::DenseFormat::iq4_nl:
        case weights::DenseFormat::mxfp4:
            return (w.cols % 32) == 0;
        case weights::DenseFormat::q4_k:
        case weights::DenseFormat::q5_k:
        case weights::DenseFormat::q6_k:
        case weights::DenseFormat::iq4_xs:
            return (w.cols % 256) == 0;
        default:
            return false;
    }
}

bool hc_down_is_dp4a(const HcWeights& hc, int tokens) noexcept {
    const weights::Dense& w = hc.has_merged_down_inject() ? hc.down_inject : hc.down;
    return kernels::dense::can_prepare_q8_1(w, tokens);
}

bool can_prefill_int8_sm86(const weights::Dense& w, int m) noexcept {
    return m >= 256 && w.rows >= 512 && w.cols >= 2048 && can_prefill_quant_dense(w, m);
}

}  // namespace

nn::Linear Qwen4Runtime::make_linear(const weights::Dense& w) const noexcept {
    nn::Linear lin{};
    lin.w = w;
    lin.facts = &cfg_.facts;
    lin.paths = &cfg_.profile.precision.paths;
    return lin;
}

nn::LmHead Qwen4Runtime::make_lm_head() const noexcept {
    nn::LmHead head{};
    head.w = weights_->lm_head;
    head.facts = &cfg_.facts;
    head.paths = &cfg_.profile.precision.paths;
    return head;
}

int Qwen4Runtime::prefill_chunk_cap() const noexcept {
    int cap = std::max(1, std::min(cfg_.profile.prefill_chunk_tokens, 2048));
    if (state_->has_ple && state_->ple_max_stage_tokens > 0) {
        cap = std::min(cap, state_->ple_max_stage_tokens);
    }
    return cap;
}

Qwen4Runtime::QuantAct Qwen4Runtime::prepare_prefill_act(
    nn::Ctx& c, nn::Tensor<const __nv_bfloat16> x,
    std::initializer_list<const weights::Dense*> ws) const {
    QuantAct act{};
    if (x.rows < 64 || x.cols < 256 || (x.cols % 16) != 0) return act;
    const bool use_fp8 = cfg_.facts.has_fp8;
    const bool use_int8 = !use_fp8 && cfg_.facts.cc_major >= 8 && x.rows >= 256;
    if (!use_fp8 && !use_int8) return act;

    int eligible = 0;
    for (const weights::Dense* w : ws) {
        if (w == nullptr || w->data == nullptr) continue;
        const bool ok =
            use_fp8 ? can_prefill_quant_dense(*w, x.rows) : can_prefill_int8_sm86(*w, x.rows);
        if (ok) ++eligible;
    }
    if (eligible < 2) return act;

    const int m_pad = math::align_up(x.rows, 16);
    act.rows = x.rows;
    act.m_pad = m_pad;
    act.cols = x.cols;
    act.is_fp8 = use_fp8;
    act.active = true;
    if (use_fp8) {
        auto x_fp8 = c.alloc<uint8_t>(m_pad, x.cols);
        auto x_scales = c.alloc<float>(m_pad, 1);
        act.data = x_fp8.data;
        act.scales = x_scales.data;
        if (!c.is_measuring()) {
            kernels::dense::quantize_act_fp8(x.data, x.rows, x.cols, x_fp8.data, x_scales.data,
                                             c.stream);
            if (m_pad != x.rows) {
                CUDA_CHECK(cudaMemsetAsync(
                    x_fp8.data + static_cast<std::size_t>(x.rows) * x.cols, 0,
                    static_cast<std::size_t>(m_pad - x.rows) * x.cols, c.stream));
            }
        }
    } else {
        auto x_i8 = c.alloc<int8_t>(m_pad, x.cols);
        auto x_scales = c.alloc<float>(m_pad, 1);
        act.data = x_i8.data;
        act.scales = x_scales.data;
        if (!c.is_measuring()) {
            kernels::dense::quantize_act_int8(x.data, 1, x.rows, m_pad, x.cols, x_i8.data,
                                              x_scales.data, c.stream);
        }
    }
    return act;
}

void Qwen4Runtime::run_linear_bf16(nn::Ctx& c, const weights::Dense& w,
                                   nn::Tensor<const __nv_bfloat16> x,
                                   nn::Tensor<__nv_bfloat16> out,
                                   const QuantAct* prefill_act) const {
    if (x.rows <= 0 || w.rows <= 0 || w.cols <= 0) return;
    SEPPIA_CHECK(x.cols == w.cols && out.rows == x.rows && out.cols == w.rows,
                 "qwen4::run_linear_bf16: shape mismatch");
    if (kernels::dense::supports_gemv(w, x.rows)) {
        if (c.is_measuring()) return;
        kernels::dense::gemv_bf16(x.data, x.rows, w.cols, w, out.data, cfg_.facts,
                                  cfg_.profile.precision.paths, c.stream);
        return;
    }
    if (can_prefill_quant_dense(w, x.rows) && cfg_.facts.has_fp8) {
        auto sc = c.scope();
        const int m_pad = math::align_up(x.rows, 16);
        const int n_pad = math::align_up(w.rows, 16);
        const bool reuse_x = prefill_act != nullptr && prefill_act->valid() &&
                             prefill_act->is_fp8 && prefill_act->rows == x.rows &&
                             prefill_act->cols == w.cols;
        auto w_fp8 = c.alloc<uint8_t>(n_pad, w.cols);
        auto w_scales = c.alloc<float>(n_pad, 1);
        nn::Tensor<uint8_t> x_fp8_local{};
        nn::Tensor<float> x_scales_local{};
        if (!reuse_x) {
            x_fp8_local = c.alloc<uint8_t>(m_pad, w.cols);
            x_scales_local = c.alloc<float>(m_pad, 1);
        }
        const bool need_y_pad = (m_pad != x.rows) || (n_pad != w.rows);
        auto y_pad = (need_y_pad || c.is_measuring()) ? c.alloc<__nv_bfloat16>(m_pad, n_pad) : out;
        auto blas_ws = c.alloc_ws(kernels::blas::k_default_workspace_bytes);
        if (c.is_measuring()) return;
        const void* x_q_ptr = reuse_x ? prefill_act->data : x_fp8_local.data;
        const float* x_s_ptr = reuse_x ? prefill_act->scales : x_scales_local.data;
        if (!reuse_x) {
            kernels::dense::quantize_act_fp8(x.data, x.rows, w.cols, x_fp8_local.data,
                                             x_scales_local.data, c.stream);
            if (m_pad != x.rows) {
                CUDA_CHECK(cudaMemsetAsync(
                    x_fp8_local.data + static_cast<std::size_t>(x.rows) * w.cols, 0,
                    static_cast<std::size_t>(m_pad - x.rows) * w.cols, c.stream));
            }
        }
        kernels::dense::dequant_fp8_rows(w, w_fp8.data, w_scales.data, c.stream);
        if (n_pad != w.rows) {
            CUDA_CHECK(cudaMemsetAsync(
                w_fp8.data + static_cast<std::size_t>(w.rows) * w.cols, 0,
                static_cast<std::size_t>(n_pad - w.rows) * w.cols, c.stream));
            CUDA_CHECK(cudaMemsetAsync(w_scales.data + w.rows, 0,
                                       static_cast<std::size_t>(n_pad - w.rows) * sizeof(float),
                                       c.stream));
        }
        const bool ok = kernels::blas::fp8_gemm(
            x_q_ptr, w.cols, w_fp8.data, w.cols, y_pad.data, n_pad, false, m_pad, n_pad, w.cols,
            false, blas_ws.data, blas_ws.bytes, c.stream, cfg_.profile.precision.paths.prefill_gemm,
            cfg_.facts.sms);
        if (ok) {
            if (!need_y_pad && (w.rows % 8) == 0) {
                kernels::dense::scale_bf16_rows_cols(out.data, w.rows, x_s_ptr, w_scales.data,
                                                     x.rows, w.rows, c.stream);
            } else {
                kernels_q4::scale_bf16_unpad(y_pad.data, n_pad, out.data, w.rows, x_s_ptr,
                                             w_scales.data, x.rows, w.rows, c.stream);
            }
            return;
        }
        perf::state().note("fp8_gemm_fallback", "fp8_gemm unsupported; using bf16 linear");
    } else if (can_prefill_int8_sm86(w, x.rows) && !cfg_.facts.has_fp8 &&
               cfg_.facts.cc_major >= 8) {
        auto sc = c.scope();
        const int m_pad = math::align_up(x.rows, 16);
        const int n_pad = math::align_up(w.rows, 16);
        const bool reuse_x = prefill_act != nullptr && prefill_act->valid() &&
                             !prefill_act->is_fp8 && prefill_act->rows == x.rows &&
                             prefill_act->cols == w.cols;
        auto w_i8 = c.alloc<int8_t>(n_pad, w.cols);
        auto w_scales = c.alloc<float>(n_pad, 1);
        nn::Tensor<int8_t> x_i8_local{};
        nn::Tensor<float> x_scales_local{};
        if (!reuse_x) {
            x_i8_local = c.alloc<int8_t>(m_pad, w.cols);
            x_scales_local = c.alloc<float>(m_pad, 1);
        }
        {
            auto dq_sc = c.scope();
            auto w_bf16 = c.alloc<__nv_bfloat16>(w.rows, w.cols);
            if (!c.is_measuring()) {
                kernels::dense::dequant_rows(w, w_bf16.data, c.stream);
                kernels::dense::quantize_act_int8(w_bf16.data, 1, w.rows, n_pad, w.cols, w_i8.data,
                                                  w_scales.data, c.stream);
            }
        }
        constexpr std::size_t k_max_i32_tile_bytes = std::size_t{48} << 20;
        const std::size_t row_i32_bytes = static_cast<std::size_t>(n_pad) * sizeof(int32_t);
        int m_tile = m_pad;
        if (row_i32_bytes > 0) {
            const int fit = static_cast<int>(k_max_i32_tile_bytes / row_i32_bytes);
            m_tile = std::clamp(fit & ~15, 16, m_pad);
        }
        auto y_i32 = c.alloc<int32_t>(m_tile, n_pad);
        auto blas_ws = c.alloc_ws(kernels::blas::k_default_workspace_bytes);
        if (c.is_measuring()) return;
        const auto* x_q_ptr =
            reuse_x ? static_cast<const int8_t*>(prefill_act->data) : x_i8_local.data;
        const float* x_s_ptr = reuse_x ? prefill_act->scales : x_scales_local.data;
        if (!reuse_x) {
            kernels::dense::quantize_act_int8(x.data, 1, x.rows, m_pad, w.cols, x_i8_local.data,
                                              x_scales_local.data, c.stream);
        }
        bool ok = true;
        for (int r0 = 0; r0 < x.rows; r0 += m_tile) {
            const int r_rows = std::min(m_tile, x.rows - r0);
            const int r_pad = math::align_up(r_rows, 16);
            ok = kernels::blas::int8_gemm(
                x_q_ptr + static_cast<std::size_t>(r0) * w.cols, w.cols, w_i8.data, w.cols,
                y_i32.data, n_pad, r_pad, n_pad, w.cols, blas_ws.data, blas_ws.bytes, c.stream,
                cfg_.profile.precision.paths.prefill_gemm, cfg_.facts.sms);
            if (!ok) break;
            auto* dst_row = out.data + static_cast<std::size_t>(r0) * w.rows;
            if (n_pad == w.rows && (w.rows % 8) == 0) {
                kernels::dense::scale_i32_to_bf16(y_i32.data, n_pad, dst_row, w.rows, x_s_ptr + r0,
                                                  w_scales.data, r_rows, w.rows, c.stream);
            } else {
                kernels_q4::scale_i32_to_bf16_unpad(y_i32.data, n_pad, dst_row, w.rows,
                                                    x_s_ptr + r0, w_scales.data, r_rows, w.rows,
                                                    c.stream);
            }
        }
        if (ok) return;
        perf::state().note("int8_gemm_fallback", "int8_gemm unsupported; using bf16 linear");
    }
    make_linear(w).forward(c, x, out);
}

nn::Tensor<__nv_bfloat16> Qwen4Runtime::run_linear_bf16(nn::Ctx& c, const weights::Dense& w,
                                                        nn::Tensor<const __nv_bfloat16> x,
                                                        const QuantAct* prefill_act) const {
    auto out = c.alloc<__nv_bfloat16>(x.rows, w.rows);
    run_linear_bf16(c, w, x, out, prefill_act);
    return out;
}

void Qwen4Runtime::run_linear_bf16_prepared(nn::Ctx& c, const weights::Dense& w,
                                            nn::Tensor<const __nv_bfloat16> x,
                                            nn::Tensor<__nv_bfloat16> out, bool q8_ready,
                                            const QuantAct* prefill_act, int q8_slot) const {
    if (x.rows <= 0 || w.rows <= 0 || w.cols <= 0) return;
    SEPPIA_CHECK(x.cols == w.cols && out.rows == x.rows && out.cols == w.rows,
                 "qwen4::run_linear_bf16_prepared: shape mismatch");
    if (q8_ready && kernels::dense::can_prepare_q8_1(w, x.rows)) {
        if (c.is_measuring()) return;
        kernels::dense::gemv_bf16_prepared(x.data, x.rows, w.cols, w, out.data, cfg_.facts,
                                           cfg_.profile.precision.paths, c.stream, q8_slot);
        return;
    }
    run_linear_bf16(c, w, x, out, prefill_act);
}

nn::Tensor<__nv_bfloat16> Qwen4Runtime::run_linear_bf16_prepared(
    nn::Ctx& c, const weights::Dense& w, nn::Tensor<const __nv_bfloat16> x, bool q8_ready,
    const QuantAct* prefill_act, int q8_slot) const {
    auto out = c.alloc<__nv_bfloat16>(x.rows, w.rows);
    run_linear_bf16_prepared(c, w, x, out, q8_ready, prefill_act, q8_slot);
    return out;
}

const float* Qwen4Runtime::next_layer_norm_w(int layer_idx, int end_layer,
                                             bool fuse_head_norm) const noexcept {
    const int next = layer_idx + 1;
    if (next < end_layer) {
        const LayerWeights& nlw = weights_->layers[static_cast<std::size_t>(next)];
        return nlw.has_ple ? nullptr : nlw.hc_attn.norm;
    }
    if (next == model_.num_layers && fuse_head_norm) {
        return weights_->hc_head.norm;
    }
    return nullptr;
}

bool Qwen4Runtime::next_layer_wants_hc_q8(int layer_idx, int end_layer, bool fuse_head_norm,
                                          int tokens) const noexcept {
    const int next = layer_idx + 1;
    if (next < end_layer) {
        const LayerWeights& nlw = weights_->layers[static_cast<std::size_t>(next)];
        return !nlw.has_ple && hc_down_is_dp4a(nlw.hc_attn, tokens);
    }
    if (next == model_.num_layers && fuse_head_norm) {
        return hc_down_is_dp4a(weights_->hc_head, tokens);
    }
    return false;
}

void State::PlePretouchWorker::submit(const PleHostTable* tbl, std::span<const int32_t> ids) {
    if (tbl == nullptr || ids.empty()) return;
    std::exception_ptr pending_err;
    {
        std::lock_guard<std::mutex> lock(mu);
        if (err) pending_err = std::exchange(err, nullptr);
        if (stop) return;
        if (!thread.joinable()) {
            thread = std::thread([this] {
                std::vector<int32_t> local_rows;
                for (;;) {
                    const PleHostTable* cur_tbl = nullptr;
                    uint64_t seq = 0;
                    {
                        std::unique_lock<std::mutex> lk(mu);
                        cv.wait(lk, [&] { return stop || pending_seq != done_seq; });
                        if (stop) return;
                        seq = pending_seq;
                        cur_tbl = table;
                        local_rows.swap(rows);
                    }
                    std::exception_ptr step_err;
                    try {
                        if (cur_tbl != nullptr && !local_rows.empty()) {
                            cur_tbl->gather_rows_raw(local_rows, nullptr);
                        }
                    } catch (...) {
                        step_err = std::current_exception();
                    }
                    {
                        std::lock_guard<std::mutex> lk(mu);
                        if (step_err && !err) err = step_err;
                        done_seq = seq;
                    }
                }
            });
        }
        table = tbl;
        rows.assign(ids.begin(), ids.end());
        ++pending_seq;
    }
    if (pending_err) std::rethrow_exception(pending_err);
    cv.notify_one();
}

void State::PlePretouchWorker::shutdown() noexcept {
    {
        std::lock_guard<std::mutex> lock(mu);
        stop = true;
    }
    cv.notify_one();
    if (thread.joinable()) thread.join();
}

void Qwen4Runtime::stage_ple_async(std::span<const int32_t> tokens,
                                   std::span<const int32_t> prev_tokens) {
    if (!state_->has_ple || tokens.empty()) return;
    const PleParams& pp = weights_->ple_table.params();
    const int n_tokens = static_cast<int>(tokens.size());
    SEPPIA_CHECK(n_tokens <= state_->ple_max_stage_tokens,
                 "qwen4: PLE token chunk exceeds staging capacity");
    const std::size_t n_rows = static_cast<std::size_t>(n_tokens) * pp.n_heads;
    state_->ple_row_ids.resize(n_rows);
    hash_tokens(pp, tokens, prev_tokens, state_->ple_row_ids);
    upload_ple_rows();
}

void Qwen4Runtime::stage_batch_ple(std::span<const DecodeRow> rows) {
    if (!state_->has_ple) return;
    const PleParams& pp = weights_->ple_table.params();
    state_->ple_row_ids.resize(rows.size() * static_cast<std::size_t>(pp.n_heads));
    for (std::size_t i = 0; i < rows.size(); ++i) {
        const auto& hist = state_->sequences[static_cast<std::size_t>(rows[i].slot)]->token_history;
        const auto take = std::min(hist.size(), static_cast<std::size_t>(std::max(0, pp.ngram_size - 1)));
        hash_tokens(pp, std::span<const int32_t>(&rows[i].token, 1),
                    std::span<const int32_t>(hist).last(take),
                    std::span<int32_t>(state_->ple_row_ids).subspan(i * pp.n_heads, pp.n_heads));
    }
    upload_ple_rows();
}

void Qwen4Runtime::upload_ple_rows() {
    const std::size_t n_rows = state_->ple_row_ids.size();
    const std::size_t slot = static_cast<std::size_t>(state_->ple_ring_slot);
    state_->ple_ring_slot ^= 1;
    if (state_->ple_host_in_flight[slot]) {
        state_->ple_host_done[slot].sync();
        state_->ple_host_in_flight[slot] = false;
    }
    std::byte* host_dst = state_->ple_host_ring[slot].data();
    weights_->ple_table.gather_rows_raw(state_->ple_row_ids, host_dst);

    if (state_->ple_dev_in_use) {
        state_->ple_consumed_event.wait(state_->ple_copy_stream.get());
        state_->ple_dev_in_use = false;
    }
    const std::size_t copy_bytes = n_rows * state_->ple_row_bytes;
    state_->ple_dev_raw.copy_from_host_async(host_dst, copy_bytes, state_->ple_copy_stream.get());
    state_->ple_ready_event.record(state_->ple_copy_stream.get());
    state_->ple_host_done[slot].record(state_->ple_copy_stream.get());
    state_->ple_host_in_flight[slot] = true;
}

void Qwen4Runtime::pretouch_ple_async(std::span<const int32_t> tokens,
                                      std::span<const int32_t> prev_tokens) {
    if (!state_->has_ple || tokens.empty()) return;
    if (!state_->ple_pretouch_checked) {
        state_->ple_pretouch_enabled = env::flag("SEPPIA_PLE_PRETOUCH").value_or(true);
        state_->ple_pretouch_checked = true;
    }
    if (!state_->ple_pretouch_enabled) return;
    const PleParams& pp = weights_->ple_table.params();
    const std::size_t n_rows = tokens.size() * static_cast<std::size_t>(pp.n_heads);
    state_->ple_pretouch_ids.resize(n_rows);
    hash_tokens(pp, tokens, prev_tokens, state_->ple_pretouch_ids);
    state_->ple_pretouch.submit(&weights_->ple_table, state_->ple_pretouch_ids);
}

void Qwen4Runtime::stage_embed_if_host(std::span<const int32_t> tokens) {
    if (!weights_->embed_on_host || tokens.empty()) return;
    const int n_tokens = static_cast<int>(tokens.size());
    SEPPIA_CHECK(n_tokens <= k_max_decode_m, "qwen4: host embed stage exceeds k_max_decode_m");
    const std::size_t rb = static_cast<std::size_t>(model_.hidden) * sizeof(uint16_t);
    const auto* base = static_cast<const std::byte*>(weights_->embed.data);
    for (int i = 0; i < n_tokens; ++i) {
        const int32_t id = tokens[static_cast<std::size_t>(i)];
        SEPPIA_CHECK(id >= 0 && id < model_.vocab_size, "qwen4: token id out of range");
        CUDA_CHECK(cudaMemcpyAsync(
            state_->dev_embed_stage + static_cast<std::size_t>(i) * model_.hidden,
            base + static_cast<std::size_t>(id) * rb, rb, cudaMemcpyHostToDevice, stream_.get()));
    }
}

nn::Tensor<__nv_bfloat16> Qwen4Runtime::run_hc_mix(nn::Ctx& c, const HcWeights& hc,
                                                   nn::Tensor<const __nv_bfloat16> hc_state,
                                                   nn::Tensor<const __nv_bfloat16> pre_normed,
                                                   float* inject_out, bool xn_q8_ready,
                                                   bool emit_x_q8, uint16_t* taps, int num_taps,
                                                   int tap_slot, bool& x_q8_ready) const {
    const int tokens = hc_state.rows;
    const int hidden = model_.hidden;
    const int hc_count = model_.hc_count > 0 ? model_.hc_count : k_hc_count;
    const int hc_lowrank = model_.hc_lowrank > 0 ? model_.hc_lowrank : k_hc_lowrank;
    const int hc_dim = hc_count * hidden;
    x_q8_ready = false;

    auto mixed = c.alloc<__nv_bfloat16>(tokens, hidden);
    auto tmp = c.scope();
    nn::Tensor<const __nv_bfloat16> xn = pre_normed;
    bool q8_xn = (pre_normed.rows > 0) && xn_q8_ready;
    if (pre_normed.rows == 0) {
        auto xn_buf = c.alloc<__nv_bfloat16>(tokens, hc_dim);
        if (!c.is_measuring()) {
            const bool want_xn_q8 = hc_down_is_dp4a(hc, tokens);
            const kernels::dense::Q8Scratch q8_xn_buf =
                want_xn_q8 ? kernels::dense::q8_1_scratch() : kernels::dense::Q8Scratch{};
            q8_xn = kernels_q4::grouped_rms_norm_bf16(
                hc_state.data, hc.norm, xn_buf.data, tokens, hc_count, hidden, model_.rms_norm_eps,
                c.stream, want_xn_q8 ? q8_xn_buf.qs : nullptr, want_xn_q8 ? q8_xn_buf.ds : nullptr);
        }
        xn = xn_buf;
    }

    const weights::Dense& down_w = hc.has_merged_down_inject() ? hc.down_inject : hc.down;
    const int tail_rows = (inject_out != nullptr && hc.has_merged_down_inject()) ? hc_count : 0;
    const bool want_lo_q8 = kernels::dense::can_prepare_q8_1(hc.up, tokens);
    const bool use_fused_down =
        want_lo_q8 && (inject_out == nullptr || hc.has_merged_down_inject()) &&
        kernels::dense::can_gemv_silu_q8(down_w, tokens, hc_lowrank, tail_rows);
    const bool use_fused_up =
        kernels::dense::can_gemv_gated_mix(hc.up, tokens, hc_count, hidden);
    const int lo_q8_slot = (use_fused_down || use_fused_up) ? 1 : 0;
    bool lo_q8 = false;
    nn::Tensor<__nv_bfloat16> lo{nullptr, tokens, hc_lowrank};
    if (use_fused_down) {
        lo_q8 = true;
        if (!c.is_measuring()) {
            kernels::dense::SiluQ8Spec spec{};
            spec.silu_rows = hc_lowrank;
            spec.tail_rows = tail_rows;
            spec.pre_scale = 1.0f / static_cast<float>(hc_count);
            spec.tail_scale = 2.0f;
            spec.q8_in_slot = 0;
            spec.q8_out_slot = lo_q8_slot;
            kernels::dense::gemv_silu_q8(xn.data, tokens, hc_dim, down_w, spec, q8_xn, nullptr,
                                         tail_rows > 0 ? inject_out : nullptr, cfg_.facts,
                                         cfg_.profile.precision.paths, c.stream);
        }
    } else {
        lo = c.alloc<__nv_bfloat16>(tokens, hc_lowrank);
        const bool emit_lo_q8 = !c.is_measuring() && want_lo_q8;
        const kernels::dense::Q8Scratch q8_lo =
            emit_lo_q8 ? kernels::dense::q8_1_scratch(lo_q8_slot) : kernels::dense::Q8Scratch{};
        if (hc.has_merged_down_inject()) {
            auto raw = run_linear_bf16_prepared(c, hc.down_inject, xn, q8_xn);
            if (!c.is_measuring()) {
                lo_q8 = kernels_q4::hc_silu_div_and_inject(
                    raw.data, nullptr, lo.data, inject_out, tokens, hc_lowrank, hc_count, true,
                    c.stream, q8_lo.qs, q8_lo.ds);
            }
        } else {
            if (!q8_xn && inject_out != nullptr && hc.inject.data != nullptr) {
                q8_xn = prepare_shared_x(c, xn, {&hc.down, &hc.inject});
            }
            const QuantAct qx_hc =
                (inject_out != nullptr && hc.inject.data != nullptr)
                    ? prepare_prefill_act(c, xn, {&hc.down, &hc.inject})
                    : QuantAct{};
            auto raw_lo = run_linear_bf16_prepared(c, hc.down, xn, q8_xn, &qx_hc);
            nn::Tensor<__nv_bfloat16> raw_inj{};
            if (inject_out != nullptr && hc.inject.data != nullptr) {
                raw_inj = run_linear_bf16_prepared(c, hc.inject, xn, q8_xn, &qx_hc);
            }
            if (!c.is_measuring()) {
                lo_q8 = kernels_q4::hc_silu_div_and_inject(
                    raw_lo.data, raw_inj.data, lo.data, inject_out, tokens, hc_lowrank, hc_count,
                    false, c.stream, q8_lo.qs, q8_lo.ds);
            }
        }
    }

    if (use_fused_up) {
        if (!c.is_measuring()) {
            kernels::dense::GatedMixSpec spec{};
            spec.groups = hc_count;
            spec.group_dim = hidden;
            spec.q8_in_slot = lo_q8_slot;
            spec.q8_out_slot = 0;
            spec.emit_q8 = emit_x_q8;
            if (taps != nullptr && num_taps > 0 && tap_slot >= 0 && tap_slot < num_taps) {
                spec.tap_out = taps;
                spec.tap_row_elems = static_cast<std::size_t>(num_taps) * hidden;
                spec.tap_col_offset = static_cast<std::size_t>(tap_slot) * hidden;
            }
            kernels::dense::gemv_gated_mix(lo.data, xn.data, tokens, hc_lowrank, hc.up, spec,
                                           lo_q8, mixed.data, cfg_.facts,
                                           cfg_.profile.precision.paths, c.stream);
        }
        x_q8_ready = emit_x_q8;
    } else {
        auto gate = run_linear_bf16_prepared(c, hc.up, lo, lo_q8, nullptr, lo_q8_slot);
        if (!c.is_measuring()) {
            const kernels::dense::Q8Scratch q8_x =
                emit_x_q8 ? kernels::dense::q8_1_scratch(0) : kernels::dense::Q8Scratch{};
            x_q8_ready = kernels_q4::hc_pre_mix(xn.data, gate.data, mixed.data, tokens, hidden,
                                                hc_count, c.stream, taps, num_taps, tap_slot,
                                                q8_x.qs, q8_x.ds);
        }
    }
    return mixed;
}

void Qwen4Runtime::run_ple_layer(nn::Ctx& c, const LayerWeights& lw,
                                 nn::Tensor<__nv_bfloat16> hc_state, int tokens,
                                 bool record_snapshots) const {
    if (!state_->has_ple || !lw.ple.valid() || tokens <= 0) return;

    const PleParams& pp = weights_->ple_table.params();
    const int hidden = model_.hidden;
    const int hc_count = model_.hc_count > 0 ? model_.hc_count : k_hc_count;
    const int hc_dim = hc_count * hidden;

    auto tmp = c.scope();
    auto ple_emb = c.alloc<__nv_bfloat16>(tokens, pp.embed_dim);
    if (!c.is_measuring()) {
        const weights::Storage st = weights_->ple_table.storage();
        if (const auto dfmt = model::storage_to_dense(st); dfmt.has_value()) {
            weights::Dense raw_d{state_->ple_dev_raw.data(), nullptr, nullptr, nullptr,
                                 tokens * pp.n_heads,        pp.head_dim, 0,   *dfmt};
            kernels::dense::dequant_rows(raw_d, ple_emb.data, c.stream);
        } else {
            kernels_q4::dequant_ple_scalar(state_->ple_dev_raw.data(), st,
                                           weights_->ple_table.fp8_scale(),
                                           tokens * pp.embed_dim, ple_emb.data, c.stream);
        }
    }

    const bool q8_ple = prepare_shared_x(c, ple_emb, {&lw.ple.key, &lw.ple.value});
    const QuantAct qx_ple = prepare_prefill_act(c, ple_emb, {&lw.ple.key, &lw.ple.value});
    auto key = run_linear_bf16_prepared(c, lw.ple.key, ple_emb, q8_ple, &qx_ple);
    auto val = run_linear_bf16_prepared(c, lw.ple.value, ple_emb, q8_ple, &qx_ple);
    auto query = c.alloc<__nv_bfloat16>(tokens, hc_dim);
    auto gated = c.alloc<__nv_bfloat16>(tokens, hc_dim);
    auto gated_norm = c.alloc<__nv_bfloat16>(tokens, hc_dim);

    if (!c.is_measuring()) {
        kernels_q4::grouped_rms_norm_bf16(key.data, lw.ple.norm_key, key.data, tokens, hc_count,
                                          hidden, model_.rms_norm_eps, c.stream);
        kernels_q4::grouped_rms_norm_bf16(hc_state.data, lw.ple.norm_query, query.data, tokens,
                                          hc_count, hidden, model_.rms_norm_eps, c.stream);
        kernels_q4::ple_gate_value(key.data, query.data, val.data, gated.data, tokens, hc_count,
                                   hidden, c.stream);
        kernels_q4::grouped_rms_norm_bf16(gated.data, lw.ple.norm_conv, gated_norm.data, tokens,
                                          hc_count, hidden, model_.rms_norm_eps, c.stream);
        const int snap_tok = record_snapshots ? std::max(0, tokens - 1) : 0;
        if (state_->batch_count > 0) {
            for (int row = 0; row < tokens; ++row) {
                auto* conv = batch_sequence(row).ple_conv;
                const std::size_t off = static_cast<std::size_t>(row) * hc_dim;
                kernels_q4::ple_dilated_conv1d_silu_add(
                    gated_norm.data + off, gated.data + off, lw.ple.conv_w, conv, conv,
                    hc_state.data + off, 1, hc_dim, pp.conv_k, pp.ngram_size, c.stream,
                    nullptr, -1, 0);
            }
        } else {
            kernels_q4::ple_dilated_conv1d_silu_add(
                gated_norm.data, gated.data, lw.ple.conv_w, state_->seq->ple_conv, state_->seq->ple_conv,
                hc_state.data, tokens, hc_dim, pp.conv_k, pp.ngram_size, c.stream,
                record_snapshots ? state_->ple_conv_snap : nullptr, -1, snap_tok);
        }
    }
}

nn::Tensor<__nv_bfloat16> Qwen4Runtime::run_gdn_layer(nn::Ctx& c, const LayerWeights& lw,
                                                      int gdn_idx,
                                                      nn::Tensor<const __nv_bfloat16> x,
                                                      bool x_q8_ready, bool is_prefill,
                                                      bool record_snapshots) const {
    const int tokens = x.rows;
    const int hidden = model_.hidden;
    const kernels::gdn::Shape shape{
        .k_heads = model_.gdn_k_heads > 0 ? model_.gdn_k_heads : k_gdn_k_heads,
        .v_heads = model_.gdn_v_heads > 0 ? model_.gdn_v_heads : k_gdn_v_heads,
        .head_dim = model_.gdn_head_dim > 0 ? model_.gdn_head_dim : k_gdn_head_dim,
        .conv_k = model_.gdn_conv_k > 0 ? model_.gdn_conv_k : k_gdn_conv_k,
        .rms_eps = model_.rms_norm_eps,
        .head_map = lw.gdn.head_map,
    };
    const int qkv_dim = shape.qkv_dim();
    const int val_dim = shape.value_dim();
    const int key_dim = shape.key_dim();

    auto out = c.alloc<__nv_bfloat16>(tokens, hidden);
    auto tmp = c.scope();

    const bool q8_x =
        x_q8_ready ||
        prepare_shared_x(c, x,
                         {lw.gdn.qkv_z.data ? &lw.gdn.qkv_z : &lw.gdn.qkv,
                          lw.gdn.qkv_z.data ? nullptr : &lw.gdn.z,
                          lw.gdn.ba.data ? &lw.gdn.ba : &lw.gdn.b,
                          lw.gdn.ba.data ? nullptr : &lw.gdn.a});

    const QuantAct qx_gdn =
        is_prefill ? prepare_prefill_act(c, x,
                                         {lw.gdn.qkv_z.data ? &lw.gdn.qkv_z : &lw.gdn.qkv,
                                          lw.gdn.qkv_z.data ? nullptr : &lw.gdn.z,
                                          lw.gdn.ba.data ? &lw.gdn.ba : &lw.gdn.b,
                                          lw.gdn.ba.data ? nullptr : &lw.gdn.a})
                   : QuantAct{};

    const __nv_bfloat16* qkv_in = nullptr;
    const __nv_bfloat16* z_in = nullptr;
    int qkv_stride = qkv_dim;
    int z_stride = val_dim;
    const bool merged_qkvz = (lw.gdn.qkv_z.data != nullptr);
    if (merged_qkvz) {
        auto qkvz = run_linear_bf16_prepared(c, lw.gdn.qkv_z, x, q8_x, &qx_gdn);
        qkv_in = qkvz.data;
        z_in = qkvz.data ? (qkvz.data + qkv_dim) : nullptr;
        qkv_stride = qkv_dim + val_dim;
        z_stride = qkv_dim + val_dim;
    } else {
        auto qkv = run_linear_bf16_prepared(c, lw.gdn.qkv, x, q8_x, &qx_gdn);
        auto z = run_linear_bf16_prepared(c, lw.gdn.z, x, q8_x, &qx_gdn);
        qkv_in = qkv.data;
        z_in = z.data;
    }

    const bool merged_ba = (lw.gdn.ba.data != nullptr);
    nn::Tensor<__nv_bfloat16> ba{};
    nn::Tensor<__nv_bfloat16> b{};
    nn::Tensor<__nv_bfloat16> a{};
    if (merged_ba) {
        ba = run_linear_bf16_prepared(c, lw.gdn.ba, x, q8_x, &qx_gdn);
        if (tokens == 1) {
            b = {ba.data, 1, shape.v_heads};
            a = {ba.data ? ba.data + shape.v_heads : nullptr, 1, shape.v_heads};
        }
    } else {
        b = run_linear_bf16_prepared(c, lw.gdn.b, x, q8_x, &qx_gdn);
        a = run_linear_bf16_prepared(c, lw.gdn.a, x, q8_x, &qx_gdn);
    }

    auto qkv_conv = c.alloc<__nv_bfloat16>(tokens, qkv_dim);
    auto core_out = c.alloc<__nv_bfloat16>(tokens, val_dim);

    float* const conv_s = state_->seq->gdn_conv[static_cast<std::size_t>(gdn_idx)];
    float* const rec_s = state_->seq->gdn_rec[static_cast<std::size_t>(gdn_idx)];
    float* const conv_snap =
        record_snapshots ? state_->gdn_conv_snap[static_cast<std::size_t>(gdn_idx)] : nullptr;
    __half* const rec_snap =
        record_snapshots ? state_->gdn_rec_snap[static_cast<std::size_t>(gdn_idx)] : nullptr;
    const int snap_tok = record_snapshots ? std::max(0, tokens - 1) : 0;

    if (!c.is_measuring()) {
        if (state_->batch_count > 0) {
            for (int row = 0; row < tokens; ++row) {
                auto* conv = batch_sequence(row).gdn_conv[static_cast<std::size_t>(gdn_idx)];
                kernels::gdn::conv1d_silu(qkv_in + static_cast<std::size_t>(row) * qkv_stride,
                    lw.gdn.conv_w, conv, conv, qkv_conv.data + static_cast<std::size_t>(row) * qkv_dim,
                    1, qkv_dim, shape.conv_k, c.stream, nullptr, -1);
            }
        } else         if (merged_qkvz && tokens > 1) {
            kernels_q4::gdn_conv1d_silu_strided(qkv_in, qkv_stride, lw.gdn.conv_w, conv_s, conv_s,
                                                qkv_conv.data, tokens, qkv_dim, shape.conv_k,
                                                c.stream, conv_snap, -1, snap_tok);
        } else {
            kernels::gdn::conv1d_silu(qkv_in, lw.gdn.conv_w, conv_s, conv_s, qkv_conv.data, tokens,
                                      qkv_dim, shape.conv_k, c.stream, conv_snap, -1);
        }
    }

    const __nv_bfloat16* const q_ptr = qkv_conv.data;
    const __nv_bfloat16* const k_ptr = qkv_conv.data ? (qkv_conv.data + key_dim) : nullptr;
    const __nv_bfloat16* const v_ptr = qkv_conv.data ? (qkv_conv.data + 2 * key_dim) : nullptr;

    if (!is_prefill) {
        if (!c.is_measuring()) {
            const __nv_bfloat16* const a_ptr = merged_ba ? (ba.data + shape.v_heads) : a.data;
            const __nv_bfloat16* const b_ptr = merged_ba ? ba.data : b.data;
            const int ba_stride = merged_ba ? (2 * shape.v_heads) : shape.v_heads;
            if (state_->batch_count > 0) {
                for (int row = 0; row < tokens; ++row) {
                    auto* rec = batch_sequence(row).gdn_rec[static_cast<std::size_t>(gdn_idx)];
                    const auto qoff = static_cast<std::size_t>(row) * qkv_dim;
                    const auto boff = static_cast<std::size_t>(row) * ba_stride;
                    kernels::gdn::recurrent_step_fused_snap16(
                        shape, q_ptr + qoff, k_ptr + qoff, v_ptr + qoff, qkv_dim, qkv_dim, qkv_dim,
                        a_ptr + boff, b_ptr + boff, lw.gdn.a_log, lw.gdn.dt_bias, lw.gdn.a_is_neg_exp,
                        rec, rec, core_out.data + static_cast<std::size_t>(row) * val_dim, 1, c.stream,
                        nullptr, -1, 0, ba_stride);
                }
            } else {
                kernels::gdn::recurrent_step_fused_snap16(
                    shape, q_ptr, k_ptr, v_ptr, qkv_dim, qkv_dim, qkv_dim, a_ptr, b_ptr, lw.gdn.a_log,
                    lw.gdn.dt_bias, lw.gdn.a_is_neg_exp, rec_s, rec_s, core_out.data, tokens, c.stream,
                    rec_snap, -1, snap_tok, ba_stride);
            }
        }
    } else {
        auto g_buf = c.alloc<float>(tokens, shape.v_heads);
        auto beta_buf = c.alloc<float>(tokens, shape.v_heads);
        const std::size_t wy_bytes = kernels::gdn::prefill_workspace_bytes(shape, tokens);
        auto wy_buf =
            wy_bytes > 0 ? c.alloc<uint8_t>(1, static_cast<int>(wy_bytes)) : nn::Tensor<uint8_t>{};
        if (!c.is_measuring()) {
            if (merged_ba && tokens > 1) {
                kernels_q4::gdn_compute_gates_strided(ba.data, 2 * shape.v_heads, lw.gdn.a_log,
                                                      lw.gdn.dt_bias, tokens, shape.v_heads,
                                                      g_buf.data, beta_buf.data, c.stream,
                                                      lw.gdn.a_is_neg_exp);
            } else {
                kernels::gdn::compute_gates(a.data, b.data, lw.gdn.a_log, lw.gdn.dt_bias, tokens,
                                            shape.v_heads, g_buf.data, beta_buf.data, c.stream,
                                            lw.gdn.a_is_neg_exp);
            }
            kernels::gdn::prefill(shape, q_ptr, k_ptr, v_ptr, qkv_dim, qkv_dim, qkv_dim, g_buf.data,
                                  beta_buf.data, rec_s, rec_s, core_out.data, tokens, c.stream,
                                  wy_buf.data, wy_bytes);
        }
    }

    bool out_q8 = false;
    if (!c.is_measuring()) {
        const bool use_strided_z = merged_qkvz && tokens > 1;
        if (!is_prefill && kernels::dense::can_prepare_q8_1(lw.gdn.out, tokens)) {
            const kernels::dense::Q8Scratch q8 = kernels::dense::q8_1_scratch();
            out_q8 = use_strided_z
                         ? kernels_q4::gdn_rms_norm_gated_sigmoid_strided_q8(
                               core_out.data, z_in, z_stride, lw.gdn.norm_w, tokens, shape.v_heads,
                               shape.head_dim, shape.rms_eps, core_out.data, q8.qs, q8.ds, c.stream)
                         : kernels::gdn::rms_norm_gated_sigmoid_q8(
                               core_out.data, z_in, lw.gdn.norm_w, tokens * shape.v_heads,
                               shape.head_dim, shape.rms_eps, core_out.data, q8.qs, q8.ds,
                               c.stream);
        } else if (use_strided_z) {
            kernels_q4::gdn_rms_norm_gated_sigmoid_strided(
                core_out.data, z_in, z_stride, lw.gdn.norm_w, tokens, shape.v_heads, shape.head_dim,
                shape.rms_eps, core_out.data, c.stream);
        } else {
            kernels::gdn::rms_norm_gated_sigmoid(core_out.data, z_in, lw.gdn.norm_w,
                                                 tokens * shape.v_heads, shape.head_dim,
                                                 shape.rms_eps, core_out.data, c.stream);
        }
    }
    run_linear_bf16_prepared(c, lw.gdn.out, core_out, out, out_q8);
    return out;
}

nn::Tensor<__nv_bfloat16> Qwen4Runtime::run_qsa_layer(nn::Ctx& c, const LayerWeights& lw,
                                                      int full_idx,
                                                      nn::Tensor<const __nv_bfloat16> x,
                                                      bool x_q8_ready, int pos0,
                                                      const int64_t* pos_dev,
                                                      const int32_t* mrope_thw, bool is_prefill,
                                                      bool sparse_qsa) const {
    const int tokens = x.rows;
    const int hidden = model_.hidden;
    const int q_heads = model_.q_heads;
    const int kv_heads = model_.kv_heads;
    const int head_dim = model_.head_dim;
    const int rotary_dim = model_.effective_rotary_dim();
    const int idx_q_heads = model_.indexer_q_heads > 0 ? model_.indexer_q_heads : k_idx_q_heads;
    const int idx_kv_heads = model_.indexer_kv_heads > 0 ? model_.indexer_kv_heads : k_idx_kv_heads;
    const int idx_hd = model_.indexer_head_dim > 0 ? model_.indexer_head_dim : k_idx_head_dim;
    const int idx_ratio =
        model_.indexer_compress_ratio > 0 ? model_.indexer_compress_ratio : k_idx_compress;
    const int idx_budget = model_.indexer_budget > 0 ? model_.indexer_budget : k_idx_budget;
    const int top_blocks = idx_budget / idx_ratio;

    const kernels::attn::GqaShape shape{
        .q_heads = q_heads,
        .kv_heads = kv_heads,
        .head_dim = head_dim,
    };

    auto out = c.alloc<__nv_bfloat16>(tokens, hidden);
    auto tmp = c.scope();

    const bool batch = state_->batch_count > 0;
    const int lanes = batch ? tokens : 1;
    const int lane_tokens = batch ? 1 : tokens;
    const bool use_sparse = top_blocks > 0 &&
        (is_prefill ? ((pos0 + tokens) > idx_budget) : (batch ? state_->batch_sparse != 0 : sparse_qsa));
    const bool need_idx_q = use_sparse || c.is_measuring();
    const bool q8_x =
        x_q8_ready ||
        prepare_shared_x(c, x,
                         {lw.qsa.qkv.data ? &lw.qsa.qkv : &lw.qsa.q,
                          lw.qsa.qkv.data ? nullptr : &lw.qsa.k,
                          lw.qsa.qkv.data ? nullptr : &lw.qsa.v,
                          lw.qsa.idx_qk.data ? &lw.qsa.idx_qk : (need_idx_q ? &lw.qsa.idx_q : nullptr),
                          lw.qsa.idx_qk.data ? nullptr : &lw.qsa.idx_k});

    const QuantAct qx_qsa =
        is_prefill
            ? prepare_prefill_act(c, x,
                                  {lw.qsa.qkv.data ? &lw.qsa.qkv : &lw.qsa.q,
                                   lw.qsa.qkv.data ? nullptr : &lw.qsa.k,
                                   lw.qsa.qkv.data ? nullptr : &lw.qsa.v,
                                   lw.qsa.idx_qk.data ? &lw.qsa.idx_qk
                                                      : (need_idx_q ? &lw.qsa.idx_q : nullptr),
                                   lw.qsa.idx_qk.data ? nullptr : &lw.qsa.idx_k})
            : QuantAct{};

    const int qg_dim = q_heads * head_dim * 2;
    const int kv_dim = kv_heads * head_dim;
    const bool merged_qkv = (lw.qsa.qkv.data != nullptr);
    const __nv_bfloat16* qg_ptr = nullptr;
    const __nv_bfloat16* k_src_ptr = nullptr;
    const __nv_bfloat16* v_src_ptr = nullptr;
    int qg_row_stride = qg_dim;
    int k_src_stride = kv_dim;
    int v_src_stride = kv_dim;
    nn::Tensor<__nv_bfloat16> k{};
    nn::Tensor<__nv_bfloat16> v{};
    if (merged_qkv) {
        auto qkv = run_linear_bf16_prepared(c, lw.qsa.qkv, x, q8_x, &qx_qsa);
        const int qkv_stride = qg_dim + 2 * kv_dim;
        qg_ptr = qkv.data;
        k_src_ptr = qkv.data ? (qkv.data + qg_dim) : nullptr;
        v_src_ptr = qkv.data ? (qkv.data + qg_dim + kv_dim) : nullptr;
        qg_row_stride = (tokens == 1) ? qg_dim : qkv_stride;
        k_src_stride = qkv_stride;
        v_src_stride = qkv_stride;
        if (tokens == 1 && (qg_dim & 7) == 0 && (kv_dim & 7) == 0) {
            k = {qkv.data ? qkv.data + qg_dim : nullptr, 1, kv_dim};
            v = {qkv.data ? qkv.data + qg_dim + kv_dim : nullptr, 1, kv_dim};
        } else {
            k = c.alloc<__nv_bfloat16>(tokens, kv_dim);
            v = c.alloc<__nv_bfloat16>(tokens, kv_dim);
        }
    } else {
        auto qg = run_linear_bf16_prepared(c, lw.qsa.q, x, q8_x, &qx_qsa);
        k = run_linear_bf16_prepared(c, lw.qsa.k, x, q8_x, &qx_qsa);
        v = run_linear_bf16_prepared(c, lw.qsa.v, x, q8_x, &qx_qsa);
        qg_ptr = qg.data;
        k_src_ptr = k.data;
        v_src_ptr = v.data;
    }

    const int idx_q_dim = idx_q_heads * idx_hd;
    const int idx_k_dim = idx_kv_heads * idx_hd;
    const bool merged_idx_qk = (lw.qsa.idx_qk.data != nullptr);
    const __nv_bfloat16* idx_src_ptr = nullptr;
    int idx_src_stride = idx_q_dim;
    nn::Tensor<__nv_bfloat16> q_idx{};
    nn::Tensor<__nv_bfloat16> k_idx{};
    if (merged_idx_qk) {
        auto qk_idx = run_linear_bf16_prepared(c, lw.qsa.idx_qk, x, q8_x, &qx_qsa);
        idx_src_ptr = qk_idx.data;
        idx_src_stride = idx_q_dim + idx_k_dim;
        if (tokens == 1 && (idx_q_dim & 7) == 0) {
            if (need_idx_q) q_idx = {qk_idx.data, 1, idx_q_dim};
            k_idx = {qk_idx.data ? qk_idx.data + idx_q_dim : nullptr, 1, idx_k_dim};
        } else {
            if (need_idx_q) q_idx = c.alloc<__nv_bfloat16>(tokens, idx_q_dim);
            k_idx = c.alloc<__nv_bfloat16>(tokens, idx_k_dim);
        }
    } else {
        if (need_idx_q) {
            q_idx = run_linear_bf16_prepared(c, lw.qsa.idx_q, x, q8_x, &qx_qsa);
            idx_src_ptr = q_idx.data;
        }
        k_idx = run_linear_bf16_prepared(c, lw.qsa.idx_k, x, q8_x, &qx_qsa);
    }

    auto q = c.alloc<__nv_bfloat16>(tokens, q_heads * head_dim);
    if (!c.is_measuring()) {
        if (batch) {
            SEPPIA_CHECK(head_dim <= 256 && idx_hd <= 128, "qwen4: unsupported batch attention shape");
            for (int row = 0; row < lanes; ++row) {
                const auto r = static_cast<std::size_t>(row);
                kernels_q4::qsa_qkv_prep_bf16(
                    qg_ptr + r * qg_row_stride, qg_row_stride, k_src_ptr + r * k_src_stride,
                    k_src_stride, v_src_ptr + r * v_src_stride, v_src_stride,
                    lw.qsa.q_norm, lw.qsa.k_norm, q.data + r * q_heads * head_dim,
                    k.data + r * kv_dim, v.data + r * kv_dim, 1, q_heads, kv_heads,
                    head_dim, rotary_dim, model_.rms_norm_eps, model_.rope_theta, 0,
                    pos_dev + 2 * row + 1, true, c.stream);
            }
        } else if (head_dim <= 256) {
            kernels_q4::qsa_qkv_prep_bf16(
                qg_ptr, qg_row_stride, k_src_ptr, k_src_stride, v_src_ptr, v_src_stride,
                lw.qsa.q_norm, lw.qsa.k_norm, q.data, k.data, v.data, tokens, q_heads, kv_heads,
                head_dim, rotary_dim, model_.rms_norm_eps, model_.rope_theta, pos_dev ? 0 : pos0,
                pos_dev ? (pos_dev + 1) : nullptr, mrope_thw == nullptr, c.stream);
            if (mrope_thw != nullptr) {
                kernels_q4::apply_imrope_neox_bf16(q.data, k.data, mrope_thw, tokens, q_heads,
                                                   kv_heads, head_dim, rotary_dim,
                                                   model_.rope_theta, c.stream);
            }
        } else {
            if (merged_qkv && tokens > 1) {
                auto qg_tmp = c.alloc<__nv_bfloat16>(tokens, qg_dim);
                kernels_q4::split_qkv_bf16(qg_ptr, qg_tmp.data, k.data, v.data, tokens, qg_dim,
                                           kv_dim, kv_dim, c.stream);
                kernels_q4::q_extract_rmsnorm(qg_tmp.data, lw.qsa.q_norm, q.data, tokens, q_heads,
                                              head_dim, model_.rms_norm_eps, c.stream);
            } else {
                kernels_q4::q_extract_rmsnorm(qg_ptr, lw.qsa.q_norm, q.data, tokens, q_heads,
                                              head_dim, model_.rms_norm_eps, c.stream);
            }
            kernels::norm::rms_norm(k.data, lw.qsa.k_norm, tokens * kv_heads, head_dim,
                                    model_.rms_norm_eps, k.data, c.stream);
            if (mrope_thw != nullptr) {
                kernels_q4::apply_imrope_neox_bf16(q.data, k.data, mrope_thw, tokens, q_heads,
                                                   kv_heads, head_dim, rotary_dim,
                                                   model_.rope_theta, c.stream);
            } else {
                kernels::rope::Args ra{};
                ra.q = q.data;
                ra.k = k.data;
                ra.tokens = tokens;
                ra.q_heads = q_heads;
                ra.kv_heads = kv_heads;
                ra.pos_offset = pos_dev ? 0 : pos0;
                ra.positions = pos_dev ? (pos_dev + 1) : nullptr;
                ra.pos_stride = 0;
                ra.params.theta = model_.rope_theta;
                ra.params.head_dim = head_dim;
                ra.params.rotary_dim = rotary_dim;
                kernels::rope::apply_neox(ra, c.stream);
            }
        }

        const bool copy_k_idx = merged_idx_qk && (k_idx.data != idx_src_ptr + idx_q_dim);
        if (batch) {
            for (int row = 0; row < lanes; ++row) {
                const auto r = static_cast<std::size_t>(row);
                const bool sparse = (state_->batch_sparse & (1u << row)) != 0;
                if (!sparse && !copy_k_idx) continue;
                kernels_q4::qsa_idx_prep_bf16(
                    idx_src_ptr + r * idx_src_stride, idx_src_stride, lw.qsa.idx_q_norm,
                    sparse ? q_idx.data + r * idx_q_dim : nullptr,
                    copy_k_idx ? k_idx.data + r * idx_k_dim : nullptr, 1, idx_q_heads,
                    idx_kv_heads, idx_hd, rotary_dim, model_.rms_norm_eps, model_.rope_theta,
                    0, pos_dev + 2 * row, sparse, copy_k_idx, c.stream);
            }
        } else if (idx_hd <= 128) {
            if (use_sparse || copy_k_idx) {
                kernels_q4::qsa_idx_prep_bf16(
                    idx_src_ptr, idx_src_stride, lw.qsa.idx_q_norm, use_sparse ? q_idx.data : nullptr,
                    copy_k_idx ? k_idx.data : nullptr, tokens, idx_q_heads, idx_kv_heads, idx_hd,
                    rotary_dim, model_.rms_norm_eps, model_.rope_theta, pos_dev ? 0 : pos0, pos_dev,
                    use_sparse, copy_k_idx, c.stream);
            }
        } else {
            if (copy_k_idx) {
                auto q_tmp = use_sparse ? q_idx : c.alloc<__nv_bfloat16>(tokens, idx_q_dim);
                kernels_q4::split_cols_bf16(idx_src_ptr, q_tmp.data, k_idx.data, tokens, idx_q_dim,
                                            idx_k_dim, c.stream);
            }
            if (use_sparse) {
                kernels::norm::rms_norm(q_idx.data, lw.qsa.idx_q_norm, tokens * idx_q_heads, idx_hd,
                                        model_.rms_norm_eps, q_idx.data, c.stream);
                kernels::rope::Args ira{};
                ira.q = q_idx.data;
                ira.tokens = tokens;
                ira.q_heads = idx_q_heads;
                ira.pos_offset = pos_dev ? 0 : pos0;
                ira.positions = pos_dev;
                ira.pos_stride = 0;
                ira.params.theta = model_.rope_theta;
                ira.params.head_dim = idx_hd;
                ira.params.rotary_dim = rotary_dim;
                kernels::rope::apply_neox(ira, c.stream);
            }
        }

        for (int row = 0; row < lanes; ++row) {
            const auto r = static_cast<std::size_t>(row);
            const auto& seq = batch ? batch_sequence(row) : *state_->seq;
            const int64_t* lane_pos = batch ? pos_dev + 2 * row : pos_dev;
            kernels::attn::GqaPackKv pk{};
            pk.format = state_->kv_fmt;
            pk.k = k.data + r * kv_dim;
            pk.v = v.data + r * kv_dim;
            pk.tokens = lane_tokens;
            pk.pos0 = pos_dev ? 0 : pos0;
            pk.pos_dev = lane_pos;
            pk.k_cache = seq.kv_k[full_idx];
            pk.v_cache = seq.kv_v[full_idx];
            pk.aux_cache = seq.kv_aux[full_idx];
            pk.k_sink = seq.kv_k_sink[full_idx];
            pk.v_sink = seq.kv_v_sink[full_idx];
            pk.k_win = seq.kv_k_win[full_idx];
            pk.v_win = seq.kv_v_win[full_idx];
            pk.shape = shape;
            kernels::attn::gqa_pack_kv(pk, c.stream);

            kernels::attn::QsaIndexAppend app{};
            app.k_raw = k_idx.data + r * idx_k_dim;
            app.k_norm_weight = lw.qsa.idx_k_norm;
            app.norm_eps = model_.rms_norm_eps;
            app.rotary_dim = rotary_dim;
            app.rope_theta = model_.rope_theta;
            app.head_dim = idx_hd;
            app.compress_ratio = idx_ratio;
            app.tokens = lane_tokens;
            app.pos0 = pos_dev ? 0 : pos0;
            app.pos_dev = lane_pos;
            app.k_raw_tail = seq.qsa_k_tail[full_idx];
            app.k_pool_fp8 = seq.qsa_k_pool[full_idx];
            kernels::attn::qsa_index_append(app, c.stream);
        }
    }

    auto attn_out = c.alloc<__nv_bfloat16>(tokens, q_heads * head_dim);
    const __nv_bfloat16* const gate_ptr = qg_ptr ? (qg_ptr + head_dim) : nullptr;
    const int gate_hs = 2 * head_dim;
    const int gate_rs = qg_row_stride;

    if (!is_prefill) {
        nn::Tensor<int32_t> sel_blocks{};
        nn::Tensor<int32_t> sel_counts{};
        nn::Workspace sel_ws{};
        if (use_sparse || c.is_measuring()) {
            sel_blocks = c.alloc<int32_t>(tokens, top_blocks);
            sel_counts = c.alloc<int32_t>(tokens, 1);
            sel_ws = c.alloc_ws(
                kernels::attn::qsa_index_select_scratch_bytes(tokens, state_->max_qsa_blocks));
        }
        auto dec_ws = c.alloc_ws(kernels::attn::gqa_decode_scratch_bytes(tokens, shape));

        if (!c.is_measuring()) {
            for (int row = 0; row < lanes; ++row) {
                const auto r = static_cast<std::size_t>(row);
                const auto& seq = batch ? batch_sequence(row) : *state_->seq;
                const int64_t* lane_pos = batch ? pos_dev + 2 * row : pos_dev;
                const bool lane_sparse = batch ? (state_->batch_sparse & (1u << row)) != 0 : use_sparse;
                if (lane_sparse) {
                    kernels::attn::QsaIndexSelect sel{};
                    sel.q_idx = q_idx.data + r * idx_q_dim;
                    sel.k_pool_fp8 = seq.qsa_k_pool[full_idx];
                    sel.m = lane_tokens;
                    sel.q_heads = idx_q_heads;
                    sel.head_dim = idx_hd;
                    sel.compress_ratio = idx_ratio;
                    sel.budget_tokens = idx_budget;
                    sel.pos0 = pos_dev ? 0 : pos0;
                    sel.pos_dev = lane_pos;
                    sel.max_blocks = state_->max_qsa_blocks;
                    sel.scratch = sel_ws.data;
                    sel.scratch_bytes = sel_ws.bytes;
                    sel.selected_blocks = sel_blocks.data;
                    sel.selected_counts = sel_counts.data;
                    kernels::attn::qsa_index_select(sel, c.stream);
                }

                kernels::attn::GqaDecode dec{};
                dec.q = q.data + r * q_heads * head_dim;
                dec.gate = gate_ptr + r * gate_rs;
                dec.gate_head_stride = gate_hs;
                dec.gate_row_stride = gate_rs;
                dec.m = lane_tokens;
                dec.format = state_->kv_fmt;
                dec.k_cache = seq.kv_k[full_idx];
                dec.v_cache = seq.kv_v[full_idx];
                dec.aux_cache = seq.kv_aux[full_idx];
                dec.k_sink = seq.kv_k_sink[full_idx];
                dec.v_sink = seq.kv_v_sink[full_idx];
                dec.k_win = seq.kv_k_win[full_idx];
                dec.v_win = seq.kv_v_win[full_idx];
                dec.pos0 = pos_dev ? 0 : pos0;
                dec.pos_dev = lane_pos;
                dec.max_ctx_tokens = state_->max_ctx;
                dec.selected_blocks = lane_sparse ? sel_blocks.data : nullptr;
                dec.top_blocks = lane_sparse ? top_blocks : 0;
                dec.compress_ratio = idx_ratio;
                dec.budget_tokens = idx_budget;
                dec.scratch = dec_ws.data;
                dec.scratch_bytes = dec_ws.bytes;
                dec.out = attn_out.data + r * q_heads * head_dim;
                dec.shape = shape;
                kernels::attn::gqa_decode(dec, c.stream);
            }
        }
    } else {
        constexpr int k_min_sel_slice = 16;
        constexpr std::size_t k_max_sel_scratch_bytes = std::size_t{32} << 20;
        nn::Tensor<int32_t> sel_blocks{};
        if ((use_sparse || c.is_measuring()) && top_blocks > 0) {
            sel_blocks = c.alloc<int32_t>(tokens, top_blocks);
        }
        if ((use_sparse || c.is_measuring()) && top_blocks > 0) {
            auto sel_sc = c.scope();
            const int blocks_for_alloc =
                c.is_measuring() ? state_->max_qsa_blocks
                                 : static_cast<int>((pos0 + tokens) / idx_ratio);
            const std::size_t full_sel_bytes =
                kernels::attn::qsa_index_select_scratch_bytes(tokens, blocks_for_alloc);
            const std::size_t min_sel_bytes = kernels::attn::qsa_index_select_scratch_bytes(
                std::min(tokens, k_min_sel_slice), blocks_for_alloc);
            const std::size_t sel_ws_bytes =
                std::max(min_sel_bytes, std::min(full_sel_bytes, k_max_sel_scratch_bytes));
            auto sel_ws = c.alloc_ws(sel_ws_bytes);
            if (!c.is_measuring() && use_sparse && blocks_for_alloc > 0) {
                const std::size_t bytes_per_tok =
                    kernels::attn::qsa_index_select_scratch_bytes(1, blocks_for_alloc);
                int sel_slice = tokens;
                if (bytes_per_tok > 0) {
                    const int fit = static_cast<int>(sel_ws.bytes / bytes_per_tok);
                    sel_slice = std::clamp(fit, 1, tokens);
                    if (sel_slice >= k_min_sel_slice && sel_slice < tokens) {
                        sel_slice &= ~(k_min_sel_slice - 1);
                    }
                }
                for (int off = 0; off < tokens; off += sel_slice) {
                    const int m_sub = std::min(sel_slice, tokens - off);
                    kernels::attn::QsaIndexSelect sel{};
                    sel.q_idx = q_idx.data + static_cast<std::size_t>(off) * idx_q_heads * idx_hd;
                    sel.k_pool_fp8 = state_->seq->qsa_k_pool[full_idx];
                    sel.m = m_sub;
                    sel.q_heads = idx_q_heads;
                    sel.head_dim = idx_hd;
                    sel.compress_ratio = idx_ratio;
                    sel.budget_tokens = idx_budget;
                    sel.pos0 = pos0 + off;
                    sel.pos_dev = nullptr;
                    sel.max_blocks = blocks_for_alloc;
                    sel.scratch = sel_ws.data;
                    sel.scratch_bytes = sel_ws.bytes;
                    sel.selected_blocks =
                        sel_blocks.data + static_cast<std::size_t>(off) * top_blocks;
                    sel.selected_counts = nullptr;
                    kernels::attn::qsa_index_select(sel, c.stream);
                }
            }
        }
        if (!c.is_measuring()) {
            kernels::attn::GqaPrefill pre{};
            pre.q = q.data;
            pre.gate = gate_ptr;
            pre.gate_head_stride = gate_hs;
            pre.gate_row_stride = gate_rs;
            pre.format = state_->kv_fmt;
            pre.k_cache = state_->seq->kv_k[full_idx];
            pre.v_cache = state_->seq->kv_v[full_idx];
            pre.aux_cache = state_->seq->kv_aux[full_idx];
            pre.k_sink = state_->seq->kv_k_sink[full_idx];
            pre.v_sink = state_->seq->kv_v_sink[full_idx];
            pre.k_win = state_->seq->kv_k_win[full_idx];
            pre.v_win = state_->seq->kv_v_win[full_idx];
            pre.tokens = tokens;
            pre.pos0 = pos0;
            pre.kv_len = pos0 + tokens;
            pre.selected_blocks = use_sparse ? sel_blocks.data : nullptr;
            pre.top_blocks = use_sparse ? top_blocks : 0;
            pre.compress_ratio = idx_ratio;
            pre.budget_tokens = idx_budget;
            pre.out = attn_out.data;
            pre.shape = shape;
            kernels::attn::gqa_prefill(pre, c.stream);
        }
    }

    run_linear_bf16(c, lw.qsa.o, attn_out, out);
    return out;
}

void Qwen4Runtime::run_moe_and_combine(nn::Ctx& c, const LayerWeights& lw,
                                       nn::Tensor<const __nv_bfloat16> x, bool x_q8_ready,
                                       nn::Tensor<__nv_bfloat16> hc_state, const float* inject_w,
                                       const float* next_norm_w,
                                       nn::Tensor<__nv_bfloat16> hc_norm_out, bool want_next_hc_q8,
                                       bool& next_hc_q8_ready, bool is_prefill) const {
    const int tokens = x.rows;
    const int hidden = model_.hidden;
    const int hc_count = model_.hc_count > 0 ? model_.hc_count : k_hc_count;
    const kernels::moe::Shape shape = kernels::moe::Shape::from(model_);
    next_hc_q8_ready = false;

    auto tmp = c.scope();

    const bool piggyback_gate =
        !is_prefill && lw.moe.shared_gate_inp.format == weights::DenseFormat::bf16 &&
        lw.moe.shared_gate_inp.rows == 1 && lw.moe.shared_gate_inp.cols == shape.hidden &&
        shape.experts == 256 && shape.top_k == 8 && shape.hidden == 2048;

    auto shared_out = c.alloc<__nv_bfloat16>(tokens, lw.moe.shared_down.rows);
    auto shared_gate = c.alloc<__nv_bfloat16>(tokens, lw.moe.shared_gate_inp.rows);
    nn::Tensor<int32_t> top_idx{};
    nn::Tensor<int32_t> slot_idx{};
    nn::Tensor<float> top_wts{};
    nn::Tensor<__nv_bfloat16> up_act{};
    nn::Tensor<float> moe_acc{};
    const kernels::moe::cache::Table& cache = lw.moe.cache;
    if (!is_prefill) {
        top_idx = c.alloc<int32_t>(tokens, shape.top_k);
        slot_idx = cache.active() ? c.alloc<int32_t>(tokens, shape.top_k) : top_idx;
        top_wts = c.alloc<float>(tokens, shape.top_k);
        up_act = c.alloc<__nv_bfloat16>(tokens * shape.top_k, shape.inter);
        moe_acc = c.alloc<float>(tokens, hidden);
    }
    const cudaStream_t main_stream = c.stream;
    const bool fork_shared = !is_prefill && !c.is_measuring() && state_->aux_stream && cfg_.facts.sms >= 100;
    if (fork_shared) {
        state_->fork_event.record(main_stream);
        state_->fork_event.wait(state_->aux_stream.get());
        c.stream = state_->aux_stream.get();
    }
    {
        auto sh_sc = c.scope();
        const bool q8_x =
            x_q8_ready ||
            prepare_shared_x(c, x,
                             {&lw.moe.shared_gate, &lw.moe.shared_up,
                              piggyback_gate ? nullptr : &lw.moe.shared_gate_inp});
        if (!piggyback_gate) {
            run_linear_bf16_prepared(c, lw.moe.shared_gate_inp, x, shared_gate, q8_x);
        }
        bool gate_q8_ready = false;
        int gate_q8_slot = 0;
        nn::Tensor<__nv_bfloat16> gate_buf{nullptr, tokens, lw.moe.shared_gate.rows};
        const bool want_gate_q8 = kernels::dense::can_prepare_q8_1(lw.moe.shared_down, tokens) &&
                                  kernels::dense::can_gemv_swiglu_q8(lw.moe.shared_gate,
                                                                     lw.moe.shared_up, tokens);
        if (q8_x &&
            kernels::dense::supports_gemv_swiglu(lw.moe.shared_gate, lw.moe.shared_up, tokens)) {
            gate_q8_ready = want_gate_q8;
            gate_q8_slot = want_gate_q8 ? 1 : 0;
            if (!want_gate_q8) {
                gate_buf = c.alloc<__nv_bfloat16>(tokens, lw.moe.shared_gate.rows);
            }
            if (!c.is_measuring()) {
                (void)kernels::dense::gemv_swiglu_bf16_prepared(
                    x.data, tokens, x.cols, lw.moe.shared_gate, lw.moe.shared_up, gate_buf.data,
                    cfg_.facts, cfg_.profile.precision.paths, c.stream, 0,
                    want_gate_q8 ? gate_q8_slot : -1);
            }
        } else {
            const QuantAct qx_sh =
                is_prefill ? prepare_prefill_act(c, x, {&lw.moe.shared_gate, &lw.moe.shared_up})
                           : QuantAct{};
            gate_buf = run_linear_bf16_prepared(c, lw.moe.shared_gate, x, q8_x, &qx_sh);
            auto up_sc = c.scope();
            auto up_buf = run_linear_bf16_prepared(c, lw.moe.shared_up, x, q8_x, &qx_sh);
            if (!c.is_measuring()) {
                kernels::norm::swiglu_split(gate_buf.data, up_buf.data, gate_buf.data,
                                              gate_buf.numel(), c.stream);
            }
        }
        run_linear_bf16_prepared(c, lw.moe.shared_down, gate_buf, shared_out, gate_q8_ready, nullptr,
                                 gate_q8_slot);
    }
    if (fork_shared) {
        state_->join_event.record(state_->aux_stream.get());
        c.stream = main_stream;
    }

    if (!is_prefill) {
        if (!c.is_measuring()) {
            kernels::dense::Router rcall{};
            rcall.x_bf16 = x.data;
            rcall.m = tokens;
            rcall.w_bf16 = lw.moe.router_w;
            rcall.idx = top_idx.data;
            rcall.wts = top_wts.data;
            rcall.hidden = shape.hidden;
            rcall.experts = shape.experts;
            rcall.top_k = shape.top_k;
            rcall.workspace = kernels::dense::Workspace{
                state_->router_scratch, state_->router_scratch_bytes, state_->router_counters,
                state_->router_counter_bytes};
            rcall.use_softmax = true;
            if (piggyback_gate) {
                rcall.extra_row_w_bf16 = lw.moe.shared_gate_inp.data;
                rcall.extra_row_out_bf16 = shared_gate.data;
            }
            kernels::dense::router(rcall, cfg_.facts, cfg_.profile.precision.paths, c.stream);
            if (cache.active()) {
                kernels::moe::cache::remap(cache, top_idx.data, tokens * shape.top_k,
                                           slot_idx.data, c.stream);
                kernels::moe::cache::fill(cache, cfg_.facts.sms, c.stream);
            }

            const auto* x_u16 = reinterpret_cast<const uint16_t*>(x.data);
            auto* act_u16 = reinterpret_cast<uint16_t*>(up_act.data);
            kernels::moe::up(x_u16, tokens, slot_idx.data, lw.moe.experts, act_u16, cfg_.facts,
                             cfg_.profile.precision.paths, c.stream, shape);

            kernels::moe::Workspace mws{state_->moe_scratch, state_->moe_scratch_bytes,
                                        state_->moe_counters, state_->moe_counter_bytes};
            kernels::moe::down(act_u16, tokens, slot_idx.data, top_wts.data, lw.moe.experts, nullptr,
                               nullptr, moe_acc.data, nullptr, mws, cfg_.facts,
                               cfg_.profile.precision.paths, c.stream, shape);
            if (fork_shared) state_->join_event.wait(main_stream);
            const bool emit_q8 = want_next_hc_q8 && next_norm_w != nullptr &&
                                 hc_norm_out.data != nullptr;
            const kernels::dense::Q8Scratch q8 =
                emit_q8 ? kernels::dense::q8_1_scratch() : kernels::dense::Q8Scratch{};
            next_hc_q8_ready = kernels_q4::hc_post_combine(
                hc_state.data, moe_acc.data, nullptr, shared_out.data, shared_gate.data, inject_w,
                next_norm_w, hc_norm_out.data, tokens, hidden, hc_count, model_.rms_norm_eps,
                c.stream, emit_q8 ? q8.qs : nullptr, emit_q8 ? q8.ds : nullptr);
        }
        return;
    }

    auto moe_bf16 = c.alloc<__nv_bfloat16>(tokens, hidden);
    const nn::MoE moe{lw.moe.experts, lw.moe.router_w, nullptr, &cfg_.facts,
                      &cfg_.profile.precision.paths, shape};
    moe.prefill(c, x, nullptr, moe_bf16, {}, cache.active() ? &cache : nullptr, true);

    if (!c.is_measuring()) {
        kernels_q4::hc_post_combine(hc_state.data, nullptr, moe_bf16.data, shared_out.data,
                                    shared_gate.data, inject_w, next_norm_w, hc_norm_out.data,
                                    tokens, hidden, hc_count, model_.rms_norm_eps, c.stream);
    }
}

void Qwen4Runtime::run_layer(nn::Ctx& c, int layer_idx, nn::Tensor<__nv_bfloat16> hc_state,
                             nn::Tensor<__nv_bfloat16> hc_norm, bool& hc_norm_valid,
                             bool& hc_q8_valid, const float* next_norm_w, bool want_next_hc_q8,
                             int pos0, const int64_t* pos_dev, const int32_t* mrope_thw,
                             bool is_prefill, bool sparse_qsa, bool record_snapshots,
                             uint16_t* taps_out) const {
    const LayerWeights& lw = weights_->layers[static_cast<std::size_t>(layer_idx)];
    const int tokens = hc_state.rows;
    const int hidden = model_.hidden;
    const int hc_count = model_.hc_count > 0 ? model_.hc_count : k_hc_count;
    const int full_iv = model_.full_attn_interval > 0 ? model_.full_attn_interval : k_full_interval;

    if (lw.has_ple) {
        run_ple_layer(c, lw, hc_state, tokens, record_snapshots);
        hc_norm_valid = false;
        hc_q8_valid = false;
    }

    const int prev_slot =
        (layer_idx > 0) ? tap_slot_[static_cast<std::size_t>(layer_idx - 1)] : -1;
    uint16_t* const attn_taps = (prev_slot >= 0) ? taps_out : nullptr;

    {
        auto sc = c.scope();
        auto inj = c.alloc<float>(tokens, hc_count);
        const bool want_attn_q8 =
            !is_prefill &&
            (lw.full_attn
                 ? any_dp4a_weight(tokens,
                                   {lw.qsa.qkv.data ? &lw.qsa.qkv : &lw.qsa.q,
                                    lw.qsa.qkv.data ? nullptr : &lw.qsa.k,
                                    lw.qsa.qkv.data ? nullptr : &lw.qsa.v,
                                    lw.qsa.idx_qk.data ? &lw.qsa.idx_qk : &lw.qsa.idx_k})
                 : any_dp4a_weight(tokens,
                                   {lw.gdn.qkv_z.data ? &lw.gdn.qkv_z : &lw.gdn.qkv,
                                    lw.gdn.qkv_z.data ? nullptr : &lw.gdn.z,
                                    lw.gdn.ba.data ? &lw.gdn.ba : &lw.gdn.b}));
        bool x_q8_ready = false;
        auto x = run_hc_mix(c, lw.hc_attn, hc_state,
                            hc_norm_valid ? nn::Tensor<const __nv_bfloat16>(hc_norm)
                                          : nn::Tensor<const __nv_bfloat16>{},
                            inj.data, hc_q8_valid, want_attn_q8, attn_taps, num_taps_, prev_slot,
                            x_q8_ready);
        auto attn_out =
            lw.full_attn
                ? run_qsa_layer(c, lw, full_attn_index(layer_idx, full_iv), x, x_q8_ready, pos0,
                                pos_dev, mrope_thw, is_prefill, sparse_qsa)
                : run_gdn_layer(c, lw, gdn_index(layer_idx, full_iv), x, x_q8_ready, is_prefill,
                                record_snapshots);
        hc_q8_valid = false;
        if (!c.is_measuring()) {
            const bool emit_mlp_q8 = !is_prefill && hc_down_is_dp4a(lw.hc_mlp, tokens);
            const kernels::dense::Q8Scratch q8 =
                emit_mlp_q8 ? kernels::dense::q8_1_scratch() : kernels::dense::Q8Scratch{};
            hc_q8_valid = kernels_q4::hc_post_combine(
                hc_state.data, nullptr, attn_out.data, nullptr, nullptr, inj.data, lw.hc_mlp.norm,
                hc_norm.data, tokens, hidden, hc_count, model_.rms_norm_eps, c.stream,
                emit_mlp_q8 ? q8.qs : nullptr, emit_mlp_q8 ? q8.ds : nullptr);
        }
        hc_norm_valid = true;
    }

    {
        auto sc = c.scope();
        auto inj = c.alloc<float>(tokens, hc_count);
        const bool want_mlp_q8 =
            !is_prefill && any_dp4a_weight(tokens, {&lw.moe.shared_gate, &lw.moe.shared_up});
        bool x_q8_ready = false;
        auto x = run_hc_mix(c, lw.hc_mlp, hc_state, hc_norm, inj.data, hc_q8_valid, want_mlp_q8,
                            nullptr, 0, -1, x_q8_ready);
        bool next_q8 = false;
        run_moe_and_combine(c, lw, x, x_q8_ready, hc_state, inj.data, next_norm_w,
                            next_norm_w ? hc_norm : nn::Tensor<__nv_bfloat16>{}, want_next_hc_q8,
                            next_q8, is_prefill);
        hc_norm_valid = (next_norm_w != nullptr);
        hc_q8_valid = hc_norm_valid && next_q8;
    }
}

void Qwen4Runtime::seal_step_all_layers(int m, const int64_t* positions) const {
    if (!kv::is_sealed(state_->kv_fmt) || state_->num_full <= 0) return;
    kernels::attn::GqaSealStep st{};
    st.format = state_->kv_fmt;
    st.pos = positions ? positions : state_->dev_pos;
    st.m = m;
    st.layers = state_->num_full;
    for (int f = 0; f < state_->num_full; ++f) {
        st.k_cache[f] = state_->seq->kv_k[f];
        st.v_cache[f] = state_->seq->kv_v[f];
        st.aux_cache[f] = state_->seq->kv_aux[f];
        st.k_win[f] = state_->seq->kv_k_win[f];
        st.v_win[f] = state_->seq->kv_v_win[f];
    }
    st.shape = kernels::attn::GqaShape{
        .q_heads = model_.q_heads,
        .kv_heads = model_.kv_heads,
        .head_dim = model_.head_dim,
    };
    kernels::attn::gqa_seal_step(st, stream_.get());
}

void Qwen4Runtime::emit_decode_full(nn::Ctx& c, int m, bool record_snapshots,
                                    bool sparse_qsa) const {
    const int hidden = model_.hidden;
    const int hc_count = model_.hc_count > 0 ? model_.hc_count : k_hc_count;
    const int hc_dim = hc_count * hidden;

    nn::Tensor<__nv_bfloat16> hc_state{state_->dev_hc_mid, m, hc_dim};
    {
        auto sc = c.scope();
        nn::Tensor<__nv_bfloat16> emb_out{};
        if (weights_->embed_on_host) {
            emb_out = nn::Tensor<__nv_bfloat16>{state_->dev_embed_stage, m, hidden};
        } else {
            nn::Embedding emb{};
            emb.table = weights_->embed;
            emb.paths = &cfg_.profile.precision.paths;
            emb_out = emb(c, state_->dev_tokens, m);
        }
        if (!c.is_measuring()) {
            kernels_q4::broadcast_hc_init(emb_out.data, hc_state.data, m, hidden, hc_count,
                                          c.stream);
        }
    }

    auto hc_norm = c.alloc<__nv_bfloat16>(m, hc_dim);
    bool hc_norm_valid = false;
    bool hc_q8_valid = false;
    for (int il = 0; il < model_.num_layers; ++il) {
        run_layer(c, il, hc_state, hc_norm, hc_norm_valid, hc_q8_valid,
                  next_layer_norm_w(il, model_.num_layers, true),
                  next_layer_wants_hc_q8(il, model_.num_layers, true, m), 0, state_->dev_pos,
                  nullptr, false, sparse_qsa, record_snapshots, state_->dev_taps);
    }
    if (!c.is_measuring()) {
        if (state_->batch_count > 0) {
            Sequence* const saved = state_->seq;
            for (int row = 0; row < m; ++row) {
                state_->seq = &batch_sequence(row);
                seal_step_all_layers(1, state_->dev_pos + 2 * row);
            }
            state_->seq = saved;
        } else {
            seal_step_all_layers(m);
        }
    }

    const int last_slot = tap_slot_[static_cast<std::size_t>(model_.num_layers - 1)];
    uint16_t* const head_taps = (last_slot >= 0) ? state_->dev_taps : nullptr;
    bool dummy_q8 = false;
    auto final_h = run_hc_mix(c, weights_->hc_head, hc_state,
                              hc_norm_valid ? nn::Tensor<const __nv_bfloat16>(hc_norm)
                                            : nn::Tensor<const __nv_bfloat16>{},
                              nullptr, hc_q8_valid, false, head_taps, num_taps_, last_slot,
                              dummy_q8);
    make_lm_head().forward(c, final_h, {state_->dev_logits, m, model_.vocab_size});
}

const float* Qwen4Runtime::run_decode_impl(int m, bool allow_graph, bool record_snapshots) {
    SEPPIA_CHECK(m >= 1 && m <= k_max_decode_m, "qwen4: decode width out of range");

    const std::span<const int32_t> tok_span(state_->last_set_tokens.data(),
                                            static_cast<std::size_t>(m));
    stage_embed_if_host(tok_span);
    if (state_->has_ple) {
        const int n_prev = std::max(0, weights_->ple_table.params().ngram_size - 1);
        const int hist_len = static_cast<int>(state_->seq->token_history.size());
        const int take = std::min(n_prev, hist_len);
        const std::span<const int32_t> prev_span(
            take > 0 ? (state_->seq->token_history.data() + (hist_len - take)) : nullptr,
            static_cast<std::size_t>(take));
        stage_ple_async(tok_span, prev_span);
        state_->ple_ready_event.wait(stream_.get());
    }

    const bool use_graph = allow_graph && graphs_enabled_;
    const int idx_budget = model_.indexer_budget > 0 ? model_.indexer_budget : k_idx_budget;
    const int idx_ratio =
        model_.indexer_compress_ratio > 0 ? model_.indexer_compress_ratio : k_idx_compress;
    const bool sparse_qsa = (state_->seq->cur_pos + m) > idx_budget && (idx_budget / idx_ratio) > 0;

    if (use_graph) {
        const GraphKey key{m, record_snapshots, sparse_qsa};
        const auto r = model::capture_or_replay(graphs_, key, stream_.get(), [&] {
            nn::Ctx c = nn::Ctx::over(state_->decode_scratch.data(),
                                      state_->decode_scratch.capacity_bytes(), stream_.get());
            emit_decode_full(c, m, record_snapshots, sparse_qsa);
        });
        if (r.status == model::GraphReplay::fallback) {
            nn::Ctx c = nn::Ctx::over(state_->decode_scratch.data(),
                                      state_->decode_scratch.capacity_bytes(), stream_.get());
            emit_decode_full(c, m, record_snapshots, sparse_qsa);
        }
        const bool ok = (r.status != model::GraphReplay::fallback);
        const char* err = r.error ? r.error : "capture_fallback";
        if (record_snapshots) {
            perf::state().spec_graph.hit(ok, err);
        } else {
            perf::state().decode_graph.hit(ok, err);
        }
    } else {
        if (!graphs_enabled_) {
            if (record_snapshots) {
                perf::state().spec_graph.hit(false, "disabled by config", false);
            } else {
                perf::state().decode_graph.hit(false, "disabled by config", false);
            }
        }
        nn::Ctx c = nn::Ctx::over(state_->decode_scratch.data(),
                                  state_->decode_scratch.capacity_bytes(), stream_.get());
        emit_decode_full(c, m, record_snapshots, sparse_qsa);
    }

    if (state_->has_ple) {
        state_->ple_consumed_event.record(stream_.get());
        state_->ple_dev_in_use = true;
    }

    return state_->dev_logits;
}

const float* Qwen4Runtime::decode_rows(std::span<const DecodeRow> rows) {
    const int m = static_cast<int>(rows.size());
    SEPPIA_CHECK(m > 0 && m <= parallel_slots(), "qwen4: invalid batch size");
    BatchGraphKey key{};
    std::array<int32_t, k_max_decode_m> tokens{};
    const int idx_budget = model_.indexer_budget > 0 ? model_.indexer_budget : k_idx_budget;
    for (int i = 0; i < m; ++i) {
        const auto& row = rows[static_cast<std::size_t>(i)];
        SEPPIA_CHECK(row.slot >= 0 && row.slot < parallel_slots() && row.position >= 0 &&
                     row.position < state_->max_ctx, "qwen4: invalid batch row");
        SEPPIA_CHECK(i == 0 || row.slot > rows[static_cast<std::size_t>(i - 1)].slot,
                     "qwen4: batch slots must be ordered and unique");
        state_->batch_slots[static_cast<std::size_t>(i)] = row.slot;
        key.slots |= 1u << row.slot;
        if (row.position + 1 > idx_budget) key.sparse |= 1u << i;
        tokens[static_cast<std::size_t>(i)] = row.token;
        state_->host_tokens_pinned[i] = row.token;
        state_->host_pos_pinned[2 * i] = row.position;
        state_->host_pos_pinned[2 * i + 1] = row.position;
    }
    CUDA_CHECK(cudaMemcpyAsync(state_->dev_tokens, state_->host_tokens_pinned,
        rows.size() * sizeof(int32_t), cudaMemcpyHostToDevice, stream_.get()));
    CUDA_CHECK(cudaMemcpyAsync(state_->dev_pos, state_->host_pos_pinned,
        2 * rows.size() * sizeof(int64_t), cudaMemcpyHostToDevice, stream_.get()));
    stage_embed_if_host(std::span<const int32_t>(tokens).first(rows.size()));
    stage_batch_ple(rows);
    if (state_->has_ple) state_->ple_ready_event.wait(stream_.get());
    state_->batch_count = m;
    state_->batch_sparse = key.sparse;
    const auto emit = [&] {
        nn::Ctx c = nn::Ctx::over(state_->decode_scratch.data(),
                                  state_->decode_scratch.capacity_bytes(), stream_.get());
        emit_decode_full(c, m, false);
    };
    try {
        if (graphs_enabled_) {
            const auto r = model::capture_or_replay(batch_graphs_, key, stream_.get(), emit);
            if (r.status == model::GraphReplay::fallback) emit();
            perf::state().decode_graph.hit(r.status != model::GraphReplay::fallback,
                r.error ? r.error : "batch graph capture fallback");
        } else {
            emit();
            perf::state().decode_graph.hit(false, "disabled by config", false);
        }
    } catch (...) {
        state_->batch_count = 0;
        throw;
    }
    state_->batch_count = 0;
    if (state_->has_ple) {
        state_->ple_consumed_event.record(stream_.get());
        state_->ple_dev_in_use = true;
    }
    for (const auto& row : rows) {
        auto& seq = *state_->sequences[static_cast<std::size_t>(row.slot)];
        seq.token_history.resize(static_cast<std::size_t>(row.position));
        seq.token_history.push_back(row.token);
        seq.cur_pos = row.position + 1;
    }
    return state_->dev_logits;
}

PrefillResult Qwen4Runtime::prefill(const PrefillRequest& req, draft::Drafter* drafter) {
    const int total = static_cast<int>(req.tokens.size());
    SEPPIA_CHECK(total > 0, "qwen4::prefill: empty prompt");
    SEPPIA_CHECK(req.start_pos >= 0 && req.start_pos + total <= state_->max_ctx,
                 "qwen4::prefill: prompt exceeds max_ctx_tokens");

    draft::Drafter* const active_drafter = drafter != nullptr ? drafter : drafter_;
    const bool record_taps =
        req.record_taps && active_drafter != nullptr && active_drafter->has_taps() && num_taps_ > 0;

    const int chunk_cap = prefill_chunk_cap();
    const int hidden = model_.hidden;
    const int hc_count = model_.hc_count > 0 ? model_.hc_count : k_hc_count;
    const int hc_dim = hc_count * hidden;
    const int ple_layer = state_->has_ple ? model_.ple_layer_idx : -1;

    if (req.start_pos < static_cast<int>(state_->seq->token_history.size())) {
        state_->seq->token_history.resize(static_cast<std::size_t>(req.start_pos));
    }

    const bool has_images = !req.images.empty();
    const int full_len = req.start_pos + total;
    const int32_t img_pad_id = model_.ple_image_token_id > 0 ? model_.ple_image_token_id : 248056;
    std::vector<int32_t> mrope_thw;
    struct EncodedImage {
        int begin = 0;
        int end = 0;
        cuda::DeviceBuffer emb;
    };
    std::vector<EncodedImage> encoded_imgs;
    if (has_images) {
        mrope_thw.resize(static_cast<std::size_t>(full_len) * 3);
        int p = 0;
        std::size_t img_idx = 0;
        for (int c_pos = 0; c_pos < full_len;) {
            if (img_idx < req.images.size() && c_pos == req.images[img_idx].token_pos) {
                const PromptImage& im = req.images[img_idx++];
                const int ny = math::ceil_div(im.height_px, vk::k_tile_px);
                const int nx = math::ceil_div(im.width_px, vk::k_tile_px);
                const int n_im = ny * nx;
                for (int j = 0; j < n_im && c_pos + j < full_len; ++j) {
                    const std::size_t off = static_cast<std::size_t>(c_pos + j) * 3;
                    mrope_thw[off + 0] = p;
                    mrope_thw[off + 1] = p + j / nx;
                    mrope_thw[off + 2] = p + j % nx;
                }
                if (c_pos + n_im > req.start_pos && c_pos < full_len) {
                    SEPPIA_CHECK(vision_ != nullptr,
                                 "qwen4::prefill: prompt contains images but vision is disabled");
                    encoded_imgs.push_back(EncodedImage{
                        c_pos,
                        c_pos + n_im,
                        vision_->encode(im.rgb->data(), im.height_px, im.width_px),
                    });
                }
                c_pos += n_im;
                p += std::max(nx, ny);
            } else {
                const std::size_t off = static_cast<std::size_t>(c_pos) * 3;
                mrope_thw[off + 0] = p;
                mrope_thw[off + 1] = p;
                mrope_thw[off + 2] = p;
                ++p;
                ++c_pos;
            }
        }
        state_->seq->rope_pos_delta = static_cast<int64_t>(p) - static_cast<int64_t>(full_len);
    } else if (req.start_pos == 0) {
        state_->seq->rope_pos_delta = 0;
    }

    std::vector<int32_t> all_sanitized;
    if (has_images && draft::has_negative_tokens(req.tokens)) {
        draft::sanitize_tokens(req.tokens, all_sanitized, img_pad_id);
    }

    int done = 0;
    while (done < total) {
        if (req.cancel.is_requested()) {
            return PrefillResult{nullptr, done, true};
        }
        const int n = std::min(chunk_cap, total - done);
        const int pos0 = req.start_pos + done;
        const std::span<const int32_t> chunk_toks =
            req.tokens.subspan(static_cast<std::size_t>(done), static_cast<std::size_t>(n));
        const std::span<const int32_t> safe_toks =
            all_sanitized.empty()
                ? chunk_toks
                : std::span<const int32_t>(all_sanitized.data() + done, static_cast<std::size_t>(n));

        auto stage_chunk_ple = [&] {
            const int n_prev = std::max(0, weights_->ple_table.params().ngram_size - 1);
            const int hist_len = static_cast<int>(state_->seq->token_history.size());
            const int take = std::min(n_prev, hist_len);
            const std::span<const int32_t> prev_span(
                take > 0 ? (state_->seq->token_history.data() + (hist_len - take)) : nullptr,
                static_cast<std::size_t>(take));
            stage_ple_async(chunk_toks, prev_span);
            if (done + n < total) {
                const int next_n = std::min(chunk_cap, total - (done + n));
                const std::span<const int32_t> next_toks = req.tokens.subspan(
                    static_cast<std::size_t>(done + n), static_cast<std::size_t>(next_n));
                const int next_prev = std::min(n_prev, n);
                const std::span<const int32_t> next_prev_span(
                    next_prev > 0 ? (chunk_toks.data() + (n - next_prev)) : nullptr,
                    static_cast<std::size_t>(next_prev));
                pretouch_ple_async(next_toks, next_prev_span);
            }
        };
        if (state_->has_ple && ple_layer == 0) {
            stage_chunk_ple();
        }

        nn::Ctx c = nn::Ctx::over(state_->prefill_scratch.data(),
                                  state_->prefill_scratch.capacity_bytes(), stream_.get());
        auto hc_state = c.alloc<__nv_bfloat16>(n, hc_dim);
        auto hc_norm = c.alloc<__nv_bfloat16>(n, hc_dim);
        auto taps =
            record_taps ? c.alloc<uint16_t>(n, num_taps_ * hidden) : nn::Tensor<uint16_t>{};
        auto mrope_dev = has_images ? c.alloc<int32_t>(n, 3) : nn::Tensor<int32_t>{};
        if (has_images) {
            CUDA_CHECK(cudaMemcpyAsync(
                mrope_dev.data, mrope_thw.data() + static_cast<std::size_t>(pos0) * 3,
                static_cast<std::size_t>(n) * 3 * sizeof(int32_t), cudaMemcpyHostToDevice,
                c.stream));
        }
        {
            auto sc = c.scope();
            nn::Embedding emb{};
            emb.table = weights_->embed;
            emb.paths = &cfg_.profile.precision.paths;
            nn::Tensor<__nv_bfloat16> emb_out{};
            if (weights_->embed_on_host) {
                emb_out = emb.forward_host(c, safe_toks);
            } else {
                auto tok_dev = c.alloc<int32_t>(n, 1);
                CUDA_CHECK(cudaMemcpyAsync(tok_dev.data, safe_toks.data(),
                                           static_cast<std::size_t>(n) * sizeof(int32_t),
                                           cudaMemcpyHostToDevice, c.stream));
                emb_out = emb(c, tok_dev.data, n);
            }
            for (const EncodedImage& ei : encoded_imgs) {
                const int ov_lo = std::max(pos0, ei.begin);
                const int ov_hi = std::min(pos0 + n, ei.end);
                if (ov_lo < ov_hi) {
                    const std::size_t row_bytes =
                        static_cast<std::size_t>(hidden) * sizeof(__nv_bfloat16);
                    const auto* src = static_cast<const std::byte*>(ei.emb.data()) +
                                      static_cast<std::size_t>(ov_lo - ei.begin) * row_bytes;
                    auto* dst = reinterpret_cast<std::byte*>(emb_out.data) +
                                static_cast<std::size_t>(ov_lo - pos0) * row_bytes;
                    CUDA_CHECK(cudaMemcpyAsync(dst, src,
                                               static_cast<std::size_t>(ov_hi - ov_lo) * row_bytes,
                                               cudaMemcpyDeviceToDevice, c.stream));
                }
            }
            kernels_q4::broadcast_hc_init(emb_out.data, hc_state.data, n, hidden, hc_count,
                                          c.stream);
        }

        bool hc_norm_valid = false;
        bool hc_q8_valid = false;
        for (int il = 0; il < model_.num_layers; ++il) {
            if (il == ple_layer) {
                if (ple_layer > 0) stage_chunk_ple();
                state_->ple_ready_event.wait(stream_.get());
            }
            run_layer(c, il, hc_state, hc_norm, hc_norm_valid, hc_q8_valid,
                      next_layer_norm_w(il, model_.num_layers, false), false, pos0, nullptr,
                      has_images ? mrope_dev.data : nullptr, true, false, false,
                      record_taps ? taps.data : nullptr);
            if (state_->has_ple && il == ple_layer) {
                state_->ple_consumed_event.record(stream_.get());
                state_->ple_dev_in_use = true;
            }
        }

        const int last_slot = tap_slot_[static_cast<std::size_t>(model_.num_layers - 1)];
        if (record_taps && last_slot >= 0) {
            bool dummy_q8 = false;
            (void)run_hc_mix(c, weights_->hc_head, hc_state, {}, nullptr, false, false, taps.data,
                             num_taps_, last_slot, dummy_q8);
        }

        if (done + n == total) {
            auto last_hc = c.alloc<__nv_bfloat16>(1, hc_dim);
            kernels_q4::select_row_bf16(hc_state.data, n - 1, hc_dim, last_hc.data, c.stream);
            bool dummy_q8 = false;
            auto final_h = run_hc_mix(c, weights_->hc_head, last_hc, {}, nullptr, false, false,
                                      nullptr, 0, -1, dummy_q8);
            make_lm_head().forward(c, final_h, {state_->dev_logits, 1, model_.vocab_size});
        }

        if (active_drafter != nullptr) {
            const uint16_t* tap_ptr =
                record_taps
                    ? taps.data
                    : (wants_raw_hc_ ? reinterpret_cast<const uint16_t*>(hc_state.data) : nullptr);
            active_drafter->note_prompt(safe_toks, tap_ptr, pos0, c.stream);
        }

        state_->seq->token_history.insert(state_->seq->token_history.end(), chunk_toks.begin(),
                                     chunk_toks.end());
        done += n;
        state_->seq->cur_pos = pos0 + n;
    }

    if (has_images) {
        cuda::sync_setup(stream_.get());
        encoded_imgs.clear();
    }

    return PrefillResult{state_->dev_logits, done, false};
}

}  // namespace seppia::models::qwen4
