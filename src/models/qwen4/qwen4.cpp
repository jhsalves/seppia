#include "models/qwen4/qwen4.h"
#include "models/qwen4/mtp.h"
#include "models/qwen4/qwen4_internal.h"

#include "core/cuda/check.h"
#include "core/host/check.h"
#include "core/host/bump.h"
#include "core/host/math.h"
#include "models/common/weight_helpers.h"
#include "core/host/perf.h"
#include "models/common/registry.h"
#include "models/qwen4/qwen4_kernels.h"

#include <cuda_runtime.h>

#include <algorithm>
#include <cstdio>
#include <cstring>
#include <memory>
#include <utility>

namespace seppia::models::qwen4 {
namespace {

constexpr std::size_t k_align_bytes = model::k_align_bytes;
constexpr std::size_t k_max_ple_ring_bytes = std::size_t{24} << 20;

std::unique_ptr<ModelRuntime> create_qwen4(const RuntimeConfig& cfg, edit::Plan edit_plan) {
    return std::make_unique<Qwen4Runtime>(cfg, std::move(edit_plan));
}

void report_cache(const Weights& w) noexcept {
    kernels::moe::cache::Stats sum{};
    int layers = 0;
    for (const LayerWeights& lw : w.layers) {
        if (!lw.moe.cache.active()) continue;
        kernels::moe::cache::Stats s{};
        if (cudaMemcpy(&s, lw.moe.cache.stats, sizeof(s), cudaMemcpyDeviceToHost) != cudaSuccess) {
            return;
        }
        sum.hits += s.hits;
        sum.misses += s.misses;
        ++layers;
    }
    const unsigned long long loads = sum.hits + sum.misses;
    if (layers == 0 || loads == 0) return;
    std::fprintf(stderr,
                 "seppia[qwen4]: moe-cache hit rate %.1f%% (%llu hits, %llu misses, %d layers)\n",
                 100.0 * static_cast<double>(sum.hits) / static_cast<double>(loads), sum.hits,
                 sum.misses, layers);
}

}  // namespace

void register_family() { register_factory(ArchFamily::qwen4, &create_qwen4); }

Qwen4Runtime::Qwen4Runtime(const RuntimeConfig& cfg, edit::Plan edit_plan)
    : cfg_(cfg),
      model_(cfg.model.hidden > 0 ? cfg.model : ModelConfig::qwen4_35b_a3b()),
      edit_plan_(std::move(edit_plan)),
      stream_(cuda::OwnedStream::create(true)),
      state_(std::make_unique<State>()),
      graphs_enabled_(cfg.use_cuda_graphs) {
    state_->sequences.push_back(std::make_unique<Sequence>());
    state_->seq = state_->sequences.front().get();
    state_->kv_fmt = resolve_kv_format(cfg_.profile.precision.kv);
    state_->aux_stream = cuda::OwnedStream::create(false);
    state_->fork_event = cuda::Event::create();
    state_->join_event = cuda::Event::create();
    state_->num_full = num_full_layers(model_);
    state_->num_gdn = num_gdn_layers(model_);
    verify_widths_ = {1, 2, 3, 4, 5, 6, 7, 8};
    tap_slot_.assign(static_cast<std::size_t>(model_.num_layers), -1);

    weights_ = load_weights(cfg_, model_, stream_.get());
    state_->has_ple = weights_->has_ple_table && model_.ple_layer_idx >= 0 &&
                      model_.ple_layer_idx < model_.num_layers &&
                      weights_->layers[static_cast<std::size_t>(model_.ple_layer_idx)].ple.valid();

    if (!cfg_.vision_disabled) {
        std::optional<std::filesystem::path> vpath = cfg_.vision_path;
        if (!vpath.has_value()) vpath = find_vision_weights(cfg_.model_path);
        if (vpath.has_value()) {
            vision_ = std::make_unique<VisionEncoder>(*vpath, cfg_.facts,
                                                      cfg_.profile.precision.paths,
                                                      cfg_.profile.precision.vision, stream_.get());
        }
    }

    const gpu::Paths& paths = cfg_.profile.precision.paths;
    auto& ps = perf::state();
    ps.decode_graph.hit(graphs_enabled_, "disabled by config", false);
    ps.l2_hints.hit(paths.l2_hints == gpu::L2HintMode::evict_first,
                    cfg_.facts.has_l2_evict_first ? "disabled by profile" : "requires sm_89+",
                    false);
    ps.prefill_gemm_pin.hit(paths.prefill_gemm == gpu::PrefillGemmPath::pinned_algo,
                            "heuristic cuBLASLt", false);
    ps.moe_mma.hit(paths.moe_mma == gpu::MoeMmaPath::block_scaled_120a, "bf16 dequant MMA", false);
}

Qwen4Runtime::~Qwen4Runtime() noexcept {
    batch_graphs_.clear();
    graphs_.clear();
    vision_.reset();
    if (state_ && state_->ple_copy_stream) {
        cuda::drain_teardown(state_->ple_copy_stream.get());
    }
    if (state_ && state_->aux_stream) {
        cuda::drain_teardown(state_->aux_stream.get());
    }
    cuda::drain_teardown(stream_.get());
    if (weights_ != nullptr) report_cache(*weights_);
}

draft::SharedWeights Qwen4Runtime::shared_drafter_weights() const noexcept {
    draft::SharedWeights sw{};
    if (weights_ != nullptr) {
        sw.embed = weights_->embed;
        sw.embed_norm_dev = nullptr;
        sw.unembed = weights_->lm_head;
        sw.valid_vocab_size = model_.vocab_size;
        sw.embed_on_host = weights_->embed_on_host;
    }
    return sw;
}

bool Qwen4Runtime::has_native_mtp() const noexcept {
    return weights_ != nullptr && weights_->has_mtp_tensors;
}

std::unique_ptr<draft::Drafter> Qwen4Runtime::make_native_drafter(
    draft::Kind kind, const draft::Settings& settings, int max_ctx_tokens) {
    if (!has_native_mtp()) return nullptr;
    return make_mtp_drafter(*this, kind, settings, max_ctx_tokens);
}

void Qwen4Runtime::bind_drafter(draft::Drafter* drafter) {
    drafter_ = drafter;
    graphs_.clear();
    tap_slot_.assign(static_cast<std::size_t>(model_.num_layers), -1);
    num_taps_ = 0;
    wants_raw_hc_ = false;
    if (drafter_ != nullptr && drafter_->has_taps()) {
        const std::span<const int> ids = drafter_->requested_tap_layers();
        if (ids.empty()) {
            wants_raw_hc_ = true;
            return;
        }
        for (std::size_t i = 0; i < ids.size(); ++i) {
            const int layer_id = ids[i];
            SEPPIA_CHECK(layer_id >= 0 && layer_id < model_.num_layers,
                         "qwen4::bind_drafter: target tap layer out of range");
            SEPPIA_CHECK(tap_slot_[static_cast<std::size_t>(layer_id)] < 0,
                         "qwen4::bind_drafter: duplicate target tap layer");
            tap_slot_[static_cast<std::size_t>(layer_id)] = static_cast<int>(i);
        }
        num_taps_ = static_cast<int>(ids.size());
    }
}

void Qwen4Runtime::allocate_sequence(int ctx_tokens) {
    state_->seq->token_history.reserve(static_cast<std::size_t>(ctx_tokens));
    const int ratio = model_.indexer_compress_ratio > 0 ? model_.indexer_compress_ratio : k_idx_compress;
    const kv::Format fmt = state_->kv_fmt;
    const bool sealed = kv::is_sealed(fmt);
    const std::size_t kb = kv::k_bytes(fmt, ctx_tokens, model_);
    const std::size_t vb = kv::v_bytes(fmt, ctx_tokens, model_);
    const std::size_t ab = kv::aux_bytes(fmt, ctx_tokens, model_);
    const std::size_t sb = sealed ? kv::seal_sink_visit_bytes(model_) : 0;
    const std::size_t wb = sealed ? kv::seal_win_visit_bytes(model_) : 0;

    {
        Bump b = Bump::measure();
        std::vector<std::size_t> k_off(static_cast<std::size_t>(state_->num_full));
        std::vector<std::size_t> v_off(static_cast<std::size_t>(state_->num_full));
        std::vector<std::size_t> a_off(static_cast<std::size_t>(state_->num_full));
        std::vector<std::size_t> ks_off(static_cast<std::size_t>(state_->num_full));
        std::vector<std::size_t> vs_off(static_cast<std::size_t>(state_->num_full));
        std::vector<std::size_t> kw_off(static_cast<std::size_t>(state_->num_full));
        std::vector<std::size_t> vw_off(static_cast<std::size_t>(state_->num_full));
        for (int f = 0; f < state_->num_full; ++f) {
            const auto fi = static_cast<std::size_t>(f);
            k_off[fi] = model::bump_offset(b, kb, k_align_bytes);
            v_off[fi] = model::bump_offset(b, vb, k_align_bytes);
            a_off[fi] = ab > 0 ? model::bump_offset(b, ab, k_align_bytes) : 0;
            ks_off[fi] = sb > 0 ? model::bump_offset(b, sb, k_align_bytes) : 0;
            vs_off[fi] = sb > 0 ? model::bump_offset(b, sb, k_align_bytes) : 0;
            kw_off[fi] = wb > 0 ? model::bump_offset(b, wb, k_align_bytes) : 0;
            vw_off[fi] = wb > 0 ? model::bump_offset(b, wb, k_align_bytes) : 0;
        }
        const std::size_t pl = b.used_bytes(k_align_bytes);
        state_->seq->kv_arena.resize(pl);
        for (int f = 0; f < state_->num_full; ++f) {
            const auto fi = static_cast<std::size_t>(f);
            state_->seq->kv_k[f] = state_->seq->kv_arena.at(k_off[fi]);
            state_->seq->kv_v[f] = state_->seq->kv_arena.at(v_off[fi]);
            state_->seq->kv_aux[f] = ab > 0 ? state_->seq->kv_arena.at(a_off[fi]) : nullptr;
            state_->seq->kv_k_sink[f] = sb > 0 ? state_->seq->kv_arena.at(ks_off[fi]) : nullptr;
            state_->seq->kv_v_sink[f] = sb > 0 ? state_->seq->kv_arena.at(vs_off[fi]) : nullptr;
            state_->seq->kv_k_win[f] = wb > 0 ? state_->seq->kv_arena.at(kw_off[fi]) : nullptr;
            state_->seq->kv_v_win[f] = wb > 0 ? state_->seq->kv_arena.at(vw_off[fi]) : nullptr;
        }
    }

    {
        const int idx_hd = model_.indexer_head_dim > 0 ? model_.indexer_head_dim : k_idx_head_dim;
        const std::size_t tail_b =
            static_cast<std::size_t>(ratio) * static_cast<std::size_t>(idx_hd) * sizeof(float);
        const std::size_t pool_b =
            static_cast<std::size_t>(state_->max_qsa_blocks) * static_cast<std::size_t>(idx_hd);
        Bump b = Bump::measure();
        std::vector<std::size_t> t_off(static_cast<std::size_t>(state_->num_full));
        std::vector<std::size_t> p_off(static_cast<std::size_t>(state_->num_full));
        for (int f = 0; f < state_->num_full; ++f) {
            t_off[static_cast<std::size_t>(f)] = model::bump_offset(b, tail_b, k_align_bytes);
            p_off[static_cast<std::size_t>(f)] = model::bump_offset(b, pool_b, k_align_bytes);
        }
        const std::size_t pl = b.used_bytes(k_align_bytes);
        state_->seq->qsa_arena.resize(pl);
        for (int f = 0; f < state_->num_full; ++f) {
            state_->seq->qsa_k_tail[f] =
                reinterpret_cast<float*>(state_->seq->qsa_arena.at(t_off[static_cast<std::size_t>(f)]));
            state_->seq->qsa_k_pool[f] =
                reinterpret_cast<uint8_t*>(state_->seq->qsa_arena.at(p_off[static_cast<std::size_t>(f)]));
        }
    }

    {
        const std::size_t conv_b = gdn_conv_layer_elems(model_) * sizeof(float);
        const std::size_t rec_b = gdn_rec_layer_elems(model_) * sizeof(float);
        Bump b = Bump::measure();
        std::vector<std::size_t> c_off(static_cast<std::size_t>(state_->num_gdn));
        std::vector<std::size_t> r_off(static_cast<std::size_t>(state_->num_gdn));
        for (int g = 0; g < state_->num_gdn; ++g) {
            c_off[static_cast<std::size_t>(g)] = model::bump_offset(b, conv_b, k_align_bytes);
            r_off[static_cast<std::size_t>(g)] = model::bump_offset(b, rec_b, k_align_bytes);
        }
        const std::size_t pl = b.used_bytes(k_align_bytes);
        state_->seq->gdn_arena.resize(pl);
        state_->seq->gdn_conv.resize(static_cast<std::size_t>(state_->num_gdn));
        state_->seq->gdn_rec.resize(static_cast<std::size_t>(state_->num_gdn));
        for (int g = 0; g < state_->num_gdn; ++g) {
            state_->seq->gdn_conv[static_cast<std::size_t>(g)] =
                reinterpret_cast<float*>(state_->seq->gdn_arena.at(c_off[static_cast<std::size_t>(g)]));
            state_->seq->gdn_rec[static_cast<std::size_t>(g)] =
                reinterpret_cast<float*>(state_->seq->gdn_arena.at(r_off[static_cast<std::size_t>(g)]));
        }
    }

    if (state_->has_ple) {
        const std::size_t ple_b = ple_conv_state_bytes(model_);
        state_->seq->ple_state_arena.resize(math::align_up(ple_b, k_align_bytes));
        state_->seq->ple_conv = reinterpret_cast<float*>(state_->seq->ple_state_arena.data());
    }

    {
        const int idx_hd = model_.indexer_head_dim > 0 ? model_.indexer_head_dim : k_idx_head_dim;
        const std::size_t qsa_tail_total = static_cast<std::size_t>(state_->num_full) *
                                           static_cast<std::size_t>(ratio) *
                                           static_cast<std::size_t>(idx_hd) * sizeof(float);
        const std::size_t logits_b = static_cast<std::size_t>(model_.vocab_size) * sizeof(float);
        Bump b = Bump::measure();
        const std::size_t o_gdn = model::bump_offset(b, state_->seq->gdn_arena.capacity_bytes(), k_align_bytes);
        const std::size_t o_ple =
            state_->has_ple ? model::bump_offset(b, state_->seq->ple_state_arena.capacity_bytes(), k_align_bytes)
                            : 0;
        const std::size_t o_qsa = model::bump_offset(b, qsa_tail_total, k_align_bytes);
        const std::size_t ring_b = sealed ? static_cast<std::size_t>(state_->num_full) * wb : 0;
        const std::size_t o_kw = ring_b ? model::bump_offset(b, ring_b, k_align_bytes) : 0;
        const std::size_t o_vw = ring_b ? model::bump_offset(b, ring_b, k_align_bytes) : 0;
        const std::size_t o_log = model::bump_offset(b, logits_b, k_align_bytes);
        const std::size_t pl = b.used_bytes(k_align_bytes);
        state_->seq->checkpoint_arena.resize(pl);
        state_->seq->ckpt_gdn = state_->seq->checkpoint_arena.at(o_gdn);
        state_->seq->ckpt_ple = state_->has_ple ? state_->seq->checkpoint_arena.at(o_ple) : nullptr;
        state_->seq->ckpt_qsa_tail = state_->seq->checkpoint_arena.at(o_qsa);
        state_->seq->ckpt_k_win = ring_b ? state_->seq->checkpoint_arena.at(o_kw) : nullptr;
        state_->seq->ckpt_v_win = ring_b ? state_->seq->checkpoint_arena.at(o_vw) : nullptr;
        state_->seq->ckpt_logits = reinterpret_cast<float*>(state_->seq->checkpoint_arena.at(o_log));
        state_->seq->ckpt_bytes = pl;
    }

}

void Qwen4Runtime::allocate_state(int ctx_tokens) {
    SEPPIA_CHECK(ctx_tokens >= 16, "qwen4: ctx_tokens must be >= 16");
    state_->max_ctx = ctx_tokens;
    const int ratio =
        model_.indexer_compress_ratio > 0 ? model_.indexer_compress_ratio : k_idx_compress;
    state_->max_qsa_blocks = math::ceil_div(ctx_tokens, ratio);

    allocate_sequence(ctx_tokens);

    const bool spec_enabled = (drafter_ != nullptr);
    if (spec_enabled) {
        constexpr int k_rec_snap_slots = k_max_decode_m - 1;
        const std::size_t conv_elems = gdn_conv_layer_elems(model_);
        const std::size_t rec_elems = gdn_rec_layer_elems(model_);
        const std::size_t conv_b =
            static_cast<std::size_t>(k_max_decode_m) * conv_elems * sizeof(float);
        const std::size_t rec_b =
            static_cast<std::size_t>(k_rec_snap_slots) * rec_elems * sizeof(__half);
        const int num_regions = 2 * state_->num_gdn + (state_->has_ple ? 1 : 0);
        Bump b = Bump::measure();
        std::vector<std::size_t> cs_off(static_cast<std::size_t>(state_->num_gdn));
        std::vector<std::size_t> rs_off(static_cast<std::size_t>(state_->num_gdn));
        for (int g = 0; g < state_->num_gdn; ++g) {
            cs_off[static_cast<std::size_t>(g)] = model::bump_offset(b, conv_b, k_align_bytes);
            rs_off[static_cast<std::size_t>(g)] = model::bump_offset(b, rec_b, k_align_bytes);
        }
        std::size_t ps_off = 0;
        if (state_->has_ple) {
            ps_off = model::bump_offset(b, static_cast<std::size_t>(k_max_decode_m) * ple_conv_state_bytes(model_),
                           k_align_bytes);
        }
        const std::size_t rb_off = model::bump_offset(b, static_cast<std::size_t>(num_regions) * sizeof(kernels_q4::RollbackRegion), k_align_bytes);
        const std::size_t pl = b.used_bytes(k_align_bytes);
        state_->snap_arena.resize(pl);
        state_->gdn_conv_snap.resize(static_cast<std::size_t>(state_->num_gdn));
        state_->gdn_rec_snap.resize(static_cast<std::size_t>(state_->num_gdn));
        for (int g = 0; g < state_->num_gdn; ++g) {
            state_->gdn_conv_snap[static_cast<std::size_t>(g)] =
                reinterpret_cast<float*>(state_->snap_arena.at(cs_off[static_cast<std::size_t>(g)]));
            state_->gdn_rec_snap[static_cast<std::size_t>(g)] =
                reinterpret_cast<__half*>(state_->snap_arena.at(rs_off[static_cast<std::size_t>(g)]));
        }
        if (state_->has_ple) {
            state_->ple_conv_snap = reinterpret_cast<float*>(state_->snap_arena.at(ps_off));
        }

        std::vector<kernels_q4::RollbackRegion> regions;
        regions.reserve(static_cast<std::size_t>(num_regions));
        uint32_t cta_cursor = 0;
        auto push_region = [&](const void* snap, float* dst, std::size_t elems, bool is_f16) {
            const uint32_t ctas = static_cast<uint32_t>(
                math::ceil_div(elems, std::size_t{kernels_q4::k_rollback_cta_elems}));
            regions.push_back(kernels_q4::RollbackRegion{
                snap, dst, elems, cta_cursor, cta_cursor + ctas, is_f16});
            cta_cursor += ctas;
        };
        for (int g = 0; g < state_->num_gdn; ++g) {
            const auto gi = static_cast<std::size_t>(g);
            push_region(state_->gdn_conv_snap[gi], state_->seq->gdn_conv[gi], conv_elems, false);
            push_region(state_->gdn_rec_snap[gi], state_->seq->gdn_rec[gi], rec_elems, true);
        }
        if (state_->has_ple && state_->ple_conv_snap != nullptr) {
            push_region(state_->ple_conv_snap, state_->seq->ple_conv, ple_conv_state_elems(model_),
                        false);
        }
        state_->dev_rollback_regions =
            reinterpret_cast<kernels_q4::RollbackRegion*>(state_->snap_arena.at(rb_off));
        state_->rollback_regions_count = static_cast<int>(regions.size());
        state_->rollback_total_ctas = static_cast<int>(cta_cursor);
        if (!regions.empty()) {
            CUDA_CHECK(cudaMemcpyAsync(
                state_->dev_rollback_regions, regions.data(),
                regions.size() * sizeof(kernels_q4::RollbackRegion), cudaMemcpyHostToDevice,
                stream_.get()));
            cuda::sync_setup(stream_.get());
        }
    }


    {
        const int hc_count = model_.hc_count > 0 ? model_.hc_count : k_hc_count;
        const int hc_dim = hc_count * model_.hidden;
        const kernels::head::WorkspaceBytes hwb = kernels::head::workspace_bytes(k_max_decode_m);
        const kernels::moe::Shape mshape = kernels::moe::Shape::from(model_);
        const kernels::moe::WorkspaceBytes mwb = kernels::moe::workspace_bytes(
            cfg_.facts, cfg_.profile.precision.paths, k_max_decode_m, 0, mshape);
        const kernels::dense::WorkspaceBytes rwb = kernels::dense::workspace_bytes(
            cfg_.facts, cfg_.profile.precision.paths, k_max_decode_m, mshape.experts);

        Bump b = Bump::measure();
        const std::size_t o_tok = model::bump_offset(b, k_max_decode_m * sizeof(int32_t), k_align_bytes);
        const std::size_t o_pos = model::bump_offset(b, 2 * k_max_decode_m * sizeof(int64_t), k_align_bytes);
        const std::size_t o_emb =
            model::bump_offset(b, static_cast<std::size_t>(k_max_decode_m) * model_.hidden * 2, k_align_bytes);
        const std::size_t o_hc =
            model::bump_offset(b, static_cast<std::size_t>(k_max_decode_m) * hc_dim * 2, k_align_bytes);
        const std::size_t o_log =
            model::bump_offset(b, static_cast<std::size_t>(k_max_decode_m) * model_.vocab_size * 4,
                  k_align_bytes);
        const std::size_t o_arg = model::bump_offset(b, k_max_decode_m * sizeof(int32_t), k_align_bytes);
        const std::size_t o_acc = model::bump_offset(b, sizeof(kernels::head::AcceptResult), k_align_bytes);
        const std::size_t o_hws = model::bump_offset(b, hwb.scratch_bytes, k_align_bytes);
        const std::size_t o_hct = model::bump_offset(b, hwb.counter_bytes, k_align_bytes);
        const std::size_t o_vp =
            spec_enabled
                ? model::bump_offset(b, kernels::head::verify_probs_bytes(k_max_decode_m, model_.vocab_size),
                        k_align_bytes)
                : 0;
        const std::size_t o_vr =
            spec_enabled
                ? model::bump_offset(b, kernels::head::verify_resid_bytes(model_.vocab_size), k_align_bytes)
                : 0;
        const std::size_t o_ptok = model::bump_offset(b, k_max_decode_m * sizeof(int32_t), k_align_bytes);
        const int bm_words = kernels::head::bitmask_words(model_.vocab_size);
        const int bm_stride = kernels::head::bitmask_stride_words(model_.vocab_size);
        const std::size_t bm_bytes = static_cast<std::size_t>(k_max_decode_m) *
                                     static_cast<std::size_t>(bm_stride) * sizeof(uint32_t);
        const std::size_t o_bm = model::bump_offset(b, bm_bytes, k_align_bytes);
        const std::size_t taps_b =
            num_taps_ > 0
                ? static_cast<std::size_t>(k_max_decode_m) * static_cast<std::size_t>(num_taps_) *
                      static_cast<std::size_t>(model_.hidden) * sizeof(uint16_t)
                : 0;
        const std::size_t o_taps = taps_b > 0 ? model::bump_offset(b, taps_b, k_align_bytes) : 0;
        const std::size_t o_mws =
            mwb.scratch_bytes > 0 ? model::bump_offset(b, mwb.scratch_bytes, k_align_bytes) : 0;
        const std::size_t o_mct =
            mwb.counter_bytes > 0 ? model::bump_offset(b, mwb.counter_bytes, k_align_bytes) : 0;
        const std::size_t o_rws =
            rwb.scratch_bytes > 0 ? model::bump_offset(b, rwb.scratch_bytes, k_align_bytes) : 0;
        const std::size_t o_rct =
            rwb.counter_bytes > 0 ? model::bump_offset(b, rwb.counter_bytes, k_align_bytes) : 0;

        const std::size_t pl = b.used_bytes(k_align_bytes);
        state_->fixed_io_arena.resize(pl);
        state_->dev_tokens = reinterpret_cast<int32_t*>(state_->fixed_io_arena.at(o_tok));
        state_->dev_pos = reinterpret_cast<int64_t*>(state_->fixed_io_arena.at(o_pos));
        state_->dev_embed_stage =
            reinterpret_cast<__nv_bfloat16*>(state_->fixed_io_arena.at(o_emb));
        state_->dev_hc_mid = reinterpret_cast<__nv_bfloat16*>(state_->fixed_io_arena.at(o_hc));
        state_->dev_logits = reinterpret_cast<float*>(state_->fixed_io_arena.at(o_log));
        state_->dev_argmax = reinterpret_cast<int32_t*>(state_->fixed_io_arena.at(o_arg));
        state_->dev_accept =
            reinterpret_cast<kernels::head::AcceptResult*>(state_->fixed_io_arena.at(o_acc));
        state_->head_scratch = state_->fixed_io_arena.at(o_hws);
        state_->head_scratch_bytes = hwb.scratch_bytes;
        state_->head_counters = reinterpret_cast<uint32_t*>(state_->fixed_io_arena.at(o_hct));
        state_->head_counter_bytes = hwb.counter_bytes;
        state_->verify_probs =
            spec_enabled ? reinterpret_cast<float*>(state_->fixed_io_arena.at(o_vp)) : nullptr;
        state_->verify_resid =
            spec_enabled ? reinterpret_cast<float*>(state_->fixed_io_arena.at(o_vr)) : nullptr;
        state_->dev_prop_tokens = reinterpret_cast<int32_t*>(state_->fixed_io_arena.at(o_ptok));
        state_->dev_bitmask = reinterpret_cast<uint32_t*>(state_->fixed_io_arena.at(o_bm));
        state_->bitmask_words = bm_words;
        state_->bitmask_stride_words = bm_stride;
        state_->dev_taps =
            taps_b > 0 ? reinterpret_cast<uint16_t*>(state_->fixed_io_arena.at(o_taps)) : nullptr;
        state_->moe_scratch = mwb.scratch_bytes > 0 ? state_->fixed_io_arena.at(o_mws) : nullptr;
        state_->moe_scratch_bytes = mwb.scratch_bytes;
        state_->moe_counters =
            mwb.counter_bytes > 0 ? reinterpret_cast<uint32_t*>(state_->fixed_io_arena.at(o_mct))
                                  : nullptr;
        state_->moe_counter_bytes = mwb.counter_bytes;
        state_->router_scratch = rwb.scratch_bytes > 0 ? state_->fixed_io_arena.at(o_rws) : nullptr;
        state_->router_scratch_bytes = rwb.scratch_bytes;
        state_->router_counters =
            rwb.counter_bytes > 0 ? reinterpret_cast<uint32_t*>(state_->fixed_io_arena.at(o_rct))
                                  : nullptr;
        state_->router_counter_bytes = rwb.counter_bytes;
    }

    {
        const std::size_t bm_bytes = static_cast<std::size_t>(k_max_decode_m) *
                                     static_cast<std::size_t>(state_->bitmask_stride_words) *
                                     sizeof(uint32_t);
        const std::size_t io_bytes = 4096 + bm_bytes;
        auto pinned = cuda::try_pin(io_bytes);
        if (!pinned) {
            perf::state().note("unpinned_host", "qwen4: decode IO buffer fell back to pageable");
        }
        state_->io_pinned = pinned ? std::move(*pinned) : cuda::PinnedHost::unpinned(io_bytes);
        std::byte* p = state_->io_pinned.data();
        state_->host_tokens_pinned = reinterpret_cast<int32_t*>(p);
        state_->host_pos_pinned = reinterpret_cast<int64_t*>(p + 640);
        state_->host_out_token_pinned = reinterpret_cast<int32_t*>(p + 128);
        state_->host_accept_pinned = reinterpret_cast<kernels::head::AcceptResult*>(p + 192);
        state_->host_draft_count_pinned = reinterpret_cast<int32_t*>(p + 256);
        state_->host_draft_tokens_pinned = reinterpret_cast<int32_t*>(p + 320);
        state_->host_bitmask_pinned = reinterpret_cast<uint32_t*>(p + 4096);
    }

    if (state_->has_ple) {
        state_->ple_copy_stream = cuda::OwnedStream::create(false);
        state_->ple_ready_event = cuda::Event::create();
        state_->ple_consumed_event = cuda::Event::create();
        state_->ple_host_done[0] = cuda::Event::create();
        state_->ple_host_done[1] = cuda::Event::create();
        state_->ple_host_in_flight = {false, false};
        state_->ple_dev_in_use = false;
        state_->ple_row_bytes = weights_->ple_table.row_bytes();
        const int n_heads = weights_->ple_table.params().n_heads;
        const int chunk_cap = std::max(k_max_decode_m, std::min(cfg_.profile.prefill_chunk_tokens, 2048));
        const std::size_t per_tok_bytes = static_cast<std::size_t>(n_heads) * state_->ple_row_bytes;
        const std::size_t want_bytes =
            std::min(k_max_ple_ring_bytes, static_cast<std::size_t>(chunk_cap) * per_tok_bytes);
        const std::size_t stage_bytes =
            math::align_up(std::max(want_bytes, static_cast<std::size_t>(k_max_decode_m) * per_tok_bytes),
                           k_align_bytes);
        state_->ple_max_stage_tokens = static_cast<int>(stage_bytes / per_tok_bytes);
        state_->ple_row_ids.reserve(static_cast<std::size_t>(state_->ple_max_stage_tokens) * n_heads);
        for (int s = 0; s < 2; ++s) {
            auto pinned = cuda::try_pin(stage_bytes);
            if (!pinned) {
                perf::state().note("unpinned_host", "qwen4: PLE staging ring fell back to pageable");
            }
            state_->ple_host_ring[static_cast<std::size_t>(s)] =
                pinned ? std::move(*pinned) : cuda::PinnedHost::unpinned(stage_bytes);
        }
        state_->ple_dev_raw = cuda::DeviceBuffer(stage_bytes);
    }
}

void Qwen4Runtime::allocate_scratch() {
    nn::Ctx m0 = nn::Ctx::measure();
    emit_decode_full(m0, k_max_decode_m, false);
    std::size_t decode_bytes = m0.total_bytes();
    if (cfg_.parallel_mode) {
        nn::Ctx mb = nn::Ctx::measure();
        state_->batch_count = k_max_decode_m;
        emit_decode_full(mb, k_max_decode_m, false);
        state_->batch_count = 0;
        decode_bytes = std::max(decode_bytes, mb.total_bytes());
    }
    state_->decode_scratch.resize(std::max(decode_bytes, std::size_t{4096}));

    const int chunk_cap = prefill_chunk_cap();
    const int hc_count = model_.hc_count > 0 ? model_.hc_count : k_hc_count;
    const int hc_dim = hc_count * model_.hidden;

    nn::Ctx mp = nn::Ctx::measure();
    auto hc_state = mp.alloc<__nv_bfloat16>(chunk_cap, hc_dim);
    auto hc_norm = mp.alloc<__nv_bfloat16>(chunk_cap, hc_dim);
    if (num_taps_ > 0) (void)mp.alloc<uint16_t>(chunk_cap, num_taps_ * model_.hidden);
    (void)mp.alloc<int32_t>(chunk_cap, 3);
    {
        auto sc = mp.scope();
        if (!weights_->embed_on_host) (void)mp.alloc<int32_t>(chunk_cap, 1);
        (void)mp.alloc<__nv_bfloat16>(chunk_cap, model_.hidden);
    }
    bool hc_norm_valid = false;
    bool hc_q8_valid = false;
    for (int il = 0; il < model_.num_layers; ++il) {
        run_layer(mp, il, hc_state, hc_norm, hc_norm_valid, hc_q8_valid,
                  next_layer_norm_w(il, model_.num_layers, false), false, 0, nullptr, nullptr, true,
                  false, false, nullptr);
    }
    if (tap_slot_[static_cast<std::size_t>(model_.num_layers - 1)] >= 0) {
        bool dummy_q8 = false;
        (void)run_hc_mix(mp, weights_->hc_head, hc_state, {}, nullptr, false, false, nullptr, 0, -1,
                         dummy_q8);
    }
    {
        auto last_hc = mp.alloc<__nv_bfloat16>(1, hc_dim);
        bool dummy_q8 = false;
        auto final_h = run_hc_mix(mp, weights_->hc_head, last_hc, {}, nullptr, false, false,
                                  nullptr, 0, -1, dummy_q8);
        make_lm_head().forward(mp, final_h, {nullptr, 1, model_.vocab_size});
    }
    state_->prefill_scratch.resize(std::max(mp.total_bytes(), std::size_t{4096}));
}

void Qwen4Runtime::finalize_ctx_and_graphs(int fitted_ctx_tokens) {
    graphs_.clear();
    allocate_state(fitted_ctx_tokens);
    allocate_scratch();
    for (int i = 1; i < cfg_.parallel_slots; ++i) {
        const std::size_t need = state_->seq->kv_arena.capacity_bytes() +
                                 state_->seq->qsa_arena.capacity_bytes() +
                                 state_->seq->gdn_arena.capacity_bytes() +
                                 state_->seq->ple_state_arena.capacity_bytes() +
                                 state_->seq->checkpoint_arena.capacity_bytes();
        std::size_t free_bytes = 0, total_bytes = 0;
        CUDA_CHECK(cudaMemGetInfo(&free_bytes, &total_bytes));
        if (free_bytes < need + (std::size_t{512} << 20)) {
            perf::state().note("parallel_slots", "VRAM margin limits parallel capacity");
            break;
        }
        state_->sequences.push_back(std::make_unique<Sequence>());
        state_->seq = state_->sequences.back().get();
        allocate_sequence(fitted_ctx_tokens);
        reset_state();
    }
    state_->seq = state_->sequences.front().get();
    if (cfg_.parallel_mode) {
        std::size_t free_bytes = 0, total_bytes = 0;
        CUDA_CHECK(cudaMemGetInfo(&free_bytes, &total_bytes));
        if (free_bytes < (std::size_t{512} << 20)) {
            throw std::runtime_error("qwen4: parallel profile cannot retain 512 MiB VRAM headroom");
        }
    }
    resize_mtp_drafter_ctx(drafter_, fitted_ctx_tokens);
    reset_state();
    perf::state().decode_graph.hit(graphs_enabled_, "disabled by config", false);
    if (drafter_ != nullptr || cfg_.enable_spec) {
        perf::state().spec_graph.hit(graphs_enabled_, "disabled by config", false);
    }
}

void Qwen4Runtime::select_slot(int slot) {
    SEPPIA_CHECK(slot >= 0 && slot < parallel_slots(), "qwen4: slot out of range");
    state_->seq = state_->sequences[static_cast<std::size_t>(slot)].get();
}

void Qwen4Runtime::reset_state() {
    if (state_->seq->gdn_arena) {
        CUDA_CHECK(cudaMemsetAsync(state_->seq->gdn_arena.data(), 0,
                                   state_->seq->gdn_arena.capacity_bytes(), stream_.get()));
    }
    if (state_->seq->ple_state_arena) {
        CUDA_CHECK(cudaMemsetAsync(state_->seq->ple_state_arena.data(), 0,
                                   state_->seq->ple_state_arena.capacity_bytes(), stream_.get()));
    }
    if (state_->seq->qsa_arena) {
        CUDA_CHECK(cudaMemsetAsync(state_->seq->qsa_arena.data(), 0,
                                   state_->seq->qsa_arena.capacity_bytes(), stream_.get()));
    }
    if (state_->head_counters && state_->head_counter_bytes > 0) {
        CUDA_CHECK(
            cudaMemsetAsync(state_->head_counters, 0, state_->head_counter_bytes, stream_.get()));
    }
    if (state_->moe_counters && state_->moe_counter_bytes > 0) {
        CUDA_CHECK(
            cudaMemsetAsync(state_->moe_counters, 0, state_->moe_counter_bytes, stream_.get()));
    }
    if (state_->router_counters && state_->router_counter_bytes > 0) {
        CUDA_CHECK(cudaMemsetAsync(state_->router_counters, 0, state_->router_counter_bytes,
                                   stream_.get()));
    }
    state_->seq->token_history.clear();
    state_->seq->cur_pos = 0;
    state_->seq->rope_pos_delta = 0;
}

std::size_t Qwen4Runtime::full_rows_bytes(int tokens) const noexcept {
    if (tokens <= 0) return 0;
    const int ratio =
        model_.indexer_compress_ratio > 0 ? model_.indexer_compress_ratio : k_idx_compress;
    const int idx_hd = model_.indexer_head_dim > 0 ? model_.indexer_head_dim : k_idx_head_dim;
    const std::size_t qsa_pool = static_cast<std::size_t>(state_->num_full) *
                                 static_cast<std::size_t>(math::ceil_div(tokens, ratio)) *
                                 static_cast<std::size_t>(idx_hd);
    return kv_cache_bytes(state_->kv_fmt, tokens, model_) + qsa_pool;
}

void Qwen4Runtime::save_device_checkpoint() {
    if (state_->seq->gdn_arena) {
        CUDA_CHECK(cudaMemcpyAsync(state_->seq->ckpt_gdn, state_->seq->gdn_arena.data(),
                                   state_->seq->gdn_arena.capacity_bytes(), cudaMemcpyDeviceToDevice,
                                   stream_.get()));
    }
    if (state_->has_ple && state_->seq->ple_state_arena) {
        CUDA_CHECK(cudaMemcpyAsync(state_->seq->ckpt_ple, state_->seq->ple_state_arena.data(),
                                   state_->seq->ple_state_arena.capacity_bytes(),
                                   cudaMemcpyDeviceToDevice, stream_.get()));
    }
    const int ratio =
        model_.indexer_compress_ratio > 0 ? model_.indexer_compress_ratio : k_idx_compress;
    const int idx_hd = model_.indexer_head_dim > 0 ? model_.indexer_head_dim : k_idx_head_dim;
    const std::size_t tail_b =
        static_cast<std::size_t>(ratio) * static_cast<std::size_t>(idx_hd) * sizeof(float);
    for (int f = 0; f < state_->num_full; ++f) {
        CUDA_CHECK(cudaMemcpyAsync(static_cast<std::byte*>(state_->seq->ckpt_qsa_tail) +
                                       static_cast<std::size_t>(f) * tail_b,
                                   state_->seq->qsa_k_tail[f], tail_b, cudaMemcpyDeviceToDevice,
                                   stream_.get()));
    }
    if (state_->seq->ckpt_k_win) {
        const std::size_t bytes = kv::seal_win_visit_bytes(model_);
        for (int f = 0; f < state_->num_full; ++f) {
            const auto off = static_cast<std::size_t>(f) * bytes;
            CUDA_CHECK(cudaMemcpyAsync(static_cast<std::byte*>(state_->seq->ckpt_k_win) + off,
                state_->seq->kv_k_win[f], bytes, cudaMemcpyDeviceToDevice, stream_.get()));
            CUDA_CHECK(cudaMemcpyAsync(static_cast<std::byte*>(state_->seq->ckpt_v_win) + off,
                state_->seq->kv_v_win[f], bytes, cudaMemcpyDeviceToDevice, stream_.get()));
        }
    }
    CUDA_CHECK(cudaMemcpyAsync(state_->seq->ckpt_logits, state_->dev_logits,
                               static_cast<std::size_t>(model_.vocab_size) * sizeof(float),
                               cudaMemcpyDeviceToDevice, stream_.get()));
    state_->seq->ckpt_rope_pos_delta = state_->seq->rope_pos_delta;
}

void Qwen4Runtime::restore_device_checkpoint(std::span<const int32_t> tokens) {
    if (state_->seq->gdn_arena) {
        CUDA_CHECK(cudaMemcpyAsync(state_->seq->gdn_arena.data(), state_->seq->ckpt_gdn,
                                   state_->seq->gdn_arena.capacity_bytes(), cudaMemcpyDeviceToDevice,
                                   stream_.get()));
    }
    if (state_->has_ple && state_->seq->ple_state_arena) {
        CUDA_CHECK(cudaMemcpyAsync(state_->seq->ple_state_arena.data(), state_->seq->ckpt_ple,
                                   state_->seq->ple_state_arena.capacity_bytes(),
                                   cudaMemcpyDeviceToDevice, stream_.get()));
    }
    const int ratio =
        model_.indexer_compress_ratio > 0 ? model_.indexer_compress_ratio : k_idx_compress;
    const int idx_hd = model_.indexer_head_dim > 0 ? model_.indexer_head_dim : k_idx_head_dim;
    const std::size_t tail_b =
        static_cast<std::size_t>(ratio) * static_cast<std::size_t>(idx_hd) * sizeof(float);
    for (int f = 0; f < state_->num_full; ++f) {
        CUDA_CHECK(cudaMemcpyAsync(state_->seq->qsa_k_tail[f],
                                   static_cast<const std::byte*>(state_->seq->ckpt_qsa_tail) +
                                       static_cast<std::size_t>(f) * tail_b,
                                   tail_b, cudaMemcpyDeviceToDevice, stream_.get()));
    }
    if (state_->seq->ckpt_k_win) {
        const std::size_t bytes = kv::seal_win_visit_bytes(model_);
        for (int f = 0; f < state_->num_full; ++f) {
            const auto off = static_cast<std::size_t>(f) * bytes;
            CUDA_CHECK(cudaMemcpyAsync(state_->seq->kv_k_win[f],
                static_cast<const std::byte*>(state_->seq->ckpt_k_win) + off, bytes,
                cudaMemcpyDeviceToDevice, stream_.get()));
            CUDA_CHECK(cudaMemcpyAsync(state_->seq->kv_v_win[f],
                static_cast<const std::byte*>(state_->seq->ckpt_v_win) + off, bytes,
                cudaMemcpyDeviceToDevice, stream_.get()));
        }
    }
    state_->seq->token_history.assign(tokens.begin(), tokens.end());
    state_->seq->cur_pos = static_cast<int>(tokens.size());
    state_->seq->rope_pos_delta = state_->seq->ckpt_rope_pos_delta;
}

std::vector<ConstDeviceSpan> Qwen4Runtime::park_read_spans(int tokens) const {
    std::vector<ConstDeviceSpan> out;
    if (state_->seq->checkpoint_arena) {
        out.push_back(ConstDeviceSpan{state_->seq->checkpoint_arena.data(), state_->seq->ckpt_bytes, 0, 1});
    }
    const kv::Format fmt = state_->kv_fmt;
    const std::size_t kb = kv::k_bytes(fmt, tokens, model_);
    const std::size_t vb = kv::v_bytes(fmt, tokens, model_);
    const std::size_t ab = kv::aux_bytes(fmt, tokens, model_);
    const int ratio =
        model_.indexer_compress_ratio > 0 ? model_.indexer_compress_ratio : k_idx_compress;
    const int idx_hd = model_.indexer_head_dim > 0 ? model_.indexer_head_dim : k_idx_head_dim;
    const std::size_t pb =
        static_cast<std::size_t>(math::ceil_div(tokens, ratio)) * static_cast<std::size_t>(idx_hd);

    for (int f = 0; f < state_->num_full; ++f) {
        out.push_back(ConstDeviceSpan{state_->seq->kv_k[f], kb, 0, 1});
        out.push_back(ConstDeviceSpan{state_->seq->kv_v[f], vb, 0, 1});
        if (ab > 0 && state_->seq->kv_aux[f]) out.push_back(ConstDeviceSpan{state_->seq->kv_aux[f], ab, 0, 1});
        if (kv::is_sealed(fmt)) {
            const std::size_t sb = kv::seal_sink_visit_bytes(model_);
            const std::size_t wb = kv::seal_win_visit_bytes(model_);
            out.push_back(ConstDeviceSpan{state_->seq->kv_k_sink[f], sb, 0, 1});
            out.push_back(ConstDeviceSpan{state_->seq->kv_v_sink[f], sb, 0, 1});
            out.push_back(ConstDeviceSpan{state_->seq->kv_k_win[f], wb, 0, 1});
            out.push_back(ConstDeviceSpan{state_->seq->kv_v_win[f], wb, 0, 1});
        }
        out.push_back(ConstDeviceSpan{state_->seq->qsa_k_pool[f], pb, 0, 1});
    }
    return out;
}

std::vector<DeviceSpan> Qwen4Runtime::park_write_spans(int tokens) {
    const auto rd = park_read_spans(tokens);
    std::vector<DeviceSpan> out;
    out.reserve(rd.size());
    for (const auto& s : rd) {
        out.push_back(DeviceSpan{const_cast<void*>(s.ptr), s.row_bytes, s.stride_bytes, s.rows});
    }
    return out;
}

void Qwen4Runtime::copy_logits_to_host(const float* logits_dev, std::span<float> out_host) const {
    SEPPIA_CHECK(logits_dev != nullptr &&
                     out_host.size() >= static_cast<std::size_t>(model_.vocab_size),
                 "qwen4::copy_logits_to_host: invalid buffer");
    CUDA_CHECK(cudaMemcpyAsync(out_host.data(), logits_dev,
                               static_cast<std::size_t>(model_.vocab_size) * sizeof(float),
                               cudaMemcpyDeviceToHost, stream_.get()));
    cuda::sync_download(stream_.get());
}

}  // namespace seppia::models::qwen4
