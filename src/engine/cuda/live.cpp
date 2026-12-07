#include "seppia/engine.h"

#include "core/cuda/check.h"
#include "core/host/math.h"
#include "core/host/parse.h"
#include "core/host/perf.h"
#include "engine/cuda/session.h"
#include "engine/host/options.h"
#include "image/image.h"
#include "models/common/dflash2.h"
#include "models/common/model.h"
#include "models/common/registry.h"

#include <cuda_runtime.h>

#include <algorithm>
#include <array>
#include <chrono>
#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <memory>
#include <mutex>
#include <optional>
#include <stdexcept>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

namespace seppia {
namespace {

constexpr std::size_t k_auto_fit_margin_bytes = std::size_t{320} << 20;

double seconds_since(std::chrono::steady_clock::time_point t0) noexcept {
    return std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
}



void validate_prompt_images(const Prompt& prompt, bool has_vision, int tile_px) {
    if (!prompt.images.empty() && !has_vision) {
        throw std::invalid_argument("LiveEngine::generate: prompt has images but vision is disabled");
    }
    const int64_t n = static_cast<int64_t>(prompt.ids.size());
    int64_t end = 0;
    int64_t total_img_tokens = 0;
    for (const PromptImage& img : prompt.images) {
        if (!img.rgb || img.height_px <= 0 || img.width_px <= 0 ||
            img.rgb->size() != static_cast<std::size_t>(img.height_px) *
                                   static_cast<std::size_t>(img.width_px) * 3) {
            throw std::invalid_argument("LiveEngine::generate: invalid prompt image dimensions");
        }
        const int tokens = image::tokens(img.height_px, img.width_px, tile_px);
        if (img.token_pos < end || static_cast<int64_t>(img.token_pos) + tokens > n) {
            throw std::invalid_argument("LiveEngine::generate: prompt images overlap or out of bounds");
        }
        end = static_cast<int64_t>(img.token_pos) + tokens;
        total_img_tokens += tokens;
    }

    int64_t negative_count = 0;
    for (int32_t id : prompt.ids) {
        if (id < 0) ++negative_count;
    }
    bool covered = negative_count == total_img_tokens;
    for (const PromptImage& img : prompt.images) {
        const int tokens = image::tokens(img.height_px, img.width_px, tile_px);
        for (int k = 0; covered && k < tokens; ++k) {
            covered = prompt.ids[static_cast<std::size_t>(img.token_pos + k)] < 0;
        }
    }
    if (!covered) {
        throw std::invalid_argument(
            "LiveEngine::generate: negative token ids do not match prompt image spans");
    }
}

std::string derive_model_id(std::string_view family, edit::Kind edit_kind) {
    const std::string base = (family == "qwen4") ? "qwen4-35b-a3b" : "inkling-2-mini";
    if (edit_kind == edit::Kind::ablation || edit_kind == edit::Kind::combined) {
        return base + "-abliterated";
    }
    return base;
}

class LiveEngine final : public Engine {
  public:
    explicit LiveEngine(const Options& options) {
        const auto t_start = std::chrono::steady_clock::now();
        CUDA_CHECK(cudaSetDevice(options.device_index));

        const gpu::Facts facts = gpu::read(options.device_index);
        const ResolvedOptions resolved = resolve_options(options, facts, free_vram_bytes());
        if (options.parallel_mode && (options.parallel_slots < 1 || options.parallel_slots > 8 ||
            resolved.profile.ctx.mode != gpu::CtxMode::fixed || resolved.profile.ctx.tokens > 32768 ||
            resolved.profile.precision.kv != kv::Format::seal2 || resolved.profile.drafter != draft::Kind::none)) {
            throw std::invalid_argument("parallel mode requires 1-8 slots, fixed context <= 32K, SealKV and no drafter");
        }

#ifdef NDEBUG
        (void)cudaDeviceSetLimit(cudaLimitStackSize, 0);
#endif

        edit::Plan edit_plan = edit::load(resolved.options.edit, nullptr);

        register_builtin_models();
        const models::RuntimeConfig cfg = make_runtime_config(
            resolved, facts, resolved.options.use_pruned_unembed,
            resolved.profile.drafter != draft::Kind::none);
        runtime_ = models::open_model(cfg, std::move(edit_plan));
        parallel_mode_ = options.parallel_mode;
        parallel_prefill_chunk_ = resolved.profile.prefill_chunk_tokens;
        if (parallel_mode_ && runtime_->family_name() != "qwen4") {
            throw std::invalid_argument("parallel mode is supported only by Qwen4");
        }

        const draft::SharedWeights shared_weights = runtime_->shared_drafter_weights();
        draft::Settings draft_settings = resolved.options.drafter;
        const std::optional<draft::Kind> requested = resolved.options.overrides.drafter;
        const bool wants_dflash2 =
            !requested || *requested == draft::Kind::dflash2 || *requested == draft::Kind::hybrid;
        if (!draft_settings.weights_path.has_value() && wants_dflash2) {
            draft_settings.weights_path = find_dflash2(resolved.options.model_path);
        }
        const bool has_dflash2_path = draft_settings.weights_path.has_value() &&
                                      dflash2::is_dflash2_checkpoint(*draft_settings.weights_path);
        const bool has_native_mtp = runtime_->has_native_mtp();
        draft::Kind drafter_kind = resolved.profile.drafter;
        if (!requested && has_dflash2_path && drafter_kind != draft::Kind::none) {
            drafter_kind = draft::Kind::dflash2;
        }
        if (runtime_->family_name() != "inkling2" && !requested) {
            if (has_dflash2_path) {
                drafter_kind = draft::Kind::dflash2;
            } else if (has_native_mtp) {
                drafter_kind = draft::Kind::mtp;
            } else if (drafter_kind == draft::Kind::dspark ||
                       drafter_kind == draft::Kind::hybrid ||
                       drafter_kind == draft::Kind::mtp) {
                drafter_kind = draft::Kind::none;
            }
        }
        if (draft_settings.suffix_corpus_path.has_value() &&
            (drafter_kind == draft::Kind::dflash2 || drafter_kind == draft::Kind::dspark ||
             drafter_kind == draft::Kind::mtp)) {
            drafter_kind = draft::Kind::hybrid;
        }
        if (shared_weights.embed.data == nullptr &&
            (drafter_kind == draft::Kind::dspark || drafter_kind == draft::Kind::dflash2 ||
             drafter_kind == draft::Kind::mtp || drafter_kind == draft::Kind::hybrid)) {
            drafter_kind = draft::Kind::none;
        }
        if (resolved.options.overrides.draft.has_value()) {
            draft_settings.weight_format = *resolved.options.overrides.draft;
        } else if (drafter_kind == draft::Kind::dflash2 ||
                   (drafter_kind == draft::Kind::hybrid && has_dflash2_path)) {
            draft_settings.weight_format =
                (resolved.profile.precision.dense == weights::DenseFormat::bf16)
                    ? weights::DenseFormat::bf16
                    : weights::DenseFormat::int8;
        } else {
            draft_settings.weight_format =
                (resolved.profile.precision.dense == weights::DenseFormat::int8)
                    ? weights::DenseFormat::int8
                    : weights::DenseFormat::bf16;
        }
        const bool use_native_mtp =
            has_native_mtp &&
            (drafter_kind == draft::Kind::mtp || drafter_kind == draft::Kind::dspark ||
             (drafter_kind == draft::Kind::hybrid && !has_dflash2_path));
        if (use_native_mtp) {
            drafter_ = runtime_->make_native_drafter(drafter_kind, draft_settings,
                                                     resolved.profile.ctx.tokens);
        } else {
            drafter_ = draft::make(drafter_kind, draft_settings, facts,
                                   resolved.options.use_cuda_graphs, resolved.options.model_path,
                                   &shared_weights, resolved.profile.ctx.tokens, runtime_->stream());
        }
        runtime_->bind_drafter(drafter_.get());

        runtime_->finalize_ctx_and_graphs(fit_ctx_or_throw(
            resolved, k_auto_fit_margin_bytes, "open_engine", runtime_->config()));

        const weights::Policy& resolved_policy = runtime_->resolved_policy();
        gpu::Precision precision = resolved.profile.precision;
        if (!resolved_policy.w13_expert.empty()) precision.w13_expert = resolved_policy.w13_expert[0];
        if (!resolved_policy.w2_expert.empty()) precision.w2_expert = resolved_policy.w2_expert[0];
        precision.kv = runtime_->kv_format();
        kv_format_ = precision.kv;

        tier::Fingerprint fp{};
        fp.model_hash = runtime_->model_hash();
        fp.policy_hash = weights::hash(resolved_policy);
        fp.edit_hash = runtime_->edit_plan().hash;
        fp.drafter_hash = drafter_ ? drafter_->fingerprint_hash() : 0;
        fp.kv_format = kv_format_;
        fp.layout_version = runtime_->family_name() == "qwen4" && kv::is_sealed(kv_format_) ? 2 : 1;
        fingerprint_ = fp;

        std::size_t drafter_ckpt_bytes = 0;
        if (drafter_) {
            for (const ConstDeviceSpan& sp : drafter_->checkpoint_read_spans()) {
                drafter_ckpt_bytes += sp.packed_bytes();
            }
        }
        const std::size_t full_snapshot_bytes =
            runtime_->checkpoint_bytes() + runtime_->full_rows_bytes(runtime_->max_ctx_tokens()) +
            drafter_ckpt_bytes;
        store_ = tier::make(resolved.options.tier, fp, full_snapshot_bytes);
        if (!parallel_mode_) {
            session_ = std::make_unique<Session>(*runtime_, drafter_.get(), store_.get(),
                                                 resolved.options.tier.min_park_tokens);
        } else {
            parallel_.resize(static_cast<std::size_t>(runtime_->parallel_slots()));
            for (auto& slot : parallel_) {
                slot.session = std::make_unique<Session>(*runtime_, nullptr, store_.get(),
                    resolved.options.tier.min_park_tokens, true);
                slot.generated.reserve(static_cast<std::size_t>(runtime_->max_ctx_tokens()));
            }
            std::fprintf(stderr, "parallel slots=%d requested=%d ctx=%d\n", runtime_->parallel_slots(),
                         options.parallel_slots, runtime_->max_ctx_tokens());
        }

        std::size_t free_bytes = 0;
        std::size_t total_bytes = 0;
        CUDA_CHECK(cudaMemGetInfo(&free_bytes, &total_bytes));

        model_id_ = derive_model_id(runtime_->family_name(), runtime_->edit_plan().kind);

        LiveStats st{};
        st.model_id = model_id_;
        st.gpu_name = std::string(facts.name.data());
        st.gpu_cc = facts.cc();
        st.gpu_sms = facts.sms;
        st.vram_used_bytes = total_bytes - free_bytes;
        st.vram_total_bytes = total_bytes;
        st.ready_s = seconds_since(t_start);
        st.precision_name = gpu::describe(precision);
        st.dense_summary = weights::summarize(resolved_policy);
        st.kv_format = kv_format_;
        st.kv_bytes = kv::total_bytes(kv_format_, runtime_->max_ctx_tokens(), runtime_->config()) *
                      static_cast<std::size_t>(runtime_->parallel_slots());
        st.max_ctx_tokens = runtime_->max_ctx_tokens();
        st.used_ctx_tokens = 0;
        st.prefill_chunk_tokens = resolved.profile.prefill_chunk_tokens;
        st.parallel_mode = parallel_mode_;
        st.parallel_slots = runtime_->parallel_slots();
        st.drafter = drafter_ ? drafter_->kind() : draft::Kind::none;
        if (drafter_) st.drafter_label = std::string(drafter_->display_name());
        st.drafter_min_confidence = resolved.options.drafter.min_confidence;
        st.edit_kind = runtime_->edit_plan().kind;
        st.has_vision = runtime_->has_vision();
        st.parking = store_ ? store_->stats() : tier::Stats{};

        std::lock_guard lock(stats_mu_);
        cached_stats_ = std::move(st);
    }

    ~LiveEngine() noexcept override {
        if (runtime_) cuda::drain_teardown(runtime_->stream());
    }

    std::string_view model_id() const noexcept override { return model_id_; }
    int max_ctx_tokens() const noexcept override { return runtime_->max_ctx_tokens(); }
    bool has_vision() const noexcept override { return runtime_->has_vision(); }
    int vision_tile_px() const noexcept override { return runtime_->vision_tile_px(); }

    LiveStats live_stats() const override {
        LiveStats out;
        {
            std::lock_guard lock(stats_mu_);
            out = cached_stats_;
        }
        if (store_) out.parking = store_->stats();
        return out;
    }

    int parallel_slots() const noexcept override { return runtime_->parallel_slots(); }
    bool parallel_mode() const noexcept override { return parallel_mode_; }

    ParallelStep parallel_start(int slot_id, const Prompt& prompt, int max_new_tokens,
                                const Sampling& sampling, std::span<const int32_t> stop_ids,
                                CancelToken cancel, int shared_prefix) override {
        auto& slot = parallel_.at(static_cast<std::size_t>(slot_id));
        runtime_->select_slot(slot_id);
        const int n = static_cast<int>(prompt.ids.size());
        if (n <= 0 || n >= runtime_->max_ctx_tokens() || !prompt.images.empty() ||
            max_new_tokens < 0 || shared_prefix < 0 || shared_prefix > n) {
            throw std::invalid_argument("invalid parallel text prompt or context length");
        }
        slot.stats = {};
        slot.stats.prompt_tokens = n;
        slot.sampling = sampling;
        slot.cancel = cancel;
        slot.stop_ids = stop_ids;
        slot.generated.clear();
        slot.budget = std::min(max_new_tokens, runtime_->max_ctx_tokens() - n);
        if (!sampling.forced.empty()) slot.budget = std::min(slot.budget, static_cast<int>(sampling.forced.size()));
        slot.start = std::chrono::steady_clock::now();
        slot.prompt = prompt;
        slot.active = true;
        slot.wait_for = -1;
        if (store_ && shared_prefix == 0) {
            for (int other_id = 0; other_id < static_cast<int>(parallel_.size()); ++other_id) {
                const auto& other = parallel_[static_cast<std::size_t>(other_id)];
                if (other_id == slot_id || !other.active || other.wait_for >= 0 ||
                    other.prompt.ids.size() != prompt.ids.size() ||
                    !std::equal(other.prompt.ids.begin(), other.prompt.ids.end(), prompt.ids.begin())) continue;
                if (other.prefilled) {
                    runtime_->select_slot(other_id);
                    other.session->park_checkpoint();
                    runtime_->select_slot(slot_id);
                } else {
                    slot.wait_for = other_id;
                }
                break;
            }
        }
        slot.prefilled = false;
        slot.prefill_started = false;
        if (shared_prefix > 0 && slot.session->checkpoint_matches(prompt.ids, shared_prefix) &&
            slot.session->park_checkpoint()) shared_prefix = 0;
        slot.shared_prefix = shared_prefix;
        if (shared_prefix > 0) warm_slot_ = slot_id;
        return {};

    }

    void parallel_step(std::span<const int> ids, std::span<ParallelStep> results) override {
        std::array<models::DecodeRow, 8> rows{};
        std::array<const Sampling*, 8> samples{};
        std::array<int, 8> steps{};
        std::array<int32_t, 8> tokens{};
        std::array<std::size_t, 8> indices{};
        std::size_t count = 0;
        for (std::size_t i = 0; i < ids.size(); ++i) {
            auto& slot = parallel_[static_cast<std::size_t>(ids[i])];
            results[i] = {};
            if (slot.cancel.is_requested()) {
                if (!slot.prefilled) {
                    runtime_->select_slot(ids[i]);
                    slot.session->forget_state();
                }
                if (warm_slot_ == ids[i]) warm_slot_ = -1;
                results[i] = finish_slot(ids[i], FinishReason::cancelled, {});
                continue;
            }
            if (!slot.prefilled) {
                if (waiting_for(slot)) continue;
                const bool cached = warm_slot_ < 0 && !slot.prefill_started &&
                    (slot.session->checkpoint_matches(slot.prompt.ids, slot.stats.prompt_tokens) ||
                     (store_ && store_->find_prefix(slot.prompt.ids, slot.stats.prompt_tokens, true)));
                if (cached) results[i] = advance_prefill(ids[i]);
                continue;
            }
            rows[count] = {ids[i], slot.generated.back(),
                slot.stats.prompt_tokens + static_cast<int>(slot.generated.size()) - 1};
            samples[count] = &slot.sampling;
            steps[count] = static_cast<int>(slot.generated.size());
            indices[count++] = i;
        }
        if (count > 0) {
            const auto batch_start = std::chrono::steady_clock::now();
            const float* logits = runtime_->decode_rows(std::span(rows).first(count));
            runtime_->sample_rows(logits, std::span(samples).first(count), std::span(steps).first(count),
                                  std::span(tokens).first(count));
            {
                std::lock_guard lock(stats_mu_);
                ++cached_stats_.batch_rounds;
                cached_stats_.batch_rows += count;
                cached_stats_.batch_decode_s += seconds_since(batch_start);
                cached_stats_.peak_batch = std::max(cached_stats_.peak_batch, static_cast<int>(count));
            }
            for (std::size_t i = 0; i < count; ++i) {
                results[indices[i]] = accept_slot(rows[i].slot, tokens[i]);
            }
        }
        if (count == 0 || ++parallel_decode_round_ >= 4) {
            parallel_decode_round_ = 0;
            for (std::size_t n = 0; n < ids.size(); ++n) {
                const std::size_t i = (parallel_prefill_cursor_ + n) % ids.size();
                const int id = ids[i];
                if (results[i].done || parallel_[static_cast<std::size_t>(id)].prefilled ||
                    waiting_for(parallel_[static_cast<std::size_t>(id)]) ||
                    (warm_slot_ >= 0 && warm_slot_ != id)) continue;
                results[i] = advance_prefill(id);
                parallel_prefill_cursor_ = (i + 1) % ids.size();
                break;
            }
        }
    }

    void parallel_cancel(int slot) override {
        runtime_->select_slot(slot);
        parallel_.at(static_cast<std::size_t>(slot)).session->forget_state();
        parallel_.at(static_cast<std::size_t>(slot)).active = false;
        for (auto& other : parallel_) if (other.wait_for == slot) other.wait_for = -1;
        if (warm_slot_ == slot) warm_slot_ = -1;
    }

    GenerateStats generate(const Prompt& prompt, int max_new_tokens, const Sampling& sampling,
                           std::span<const int32_t> stop_ids,
                           const std::function<bool(std::span<const int32_t>)>& on_tokens,
                           CancelToken cancel) override {
        if (parallel_mode_) throw std::logic_error("use parallel_start/parallel_step in parallel mode");
        if (prompt.ids.empty()) {
            throw std::invalid_argument("LiveEngine::generate: prompt is empty");
        }
        if (max_new_tokens < 0) {
            throw std::invalid_argument("LiveEngine::generate: max_new_tokens must be non-negative");
        }
        validate_prompt_images(prompt, runtime_->has_vision(), runtime_->vision_tile_px());

        const int prompt_tokens = static_cast<int>(prompt.ids.size());
        const int max_ctx = runtime_->max_ctx_tokens();
        if (prompt_tokens >= max_ctx) {
            throw std::invalid_argument("LiveEngine::generate: prompt of " +
                                        std::to_string(prompt_tokens) +
                                        " tokens does not fit max_ctx " + std::to_string(max_ctx));
        }

        int budget = max_new_tokens;
        if (!sampling.forced.empty()) {
            budget = std::min(budget, static_cast<int>(sampling.forced.size()));
        }

        int verify_reserve = 0;
        if (drafter_ != nullptr && !runtime_->verify_widths().empty()) {
            verify_reserve = *std::max_element(runtime_->verify_widths().begin(),
                                               runtime_->verify_widths().end());
        }
        const bool use_spec = drafter_ != nullptr && (prompt_tokens + verify_reserve < max_ctx);
        const int ctx_budget = max_ctx - prompt_tokens - (use_spec ? verify_reserve : 0);
        const bool hit_ctx_cap = budget > ctx_budget;
        if (hit_ctx_cap) budget = std::max(0, ctx_budget);

        GenerateStats stats{};
        stats.prompt_tokens = prompt_tokens;
        const auto t_req = std::chrono::steady_clock::now();

        try {
            const Session::PrefillOutcome pre = session_->prepare_and_prefill(prompt, cancel);
            stats.reuse = pre.reuse;
            stats.reused_tokens = pre.reused_tokens;

            if (pre.cancelled) {
                stats.prefill_s = seconds_since(t_req);
                stats.ttft_s = stats.prefill_s;
                stats.finish = FinishReason::cancelled;
                session_->forget_state();
                finalize_request_metrics(stats);
                return stats;
            }

            if (budget == 0) {
                cuda::sync_download(runtime_->stream());
                stats.prefill_s = seconds_since(t_req);
                stats.ttft_s = stats.prefill_s;
                stats.finish = hit_ctx_cap ? FinishReason::ctx_limit : FinishReason::length;
                finalize_request_metrics(stats);
                return stats;
            }

            bool saw_first = false;
            auto decode_t0 = t_req;
            std::vector<int32_t> generated;
            generated.reserve(static_cast<std::size_t>(budget));
            auto emit_cb = [&](std::span<const int32_t> chunk) -> bool {
                if (!saw_first && !chunk.empty()) {
                    const auto t_first = std::chrono::steady_clock::now();
                    stats.ttft_s = std::chrono::duration<double>(t_first - t_req).count();
                    stats.prefill_s = stats.ttft_s;
                    decode_t0 = t_first;
                    saw_first = true;
                }
                generated.insert(generated.end(), chunk.begin(), chunk.end());
                return on_tokens ? on_tokens(chunk) : true;
            };

            const models::SpecStats dec =
                use_spec
                    ? runtime_->run_spec_decode(pre.last_logits_dev, prompt_tokens, budget, sampling,
                                                stop_ids, *drafter_, emit_cb, cancel)
                    : runtime_->run_plain_decode(pre.last_logits_dev, prompt_tokens, budget, sampling,
                                                 stop_ids, emit_cb, cancel);
            cuda::sync_download(runtime_->stream());

            if (saw_first) {
                stats.decode_s = dec.generated_tokens > 1 ? seconds_since(decode_t0) : 0.0;
            } else {
                stats.prefill_s = seconds_since(t_req);
                stats.ttft_s = stats.prefill_s;
                stats.decode_s = 0.0;
            }
            stats.generated_tokens = dec.generated_tokens;
            stats.spec_rounds = dec.rounds;
            stats.spec_accepted_tokens = dec.accepted_tokens;
            stats.spec_verified_tokens = dec.verified_tokens;
            stats.finish = (hit_ctx_cap && dec.finish == FinishReason::length)
                               ? FinishReason::ctx_limit
                               : dec.finish;

            const std::size_t materialized = generated.empty() ? 0 : generated.size() - 1;
            const bool drafter_synced =
                drafter_ == nullptr || use_spec || materialized == 0;
            session_->note_decoded(std::span<const int32_t>(generated.data(), materialized),
                                   drafter_synced);
            finalize_request_metrics(stats);
            return stats;
        } catch (...) {
            session_->forget_state();
            refresh_vram_cache();
            throw;
        }
    }

    WarmStats warm_prefix(std::span<const int32_t> prefix) override {
        if (parallel_mode_) throw std::logic_error("warm prefix via parallel request admission");
        if (prefix.empty()) throw std::invalid_argument("LiveEngine::warm_prefix: prefix is empty");
        if (static_cast<int>(prefix.size()) >= runtime_->max_ctx_tokens()) {
            throw std::invalid_argument("LiveEngine::warm_prefix: prefix of " + std::to_string(prefix.size()) +
                                        " tokens does not fit max_ctx " +
                                        std::to_string(runtime_->max_ctx_tokens()));
        }
        if (store_ == nullptr) {
            throw std::runtime_error("LiveEngine::warm_prefix: KV parking is disabled (pass --kv-disk)");
        }
        const auto t0 = std::chrono::steady_clock::now();
        try {
            const Session::PrefillOutcome pre = session_->prepare_and_prefill(Prompt{prefix, {}}, {});
            cuda::sync_download(runtime_->stream());
            WarmStats out;
            out.prefix_tokens = static_cast<int>(prefix.size());
            out.reused_tokens = pre.reused_tokens;
            out.reuse = pre.reuse;
            out.prefill_s = seconds_since(t0);
            out.parked = session_->park_checkpoint();
            out.fingerprint = fingerprint_;
            out.parking = store_->stats();
            refresh_vram_cache();
            return out;
        } catch (...) {
            session_->forget_state();
            refresh_vram_cache();
            throw;
        }
    }

  private:
    struct Slot {
        std::unique_ptr<Session> session;
        Prompt prompt{};
        bool active = false;
        int wait_for = -1;
        bool prefilled = false;
        bool prefill_started = false;
        int shared_prefix = 0;
        Sampling sampling{};
        CancelToken cancel{};
        std::span<const int32_t> stop_ids;
        std::vector<int32_t> generated;
        GenerateStats stats{};
        int budget = 0;
        std::chrono::steady_clock::time_point start;
        std::chrono::steady_clock::time_point decode_start;
    };

    bool waiting_for(const Slot& slot) const noexcept {
        if (slot.wait_for < 0) return false;
        const auto& leader = parallel_[static_cast<std::size_t>(slot.wait_for)];
        return leader.active && !leader.prefilled;
    }

    ParallelStep advance_prefill(int id) {
        auto& slot = parallel_[static_cast<std::size_t>(id)];
        runtime_->select_slot(id);
        const Prompt target = slot.shared_prefix > 0
            ? Prompt{slot.prompt.ids.first(static_cast<std::size_t>(slot.shared_prefix)), {}}
            : slot.prompt;
        const auto t0 = std::chrono::steady_clock::now();
        const auto pre = slot.session->prepare_and_prefill(target, slot.cancel, parallel_prefill_chunk_);
        cuda::sync_download(runtime_->stream());
        slot.stats.prefill_s += seconds_since(t0);
        if (!pre.cancelled) {
            std::lock_guard lock(stats_mu_);
            cached_stats_.parallel_prefill_tokens += static_cast<uint64_t>(std::max(0, pre.processed_tokens - pre.reused_tokens));
            cached_stats_.parallel_prefill_s += seconds_since(t0);
        }
        if (!slot.prefill_started) {
            slot.stats.reused_tokens = pre.reused_tokens;
            slot.stats.reuse = pre.reuse;
            slot.prefill_started = true;
        }
        if (pre.cancelled || slot.cancel.is_requested()) {
            slot.session->forget_state();
            if (warm_slot_ == id) warm_slot_ = -1;
            return finish_slot(id, FinishReason::cancelled, {});
        }
        if (pre.processed_tokens < static_cast<int>(target.ids.size())) return {};
        if (slot.shared_prefix > 0) {
            slot.session->park_checkpoint();
            slot.shared_prefix = 0;
            warm_slot_ = -1;
            return {};
        }
        slot.prefilled = true;
        if (std::any_of(parallel_.begin(), parallel_.end(), [id](const Slot& other) {
                return other.active && other.wait_for == id;
            })) slot.session->park_checkpoint();
        for (auto& other : parallel_) if (other.wait_for == id) other.wait_for = -1;
        slot.stats.ttft_s = seconds_since(slot.start);
        slot.decode_start = std::chrono::steady_clock::now();
        if (slot.budget <= 0) return finish_slot(id, FinishReason::length, {});
        const int32_t token = runtime_->sample_row(pre.last_logits_dev, slot.sampling, 0);
        return accept_slot(id, token);
    }

    ParallelStep finish_slot(int id, FinishReason reason, std::optional<int32_t> token) {
        auto& slot = parallel_[static_cast<std::size_t>(id)];
        runtime_->select_slot(id);
        slot.active = false;
        for (auto& other : parallel_) if (other.wait_for == id) other.wait_for = -1;
        slot.stats.finish = reason;
        slot.stats.generated_tokens = static_cast<int>(slot.generated.size());
        slot.stats.decode_s = slot.generated.size() > 1 ? seconds_since(slot.decode_start) : 0.0;
        if (!slot.generated.empty()) {
            slot.session->note_decoded(std::span<const int32_t>(slot.generated).first(slot.generated.size() - 1), true);
        }
        finalize_request_metrics(slot.stats);
        return {token, true, slot.stats};
    }

    ParallelStep accept_slot(int id, int32_t token) {
        auto& slot = parallel_[static_cast<std::size_t>(id)];
        if (slot.sampling.constraint) slot.sampling.constraint->accept(token);
        slot.generated.push_back(token);
        if (std::find(slot.stop_ids.begin(), slot.stop_ids.end(), token) != slot.stop_ids.end()) {
            return finish_slot(id, FinishReason::stop, token);
        }
        if (static_cast<int>(slot.generated.size()) >= slot.budget) {
            return finish_slot(id, FinishReason::length, token);
        }
        return {token, false, {}};
    }

    int warm_slot_ = -1;
    int parallel_prefill_chunk_ = 2048;
    int parallel_decode_round_ = 0;
    std::size_t parallel_prefill_cursor_ = 0;
    bool parallel_mode_ = false;
    std::vector<Slot> parallel_;

    void refresh_vram_cache() noexcept {
        std::size_t free_bytes = 0;
        std::size_t total_bytes = 0;
        if (cudaMemGetInfo(&free_bytes, &total_bytes) != cudaSuccess) return;
        std::lock_guard lock(stats_mu_);
        cached_stats_.vram_used_bytes = total_bytes - free_bytes;
        cached_stats_.vram_total_bytes = total_bytes;
        if (parallel_mode_) {
            cached_stats_.used_ctx_tokens = 0;
            for (const auto& slot : parallel_) cached_stats_.used_ctx_tokens += slot.session->used_ctx_tokens();
        } else if (session_) cached_stats_.used_ctx_tokens = session_->used_ctx_tokens();
        if (store_) cached_stats_.parking = store_->stats();
    }

    void finalize_request_metrics(const GenerateStats& stats) {
        perf::state().emit(perf::Summary{
            .kv_format = kv::name_of(kv_format_),
            .reuse_mode = name_of(stats.reuse),
            .prompt_tokens = stats.prompt_tokens,
            .reused_tokens = stats.reused_tokens,
            .generated_tokens = stats.generated_tokens,
            .spec_rounds = stats.spec_rounds,
            .spec_accepted_tokens = stats.spec_accepted_tokens,
            .prefill_s = stats.prefill_s,
            .decode_s = stats.decode_s,
            .ttft_s = stats.ttft_s,
        });

        refresh_vram_cache();
        std::lock_guard lock(stats_mu_);
        cached_stats_.last_request = stats;
    }

    std::string model_id_;
    kv::Format kv_format_ = kv::Format::int8;
    tier::Fingerprint fingerprint_{};
    std::unique_ptr<models::ModelRuntime> runtime_;
    std::unique_ptr<draft::Drafter> drafter_;
    std::unique_ptr<tier::Store> store_;
    std::unique_ptr<Session> session_;

    mutable std::mutex stats_mu_;
    LiveStats cached_stats_{};
};

}  // namespace

std::optional<std::filesystem::path> find_dflash2(const std::filesystem::path& model_path) {
    namespace fs = std::filesystem;
    std::error_code ec;
    const fs::path abs = fs::absolute(model_path, ec).lexically_normal();
    fs::path dir = fs::is_directory(abs, ec) ? abs : abs.parent_path();
    if (dir.filename().empty()) dir = dir.parent_path();
    const std::string stem = parse::ascii_lower(dir.filename().string());
    const std::array<std::pair<fs::path, std::string>, 4> wanted{{
        {dir, "dflash2"},
        {dir.parent_path(), stem + "-dflash2"},
        {dir.parent_path(), stem + "_dflash2"},
        {dir.parent_path(), "dflash2"},
    }};
    for (const auto& [root, name] : wanted) {
        if (root.empty()) continue;
        for (fs::directory_iterator it(root, ec), end; !ec && it != end; it.increment(ec)) {
            if (!it->is_directory(ec)) continue;
            if (parse::ascii_lower(it->path().filename().string()) != name) continue;
            if (dflash2::is_dflash2_checkpoint(it->path())) return it->path();
        }
        ec.clear();
    }
    return std::nullopt;
}

std::unique_ptr<Engine> open_engine(const Options& options) {
    return std::make_unique<LiveEngine>(options);
}

}  // namespace seppia
