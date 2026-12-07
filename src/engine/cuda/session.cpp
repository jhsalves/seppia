#include "engine/cuda/session.h"

#include "models/inkling2/inkling2.h"
#include "models/qwen4/qwen4.h"

#include <mutex>

#include "core/cuda/check.h"
#include "core/host/check.h"
#include "core/host/perf.h"

#include <cuda_runtime.h>

#include <algorithm>
#include <memory>
#include <optional>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace seppia {

void register_builtin_models() {
    static std::once_flag once;
    std::call_once(once, [] {
        models::inkling2::register_family();
        models::qwen4::register_family();
    });
}

models::RuntimeConfig make_runtime_config(const ResolvedOptions& resolved, const gpu::Facts& facts,
                                         bool allow_pruned_unembed, bool enable_spec) {
    models::RuntimeConfig cfg{};
    cfg.model_path = resolved.options.model_path;
    cfg.vision_path = resolved.options.vision_path;
    cfg.ple_path = resolved.options.ple_path;
    cfg.vision_disabled = resolved.options.overrides.has_vision.has_value() &&
                          !*resolved.options.overrides.has_vision;
    cfg.model = ModelConfig{};
    cfg.facts = facts;
    cfg.profile = resolved.profile;
    cfg.policy = resolved.weight_policy;
    cfg.max_ctx_tokens = resolved.profile.ctx.tokens;
    cfg.cap_ctx_tokens = resolved.profile.ctx.tokens;
    cfg.use_cuda_graphs = resolved.options.use_cuda_graphs;
    cfg.use_pruned_unembed = allow_pruned_unembed;
    cfg.enable_spec = enable_spec;
    cfg.parallel_slots = resolved.options.parallel_slots;
    cfg.parallel_mode = resolved.options.parallel_mode;
    cfg.vram_budget_bytes = resolved.vram_budget_bytes;
    cfg.moe_host_bytes = resolved.options.moe_host_bytes;
    cfg.is_vram_tight = resolved.is_vram_tight;
    return cfg;
}

std::size_t free_vram_bytes() {
    std::size_t free_bytes = 0;
    std::size_t total_bytes = 0;
    CUDA_CHECK(cudaMemGetInfo(&free_bytes, &total_bytes));
    return free_bytes;
}

int fit_ctx_or_throw(const ResolvedOptions& resolved, std::size_t margin_bytes, const char* caller,
                     const ModelConfig& model) {
    const gpu::Profile& profile = resolved.profile;
    if (profile.ctx.mode != gpu::CtxMode::auto_fit) return profile.ctx.tokens;
    std::size_t free_bytes = free_vram_bytes();
    if (resolved.options.vram_budget_bytes > 0 && resolved.free_vram_bytes >= free_bytes) {
        const std::size_t used = resolved.free_vram_bytes - free_bytes;
        const std::size_t left = resolved.vram_budget_bytes > used ? resolved.vram_budget_bytes - used : 0;
        free_bytes = std::min(free_bytes, left + margin_bytes);
    }
    const int fitted = gpu::fit_ctx(free_bytes, margin_bytes, profile.precision.kv,
                                    profile.ctx.tokens, model);
    if (fitted < 16) {
        throw std::runtime_error(std::string(caller) +
                                 ": insufficient free VRAM to fit minimum context");
    }
    return fitted;
}

Session::Session(models::ModelRuntime& runtime, draft::Drafter* drafter, tier::Store* store,
                 int min_park_tokens, bool allow_equal) noexcept
    : runtime_(runtime),
      drafter_(drafter),
      store_(store),
      min_park_tokens_(std::max(0, min_park_tokens)), allow_equal_(allow_equal) {}

bool Session::checkpoint_matches(std::span<const int32_t> ids, int minimum) const noexcept {
    return has_checkpoint_ && checkpoint_ids_.size() >= static_cast<std::size_t>(minimum) &&
        checkpoint_ids_.size() <= ids.size() &&
        std::equal(checkpoint_ids_.begin(), checkpoint_ids_.end(), ids.begin());
}

bool Session::park_checkpoint() {
    if (store_ == nullptr || !has_checkpoint_) return false;
    const int n = static_cast<int>(checkpoint_ids_.size());
    if (n < min_park_tokens_) return false;
    if (allow_equal_ && store_->find_prefix(checkpoint_ids_, n, true)) return true;

    tier::Entry entry;
    entry.tokens = checkpoint_ids_;
    if (drafter_ != nullptr) {
        const std::span<const int32_t> ctx = drafter_->context_tokens();
        entry.drafter_context.assign(ctx.begin(), ctx.end());
    }

    std::vector<ConstDeviceSpan> src = runtime_.park_read_spans(n);
    if (drafter_ != nullptr) {
        const std::vector<ConstDeviceSpan> draft_spans = drafter_->checkpoint_read_spans();
        src.insert(src.end(), draft_spans.begin(), draft_spans.end());
    }
    return store_->park(std::move(entry), src, runtime_.stream()).has_value();
}

void Session::reset_all() {
    runtime_.reset_state();
    if (drafter_ != nullptr) drafter_->reset(runtime_.stream());
    tokens_in_state_.clear();
    checkpoint_ids_.clear();
    has_checkpoint_ = false;
    drafter_in_step_ = true;
}

Session::PrefillOutcome Session::prepare_and_prefill(const Prompt& prompt, CancelToken cancel, int max_chunk_tokens) {
    const std::span<const int32_t> ids = prompt.ids;
    SEPPIA_CHECK(!ids.empty(), "Session::prepare_and_prefill: prompt is empty");
    const std::size_t n = ids.size();

    const bool can_extend =
        !tokens_in_state_.empty() && (drafter_ == nullptr || drafter_in_step_) &&
        tokens_in_state_.size() < n &&
        std::equal(tokens_in_state_.begin(), tokens_in_state_.end(), ids.begin());

    const bool can_checkpoint =
        !can_extend && has_checkpoint_ && !checkpoint_ids_.empty() &&
        checkpoint_ids_.size() <= n &&
        std::equal(checkpoint_ids_.begin(), checkpoint_ids_.end(), ids.begin());

    const std::size_t live_matched =
        can_extend ? tokens_in_state_.size() : (can_checkpoint ? checkpoint_ids_.size() : 0);

    std::optional<tier::PrefixMatch> parked_match;
    if (store_ != nullptr) {
        const int min_tokens = std::max(min_park_tokens_, static_cast<int>(live_matched) + 1);
        parked_match = store_->find_prefix(ids, min_tokens, allow_equal_);
    }

    int start = 0;
    ReuseMode reuse = ReuseMode::none;
    const float* last_logits_dev = nullptr;

    if (parked_match.has_value()) {
        const uint64_t restore_id = parked_match->id;
        const std::shared_ptr<const tier::Meta> meta = store_->meta(restore_id);
        park_checkpoint();

        bool restored = false;
        if (meta != nullptr && !meta->entry.tokens.empty() && meta->entry.tokens.size() <= n) {
            const int matched = static_cast<int>(meta->entry.tokens.size());
            std::vector<DeviceSpan> dst = runtime_.park_write_spans(matched);
            if (drafter_ != nullptr) {
                const std::vector<DeviceSpan> draft_spans = drafter_->checkpoint_write_spans();
                dst.insert(dst.end(), draft_spans.begin(), draft_spans.end());
            }
            restored = store_->restore(restore_id, dst, runtime_.stream());
            if (restored) {
                if (drafter_ != nullptr) {
                    drafter_->adopt_checkpoint(meta->entry.drafter_context, runtime_.stream());
                }
                runtime_.restore_device_checkpoint(meta->entry.tokens);
                if (drafter_ != nullptr) drafter_->restore_checkpoint(runtime_.stream());
                checkpoint_ids_ = meta->entry.tokens;
                tokens_in_state_ = checkpoint_ids_;
                has_checkpoint_ = true;
                drafter_in_step_ = true;
                start = matched;
                last_logits_dev = runtime_.checkpoint_logits_dev();
                reuse = ReuseMode::parked;
            }
        }
        if (!restored) {
            perf::state().note("tier_restore_evicted",
                               "parked entry evicted under tight budget; falling back to reset + prefill");
            reset_all();
            start = 0;
            reuse = ReuseMode::none;
        }
    } else if (can_extend) {
        start = static_cast<int>(tokens_in_state_.size());
        reuse = ReuseMode::extend;
    } else if (can_checkpoint) {
        runtime_.restore_device_checkpoint(checkpoint_ids_);
        if (drafter_ != nullptr) drafter_->restore_checkpoint(runtime_.stream());
        tokens_in_state_ = checkpoint_ids_;
        drafter_in_step_ = true;
        start = static_cast<int>(checkpoint_ids_.size());
        last_logits_dev = runtime_.checkpoint_logits_dev();
        reuse = ReuseMode::checkpoint;
    } else {
        park_checkpoint();
        reset_all();
        start = 0;
        reuse = ReuseMode::none;
    }

    const std::size_t target = max_chunk_tokens > 0 ?
        std::min(n, static_cast<std::size_t>(start) + static_cast<std::size_t>(max_chunk_tokens)) : n;
    if (static_cast<std::size_t>(start) < target) {
        const models::PrefillRequest req{
            .tokens = ids.subspan(static_cast<std::size_t>(start), target - static_cast<std::size_t>(start)),
            .images = prompt.images,
            .start_pos = start,
            .record_taps = drafter_ != nullptr && drafter_->has_taps(),
            .cancel = cancel,
        };
        const models::PrefillResult pre = runtime_.prefill(req, drafter_);
        if (pre.cancelled) {
            return PrefillOutcome{nullptr, start, reuse, true};
        }
        last_logits_dev = pre.last_logits_dev;
        tokens_in_state_.assign(ids.begin(), ids.begin() + static_cast<std::ptrdiff_t>(target));
        drafter_in_step_ = true;

        if (target == n) {
            runtime_.save_device_checkpoint();
            if (drafter_ != nullptr) drafter_->save_checkpoint(runtime_.stream());
            checkpoint_ids_ = tokens_in_state_;
            has_checkpoint_ = true;
        }
    }

    return PrefillOutcome{last_logits_dev, start, reuse, false, static_cast<int>(target)};
}

void Session::note_decoded(std::span<const int32_t> materialized_tokens, bool drafter_synced) {
    if (!materialized_tokens.empty()) {
        tokens_in_state_.insert(tokens_in_state_.end(), materialized_tokens.begin(),
                                materialized_tokens.end());
    }
    if (!drafter_synced) drafter_in_step_ = false;
}

void Session::forget_state() noexcept {
    cuda::drain_teardown(runtime_.stream());
    tokens_in_state_.clear();
    checkpoint_ids_.clear();
    has_checkpoint_ = false;
    drafter_in_step_ = true;
    try {
        runtime_.reset_state();
        if (drafter_ != nullptr) drafter_->reset(runtime_.stream());
    } catch (...) {
    }
}

}  // namespace seppia
