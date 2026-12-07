#include "models/qwen4/qwen4_internal.h"

#include "core/cuda/check.h"
#include "core/host/perf.h"
#include "core/host/check.h"
#include "models/common/spec_helpers.h"
#include "models/qwen4/qwen4_kernels.h"

#include <cuda_runtime.h>

#include <algorithm>
#include <array>
#include <cstring>
#include <vector>

namespace seppia::models::qwen4 {
namespace {

BitmaskBuf bitmask_buf(const State& st) noexcept {
    return {st.host_bitmask_pinned, st.dev_bitmask, st.bitmask_words, st.bitmask_stride_words};
}

int32_t sample_token_host(State& st, int vocab_size, Stream stream, const nn::Sampler& sampler,
                          kernels::head::SamplerRng& rng, const kernels::head::Workspace& hws,
                          const float* logits_dev, TokenConstraint* constraint) {
    const float* masked = apply_single_bitmask(bitmask_buf(st), logits_dev, st.dev_logits,
                                               vocab_size, vocab_size, constraint, stream);
    nn::Ctx c = nn::Ctx::over(st.decode_scratch.data(), st.decode_scratch.capacity_bytes(), stream);
    if (sampler.params.temperature <= 0.0f) {
        sampler.argmax(c, {masked, 1, vocab_size}, st.dev_argmax, vocab_size, hws);
    } else {
        sampler.sample(c, {masked, 1, vocab_size}, rng, st.dev_argmax, vocab_size, hws);
    }
    CUDA_CHECK(cudaMemcpyAsync(st.host_out_token_pinned, st.dev_argmax, sizeof(int32_t),
                               cudaMemcpyDeviceToHost, stream));
    cuda::sync_download(stream);
    return *st.host_out_token_pinned;
}

}

int32_t Qwen4Runtime::sample_row(const float* logits, const Sampling& sampling, int step) {
    if (static_cast<std::size_t>(step) < sampling.forced.size()) return sampling.forced[step];
    const nn::Sampler sampler{to_sampling_params(sampling)};
    kernels::head::SamplerRng rng{sampling.seed.value_or(1337ULL), static_cast<uint64_t>(step)};
    const kernels::head::Workspace hws{state_->head_scratch, state_->head_scratch_bytes,
                                       state_->head_counters, state_->head_counter_bytes};
    return sample_token_host(*state_, model_.vocab_size, stream_.get(), sampler, rng, hws,
                             logits, sampling.constraint.get());
}

void Qwen4Runtime::sample_rows(const float* logits, std::span<const Sampling* const> sampling,
                                 std::span<const int> steps, std::span<int32_t> tokens) {
    const int rows = static_cast<int>(sampling.size());
    SEPPIA_CHECK(rows > 0 && rows <= k_max_decode_m && steps.size() == sampling.size() &&
                 tokens.size() == sampling.size(), "qwen4: invalid sampler batch");
    const int vocab = model_.vocab_size;
    if (std::any_of(sampling.begin(), sampling.end(), [](const Sampling* s) {
            return s->temperature > 0.0f;
        })) {
        perf::state().note("parallel_sample", "non-greedy rows sampled individually");
        for (int i = 0; i < rows; ++i) {
            tokens[i] = sample_row(logits + static_cast<std::size_t>(i) * vocab, *sampling[i], steps[i]);
        }
        return;
    }
    const BitmaskBuf bm = bitmask_buf(*state_);
    bool masked = false;
    for (int i = 0; i < rows; ++i) {
        uint32_t* dst = bm.host_words + static_cast<std::size_t>(i) * bm.stride_words;
        TokenConstraint* constraint = sampling[i]->constraint.get();
        if (constraint && constraint->is_active() && constraint->fill_bitmask(dst, bm.words)) {
            masked = true;
        } else {
            std::fill_n(dst, bm.stride_words, uint32_t{0xffffffffu});
        }
    }
    if (masked) {
        CUDA_CHECK(cudaMemcpyAsync(bm.dev_words, bm.host_words,
            static_cast<std::size_t>(rows) * bm.stride_words * sizeof(uint32_t),
            cudaMemcpyHostToDevice, stream_.get()));
        kernels::head::apply_bitmask(const_cast<float*>(logits), bm.dev_words, rows, vocab,
                                        vocab, bm.stride_words, stream_.get());
    }
    nn::Ctx c = nn::Ctx::over(state_->decode_scratch.data(), state_->decode_scratch.capacity_bytes(), stream_.get());
    const kernels::head::Workspace hws{state_->head_scratch, state_->head_scratch_bytes,
                                       state_->head_counters, state_->head_counter_bytes};
    nn::Sampler sampler{};
    sampler.argmax(c, {logits, rows, vocab}, state_->dev_argmax, vocab, hws);
    CUDA_CHECK(cudaMemcpyAsync(state_->host_out_token_pinned, state_->dev_argmax,
        static_cast<std::size_t>(rows) * sizeof(int32_t), cudaMemcpyDeviceToHost, stream_.get()));
    cuda::sync_download(stream_.get());
    for (int i = 0; i < rows; ++i) {
        tokens[i] = static_cast<std::size_t>(steps[i]) < sampling[i]->forced.size()
            ? sampling[i]->forced[steps[i]] : state_->host_out_token_pinned[i];
    }
}

void Qwen4Runtime::set_inputs(std::span<const int32_t> tokens, int position) {
    const int m = static_cast<int>(tokens.size());
    SEPPIA_CHECK(m >= 1 && m <= k_max_decode_m, "qwen4::set_inputs: invalid width");
    SEPPIA_CHECK(position >= 0 && position + m <= state_->max_ctx,
                 "qwen4::set_inputs: position exceeds max_ctx_tokens");

    for (int i = 0; i < m; ++i) {
        state_->last_set_tokens[static_cast<std::size_t>(i)] = tokens[static_cast<std::size_t>(i)];
        state_->host_tokens_pinned[i] = tokens[static_cast<std::size_t>(i)];
    }
    state_->host_pos_pinned[0] = static_cast<int64_t>(position);
    state_->host_pos_pinned[1] = static_cast<int64_t>(position) + state_->seq->rope_pos_delta;
    state_->last_set_m = m;
    state_->seq->cur_pos = position;

    CUDA_CHECK(cudaMemcpyAsync(state_->dev_tokens, state_->host_tokens_pinned,
                               static_cast<std::size_t>(m) * sizeof(int32_t),
                               cudaMemcpyHostToDevice, stream_.get()));
    CUDA_CHECK(cudaMemcpyAsync(state_->dev_pos, state_->host_pos_pinned, 2 * sizeof(int64_t),
                               cudaMemcpyHostToDevice, stream_.get()));
}

const float* Qwen4Runtime::run_step(int m) { return run_decode_impl(m, true, false); }

const float* Qwen4Runtime::run_step_eager(int m) { return run_decode_impl(m, false, false); }

void Qwen4Runtime::run_greedy_step1() {
    const float* logits = run_decode_impl(1, true, false);
    nn::Ctx c = nn::Ctx::over(state_->decode_scratch.data(),
                              state_->decode_scratch.capacity_bytes(), stream_.get());
    nn::Sampler sampler{};
    const kernels::head::Workspace hws{state_->head_scratch, state_->head_scratch_bytes,
                                       state_->head_counters, state_->head_counter_bytes};
    sampler.argmax(c, {logits, 1, model_.vocab_size}, state_->dev_argmax, model_.vocab_size, hws);
}

const float* Qwen4Runtime::decode_logits(int32_t token, int position) {
    if (position < static_cast<int>(state_->seq->token_history.size())) {
        state_->seq->token_history.resize(static_cast<std::size_t>(position));
    }
    const std::array<int32_t, 1> tok{token};
    set_inputs(tok, position);
    const float* logits = run_step(1);
    state_->seq->token_history.push_back(token);
    state_->seq->cur_pos = position + 1;
    return logits;
}

void Qwen4Runtime::rollback_recurrent_to(int accepted_idx) {
    SEPPIA_CHECK(accepted_idx >= 0 && accepted_idx < k_max_decode_m - 1,
                 "qwen4: invalid rollback snapshot index");
    kernels_q4::rollback_recurrent_batched(state_->dev_rollback_regions,
                                           state_->rollback_regions_count,
                                           state_->rollback_total_ctas, accepted_idx, stream_.get());
}

SpecStats Qwen4Runtime::run_plain_decode(
    const float* first_logits_dev, int start_pos, int max_new_tokens, const Sampling& sampling,
    std::span<const int32_t> stop_ids,
    const std::function<bool(std::span<const int32_t>)>& on_tokens, CancelToken cancel) {
    SpecStats stats{};
    if (max_new_tokens <= 0) {
        stats.finish = FinishReason::length;
        return stats;
    }

    const kernels::head::Workspace hws{state_->head_scratch, state_->head_scratch_bytes,
                                       state_->head_counters, state_->head_counter_bytes};
    nn::Sampler sampler{to_sampling_params(sampling)};
    kernels::head::SamplerRng rng{sampling.seed.value_or(1337ULL), 0ULL};

    TokenConstraint* constraint = sampling.constraint.get();
    auto select_token = [&](const float* logits_dev, int gen_idx) -> int32_t {
        if (static_cast<std::size_t>(gen_idx) < sampling.forced.size()) {
            return sampling.forced[static_cast<std::size_t>(gen_idx)];
        }
        return sample_token_host(*state_, model_.vocab_size, stream_.get(), sampler, rng, hws,
                                 logits_dev, constraint);
    };

    const float* logits = first_logits_dev;
    int pos = start_pos;
    stats.finish = FinishReason::length;

    for (int step = 0; step < max_new_tokens; ++step) {
        if (cancel.is_requested()) {
            stats.finish = FinishReason::cancelled;
            break;
        }
        const int32_t tok = select_token(logits, step);
        if (constraint != nullptr) constraint->accept(tok);
        ++stats.generated_tokens;
        ++stats.rounds;

        if (on_tokens) {
            const std::array<int32_t, 1> emitted{tok};
            if (!on_tokens(emitted)) {
                stats.finish = FinishReason::cancelled;
                break;
            }
        }
        if (is_stop_token(tok, stop_ids)) {
            stats.finish = FinishReason::stop;
            break;
        }
        if (step + 1 >= max_new_tokens) {
            stats.finish = FinishReason::length;
            break;
        }
        if (pos >= state_->max_ctx) {
            stats.finish = FinishReason::ctx_limit;
            break;
        }
        logits = decode_logits(tok, pos);
        ++pos;
    }

    return stats;
}

SpecStats Qwen4Runtime::run_spec_decode(
    const float* first_logits_dev, int start_pos, int max_new_tokens, const Sampling& sampling,
    std::span<const int32_t> stop_ids, draft::Drafter& drafter,
    const std::function<bool(std::span<const int32_t>)>& on_tokens, CancelToken cancel) {
    if (!sampling.forced.empty() || state_->gdn_conv_snap.empty()) {
        return run_plain_decode(first_logits_dev, start_pos, max_new_tokens, sampling, stop_ids,
                                on_tokens, cancel);
    }

    SpecStats stats{};
    stats.verified_tokens = 0;
    if (max_new_tokens <= 0) {
        stats.finish = FinishReason::length;
        return stats;
    }

    const kernels::head::Workspace hws{state_->head_scratch, state_->head_scratch_bytes,
                                       state_->head_counters, state_->head_counter_bytes};
    nn::Sampler sampler{to_sampling_params(sampling)};
    kernels::head::SamplerRng rng{sampling.seed.value_or(1337ULL), 0ULL};
    const kernels::head::VerifyScratch vsc{state_->verify_probs, state_->verify_resid, nullptr,
                                           nullptr};

    TokenConstraint* constraint = sampling.constraint.get();
    int32_t anchor =
        sample_token_host(*state_, model_.vocab_size, stream_.get(), sampler, rng, hws,
                          first_logits_dev, constraint);
    if (constraint != nullptr) constraint->accept(anchor);
    ++stats.generated_tokens;
    if (on_tokens) {
        const std::array<int32_t, 1> emitted{anchor};
        if (!on_tokens(emitted)) {
            stats.finish = FinishReason::cancelled;
            return stats;
        }
    }
    if (is_stop_token(anchor, stop_ids)) {
        stats.finish = FinishReason::stop;
        return stats;
    }
    if (stats.generated_tokens >= max_new_tokens) {
        stats.finish = FinishReason::length;
        return stats;
    }

    int pos = start_pos;
    if (pos >= state_->max_ctx) {
        stats.finish = FinishReason::ctx_limit;
        return stats;
    }

    uint64_t draft_seed = rng.seed;
    auto next_draft_seed = [&]() noexcept { return draft_seed++; };
    const uint16_t* const taps_dev =
        wants_raw_hc_ ? reinterpret_cast<const uint16_t*>(state_->dev_hc_mid)
                      : (drafter.has_taps() ? state_->dev_taps : nullptr);

    draft::Proposal prop = drafter.propose(anchor, pos, sampler.params.temperature,
                                           next_draft_seed(), stream_.get());
    std::array<int32_t, k_max_decode_m> batch_tokens{};
    std::array<int32_t, k_max_decode_m> committed{};

    while (stats.generated_tokens < max_new_tokens) {
        if (cancel.is_requested()) {
            stats.finish = FinishReason::cancelled;
            break;
        }
        if (pos >= state_->max_ctx) {
            stats.finish = FinishReason::ctx_limit;
            break;
        }

        const int rem_ctx = state_->max_ctx - pos;
        const int rem_gen = max_new_tokens - stats.generated_tokens;
        const int max_k = std::min({prop.max_tokens, k_max_decode_m - 1, rem_ctx - 1, rem_gen - 1});
        int k_draft = download_draft_tokens(prop, max_k, state_->host_draft_count_pinned,
                                            state_->host_draft_tokens_pinned, stream_.get());

        if (constraint != nullptr && k_draft > 0) {
            k_draft = clip_constrained_draft(
                constraint, std::span<const int32_t>(state_->host_draft_tokens_pinned,
                                                     static_cast<std::size_t>(k_draft)));
        }

        const int round_pos = pos;
        *stats.verified_tokens += k_draft;

        if (k_draft == 0) {
            const float* logits = decode_logits(anchor, round_pos);
            pos = round_pos + 1;
            const int32_t next_tok = sample_token_host(*state_, model_.vocab_size, stream_.get(),
                                                       sampler, rng, hws, logits, constraint);
            if (constraint != nullptr) constraint->accept(next_tok);
            ++stats.generated_tokens;
            ++stats.rounds;
            bool hit_cancel = false;
            if (on_tokens) {
                const std::array<int32_t, 1> emitted{next_tok};
                if (!on_tokens(emitted)) hit_cancel = true;
            }
            const bool hit_stop = is_stop_token(next_tok, stop_ids);
            const bool hit_len = stats.generated_tokens >= max_new_tokens;
            const bool hit_ctx = pos >= state_->max_ctx;
            if (hit_cancel || hit_stop || hit_len || hit_ctx || cancel.is_requested()) {
                drafter.finish_round({}, nullptr, taps_dev, round_pos + 1, stream_.get());
                stats.finish = finish_reason_of(hit_cancel || cancel.is_requested(), hit_stop, hit_len);
                break;
            }
            const std::array<int32_t, 1> verified{next_tok};
            anchor = next_tok;
            prop = drafter.advance(verified, nullptr, taps_dev, round_pos + 1,
                                   sampler.params.temperature, next_draft_seed(), stream_.get());
            continue;
        }

        const int m = k_draft + 1;
        batch_tokens[0] = anchor;
        for (int i = 0; i < k_draft; ++i) {
            batch_tokens[static_cast<std::size_t>(i + 1)] = state_->host_draft_tokens_pinned[i];
        }

        set_inputs(std::span<const int32_t>(batch_tokens.data(), static_cast<std::size_t>(m)),
                   round_pos);
        const float* logits = run_decode_impl(m, true, true);
        if (constraint != nullptr) {
            apply_batch_bitmask(bitmask_buf(*state_), state_->dev_logits, model_.vocab_size,
                                model_.vocab_size,
                                std::span<const int32_t>(state_->host_draft_tokens_pinned,
                                                         static_cast<std::size_t>(k_draft)),
                                constraint, stream_.get());
        }

        draft::Proposal clipped = prop;
        clipped.max_tokens = k_draft;
        clipped.host_count = k_draft;
        clipped.count_dev = nullptr;
        nn::Ctx c = nn::Ctx::over(state_->decode_scratch.data(),
                                  state_->decode_scratch.capacity_bytes(), stream_.get());
        sampler.verify(c, {logits, m, model_.vocab_size}, clipped, rng, state_->dev_accept,
                       model_.vocab_size, vsc, hws);
        CUDA_CHECK(cudaMemcpyAsync(state_->host_accept_pinned, state_->dev_accept,
                                   sizeof(kernels::head::AcceptResult), cudaMemcpyDeviceToHost,
                                   stream_.get()));
        cuda::sync_download(stream_.get());

        const int accepted = std::clamp(state_->host_accept_pinned->accepted, 0, k_draft);
        const int32_t next_tok = state_->host_accept_pinned->next;

        for (int i = 0; i < accepted; ++i) {
            committed[static_cast<std::size_t>(i)] = state_->host_draft_tokens_pinned[i];
        }
        committed[static_cast<std::size_t>(accepted)] = next_tok;

        const int round_len = accepted + 1;
        bool hit_stop = false;
        int emit_n = 0;
        for (int i = 0; i < round_len; ++i) {
            if (stats.generated_tokens + emit_n >= max_new_tokens) break;
            ++emit_n;
            if (is_stop_token(committed[static_cast<std::size_t>(i)], stop_ids)) {
                hit_stop = true;
                break;
            }
        }
        stats.rounds += 1;
        stats.accepted_tokens += accepted;
        stats.generated_tokens += emit_n;

        const std::span<const int32_t> emit_span(committed.data(), static_cast<std::size_t>(emit_n));
        bool hit_cancel = cancel.is_requested();
        if (on_tokens && !emit_span.empty() && !on_tokens(emit_span)) {
            hit_cancel = true;
        }
        const bool hit_len = stats.generated_tokens >= max_new_tokens;
        const bool hit_ctx = (round_pos + emit_n) >= state_->max_ctx;
        const bool terminal = hit_cancel || hit_stop || hit_len || hit_ctx;
        const int keep_acc = terminal ? std::max(0, emit_n - 1) : accepted;

        if (keep_acc < k_draft) {
            rollback_recurrent_to(keep_acc);
        }
        for (int i = 0; i <= keep_acc; ++i) {
            state_->seq->token_history.push_back(batch_tokens[static_cast<std::size_t>(i)]);
        }
        pos = round_pos + keep_acc + 1;
        state_->seq->cur_pos = pos;

        if (terminal) {
            drafter.finish_round(
                std::span<const int32_t>(committed.data(), static_cast<std::size_t>(keep_acc)),
                nullptr, taps_dev, round_pos + 1, stream_.get());
            stats.finish = finish_reason_of(hit_cancel, hit_stop, hit_len);
            break;
        }

        if (constraint != nullptr) {
            for (int i = 0; i < round_len; ++i) {
                constraint->accept(committed[static_cast<std::size_t>(i)]);
            }
        }
        anchor = next_tok;
        prop = drafter.advance(
            std::span<const int32_t>(committed.data(), static_cast<std::size_t>(round_len)),
            nullptr, taps_dev, round_pos + 1, sampler.params.temperature, next_draft_seed(),
            stream_.get());
    }

    return stats;
}

}  // namespace seppia::models::qwen4
