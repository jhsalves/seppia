#include "engine/host/scheduler.h"

#include "core/host/log.h"

#include <algorithm>
#include <cstdio>
#include <exception>
#include <random>
#include <span>
#include <string>
#include <utility>

namespace seppia {
namespace {

std::string random_hex32() {
    thread_local std::mt19937_64 rng{
        std::random_device{}() ^ (static_cast<uint64_t>(std::random_device{}()) << 32)};
    char buf[33];
    std::snprintf(buf, sizeof(buf), "%016llx%016llx",
                  static_cast<unsigned long long>(rng()),
                  static_cast<unsigned long long>(rng()));
    return std::string(buf, 32);
}

}  // namespace

Job::Job(std::vector<int32_t>&& prompt_ids_in, int max_new_tokens_in, Sampling sampling_in,
         std::vector<PromptImage>&& images_in)
    : id("chatcmpl-" + random_hex32()),
      prompt_ids(std::move(prompt_ids_in)),
      images(std::move(images_in)),
      max_new_tokens(max_new_tokens_in),
      sampling(sampling_in),
      submitted_at(Clock::now()) {}

std::optional<Clock::time_point> Job::started_at() const {
    std::lock_guard lock(mu_);
    return started_at_;
}

JobBatch Job::take(Clock::duration timeout) {
    std::unique_lock lock(mu_);
    cv_.wait_for(lock, timeout, [&] { return !tokens_.empty() || failure_.has_value() || end_; });
    JobBatch batch;
    batch.tokens.assign(tokens_.begin(), tokens_.end());
    tokens_.clear();
    batch.failure = std::exchange(failure_, std::nullopt);
    batch.end = std::exchange(end_, false);
    return batch;
}

void Job::mark_started() {
    std::lock_guard lock(mu_);
    started_at_ = Clock::now();
}

void Job::push(std::span<const int32_t> tokens) {
    if (tokens.empty()) return;
    {
        std::lock_guard lock(mu_);
        tokens_.insert(tokens_.end(), tokens.begin(), tokens.end());
    }
    cv_.notify_all();
}

void Job::fail(std::string message) {
    {
        std::lock_guard lock(mu_);
        failure_ = std::move(message);
    }
    cv_.notify_all();
}

void Job::finish() {
    {
        std::lock_guard lock(mu_);
        end_ = true;
    }
    cv_.notify_all();
}

Scheduler::Scheduler(Engine& engine, std::vector<int32_t> stop_ids, int max_queue)
    : engine_(engine),
      stop_list_(std::move(stop_ids)),
      stop_set_(stop_list_.begin(), stop_list_.end()),
      max_queue_(std::max(0, max_queue)),
      slots_(engine.parallel_mode() ? static_cast<std::size_t>(engine.parallel_slots()) : 0),
      worker_([this] { worker_loop(); }) {}

Scheduler::~Scheduler() { close(); }

bool Scheduler::submit(std::shared_ptr<Job> job) {
    if (!job) return false;
    {
        std::lock_guard lock(mu_);
        const int running = slots_.empty() ? (active_ != nullptr ? 1 : 0) :
            static_cast<int>(std::count_if(slots_.begin(), slots_.end(), [](const auto& p) { return p != nullptr; }));
        const int in_flight = static_cast<int>(waiting_.size()) + running;
        if (closed_ || in_flight >= engine_.parallel_slots() + max_queue_) return false;
        waiting_.push_back(std::move(job));
    }
    cv_.notify_all();
    return true;
}

void Scheduler::withdraw(const std::shared_ptr<Job>& job) {
    if (!job) return;
    job->cancel();
    bool removed = false;
    {
        std::lock_guard lock(mu_);
        auto it = std::find(waiting_.begin(), waiting_.end(), job);
        if (it != waiting_.end()) {
            waiting_.erase(it);
            removed = true;
        }
    }
    if (removed) job->finish();
}

SchedulerStats Scheduler::stats() const {
    std::lock_guard lock(mu_);
    const int running = slots_.empty() ? (active_ != nullptr ? 1 : 0) :
        static_cast<int>(std::count_if(slots_.begin(), slots_.end(), [](const auto& p) { return p != nullptr; }));
    return SchedulerStats{static_cast<int>(waiting_.size()), running > 0, max_queue_, running,
                          engine_.parallel_slots()};
}

void Scheduler::close() {
    {
        std::lock_guard lock(mu_);
        closed_ = true;
        for (auto& job : waiting_) {
            job->cancel();
            job->fail("server shutting down");
            job->finish();
        }
        waiting_.clear();
        if (active_) active_->cancel();
        for (const auto& slot : slots_) if (slot) slot->cancel();
    }
    cv_.notify_all();
    if (worker_.joinable()) worker_.join();
}

void Scheduler::worker_loop() {
    if (!slots_.empty()) {
        parallel_loop();
        return;
    }
    for (;;) {
        std::shared_ptr<Job> job;
        {
            std::unique_lock lock(mu_);
            cv_.wait(lock, [&] { return !waiting_.empty() || closed_; });
            if (closed_) return;
            job = waiting_.front();
            waiting_.pop_front();
            active_ = job;
        }
        run_job(*job);
        job->finish();
        {
            std::lock_guard lock(mu_);
            active_.reset();
        }
    }
}

void Scheduler::release_slot(int slot, const std::shared_ptr<Job>& job, const ParallelStep& result) {
    if (result.token && !job->is_cancelled()) job->push(std::span<const int32_t>(&*result.token, 1));
    if (!result.done) return;
    job->finish();
    std::lock_guard lock(mu_);
    slots_[static_cast<std::size_t>(slot)].reset();
}

void Scheduler::parallel_loop() {
    std::array<int, 8> ids{};
    std::array<ParallelStep, 8> results{};
    while (true) {
        {
            std::unique_lock lock(mu_);
            cv_.wait(lock, [&] {
                return closed_ || !waiting_.empty() ||
                    std::any_of(slots_.begin(), slots_.end(), [](const auto& p) { return p != nullptr; });
            });
            if (!closed_ && !waiting_.empty() &&
                std::none_of(slots_.begin(), slots_.end(), [](const auto& p) { return p != nullptr; })) {
                const auto delay = waiting_.front()->prompt_ids.size() >= 256 ? 20 : 2;
                cv_.wait_for(lock, std::chrono::milliseconds(delay), [&] {
                    return closed_ || waiting_.size() >= slots_.size();
                });
            }
            if (closed_) {
                for (auto& job : slots_) {
                    if (job) { job->finish(); job.reset(); }
                }
                return;
            }
        }
        int shared_prefix = 0;
        {
            std::lock_guard lock(mu_);
            if (waiting_.size() > 1 &&
                std::none_of(slots_.begin(), slots_.end(), [](const auto& p) { return p != nullptr; })) {
                const auto& first = waiting_.front()->prompt_ids;
                std::size_t prefix = first.size();
                const std::size_t n = std::min(waiting_.size(), slots_.size());
                for (std::size_t j = 1; j < n && prefix >= 256; ++j) {
                    const auto& other = waiting_[j]->prompt_ids;
                    prefix = std::min(prefix, other.size());
                    prefix = static_cast<std::size_t>(std::mismatch(first.begin(),
                        first.begin() + static_cast<std::ptrdiff_t>(prefix), other.begin()).first - first.begin());
                }
                if (prefix >= 256) shared_prefix = static_cast<int>(prefix);
            }
        }
        for (int i = 0; i < static_cast<int>(slots_.size()); ++i) {
            std::shared_ptr<Job> job;
            {
                std::lock_guard lock(mu_);
                if (closed_ || waiting_.empty() || slots_[static_cast<std::size_t>(i)]) continue;
                job = waiting_.front();
                waiting_.pop_front();
                slots_[static_cast<std::size_t>(i)] = job;
            }
            try {
                job->mark_started();
                if (job->is_cancelled()) {
                    release_slot(i, job, {std::nullopt, true, {}});
                    continue;
                }
                const auto result = engine_.parallel_start(i, Prompt{job->prompt_ids, job->images},
                    job->max_new_tokens, job->sampling, stop_list_, job->cancel_token(), shared_prefix);
                shared_prefix = 0;
                release_slot(i, job, result);
            } catch (const std::exception& e) {
                engine_.parallel_cancel(i);
                job->fail(std::string("generation failed: ") + e.what());
                release_slot(i, job, {std::nullopt, true, {}});
            }
        }
        std::size_t count = 0;
        for (int i = 0; i < static_cast<int>(slots_.size()); ++i) {
            if (slots_[static_cast<std::size_t>(i)]) ids[count++] = i;
        }
        if (count == 0) continue;
        try {
            engine_.parallel_step(std::span(ids).first(count), std::span(results).first(count));
            for (std::size_t j = 0; j < count; ++j) {
                const int id = ids[j];
                const auto job = slots_[static_cast<std::size_t>(id)];
                release_slot(id, job, results[j]);
            }
        } catch (const std::exception& e) {
            for (std::size_t j = 0; j < count; ++j) {
                const int id = ids[j];
                const auto job = slots_[static_cast<std::size_t>(id)];
                if (!job) continue;
                engine_.parallel_cancel(id);
                job->fail(std::string("generation failed: ") + e.what());
                release_slot(id, job, {std::nullopt, true, {}});
            }
        }
    }
}

void Scheduler::run_job(Job& job) {
    if (job.is_cancelled()) return;
    job.mark_started();

    int emitted = 0;
    std::vector<int32_t> batch;
    const auto on_tokens = [&](std::span<const int32_t> tokens) -> bool {
        batch.clear();
        bool keep_going = true;
        for (int32_t tok : tokens) {
            if (job.is_cancelled()) {
                keep_going = false;
                break;
            }
            batch.push_back(tok);
            ++emitted;
            if (stop_set_.contains(tok) || emitted >= job.max_new_tokens || job.is_cancelled()) {
                keep_going = false;
                break;
            }
        }
        job.push(batch);
        return keep_going;
    };

    try {
        const Prompt prompt{job.prompt_ids, job.images};
        const GenerateStats st = engine_.generate(
            prompt, job.max_new_tokens, job.sampling, stop_list_, on_tokens, job.cancel_token());
        char fields[256];
        std::snprintf(fields, sizeof(fields),
                      "id=%s reuse=%.*s reused=%d prefilled=%d generated=%d prefill_s=%.3f decode_s=%.3f",
                      job.id.c_str(),
                      static_cast<int>(name_of(st.reuse).size()), name_of(st.reuse).data(),
                      st.reused_tokens, st.prompt_tokens - st.reused_tokens, st.generated_tokens,
                      st.prefill_s, st.decode_s);
        log::emit("request", fields);
    } catch (const std::exception& e) {
        log::error(std::string("generation failed: ") + e.what());
        job.fail(std::string("generation failed: ") + e.what());
    } catch (...) {
        log::error("generation failed: unknown exception");
        job.fail("generation failed: unknown exception");
    }
}

}  // namespace seppia
