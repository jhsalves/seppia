#include "l1_common.h"
#include <cstdio>
#include <vector>

using namespace seppia;
using namespace seppia::test::l1;

int main() {
    const auto model_path = skip_unless_gpu_and_model();
    if (!model_path) return seppia::test::k_skip_code;
    return seppia::test::run("model_parked_prefix", [&] {
        auto opt = make_base_options(*model_path, 4096, true, false);
        opt.overrides.kv = kv::Format::fp8;
        opt.overrides.prefill_chunk_tokens = 512;
        opt.moe_host_bytes = 0;
        opt.tier.host_mode = tier::HostMode::fixed_bytes;
        opt.tier.host_budget_bytes = std::size_t{2048} << 20;
        opt.tier.min_park_tokens = 256;
        const auto prefix = make_random_ids(501, 600);
        const auto other = make_random_ids(502, 400);
        const auto suffix = make_random_ids(503, 26);
        auto follow = prefix;
        follow.insert(follow.end(), suffix.begin(), suffix.end());
        GenOut live, parked;
        {
            auto engine = open_engine(opt);
            SEPPIA_TEST_CHECK(engine->warm_prefix(prefix).parked);
            live = run_generate(*engine, follow, 48, greedy_sampling());
            SEPPIA_TEST_EQ(live.stats.reuse, ReuseMode::extend);
        }
        {
            auto engine = open_engine(opt);
            SEPPIA_TEST_CHECK(engine->warm_prefix(prefix).parked);
            (void)run_generate(*engine, other, 4, greedy_sampling());
            parked = run_generate(*engine, follow, 48, greedy_sampling());
            SEPPIA_TEST_EQ(parked.stats.reuse, ReuseMode::parked);
        }
        SEPPIA_TEST_EQ(live.tokens.size(), std::size_t{48});
        SEPPIA_TEST_EQ(parked.tokens.size(), live.tokens.size());
        SEPPIA_TEST_EQ(live.stats.reused_tokens, static_cast<int>(prefix.size()));
        SEPPIA_TEST_EQ(parked.stats.reused_tokens, live.stats.reused_tokens);
        std::size_t matched = 0;
        while (matched < live.tokens.size() && matched < parked.tokens.size() &&
               live.tokens[matched] == parked.tokens[matched]) ++matched;
        std::printf("matched %zu/%zu tokens, live reuse %d, parked reuse %d\n", matched,
                    live.tokens.size(), live.stats.reused_tokens, parked.stats.reused_tokens);
        SEPPIA_TEST_CHECK(live.tokens == parked.tokens);
    });
}
