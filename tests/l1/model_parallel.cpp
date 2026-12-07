#include "l1_common.h"
#include "text/chat.h"

#include <array>
#include <string>
#include <vector>

using namespace seppia;
using namespace seppia::test::l1;

namespace {

std::vector<int32_t> prompt(const text::ChatFormat& fmt, const std::string& content) {
    text::ChatOptions options;
    options.enable_thinking = false;
    return fmt.render(nlohmann::ordered_json::array({{{"role", "user"}, {"content", content}}}),
                      nullptr, options).ids;
}

std::vector<int32_t> run_one(Engine& engine, int slot, std::span<const int32_t> ids,
                             int tokens, std::span<const int32_t> stops) {
    const auto start = engine.parallel_start(slot, Prompt{ids, {}}, tokens, greedy_sampling(), stops, {});
    SEPPIA_TEST_CHECK(!start.done);
    std::vector<int32_t> generated;
    if (start.token) generated.push_back(*start.token);
    const std::array<int, 1> active{slot};
    std::array<ParallelStep, 1> result{};
    for (int step = 0; step < 2048; ++step) {
        engine.parallel_step(active, result);
        if (result[0].token) generated.push_back(*result[0].token);
        if (result[0].done) return generated;
    }
    throw std::runtime_error("parallel request did not finish");
}

std::string answer(const text::ChatFormat& fmt, std::span<const int32_t> tokens,
                   std::span<const int32_t> stops) {
    std::string decoded;
    for (const int32_t token : tokens) {
        if (std::find(stops.begin(), stops.end(), token) != stops.end()) break;
        decoded += fmt.tokenizer().token_bytes(token);
    }
    return decoded;
}

}  // namespace

int main() {
    const auto model_path = skip_unless_gpu_and_model();
    if (!model_path) return seppia::test::k_skip_code;
    const auto path = model_path->string();
    if (path.find("Qwen4") == std::string::npos && path.find("qwen4") == std::string::npos) {
        std::printf("SKIP: parallel mode is supported only by Qwen4\n");
        return seppia::test::k_skip_code;
    }

    return seppia::test::run("model_parallel", [&] {
        constexpr int slots = 8;
        constexpr int tokens = 64;
        const auto fmt = text::ChatFormat::load(*model_path);
        const auto stops = fmt.stop_ids();
        std::array<std::string, slots> expected{"391", "88", "81", "34", "CERULEAN-741", "CERULEAN-742", "CERULEAN-743", "CERULEAN-744"};
        std::array<std::string, 4> short_prompts{
            "Calculate 17 times 23. Answer with just the integer.",
            "Calculate 100 minus 12. Answer with just the integer.",
            "Calculate 9 times 9. Answer with just the integer.",
            "Calculate 21 plus 13. Answer with just the integer."};
        std::array<std::vector<int32_t>, slots> prompts;
        for (int i = 0; i < slots; ++i) {
            if (i < 4) {
                prompts[i] = prompt(fmt, short_prompts[i]);
            } else {
                std::string document = "Find the exact SPECIAL RECORD access label.\n";
                for (int k = 0; k < 110; ++k) {
                    document += k == 50 ? "SPECIAL RECORD: the access label is " + expected[i] + ".\n" :
                        "The garden contains trees and flowers. This is an ordinary observation.\n";
                }
                document += "Return the exact SPECIAL RECORD access label, without explanation.";
                prompts[i] = prompt(fmt, document);
            }
        }
        Options opt = make_base_options(*model_path, 4096, true, false);
        opt.overrides.kv = kv::Format::seal2;
        opt.overrides.is_embed_host = true;
        opt.moe_host_bytes = 0;
        {
            auto engine = open_engine(opt);
            for (int i = 0; i < slots; ++i) {
                std::vector<int32_t> out;
                engine->generate(Prompt{prompts[i], {}}, tokens, greedy_sampling(), stops,
                    [&](std::span<const int32_t> chunk) {
                        out.insert(out.end(), chunk.begin(), chunk.end());
                        return true;
                    });
                SEPPIA_TEST_CHECK(answer(fmt, out, stops).find(expected[i]) != std::string::npos);
            }
        }
        opt.parallel_mode = true;
        opt.parallel_slots = slots;
        auto engine = open_engine(opt);
        SEPPIA_TEST_EQ(engine->parallel_slots(), slots);
        std::array<std::vector<int32_t>, slots> outputs;
        std::array<int, slots> active{};
        std::array<ParallelStep, slots> steps{};
        for (int i = 0; i < slots; ++i) {
            const auto start = engine->parallel_start(i, Prompt{prompts[i], {}}, tokens,
                                                      greedy_sampling(), stops, {});
            SEPPIA_TEST_CHECK(!start.done);
            active[i] = i;
        }
        int count = slots;
        for (int round = 0; count > 0 && round < 2048; ++round) {
            engine->parallel_step(std::span(active).first(count), std::span(steps).first(count));
            int next = 0;
            for (int j = 0; j < count; ++j) {
                const int id = active[j];
                if (steps[j].token) outputs[id].push_back(*steps[j].token);
                if (!steps[j].done) active[next++] = id;
            }
            count = next;
        }
        SEPPIA_TEST_EQ(count, 0);
        for (int i = 0; i < slots; ++i) {
            const std::string result = answer(fmt, outputs[i], stops);
            SEPPIA_TEST_CHECK(result.find(expected[i]) != std::string::npos);
            if (i >= 4) {
                for (int j = 4; j < slots; ++j) {
                    if (i != j) SEPPIA_TEST_CHECK(result.find(expected[j]) == std::string::npos);
                }
            }
        }
        SEPPIA_TEST_CHECK(engine->live_stats().peak_batch > 1);
        const auto repeated = prompt(fmt, "Return a compact JSON array containing all integers from 1 to 200 inclusive, without omissions.");
        const auto first = run_one(*engine, 0, repeated, 300, {});
        const auto again = run_one(*engine, 0, repeated, 300, {});
        SEPPIA_TEST_EQ(first.size(), std::size_t{300});
        SEPPIA_TEST_CHECK(first == again);
    });
}
