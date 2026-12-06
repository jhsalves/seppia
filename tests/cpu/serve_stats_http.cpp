#include "core/host/log.h"
#include "engine/host/fake.h"
#include "serve/http.h"
#include "text/chat.h"
#include "test_chat_format.h"
#include "test_support.h"

#include <httplib.h>
#include <nlohmann/json.hpp>

#include <array>
#include <condition_variable>
#include <cstdint>
#include <mutex>
#include <string>
#include <thread>
#include <utility>
#include <vector>

namespace {

using namespace seppia;
using Json = nlohmann::json;

text::ChatFormat make_test_chat_format() {
    constexpr std::string_view k_tmpl =
        "{%- for m in messages -%}"
        "{%- if m.role == 'user' -%}"
        "<|message_user|>"
        "{%- if m.content is string -%}<|content_text|>{{ m.content }}"
        "{%- else -%}{%- for p in m.content -%}"
        "{%- if p.type == 'text' -%}<|content_text|>{{ p.text }}"
        "{%- elif p.type == 'image_url' -%}<|content_image|><|unused_200054|>"
        "{%- endif -%}{%- endfor -%}{%- endif -%}"
        "<|end_message|>"
        "{%- elif m.role == 'assistant' -%}"
        "<|message_model|><|content_text|>{{ m.content }}<|end_message|>"
        "{%- endif -%}"
        "{%- endfor -%}"
        "{%- if add_generation_prompt -%}"
        "{%- if not enable_thinking -%}<|message_model|><|content_text|>{%- endif -%}"
        "{%- endif -%}";
    return test::make_inkling_chat_format(k_tmpl);
}

text::ChatFormat make_qwen_chat_format() { return test::make_qwen_chat_format(); }

struct SseResult {
    std::string reasoning;
    std::string content;
    std::string finish;
    Json tool_calls = Json::array();
    bool done = false;
};

SseResult collect_sse(const std::string& body) {
    SseResult r;
    std::size_t pos = 0;
    while (pos < body.size()) {
        const std::size_t nl = body.find('\n', pos);
        const std::string line = body.substr(pos, nl == std::string::npos ? std::string::npos : nl - pos);
        pos = nl == std::string::npos ? body.size() : nl + 1;
        if (!line.starts_with("data: ")) continue;
        const std::string payload = line.substr(6);
        if (payload == "[DONE]") {
            r.done = true;
            break;
        }
        const Json chunk = Json::parse(payload);
        if (chunk.at("choices").empty()) continue;
        const Json& c0 = chunk.at("choices")[0];
        if (!c0.at("finish_reason").is_null()) r.finish = c0.at("finish_reason").get<std::string>();
        const Json& d = c0.at("delta");
        if (d.contains("reasoning_content")) r.reasoning += d["reasoning_content"].get<std::string>();
        if (d.contains("content") && d["content"].is_string()) r.content += d["content"].get<std::string>();
        if (!d.contains("tool_calls")) continue;
        for (const Json& tc : d["tool_calls"]) {
            const std::size_t index = tc.at("index").get<std::size_t>();
            if (tc.contains("id")) {
                SEPPIA_TEST_EQ(index, r.tool_calls.size());
                SEPPIA_TEST_EQ(tc.at("type").get<std::string>(), std::string("function"));
                r.tool_calls.push_back(Json{{"id", tc["id"]},
                                            {"name", tc.at("function").at("name")},
                                            {"arguments", tc.at("function").at("arguments")}});
                continue;
            }
            SEPPIA_TEST_CHECK(index < r.tool_calls.size());
            SEPPIA_TEST_CHECK(!tc.at("function").contains("name"));
            r.tool_calls[index]["arguments"] =
                r.tool_calls[index]["arguments"].get<std::string>() + tc.at("function").at("arguments").get<std::string>();
        }
    }
    return r;
}

void test_http_endpoints_and_completions() {
    const text::ChatFormat fmt = make_test_chat_format();

    FakeConfig cfg;
    cfg.model_id = "inkling-2-mini-test";
    cfg.initial_stats.model_id = "inkling-2-mini";
    cfg.max_ctx_tokens = 32768;
    cfg.has_vision = false;
    cfg.initial_stats.gpu_name = "NVIDIA GeForce RTX 4090";
    cfg.initial_stats.gpu_cc = 89;
    cfg.initial_stats.gpu_sms = 128;
    cfg.initial_stats.precision_name = "int8+nvfp4+k8v4";
    cfg.initial_stats.dense_summary = "int8";
    cfg.initial_stats.kv_format = kv::Format::k8v4;
    cfg.initial_stats.drafter = draft::Kind::dspark;
    cfg.initial_stats.drafter_min_confidence = 0.8f;
    cfg.responder = [&](const Prompt&) {
        std::string reply;
        reply.append(text::k_message_model).append(text::k_content_thinking);
        reply.append("step 1").append(text::k_end_message);
        reply.append(text::k_message_model).append(text::k_content_text);
        reply.append("Hello from seppia!").append(text::k_end_message).append(text::k_end_sampling);
        return fmt.tokenizer().encode(reply, true);
    };

    FakeEngine engine(std::move(cfg));
    serve::ServerOptions opts;
    opts.max_queue = 2;
    opts.model_id = "Swift-Inkling-2-Mini";
    opts.model_path = "models/test.gguf";
    opts.build_info = "seppia test";
    opts.sampling.temperature = 0.25f;
    opts.sampling.top_p = 0.875f;
    opts.sampling.top_k = 37;
    opts.sampling.seed = 17;
    serve::Server server(engine, fmt, opts);
    SEPPIA_TEST_CHECK(server.bind("127.0.0.1", 0));
    SEPPIA_TEST_CHECK(server.port() > 0);
    server.start();

    httplib::Client cli("127.0.0.1", server.port());
    cli.set_read_timeout(5, 0);

    {
        const auto res = cli.Get("/");
        SEPPIA_TEST_CHECK(res != nullptr);
        SEPPIA_TEST_EQ(res->status, 200);
        SEPPIA_TEST_CHECK(res->get_header_value("Content-Type").find("text/html") != std::string::npos);
        SEPPIA_TEST_CHECK(res->body.find("<title>seppia</title>") != std::string::npos);
        SEPPIA_TEST_CHECK(res->body.find("local inference") != std::string::npos);
        SEPPIA_TEST_CHECK(res->body.find("/v1/stats") != std::string::npos);
        SEPPIA_TEST_CHECK(res->body.find("system-prompt") == std::string::npos);
        SEPPIA_TEST_CHECK(res->body.find("x_completion_tokens") != std::string::npos);
        SEPPIA_TEST_CHECK(res->body.find("DECODE SPEED") != std::string::npos);
        SEPPIA_TEST_CHECK(res->body.find("hud-spark") != std::string::npos);
    }

    {
        const auto res = cli.Get("/health");
        SEPPIA_TEST_CHECK(res != nullptr);
        SEPPIA_TEST_EQ(res->status, 200);
        const Json j = Json::parse(res->body);
        SEPPIA_TEST_EQ(j.at("status").get<std::string>(), std::string("ok"));
        SEPPIA_TEST_EQ(j.at("model").get<std::string>(), std::string("Swift-Inkling-2-Mini"));
        SEPPIA_TEST_EQ(j.at("max_queue").get<int>(), 2);
    }

    {
        const auto res = cli.Get("/props?autoload=false");
        SEPPIA_TEST_CHECK(res != nullptr);
        SEPPIA_TEST_EQ(res->status, 200);
        const Json j = Json::parse(res->body);
        SEPPIA_TEST_EQ(j.at("role").get<std::string>(), "model");
        SEPPIA_TEST_EQ(j.at("model_alias").get<std::string>(), opts.model_id);
        SEPPIA_TEST_EQ(j.at("model_path").get<std::string>(), opts.model_path);
        SEPPIA_TEST_EQ(j.at("build_info").get<std::string>(), opts.build_info);
        SEPPIA_TEST_EQ(j.at("total_slots").get<int>(), 1);
        SEPPIA_TEST_CHECK(!j.at("modalities").at("vision").get<bool>());
        SEPPIA_TEST_CHECK(!j.at("endpoint_props").get<bool>());
        SEPPIA_TEST_EQ(j.at("chat_template").get<std::string>(), fmt.template_source());
        const Json& settings = j.at("default_generation_settings");
        SEPPIA_TEST_EQ(settings.at("n_ctx").get<int>(), 32768);
        SEPPIA_TEST_CHECK(settings.at("speculative").get<bool>());
        SEPPIA_TEST_CHECK(!settings.at("is_processing").get<bool>());
        const Json& params = settings.at("params");
        SEPPIA_TEST_EQ(params.at("temperature").get<float>(), opts.sampling.temperature);
        SEPPIA_TEST_EQ(params.at("top_p").get<float>(), opts.sampling.top_p);
        SEPPIA_TEST_EQ(params.at("top_k").get<int>(), 37);
        SEPPIA_TEST_EQ(params.at("seed").get<int>(), 17);
        SEPPIA_TEST_EQ(params.at("max_tokens").get<int>(), -1);
        SEPPIA_TEST_CHECK(params.at("enable_thinking").get<bool>());
    }

    {
        const auto res = cli.Get("/v1/models");
        SEPPIA_TEST_CHECK(res != nullptr);
        SEPPIA_TEST_EQ(res->status, 200);
        const Json j = Json::parse(res->body);
        SEPPIA_TEST_EQ(j.at("object").get<std::string>(), std::string("list"));
        SEPPIA_TEST_EQ(j.at("data").size(), std::size_t{1});
        SEPPIA_TEST_EQ(j.at("data")[0].at("id").get<std::string>(), std::string("Swift-Inkling-2-Mini"));
    }

    {
        const auto res = cli.Get("/v1/stats");
        SEPPIA_TEST_CHECK(res != nullptr);
        SEPPIA_TEST_EQ(res->status, 200);
        const Json j = Json::parse(res->body);
        SEPPIA_TEST_EQ(j.at("model").get<std::string>(), std::string("Swift-Inkling-2-Mini"));
        SEPPIA_TEST_EQ(j.at("gpu").at("name").get<std::string>(), std::string("NVIDIA GeForce RTX 4090"));
        SEPPIA_TEST_EQ(j.at("precision").get<std::string>(), std::string("int8+nvfp4+k8v4"));
        SEPPIA_TEST_EQ(j.at("kv").at("format").get<std::string>(), std::string("k8v4"));
        SEPPIA_TEST_EQ(j.at("kv").at("max_tokens").get<int>(), 32768);
        SEPPIA_TEST_EQ(j.at("drafter").at("kind").get<std::string>(), std::string("dspark"));
        SEPPIA_TEST_EQ(j.at("queue").at("max_queue").get<int>(), 2);
        SEPPIA_TEST_CHECK(!j.at("has_vision").get<bool>());
        const Json& gpu = j.at("gpu");
        SEPPIA_TEST_CHECK(gpu.contains("util_pct") && (gpu["util_pct"].is_null() || gpu["util_pct"].is_number()));
        SEPPIA_TEST_CHECK(gpu.contains("power_w") && (gpu["power_w"].is_null() || gpu["power_w"].is_number()));
        SEPPIA_TEST_CHECK(gpu.contains("power_limit_w") &&
                          (gpu["power_limit_w"].is_null() || gpu["power_limit_w"].is_number()));
        SEPPIA_TEST_CHECK(gpu.contains("temp_c") && (gpu["temp_c"].is_null() || gpu["temp_c"].is_number()));
        const Json& sys = j.at("system");
        SEPPIA_TEST_CHECK(sys.at("cpu_name").is_string());
        SEPPIA_TEST_CHECK(sys.contains("cpu_pct") && (sys["cpu_pct"].is_null() || sys["cpu_pct"].is_number()));
        SEPPIA_TEST_CHECK(sys.at("ram_total_bytes").get<uint64_t>() > 0);
        SEPPIA_TEST_CHECK(sys.at("ram_used_bytes").get<uint64_t>() <= sys.at("ram_total_bytes").get<uint64_t>());
        SEPPIA_TEST_CHECK(sys.at("swap_used_bytes").get<uint64_t>() <= sys.at("swap_total_bytes").get<uint64_t>());
    }

    {
        const Json req_body = {
            {"model", "Swift-Inkling-2-Mini"},
            {"messages", Json::array({{{"role", "user"}, {"content", "hi"}}})},
            {"stream", false},
        };
        const auto res = cli.Post("/v1/chat/completions", req_body.dump(), "application/json");
        SEPPIA_TEST_CHECK(res != nullptr);
        SEPPIA_TEST_EQ(res->status, 200);
        const Json j = Json::parse(res->body);
        SEPPIA_TEST_EQ(j.at("object").get<std::string>(), std::string("chat.completion"));
        const Json& msg = j.at("choices")[0].at("message");
        SEPPIA_TEST_EQ(msg.at("reasoning_content").get<std::string>(), std::string("step 1"));
        SEPPIA_TEST_EQ(msg.at("content").get<std::string>(), std::string("Hello from seppia!"));
        SEPPIA_TEST_EQ(j.at("choices")[0].at("finish_reason").get<std::string>(), std::string("stop"));
        SEPPIA_TEST_CHECK(j.at("usage").at("completion_tokens").get<int>() > 0);

        const auto st_res = cli.Get("/v1/stats");
        SEPPIA_TEST_CHECK(st_res != nullptr);
        const Json sj = Json::parse(st_res->body);
        SEPPIA_TEST_CHECK(sj.at("last_request").at("generated_tokens").get<int>() > 0);
        SEPPIA_TEST_CHECK(sj.at("kv").at("used_tokens").get<int>() > 0);
    }

    {
        const Json req_body = {
            {"model", "Swift-Inkling-2-Mini"},
            {"messages", Json::array({{{"role", "user"}, {"content", "stream please"}}})},
            {"stream", true},
            {"stream_options", {{"include_usage", true}}},
        };
        const auto res = cli.Post("/v1/chat/completions", req_body.dump(), "application/json");
        SEPPIA_TEST_CHECK(res != nullptr);
        SEPPIA_TEST_EQ(res->status, 200);
        SEPPIA_TEST_CHECK(res->get_header_value("Content-Type").find("text/event-stream") != std::string::npos);

        std::string reasoning;
        std::string content;
        bool saw_done = false;
        bool saw_usage = false;
        int usage_completion_tokens = 0;
        int last_x_completion_tokens = 0;
        int x_token_chunks = 0;
        std::string finish;

        std::size_t pos = 0;
        while (pos < res->body.size()) {
            const std::size_t nl = res->body.find('\n', pos);
            const std::string line = res->body.substr(pos, nl == std::string::npos ? std::string::npos : nl - pos);
            pos = nl == std::string::npos ? res->body.size() : nl + 1;
            if (!line.starts_with("data: ")) continue;
            const std::string payload = line.substr(6);
            if (payload == "[DONE]") {
                saw_done = true;
                break;
            }
            const Json chunk = Json::parse(payload);
            if (chunk.contains("usage") && !chunk["usage"].is_null()) {
                saw_usage = true;
                usage_completion_tokens = chunk["usage"].at("completion_tokens").get<int>();
                SEPPIA_TEST_CHECK(!chunk.contains("x_completion_tokens"));
            }
            if (chunk.at("choices").empty()) continue;
            const Json& c0 = chunk.at("choices")[0];
            if (!c0.at("finish_reason").is_null()) finish = c0.at("finish_reason").get<std::string>();
            const Json& d = c0.at("delta");
            if (d.contains("reasoning_content") && d["reasoning_content"].is_string()) {
                reasoning += d["reasoning_content"].get<std::string>();
            }
            if (d.contains("content") && d["content"].is_string()) {
                content += d["content"].get<std::string>();
            }
            if ((d.contains("reasoning_content") && !d["reasoning_content"].get<std::string>().empty()) || (d.contains("content") && !d["content"].get<std::string>().empty())) {
                SEPPIA_TEST_CHECK(chunk.contains("usage") && chunk["usage"].is_null());
                SEPPIA_TEST_CHECK(chunk.contains("x_completion_tokens"));
                const int xt = chunk.at("x_completion_tokens").get<int>();
                SEPPIA_TEST_CHECK(xt > 0);
                SEPPIA_TEST_CHECK(xt >= last_x_completion_tokens);
                last_x_completion_tokens = xt;
                ++x_token_chunks;
            }
        }
        SEPPIA_TEST_CHECK(saw_done);
        SEPPIA_TEST_CHECK(saw_usage);
        SEPPIA_TEST_CHECK(x_token_chunks > 0);
        SEPPIA_TEST_CHECK(last_x_completion_tokens > x_token_chunks);
        SEPPIA_TEST_EQ(last_x_completion_tokens, usage_completion_tokens);
        SEPPIA_TEST_EQ(reasoning, std::string("step 1"));
        SEPPIA_TEST_EQ(content, std::string("Hello from seppia!"));
        SEPPIA_TEST_EQ(finish, std::string("stop"));
    }

    {
        const auto res = cli.Post("/v1/chat/completions", "{bad json", "application/json");
        SEPPIA_TEST_CHECK(res != nullptr);
        SEPPIA_TEST_EQ(res->status, 400);
        const Json j = Json::parse(res->body);
        SEPPIA_TEST_EQ(j.at("error").at("type").get<std::string>(), std::string("invalid_request_error"));
    }

    server.stop();
}

void test_queue_full_503() {
    const text::ChatFormat fmt = make_test_chat_format();
    std::mutex mu;
    std::condition_variable cv;
    bool started = false;
    bool release = false;

    FakeConfig cfg;
    cfg.model_id = "inkling-2-mini-busy";
    cfg.responder = [&](const Prompt&) {
        {
            std::unique_lock lk(mu);
            started = true;
            cv.notify_all();
            cv.wait(lk, [&] { return release; });
        }
        std::string reply;
        reply.append(text::k_message_model).append(text::k_content_text);
        reply.append("ok").append(text::k_end_message).append(text::k_end_sampling);
        return fmt.tokenizer().encode(reply, true);
    };

    FakeEngine engine(std::move(cfg));
    serve::ServerOptions opts;
    opts.max_queue = 0;
    serve::Server server(engine, fmt, opts);
    SEPPIA_TEST_CHECK(server.bind("127.0.0.1", 0));
    server.start();

    const Json req_body = {
        {"model", "inkling-2-mini-busy"},
        {"messages", Json::array({{{"role", "user"}, {"content", "hold"}}})},
        {"stream", false},
    };
    const std::string payload = req_body.dump();

    std::thread first([&] {
        httplib::Client c1("127.0.0.1", server.port());
        c1.set_read_timeout(5, 0);
        const auto r1 = c1.Post("/v1/chat/completions", payload, "application/json");
        SEPPIA_TEST_CHECK(r1 != nullptr);
        SEPPIA_TEST_EQ(r1->status, 200);
    });

    {
        std::unique_lock lk(mu);
        cv.wait(lk, [&] { return started; });
    }

    httplib::Client c2("127.0.0.1", server.port());
    c2.set_read_timeout(5, 0);
    const auto r2 = c2.Post("/v1/chat/completions", payload, "application/json");
    SEPPIA_TEST_CHECK(r2 != nullptr);
    SEPPIA_TEST_EQ(r2->status, 503);
    SEPPIA_TEST_EQ(r2->get_header_value("Retry-After"), std::string("1"));

    {
        std::lock_guard lk(mu);
        release = true;
    }
    cv.notify_all();
    first.join();
    server.stop();
}

void test_max_images_truncation() {
    const text::ChatFormat fmt = make_test_chat_format();
    constexpr const char* k_png_1x1 =
        "data:image/png;base64,"
        "iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAIAAACQd1PeAAAADElEQVR4nGP4z8AAAAMBAQDJ/pLvAAAAAElFTkSuQmCC";

    const Json img_part = {{"type", "image_url"}, {"image_url", {{"url", k_png_1x1}}}};
    const Json body = {
        {"model", "test"},
        {"messages",
         Json::array({{{"role", "user"},
                       {"content", Json::array({{{"type", "text"}, {"text", "describe"}}, img_part, img_part, img_part})}}})},
    };

    serve::ImageOptions img_opts;
    img_opts.enabled = true;
    img_opts.max_images = 2;
    const serve::ChatRequest req = serve::parse_request(body, fmt, 4096, Sampling{}, img_opts);
    SEPPIA_TEST_EQ(req.images.size(), std::size_t{2});
    const std::string decoded = fmt.tokenizer().decode(req.prompt_ids);
    SEPPIA_TEST_CHECK(decoded.find("[Note: the user attached 3 images, but only up to 2 are supported; "
                                   "the first 2 images were provided and 1 extra were omitted.]") !=
                      std::string::npos);
    SEPPIA_TEST_CHECK(decoded.find(text::k_image_placeholder) == std::string::npos);

    img_opts.max_images = 0;
    bool rejected_zero = false;
    try {
        (void)serve::parse_request(body, fmt, 4096, Sampling{}, img_opts);
    } catch (const serve::BadRequest&) {
        rejected_zero = true;
    }
    SEPPIA_TEST_CHECK(rejected_zero);

    img_opts.enabled = false;
    img_opts.max_images = 2;
    bool rejected_disabled = false;
    try {
        (void)serve::parse_request(body, fmt, 4096, Sampling{}, img_opts);
    } catch (const serve::BadRequest&) {
        rejected_disabled = true;
    }
    SEPPIA_TEST_CHECK(rejected_disabled);
}

void test_adversarial_http_and_sse_boundaries() {
    const text::ChatFormat fmt = make_test_chat_format();
    bool throw_on_generate = false;
    bool emit_deep_tool = false;

    FakeConfig cfg;
    cfg.model_id = "inkling-2-mini-adv";
    cfg.max_ctx_tokens = 64;
    cfg.responder = [&](const Prompt&) -> std::vector<int32_t> {
        if (throw_on_generate) throw std::runtime_error("synthetic engine failure");
        std::string reply;
        if (emit_deep_tool) {
            const std::string deep = std::string(905, '[') + std::string(905, ']');
            reply.append(text::k_message_model)
                .append("fn")
                .append(text::k_content_invoke_tool_json)
                .append(deep)
                .append(text::k_end_message)
                .append(text::k_end_sampling);
        } else {
            reply.append(text::k_message_model)
                .append(text::k_content_text)
                .append("ok")
                .append(text::k_end_message)
                .append(text::k_end_sampling);
        }
        return fmt.tokenizer().encode(reply, true);
    };

    FakeEngine engine(std::move(cfg));
    serve::ServerOptions opts;
    opts.max_model_len = 4096;
    serve::Server server(engine, fmt, opts);
    SEPPIA_TEST_EQ(server.max_model_len(), 64);
    SEPPIA_TEST_CHECK(server.bind("127.0.0.1", 0));
    server.start();

    httplib::Client cli("127.0.0.1", server.port());
    cli.set_read_timeout(5, 0);

    {
        const Json null_bools = {
            {"model", "inkling-2-mini-adv"},
            {"stream", nullptr},
            {"enable_thinking", nullptr},
            {"chat_template_kwargs", {{"enable_thinking", nullptr}}},
            {"messages", Json::array({{{"role", "user"}, {"content", "hi"}}})},
        };
        const auto res = cli.Post("/v1/chat/completions", null_bools.dump(), "application/json");
        SEPPIA_TEST_CHECK(res != nullptr);
        SEPPIA_TEST_EQ(res->status, 200);
        const Json j = Json::parse(res->body);
        SEPPIA_TEST_EQ(j.at("choices")[0].at("message").at("content").get<std::string>(),
                       std::string("ok"));
    }

    {
        const std::string deep = std::string(905, '[') + std::string(905, ']');
        const Json body = {
            {"model", "inkling-2-mini-adv"},
            {"messages",
             Json::array({
                 {{"role", "assistant"},
                  {"content", ""},
                  {"tool_calls",
                   Json::array({{{"id", "c1"},
                                 {"type", "function"},
                                 {"function", {{"name", "fn"}, {"arguments", deep}}}}})}},
                 {{"role", "user"}, {"content", "hi"}},
             })},
        };
        const auto res = cli.Post("/v1/chat/completions", body.dump(), "application/json");
        SEPPIA_TEST_CHECK(res != nullptr);
        SEPPIA_TEST_EQ(res->status, 400);
        const Json j = Json::parse(res->body);
        SEPPIA_TEST_EQ(j.at("error").at("type").get<std::string>(),
                       std::string("invalid_request_error"));
    }

    {
        const Json oversized = {
            {"model", "inkling-2-mini-adv"},
            {"messages", Json::array({{{"role", "user"}, {"content", std::string(200, 'a')}}})},
        };
        const auto res = cli.Post("/v1/chat/completions", oversized.dump(), "application/json");
        SEPPIA_TEST_CHECK(res != nullptr);
        SEPPIA_TEST_EQ(res->status, 400);
        const Json j = Json::parse(res->body);
        SEPPIA_TEST_EQ(j.at("error").at("type").get<std::string>(),
                       std::string("invalid_request_error"));
    }

    {
        throw_on_generate = true;
        const Json stream_req = {
            {"model", "inkling-2-mini-adv"},
            {"stream", true},
            {"messages", Json::array({{{"role", "user"}, {"content", "hi"}}})},
        };
        const auto res = cli.Post("/v1/chat/completions", stream_req.dump(), "application/json");
        SEPPIA_TEST_CHECK(res != nullptr);
        SEPPIA_TEST_EQ(res->status, 200);
        SEPPIA_TEST_CHECK(res->body.find("synthetic engine failure") != std::string::npos);
        SEPPIA_TEST_CHECK(res->body.find("data: [DONE]") != std::string::npos);
        throw_on_generate = false;
    }

    {
        emit_deep_tool = true;
        const Json stream_req = {
            {"model", "inkling-2-mini-adv"},
            {"stream", true},
            {"messages", Json::array({{{"role", "user"}, {"content", "hi"}}})},
        };
        const auto res = cli.Post("/v1/chat/completions", stream_req.dump(), "application/json");
        SEPPIA_TEST_CHECK(res != nullptr);
        SEPPIA_TEST_EQ(res->status, 200);
        SEPPIA_TEST_CHECK(res->body.find("data: [DONE]") != std::string::npos);
        SEPPIA_TEST_CHECK(res->body.find("x_completion_tokens") == std::string::npos);
        emit_deep_tool = false;
    }

    {
        const auto health = cli.Get("/health");
        SEPPIA_TEST_CHECK(health != nullptr);
        SEPPIA_TEST_EQ(health->status, 200);
    }

    {
        log::clear_recent();
        log::info("serve_logs_probe_info");
        log::warn("serve_logs_probe_warn");
        const auto logs_res = cli.Get("/v1/logs");
        SEPPIA_TEST_CHECK(logs_res != nullptr);
        SEPPIA_TEST_EQ(logs_res->status, 200);
        const Json body = Json::parse(logs_res->body);
        SEPPIA_TEST_CHECK(body.contains("logs") && body["logs"].is_array());
        bool saw_info = false;
        bool saw_warn = false;
        for (const auto& entry : body["logs"]) {
            if (entry["msg"] == "serve_logs_probe_info" && entry["level"] == "info") saw_info = true;
            if (entry["msg"] == "serve_logs_probe_warn" && entry["level"] == "warn") saw_warn = true;
        }
        SEPPIA_TEST_CHECK(saw_info);
        SEPPIA_TEST_CHECK(saw_warn);
    }

    server.stop();
}

void check_tool_reply(httplib::Client& cli, const Json& request, const std::string& reasoning,
                      const std::string& content, const std::vector<std::pair<std::string, Json>>& calls) {
    Json body = request;
    body["stream"] = false;
    const auto res = cli.Post("/v1/chat/completions", body.dump(), "application/json");
    SEPPIA_TEST_CHECK(res != nullptr);
    SEPPIA_TEST_EQ(res->status, 200);
    const Json j = Json::parse(res->body);
    const Json& choice = j.at("choices")[0];
    const Json& msg = choice.at("message");
    SEPPIA_TEST_EQ(choice.at("finish_reason").get<std::string>(), std::string("tool_calls"));
    if (content.empty()) {
        SEPPIA_TEST_CHECK(msg.at("content").is_null());
    } else {
        SEPPIA_TEST_EQ(msg.at("content").get<std::string>(), content);
    }
    if (!reasoning.empty()) SEPPIA_TEST_EQ(msg.at("reasoning_content").get<std::string>(), reasoning);
    const Json& tcs = msg.at("tool_calls");
    SEPPIA_TEST_EQ(tcs.size(), calls.size());
    for (std::size_t i = 0; i < calls.size(); ++i) {
        SEPPIA_TEST_EQ(tcs[i].at("type").get<std::string>(), std::string("function"));
        SEPPIA_TEST_CHECK(tcs[i].at("id").get<std::string>().starts_with("call_"));
        SEPPIA_TEST_EQ(tcs[i].at("function").at("name").get<std::string>(), calls[i].first);
        SEPPIA_TEST_EQ(Json::parse(tcs[i].at("function").at("arguments").get<std::string>()), calls[i].second);
    }

    body["stream"] = true;
    const auto sres = cli.Post("/v1/chat/completions", body.dump(), "application/json");
    SEPPIA_TEST_CHECK(sres != nullptr);
    SEPPIA_TEST_EQ(sres->status, 200);
    const SseResult sse = collect_sse(sres->body);
    SEPPIA_TEST_CHECK(sse.done);
    SEPPIA_TEST_EQ(sse.finish, std::string("tool_calls"));
    SEPPIA_TEST_EQ(sse.content, content);
    if (!reasoning.empty()) SEPPIA_TEST_EQ(sse.reasoning, reasoning);
    SEPPIA_TEST_EQ(sse.tool_calls.size(), calls.size());
    for (std::size_t i = 0; i < calls.size(); ++i) {
        SEPPIA_TEST_CHECK(sse.tool_calls[i].at("id").get<std::string>().starts_with("call_"));
        SEPPIA_TEST_EQ(sse.tool_calls[i].at("name").get<std::string>(), calls[i].first);
        SEPPIA_TEST_EQ(Json::parse(sse.tool_calls[i].at("arguments").get<std::string>()), calls[i].second);
    }
}

void test_qwen_tool_calls_http() {
    const text::ChatFormat fmt = make_qwen_chat_format();
    std::string rendered;
    FakeConfig cfg;
    cfg.model_id = "qwen4-tools";
    cfg.max_ctx_tokens = 65536;
    cfg.responder = [&](const Prompt& prompt) {
        rendered = fmt.tokenizer().decode(prompt.ids);
        return fmt.tokenizer().encode(
            "\nI will read and list.\n</think>\n\n<tool_call>\n<function=read>\n<parameter=filePath>\n007\n"
            "</parameter>\n<parameter=offset>\n2\n</parameter>\n</function>\n</tool_call>\n<tool_call>\n"
            "<function=bash>\n<parameter=command>\nprintf 'a\\n\\n'\n</parameter>\n</function>\n</tool_call><|im_end|>",
            true);
    };
    FakeEngine engine(std::move(cfg));
    serve::Server server(engine, fmt, serve::ServerOptions{});
    SEPPIA_TEST_CHECK(server.bind("127.0.0.1", 0));
    server.start();
    httplib::Client cli("127.0.0.1", server.port());
    cli.set_read_timeout(5, 0);

    const Json tools = Json::parse(R"([
        {"type": "function", "function": {"name": "read", "parameters": {"type": "object", "properties": {
          "filePath": {"type": "string"}, "offset": {"type": "integer"}}}}},
        {"type": "function", "function": {"name": "bash", "parameters": {"type": "object", "properties": {
          "command": {"type": "string"}}}}}])");
    const Json request = {
        {"model", "qwen4-tools"},
        {"tools", tools},
        {"tool_choice", "auto"},
        {"parallel_tool_calls", true},
        {"messages",
         Json::array({{{"role", "user"}, {"content", "inspect"}},
                      {{"role", "assistant"},
                       {"content", nullptr},
                       {"tool_calls",
                        Json::array({{{"id", "call_x"},
                                      {"type", "function"},
                                      {"function", {{"name", "bash"}, {"arguments", R"({"command":"pwd"})"}}}}})}},
                      {{"role", "tool"}, {"tool_call_id", "call_x"}, {"content", "/home"}}})},
    };
    check_tool_reply(cli, request, "I will read and list.", "",
                     {{"read", Json{{"filePath", "007"}, {"offset", 2}}}, {"bash", Json{{"command", "printf 'a\\n\\n'"}}}});
    SEPPIA_TEST_CHECK(rendered.find("<tools>\n{\"function\": {\"name\": \"read\", \"parameters\":") != std::string::npos);
    SEPPIA_TEST_CHECK(rendered.find("<tool_call>\n<function=bash>\n<parameter=command>\npwd\n</parameter>\n</function>\n"
                                    "</tool_call><|im_end|>\n<|im_start|>tool\n/home\n<|im_end|>\n") != std::string::npos);
    SEPPIA_TEST_CHECK(rendered.ends_with("<|im_start|>assistant\n<think>"));
    Json no_tools = request;
    no_tools["tool_choice"] = "none";
    no_tools["stream"] = false;
    const auto nres = cli.Post("/v1/chat/completions", no_tools.dump(), "application/json");
    SEPPIA_TEST_CHECK(nres != nullptr && nres->status == 200);
    SEPPIA_TEST_CHECK(rendered.find("<tools>") == std::string::npos);
    server.stop();
}

void test_inkling_tool_calls_http() {
    const text::ChatFormat fmt = make_test_chat_format();
    FakeConfig cfg;
    cfg.model_id = "inkling-tools";
    cfg.responder = [&](const Prompt&) {
        std::string reply;
        reply.append(text::k_message_model).append(text::k_content_text).append("Checking.").append(text::k_end_message);
        reply.append(text::k_message_model).append("get_weather").append(text::k_content_invoke_tool_json);
        reply.append(R"({"name":"get_weather","args":{"city":"Paris","days":3}})").append(text::k_end_message);
        reply.append(text::k_message_model).append("get_time").append(text::k_content_invoke_tool_json);
        reply.append(R"({"name":"get_time","args":{}})").append(text::k_end_message).append(text::k_end_sampling);
        return fmt.tokenizer().encode(reply, true);
    };
    FakeEngine engine(std::move(cfg));
    serve::Server server(engine, fmt, serve::ServerOptions{});
    SEPPIA_TEST_CHECK(server.bind("127.0.0.1", 0));
    server.start();
    httplib::Client cli("127.0.0.1", server.port());
    cli.set_read_timeout(5, 0);
    const Json request = {
        {"model", "inkling-tools"},
        {"tools", Json::parse(R"([{"type": "function", "function": {"name": "get_weather", "parameters": {}}}])")},
        {"messages", Json::array({{{"role", "user"}, {"content", "weather?"}}})},
    };
    check_tool_reply(cli, request, "", "Checking.",
                     {{"get_weather", Json{{"city", "Paris"}, {"days", 3}}}, {"get_time", Json::object()}});
    server.stop();
}

void test_response_format_parsing_and_toggle() {
    const text::ChatFormat fmt = seppia::test::make_qwen_chat_format();
    const Json base = {
        {"model", "qwen4"},
        {"messages", Json::array({{{"role", "user"}, {"content", "hi"}}})},
    };

    {
        const serve::ChatRequest r = serve::parse_request(base, fmt, 4096);
        SEPPIA_TEST_CHECK(!r.response_format.is_constrained());
    }
    {
        Json b = base;
        b["response_format"] = nullptr;
        SEPPIA_TEST_CHECK(!serve::parse_request(b, fmt, 4096).response_format.is_constrained());
    }
    {
        Json b = base;
        b["response_format"] = Json{{"type", "text"}};
        SEPPIA_TEST_CHECK(!serve::parse_request(b, fmt, 4096, {}, {}, false).response_format.is_constrained());
    }
    {
        Json b = base;
        b["response_format"] = Json{{"type", "json_object"}};
        const serve::ChatRequest r = serve::parse_request(b, fmt, 4096);
        SEPPIA_TEST_CHECK(r.response_format.kind == text::ResponseFormatKind::json_object);
    }
    {
        Json b = base;
        b["response_format"] = Json{
            {"type", "json_schema"},
            {"json_schema",
             {{"name", "occ"},
              {"schema", {{"type", "object"}, {"properties", {{"k", {{"type", "string"}}}}}}},
              {"strict", true}}},
        };
        const serve::ChatRequest r = serve::parse_request(b, fmt, 4096);
        SEPPIA_TEST_CHECK(r.response_format.kind == text::ResponseFormatKind::json_schema);
        SEPPIA_TEST_CHECK(r.response_format.is_strict);
        SEPPIA_TEST_CHECK(!r.response_format.schema_json.empty());
    }
    {
        Json b = base;
        b["response_format"] = Json{
            {"type", "json_schema"},
            {"json_schema", {{"name", "occ"}, {"schema", {{"type", "object"}}}}},
        };
        const serve::ChatRequest r = serve::parse_request(b, fmt, 4096);
        SEPPIA_TEST_CHECK(!r.response_format.is_strict);
    }

    auto expect_400 = [&](const Json& rf_val, bool enabled, std::string_view substr = {}) {
        Json b = base;
        b["response_format"] = rf_val;
        bool threw = false;
        try {
            (void)serve::parse_request(b, fmt, 4096, {}, {}, enabled);
        } catch (const serve::BadRequest& e) {
            const bool msg_ok = substr.empty() ||
                                std::string_view(e.what()).find(substr) != std::string_view::npos;
            threw = (e.status == 400 && e.param == "response_format" && msg_ok);
        }
        SEPPIA_TEST_CHECK(threw);
    };

    expect_400("json_object", true);
    expect_400(Json{{"type", "xml"}}, true, "xml");
    expect_400(Json{{"type", "json_schema"}}, true);
    expect_400(Json{{"type", "json_schema"}, {"json_schema", {{"name", ""}, {"schema", Json::object()}}}}, true);
    expect_400(Json{{"type", "json_schema"}, {"json_schema", {{"name", "x"}, {"schema", "not_obj"}}}}, true);
    expect_400(Json{{"type", "json_schema"}, {"json_schema", {{"name", "x"}, {"schema", Json::object()}, {"strict", "yes"}}}}, true);
    expect_400(Json{{"type", "json_object"}}, false);
    expect_400(Json{{"type", "json_schema"}, {"json_schema", {{"name", "x"}, {"schema", Json::object()}}}}, false);

    FakeConfig cfg;
    cfg.model_id = "so-off";
    cfg.responder = [&](const Prompt&) { return fmt.tokenizer().encode("ok<|im_end|>", true); };
    FakeEngine engine(std::move(cfg));
    serve::ServerOptions off_opts{};
    off_opts.structured_outputs = false;
    serve::Server server(engine, fmt, off_opts);
    SEPPIA_TEST_CHECK(server.bind("127.0.0.1", 0));
    server.start();
    httplib::Client cli("127.0.0.1", server.port());
    cli.set_read_timeout(5, 0);
    Json disabled_req = base;
    disabled_req["response_format"] = Json{{"type", "json_object"}};
    const auto res = cli.Post("/v1/chat/completions", disabled_req.dump(), "application/json");
    SEPPIA_TEST_CHECK(res != nullptr && res->status == 400);
    const Json err = Json::parse(res->body);
    SEPPIA_TEST_EQ(err["error"]["param"].get<std::string>(), "response_format");
    server.stop();
}

void test_spec_acceptance_stats() {
    LiveStats stats{};
    auto last = [&] { return serve::stats_json(stats, {}).at("last_request"); };
    SEPPIA_TEST_CHECK(last().at("spec_verified_tokens").is_null());
    SEPPIA_TEST_CHECK(last().at("spec_acceptance_rate").is_null());
    stats.last_request.spec_verified_tokens = 0;
    SEPPIA_TEST_CHECK(last().at("spec_acceptance_rate").is_null());
    stats.last_request.spec_verified_tokens = 12;
    stats.last_request.spec_accepted_tokens = 9;
    SEPPIA_TEST_EQ(last().at("spec_verified_tokens").get<int>(), 12);
    SEPPIA_TEST_EQ(last().at("spec_acceptance_rate").get<double>(), 0.75);
}

void test_thinking_default() {
    const auto fmt = make_test_chat_format();
    Json body{{"messages", Json::array({{{"role", "user"}, {"content", "hi"}}})}};
    const auto disabled = serve::parse_request(body, fmt, 4096, {}, {}, true, false);
    const auto enabled = serve::parse_request(body, fmt, 4096, {}, {}, true, true);
    SEPPIA_TEST_CHECK(disabled.prompt_ids != enabled.prompt_ids);
    body["enable_thinking"] = false;
    SEPPIA_TEST_EQ(serve::parse_request(body, fmt, 4096).prompt_ids, disabled.prompt_ids);
    body["enable_thinking"] = true;
    SEPPIA_TEST_EQ(serve::parse_request(body, fmt, 4096, {}, {}, true, false).prompt_ids,
                   enabled.prompt_ids);
}

void test_unlimited_max_tokens() {
    const auto fmt = make_test_chat_format();
    Json body{{"messages", Json::array({{{"role", "user"}, {"content", "hi"}}})}};
    const int expected = serve::parse_request(body, fmt, 4096).max_new_tokens;
    body["max_tokens"] = -1;
    SEPPIA_TEST_EQ(serve::parse_request(body, fmt, 4096).max_new_tokens, expected);
    body["max_completion_tokens"] = 16;
    SEPPIA_TEST_EQ(serve::parse_request(body, fmt, 4096).max_new_tokens, 16);
    body.erase("max_completion_tokens");
    body["max_tokens"] = 0;
    SEPPIA_TEST_THROWS(serve::parse_request(body, fmt, 4096), serve::BadRequest);
    body["max_tokens"] = -2;
    SEPPIA_TEST_THROWS(serve::parse_request(body, fmt, 4096), serve::BadRequest);
}

}  // namespace

int main() {
    return seppia::test::run("serve_stats_http", [] {
        test_http_endpoints_and_completions();
        test_queue_full_503();
        test_max_images_truncation();
        test_adversarial_http_and_sse_boundaries();
        test_qwen_tool_calls_http();
        test_inkling_tool_calls_http();
        test_response_format_parsing_and_toggle();
        test_spec_acceptance_stats();
        test_thinking_default();
        test_unlimited_max_tokens();
    });
}
