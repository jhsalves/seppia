#pragma once

#include "engine/host/scheduler.h"
#include "seppia/engine.h"
#include "serve/openai.h"
#include "text/chat.h"
#include "text/grammar.h"

#include <cstdint>
#include <string>

namespace httplib {
struct Request;
struct Response;
}  // namespace httplib

namespace seppia::serve {

struct ServerOptions {
    int max_queue = 4;
    int max_model_len = 0;
    std::string model_id;
    Sampling sampling{};
    ImageOptions images{};
    bool structured_outputs = true;
    bool enable_thinking = true;
    std::string model_path;
    std::string build_info;
};

class ChatService {
  public:
    ChatService(Engine& engine, const text::ChatFormat& fmt, ServerOptions options = {});
    ~ChatService();

    ChatService(const ChatService&) = delete;
    ChatService& operator=(const ChatService&) = delete;

    const std::string& model_id() const noexcept { return model_id_; }
    int max_model_len() const noexcept { return max_model_len_; }

    Json model_card() const;
    Json props_json() const;
    Json health_json() const;
    Json live_stats_json() const;

    void handle_completions(const httplib::Request& req, httplib::Response& res);
    void close();

  private:
    void complete(const httplib::Request& req, httplib::Response& res, ChatRequest request);

    Engine& engine_;
    const text::ChatFormat& fmt_;
    const std::string model_id_;
    const int max_model_len_;
    const Sampling sampling_defaults_;
    const ImageOptions image_options_;
    const bool structured_outputs_;
    const bool enable_thinking_;
    const std::string model_path_;
    const std::string build_info_;
    const int64_t created_;
    text::GrammarEngine grammar_;
    Scheduler scheduler_;
};

void send_json(httplib::Response& res, int status, const Json& body);

}  // namespace seppia::serve
