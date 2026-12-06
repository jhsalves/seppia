#pragma once

#include "text/tokenizer.h"

#include <nlohmann/json.hpp>

#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <functional>
#include <memory>
#include <optional>
#include <span>
#include <stdexcept>
#include <string>
#include <string_view>
#include <vector>

namespace seppia::gguf {
class File;
}

namespace seppia::text {

inline constexpr std::string_view k_message_model = "<|message_model|>";
inline constexpr std::string_view k_message_user = "<|message_user|>";
inline constexpr std::string_view k_message_system = "<|message_system|>";
inline constexpr std::string_view k_message_tool = "<|message_tool|>";
inline constexpr std::string_view k_content_text = "<|content_text|>";
inline constexpr std::string_view k_content_thinking = "<|content_thinking|>";
inline constexpr std::string_view k_content_image = "<|content_image|>";
inline constexpr std::string_view k_image_placeholder = "<|unused_200054|>";
inline constexpr std::string_view k_content_invoke_tool_json = "<|content_invoke_tool_json|>";
inline constexpr std::string_view k_content_invoke_tool_text = "<|content_invoke_tool_text|>";
inline constexpr std::string_view k_content_tool_error = "<|content_tool_error|>";
inline constexpr std::string_view k_end_message = "<|end_message|>";
inline constexpr std::string_view k_end_sampling = "<|content_model_end_sampling|>";
inline constexpr std::string_view k_endoftext = "<|endoftext|>";
inline constexpr std::string_view k_effort_levels[] = {"none", "minimal", "low", "medium", "high", "xhigh", "max"};

struct ChatError : std::runtime_error {
    std::string param;
    explicit ChatError(const std::string& message, std::string param_name = "messages")
        : std::runtime_error(message), param(std::move(param_name)) {}
};

struct ChatOptions {
    nlohmann::ordered_json reasoning_effort;
    nlohmann::ordered_json enable_thinking = true;
    nlohmann::ordered_json template_kwargs = nlohmann::ordered_json::object();
};

struct StreamOptions {
    std::vector<std::string> stop;
    std::function<std::string()> id_factory;
    bool accumulate = true;
    bool parse_think_tags = false;
    nlohmann::ordered_json tools;
};

struct RenderedPrompt {
    std::vector<int32_t> ids;
    std::string text;
    std::vector<int32_t> prefill_ids;
};

struct ToolCallDelta {
    int index = 0;
    std::optional<std::string> id;
    std::optional<std::string> name;
    std::string arguments;
    bool operator==(const ToolCallDelta&) const = default;
};

struct Delta {
    std::string reasoning_content;
    std::string content;
    std::optional<ToolCallDelta> tool_call;
    bool operator==(const Delta&) const = default;
};

struct ToolCall {
    std::string id;
    std::string name;
    std::string arguments;
    bool operator==(const ToolCall&) const = default;
};

struct Completion {
    std::string reasoning_content;
    std::string content;
    std::vector<ToolCall> tool_calls;
    std::optional<std::string> finish_reason;
};

std::vector<Delta> merge_deltas(const std::vector<Delta>& deltas);
nlohmann::ordered_json normalize_effort(const nlohmann::ordered_json& effort);

namespace detail {
struct FormatData;
}

class StreamParser {
  public:
    void feed(int32_t token, std::vector<Delta>& out);
    std::vector<Delta> feed(int32_t token);
    void finish(std::vector<Delta>& out);
    std::vector<Delta> finish();

    bool finished() const noexcept { return saw_stop_token_ || stopped_by_string_ || finish_reason_.has_value(); }
    Completion result() const;
    int num_tokens() const noexcept { return num_tokens_; }
    const std::optional<std::string>& finish_reason() const noexcept { return finish_reason_; }
    std::size_t pending_utf8_bytes() const noexcept { return pending_utf8_.size(); }
    std::size_t held_stop_bytes() const noexcept { return hold_.size(); }
    std::size_t pending_tag_bytes() const noexcept { return tag_buf_.size(); }

  private:
    friend class ChatFormat;
    enum class State { outside, header, body };
    enum class Kind { none, thinking, text, tool_json, tool_xml };

    struct ToolState {
        int index = 0;
        std::string id;
        std::string header;
        std::string prefix_buf;
        std::string pending_args;
        std::optional<std::string> name;
        bool prefix_matched = false;
    };

    struct XmlState {
        enum class Phase { open, function, value, raw };
        Phase phase = Phase::open;
        std::string buf;
        std::string key;
        std::size_t scanned = 0;
        bool any_function = false;
        bool any_param = false;
    };

    struct Trim {
        bool started = false;
        std::string hold;
        std::string push(std::string_view text);
    };

    StreamParser(std::shared_ptr<const detail::FormatData> fmt, StreamOptions options);

    std::string decode_ids(std::span<const int32_t> ids) const;
    std::string detok_push(int32_t token);
    std::string detok_flush();
    void begin_body(Kind kind);
    void end_body(std::vector<Delta>& out);
    void end_text(std::vector<Delta>& out);
    void route(std::string_view text, std::vector<Delta>& out);
    void route_text(std::string_view text, std::vector<Delta>& out);
    void emit_reasoning(std::string_view text, std::vector<Delta>& out);
    void emit_content(std::string_view text, std::vector<Delta>& out);
    void push_text(std::string_view text, std::vector<Delta>& out);
    void push_think_tagged(std::string_view text, std::vector<Delta>& out);
    void flush_think_tag_buf(std::vector<Delta>& out);
    void push_chatml_text(std::string_view text, std::vector<Delta>& out);
    void announce_tool(ToolState& t, std::vector<Delta>& out);
    void emit_tool_args(const ToolState& t, std::string_view args, std::vector<Delta>& out);
    void flush_pending_args(ToolState& t, std::vector<Delta>& out);
    void push_tool_text(std::string_view text, std::vector<Delta>& out);
    void close_tool(std::vector<Delta>& out);
    void push_xml(std::string_view text, std::vector<Delta>& out);
    bool step_xml(std::vector<Delta>& out);
    void leave_xml(std::size_t close_at, std::vector<Delta>& out);
    void close_xml(std::vector<Delta>& out);
    void open_function(std::string_view name, std::vector<Delta>& out);
    void emit_param(std::string_view value, std::vector<Delta>& out);
    void close_function(std::vector<Delta>& out);
    void close_raw(std::string_view body, std::vector<Delta>& out);

    std::shared_ptr<const detail::FormatData> fmt_;
    std::vector<std::string> stop_;
    std::size_t hold_len_ = 0;
    std::function<std::string()> new_id_;
    nlohmann::ordered_json tools_;
    bool accumulate_ = true;
    bool parse_think_tags_ = false;
    bool in_think_tag_ = false;
    State state_ = State::outside;
    std::vector<int32_t> header_ids_;
    std::string header_;
    Kind kind_ = Kind::none;
    std::string pending_utf8_;
    std::string hold_;
    std::string tag_buf_;
    std::string tool_tag_buf_;
    std::optional<ToolState> tool_;
    XmlState xml_;
    Trim trim_reasoning_;
    Trim trim_content_;
    std::string reasoning_;
    std::string content_;
    std::vector<ToolCall> tool_calls_;
    int tool_call_count_ = 0;
    int num_tokens_ = 0;
    bool saw_stop_token_ = false;
    bool stopped_by_string_ = false;
    std::optional<std::string> finish_reason_;
};

class ChatFormat {
  public:
    static ChatFormat load(const std::filesystem::path& model_path);
    static ChatFormat from_gguf(const gguf::File& file);
    static ChatFormat from_parts(Tokenizer tokenizer, const std::string& chat_template);

    RenderedPrompt render(const nlohmann::ordered_json& messages, const nlohmann::ordered_json& tools,
                          const ChatOptions& options) const;
    StreamParser parser(std::span<const int32_t> prefill_ids, StreamOptions options) const;
    StreamParser parser(std::span<const int32_t> prefill_ids, std::vector<std::string> stop = {},
                        std::function<std::string()> id_factory = {}) const;
    Completion parse(std::span<const int32_t> ids, std::span<const int32_t> prefill_ids = {},
                     std::vector<std::string> stop = {}, std::function<std::string()> id_factory = {}) const;
    struct GrammarSpec {
        std::optional<int32_t> trigger_token;
        std::optional<int32_t> soft_stop_token;
        std::vector<int32_t> hard_stop_ids;
    };

    std::vector<int32_t> stop_ids() const;
    std::vector<int32_t> no_thinking_prefill() const;
    GrammarSpec grammar_spec() const;
    std::string decode(std::span<const int32_t> ids) const;
    const Tokenizer& tokenizer() const;
    const std::string& template_source() const noexcept;

  private:
    explicit ChatFormat(std::shared_ptr<const detail::FormatData> data) : data_(std::move(data)) {}
    std::shared_ptr<const detail::FormatData> data_;
};

}  // namespace seppia::text
