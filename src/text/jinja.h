#pragma once

#include <nlohmann/json.hpp>

#include <memory>
#include <stdexcept>
#include <string>

namespace seppia::text {

struct TemplateError : std::runtime_error {
    using std::runtime_error::runtime_error;
};

class JinjaTemplate {
  public:
    explicit JinjaTemplate(const std::string& source);
    const std::string& source() const noexcept;
    std::string render(const nlohmann::ordered_json& context) const;

  private:
    struct Impl;
    std::shared_ptr<const Impl> impl_;
};

}  // namespace seppia::text
