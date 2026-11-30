#include "chat.h"
#include "orbit-reasoning-control.h"
#include "json.h"
#include "llama.h"
#include "ggml-backend.h"

#include "nlohmann/json.hpp"

#include <algorithm>
#include <cstddef>
#include <cmath>
#include <cctype>
#include <cstdint>
#include <cstring>
#include <exception>
#include <memory>
#include <numeric>
#include <string>
#include <utility>

#if defined(_WIN32)
#define ORBIT_EXPORT __declspec(dllexport)
#else
#define ORBIT_EXPORT __attribute__((visibility("default")))
#endif

namespace {

using json = nlohmann::ordered_json;

thread_local std::string last_error;

struct orbit_chat_context {
    common_chat_templates_ptr templates;
    common_chat_format format = COMMON_CHAT_FORMAT_CONTENT_ONLY;
    std::string generation_prompt;
    common_peg_arena parser;
    std::string reasoning_start_tag;
    std::string reasoning_end_tag;
    std::vector<std::string> reasoning_close_tags;
    bool render_ready = false;
};

int copy_result(const std::string & value, char * output, size_t output_size) {
    if (output == nullptr || output_size == 0) {
        return static_cast<int>(value.size());
    }
    if (value.size() + 1 > output_size) {
        return static_cast<int>(value.size());
    }
    std::memcpy(output, value.data(), value.size());
    output[value.size()] = '\0';
    return static_cast<int>(value.size());
}

json parsed_message_json(const common_chat_msg & message) {
    json result = {
        {"content", message.content},
        {"reasoning_content", message.reasoning_content},
        {"tool_calls", json::array()},
    };
    for (const auto & call : message.tool_calls) {
        result["tool_calls"].push_back({
            {"id", call.id},
            {"type", "function"},
            {"function", {
                {"name", call.name},
                {"arguments", call.arguments},
            }},
        });
    }
    return result;
}

// The CPU scheduler pauses before any consumer of a requested activation.
constexpr size_t activation_hidden_count = 8;
constexpr size_t activation_stride = 4 + 3*activation_hidden_count;

struct orbit_direction {
    bool attention;
    size_t width;
    size_t layers;
    float scale;
    std::vector<float> values;
    std::vector<size_t> seen;
    const char * error = nullptr;
    bool sample_activations = false;
    std::vector<size_t> sample_indices;
    std::vector<double> activation_sample;
};

bool direction_eval(ggml_tensor * tensor, bool ask, void * data) {
    auto & direction = *static_cast<orbit_direction *>(data);
    const char * name = ggml_get_name(tensor);
    const char * prefix = direction.attention ? "attn_out-" : "ffn_out-";
    constexpr char renamed[] = "ffn_inp-";
    // Inkling renames the attention output as the FFN input at the first
    // layer of each six-layer block, where there is no intervening residual add.
    const bool block_start = direction.attention && std::strncmp(name, renamed, sizeof(renamed) - 1) == 0;
    const size_t prefix_size = block_start ? sizeof(renamed) - 1 : std::strlen(prefix);
    if (!block_start && std::strncmp(name, prefix, prefix_size) != 0) {
        return false;
    }
    size_t layer = 0;
    const char * digit = name + prefix_size;
    if (*digit < '0' || *digit > '9') {
        return false;
    }
    do {
        layer = 10*layer + (*digit++ - '0');
    } while (layer < direction.layers && *digit >= '0' && *digit <= '9');
    if (*digit != '\0' || layer >= direction.layers ||
            (direction.attention && block_start != (layer % 6 == 0))) {
        return false;
    }
    if (ask) {
        return true;
    }

    const size_t rows = static_cast<size_t>(tensor->ne[1]);
    if (tensor->type != GGML_TYPE_F32 || tensor->op != GGML_OP_SCALE ||
            tensor->ne[0] != static_cast<int64_t>(direction.width) ||
            rows == 0 || tensor->ne[2] != 1 || tensor->ne[3] != 1 ||
            !ggml_is_contiguous(tensor) || !tensor->data || !tensor->buffer ||
            !ggml_backend_buffer_is_host(tensor->buffer)) {
        direction.error = "unexpected CPU activation tensor";
        return true;
    }

    direction.seen[layer] += rows;
    float * const output = ggml_get_data_f32(tensor);
    float * const unit = direction.values.data() + layer*direction.width;
    if (direction.scale == 0.0f) {
        std::memcpy(unit, output + (rows - 1)*direction.width, direction.width*sizeof(float));
        return true;
    }

    for (size_t row = 0; row < rows; ++row) {
        float * const y = output + row*direction.width;
        double dot = 0.0;
        for (size_t i = 0; i < direction.width; ++i) {
            dot += static_cast<double>(unit[i])*y[i];
        }
        const float weight = static_cast<float>(direction.scale*dot);
        if (!std::isfinite(weight)) {
            direction.error = "non-finite activation projection";
            return true;
        }
        double * sample = nullptr;
        if (direction.sample_activations && rows == 1) {
            sample = direction.activation_sample.data() + layer*activation_stride;
            double square_sum = 0.0;
            for (size_t i = 0; i < direction.width; ++i) {
                square_sum += static_cast<double>(y[i])*y[i];
            }
            sample[0] = dot;
            sample[2] = std::sqrt(square_sum/direction.width);
            for (size_t i = 0; i < activation_hidden_count; ++i) {
                const size_t hidden = direction.sample_indices[layer*activation_hidden_count + i];
                sample[4 + 3*i] = hidden;
                sample[5 + 3*i] = y[hidden];
            }
        }
        for (size_t i = 0; i < direction.width; ++i) {
            y[i] -= weight*unit[i];
        }
        if (sample) {
            double projection = 0.0;
            double square_sum = 0.0;
            for (size_t i = 0; i < direction.width; ++i) {
                projection += static_cast<double>(unit[i])*y[i];
                square_sum += static_cast<double>(y[i])*y[i];
            }
            sample[1] = projection;
            sample[3] = std::sqrt(square_sum/direction.width);
            for (size_t i = 0; i < activation_hidden_count; ++i) {
                sample[6 + 3*i] = y[direction.sample_indices[layer*activation_hidden_count + i]];
            }
        }
    }
    return true;
}

}  // namespace

extern "C" {

ORBIT_EXPORT uint32_t orbit_chat_bridge_api_version() {
    return 1;
}

ORBIT_EXPORT const char * orbit_chat_bridge_last_error() {
    return last_error.c_str();
}

ORBIT_EXPORT void * orbit_chat_bridge_create(const llama_model * model) {
    last_error.clear();
    if (model == nullptr) {
        last_error = "model handle is null";
        return nullptr;
    }
    try {
        auto context = std::make_unique<orbit_chat_context>();
        context->templates = common_chat_templates_init(model, "");
        if (!context->templates) {
            last_error = "failed to initialize chat templates";
            return nullptr;
        }
        return context.release();
    } catch (const std::exception & exc) {
        last_error = exc.what();
        return nullptr;
    }
}

ORBIT_EXPORT void orbit_chat_bridge_free(void * opaque) {
    delete static_cast<orbit_chat_context *>(opaque);
}

static int render_contract(
    void * opaque,
    const char * messages_json,
    const char * tools_json,
    bool enable_thinking,
    bool required,
    char * output,
    size_t output_size,
    const char * reasoning_effort = nullptr
) {
    last_error.clear();
    auto * context = static_cast<orbit_chat_context *>(opaque);
    if (context == nullptr || messages_json == nullptr || tools_json == nullptr) {
        last_error = "invalid render arguments";
        return -1;
    }
    try {
        // upstream chat.h takes its own common_json wrapper (41abbfd); nlohmann
        // stays for the bridge's own output document only.
        const common_json messages = common_json::parse(messages_json);
        const common_json tools = common_json::parse(tools_json);
        if (!messages.is_array() || !tools.is_array()) {
            throw std::invalid_argument("messages and tools must be arrays");
        }

        common_chat_templates_inputs inputs;
        inputs.messages = common_chat_msgs_parse_oaicompat(messages);
        inputs.tools = common_chat_tools_parse_oaicompat(tools);
        inputs.add_generation_prompt = true;
        inputs.use_jinja = true;
        inputs.tool_choice = required ? COMMON_CHAT_TOOL_CHOICE_REQUIRED : COMMON_CHAT_TOOL_CHOICE_AUTO;
        inputs.parallel_tool_calls = false;
        inputs.reasoning_format = COMMON_REASONING_FORMAT_DEEPSEEK;
        bool effort_none = orbit_apply_reasoning_control(context->templates.get(), inputs, enable_thinking);
        if (reasoning_effort != nullptr) {
            const auto caps = common_chat_templates_get_caps(context->templates.get());
            // The generic capability probe lists only its standard test levels,
            // not every name supported by the model's template (e.g. minimal/max).
            // Validate our named transport here; the template validates its map.
            const std::string effort(reasoning_effort);
            const bool named = effort == "none" || effort == "minimal" || effort == "low" ||
                               effort == "medium" || effort == "high" || effort == "xhigh" || effort == "max";
            if (!named || !caps.value("supports_reasoning_effort", false)) {
                throw std::invalid_argument("unsupported reasoning_effort for this template");
            }
            inputs.chat_template_kwargs["reasoning_effort"] = common_json(reasoning_effort).dump();
            effort_none = std::string(reasoning_effort) == "none";
        }

        const common_chat_params params = common_chat_templates_apply(context->templates.get(), inputs);
        if (params.prompt.str().empty()) {
            throw std::runtime_error("chat template produced an empty prompt");
        }
        if (required && (inputs.tools.empty() || params.grammar.empty() || params.grammar_lazy)) {
            throw std::runtime_error("required tool grammar unavailable or lazy");
        }
        context->format = params.format;
        context->generation_prompt = params.generation_prompt;
        context->parser = params.parser;
        context->reasoning_start_tag = params.thinking_start_tag;
        const common_chat_parser_params guard_params(params);
        context->reasoning_end_tag = guard_params.reasoning_end_tag;
        context->reasoning_close_tags = guard_params.reasoning_close_tags;
        context->render_ready = true;

        json result = {
            {"prompt", params.prompt.str()},
            {"generation_prompt", params.generation_prompt},
            {"format", common_chat_format_name(params.format)},
            {"supports_thinking", params.supports_thinking},
            {"reasoning_control", effort_none ? "effort-none" : "template-boolean-or-default"},
            {"thinking_start_tag", params.thinking_start_tag},
            // upstream now carries a list of end tags; keep the scalar key (first
            // tag, or empty) for existing readers and expose the full list beside it.
            {"thinking_end_tag", params.thinking_end_tags.empty() ? std::string() : params.thinking_end_tags.front()},
            {"thinking_end_tags", params.thinking_end_tags},
            {"additional_stops", params.additional_stops},
        };
        result["prompt_parts"] = json::array();
        for (const auto & part : params.prompt.parts) {
            result["prompt_parts"].push_back({{"text", part.text}, {"is_input", part.is_input}});
        }
        result["prompt_tokenization"] = "parts-v1";
        if (required) {
            result["grammar"] = params.grammar;
            result["grammar_lazy"] = params.grammar_lazy;
            result["tool_choice"] = "required";
        }
        if (reasoning_effort != nullptr) result["reasoning_effort"] = reasoning_effort;
        return copy_result(result.dump(), output, output_size);
    } catch (const std::exception & exc) {
        context->render_ready = false;
        last_error = exc.what();
        return -1;
    }
}

ORBIT_EXPORT int orbit_chat_bridge_render(
    void * opaque, const char * messages_json, const char * tools_json,
    bool enable_thinking, char * output, size_t output_size
) {
    return render_contract(opaque, messages_json, tools_json, enable_thinking,
                           false, output, output_size);
}

ORBIT_EXPORT int orbit_chat_bridge_render_required(
    void * opaque, const char * messages_json, const char * tools_json,
    bool enable_thinking, char * output, size_t output_size
) {
    return render_contract(opaque, messages_json, tools_json, enable_thinking,
                           true, output, output_size);
}

ORBIT_EXPORT int orbit_chat_bridge_render_effort(
    void * opaque, const char * messages_json, const char * tools_json,
    bool enable_thinking, const char * reasoning_effort, bool required,
    char * output, size_t output_size
) {
    if (reasoning_effort == nullptr) {
        last_error = "missing reasoning_effort";
        return -1;
    }
    return render_contract(opaque, messages_json, tools_json, enable_thinking,
                           required, output, output_size, reasoning_effort);
}

// Same generation-prompt prefill as common/sampling.cpp. Catch native errors
// at the bridge boundary; never expose a half-initialized sampler to Python.
ORBIT_EXPORT llama_sampler * orbit_chat_bridge_required_sampler(
    const llama_vocab * vocab, const char * grammar, const char * generation_prompt
) {
    last_error.clear();
    llama_sampler * sampler = nullptr;
    try {
        if (!vocab || !grammar || !*grammar || !generation_prompt) {
            throw std::invalid_argument("invalid required grammar inputs");
        }
        auto params = llama_sampler_chain_default_params();
        params.no_perf = false;
        sampler = llama_sampler_chain_init(params);
        if (!sampler) throw std::runtime_error("required sampler allocation failed");
        auto * constraint = llama_sampler_init_grammar(vocab, grammar, "root");
        if (!constraint) throw std::runtime_error("required grammar compilation failed");
        llama_sampler_chain_add(sampler, constraint);
        const std::string prefill(generation_prompt);
        const auto tokens = common_tokenize(vocab, prefill, false, true);
        for (size_t i = 0; i < tokens.size(); ++i) {
            const auto piece = common_token_to_piece(vocab, tokens[i], true);
            if (i == 0 && !piece.empty() && !prefill.empty() &&
                std::isspace(static_cast<unsigned char>(piece[0])) &&
                !std::isspace(static_cast<unsigned char>(prefill[0]))) continue;
            llama_token_data token{tokens[i], 0.0f, 0.0f};
            llama_token_data_array candidates{&token, 1, -1, false};
            llama_sampler_apply(constraint, &candidates);
            if (!std::isfinite(token.logit)) throw std::runtime_error("grammar rejects generation prompt");
            llama_sampler_accept(constraint, tokens[i]);
        }
        auto * greedy = llama_sampler_init_greedy();
        if (!greedy) throw std::runtime_error("required greedy sampler allocation failed");
        llama_sampler_chain_add(sampler, greedy);
        return sampler;
    } catch (const std::exception & exc) {
        if (sampler) llama_sampler_free(sampler);
        last_error = exc.what();
        return nullptr;
    }
}

ORBIT_EXPORT int orbit_chat_bridge_parse(
    void * opaque,
    const char * generated_text,
    bool is_partial,
    char * output,
    size_t output_size
) {
    last_error.clear();
    auto * context = static_cast<orbit_chat_context *>(opaque);
    if (context == nullptr || generated_text == nullptr || !context->render_ready) {
        last_error = "chat parser is not initialized";
        return -1;
    }
    try {
        common_chat_parser_params params;
        params.format = context->format;
        params.reasoning_format = COMMON_REASONING_FORMAT_DEEPSEEK;
        params.generation_prompt = common_chat_input(context->generation_prompt);
        params.reasoning_start_tag = context->reasoning_start_tag;
        params.reasoning_end_tag = context->reasoning_end_tag;
        params.reasoning_close_tags = context->reasoning_close_tags;
        if (!context->parser.empty()) {
            params.parser = context->parser;
        }
        const common_chat_msg message = common_chat_parse(common_chat_input(generated_text), is_partial, params);
        return copy_result(parsed_message_json(message).dump(), output, output_size);
    } catch (const std::exception & exc) {
        last_error = exc.what();
        return -1;
    }
}

ORBIT_EXPORT void * orbit_direction_create(
        const llama_model * model, const char * component, const float * values, size_t count, size_t bank_width, float scale) {
    try {
        if (!model || !component ||
                (std::strcmp(component, "ffn_out") != 0 && std::strcmp(component, "attn_out") != 0) ||
                !std::isfinite(scale) || std::abs(scale) > 2.0f || (scale == 0.0f) != (values == nullptr)) {
            return nullptr;
        }
        const size_t width = llama_model_n_embd(model);
        const size_t layers = llama_model_n_layer(model);
        if (width == 0 || layers == 0 || width > 8192 || layers > 256 ||
                (values && (bank_width != width || count != layers*width)) || (!values && count != 0)) {
            return nullptr;
        }
        auto direction = std::make_unique<orbit_direction>();
        direction->attention = std::strcmp(component, "attn_out") == 0;
        direction->width = width;
        direction->layers = layers;
        direction->scale = scale;
        direction->seen.resize(layers);
        direction->values.resize(layers*width);
        if (values) {
            std::memcpy(direction->values.data(), values, count*sizeof(float));
        }
        return direction.release();
    } catch (const std::exception &) {
        return nullptr;
    }
}

ORBIT_EXPORT ggml_backend_sched_eval_callback orbit_direction_callback() {
    return direction_eval;
}

ORBIT_EXPORT void orbit_direction_free(void * state) {
    delete static_cast<orbit_direction *>(state);
}

ORBIT_EXPORT void orbit_direction_begin(void * state) {
    auto & direction = *static_cast<orbit_direction *>(state);
    std::fill(direction.seen.begin(), direction.seen.end(), 0);
    direction.error = nullptr;
    direction.sample_activations = false;
}

ORBIT_EXPORT bool orbit_direction_arm_sample(void * state) {
    auto & direction = *static_cast<orbit_direction *>(state);
    if (direction.attention || direction.scale == 0.0f || direction.layers != 48 || direction.width != 2304) {
        return false;
    }
    try {
        if (direction.sample_indices.empty()) {
            std::vector<size_t> indices(direction.width);
            std::vector<size_t> selected;
            selected.reserve(direction.layers*activation_hidden_count);
            for (size_t layer = 0; layer < direction.layers; ++layer) {
                std::iota(indices.begin(), indices.end(), size_t{0});
                const float * unit = direction.values.data() + layer*direction.width;
                std::partial_sort(indices.begin(), indices.begin() + activation_hidden_count, indices.end(),
                    [unit](size_t a, size_t b) {
                        const float x = std::abs(unit[a]);
                        const float y = std::abs(unit[b]);
                        return x == y ? a < b : x > y;
                    });
                selected.insert(selected.end(), indices.begin(), indices.begin() + activation_hidden_count);
            }
            direction.activation_sample.resize(direction.layers*activation_stride);
            direction.sample_indices = std::move(selected);
        }
        direction.sample_activations = true;
        return true;
    } catch (const std::exception &) {
        return false;
    }
}

ORBIT_EXPORT size_t orbit_direction_read_sample(void * state, double * output, size_t capacity) {
    auto & direction = *static_cast<orbit_direction *>(state);
    if (!direction.sample_activations || direction.error || output == nullptr ||
            capacity != direction.activation_sample.size() ||
            !std::all_of(direction.seen.begin(), direction.seen.end(), [](size_t rows) { return rows == 1; })) {
        return 0;
    }
    std::memcpy(output, direction.activation_sample.data(), capacity*sizeof(double));
    direction.sample_activations = false;
    return capacity;
}

ORBIT_EXPORT const char * orbit_direction_check(void * state, size_t tokens) {
    const auto & direction = *static_cast<const orbit_direction *>(state);
    if (direction.error) {
        return direction.error;
    }
    for (size_t seen : direction.seen) {
        if (seen != tokens) {
            return "missing or duplicated CPU activation rows";
        }
    }
    return nullptr;
}

ORBIT_EXPORT size_t orbit_direction_width(void * state) {
    return static_cast<const orbit_direction *>(state)->width;
}

ORBIT_EXPORT size_t orbit_direction_capture(void * state, float * output, size_t capacity) {
    const auto & direction = *static_cast<const orbit_direction *>(state);
    if (direction.scale != 0.0f) {
        return 0;
    }
    if (output && capacity == direction.values.size()) {
        std::memcpy(output, direction.values.data(), capacity*sizeof(float));
    }
    return direction.values.size();
}

}  // extern "C"
