#include "ollama.hpp"

#include <algorithm>
#include <mutex>
#include <stdexcept>
#include <string>

#include <curl/curl.h>
#include <nlohmann/json.hpp>

#include "rag/util.hpp"

namespace ragask {

namespace {

size_t write_callback(char *data, size_t size, size_t count, void *userdata) {
    auto *output = static_cast<std::string *>(userdata);
    output->append(data, size * count);
    return size * count;
}

void global_curl_init() {
    static std::once_flag once;
    std::call_once(once, [] { curl_global_init(CURL_GLOBAL_DEFAULT); });
}

std::string base_url(const std::string &base) {
    std::string url = rag::trim(base);
    while (!url.empty() && url.back() == '/') {
        url.pop_back();
    }
    return url;
}

std::string endpoint(const std::string &base, const std::string &path) {
    const std::string root = base_url(base);
    if (rag::ends_with(root, path)) {
        return root;
    }
    return root + path;
}

std::string http_post_json(const std::string &url, const std::string &body,
                           int timeout_seconds) {
    CURL *handle = curl_easy_init();
    if (!handle) {
        throw std::runtime_error("curl_easy_init failed");
    }
    std::string response;
    char error_buffer[CURL_ERROR_SIZE] = {0};
    struct curl_slist *headers = nullptr;
    headers = curl_slist_append(headers, "Content-Type: application/json");
    headers = curl_slist_append(headers, "Accept: application/json");

    curl_easy_setopt(handle, CURLOPT_URL, url.c_str());
    curl_easy_setopt(handle, CURLOPT_POST, 1L);
    curl_easy_setopt(handle, CURLOPT_POSTFIELDS, body.c_str());
    curl_easy_setopt(handle, CURLOPT_POSTFIELDSIZE,
                     static_cast<long>(body.size()));
    curl_easy_setopt(handle, CURLOPT_HTTPHEADER, headers);
    curl_easy_setopt(handle, CURLOPT_WRITEFUNCTION, write_callback);
    curl_easy_setopt(handle, CURLOPT_WRITEDATA, &response);
    curl_easy_setopt(handle, CURLOPT_CONNECTTIMEOUT, 5L);
    curl_easy_setopt(handle, CURLOPT_TIMEOUT,
                     static_cast<long>(timeout_seconds));
    curl_easy_setopt(handle, CURLOPT_NOSIGNAL, 1L);
    curl_easy_setopt(handle, CURLOPT_ERRORBUFFER, error_buffer);
    curl_easy_setopt(handle, CURLOPT_USERAGENT, "rag-ask/0.1");

    const CURLcode result = curl_easy_perform(handle);
    long status = 0;
    curl_easy_getinfo(handle, CURLINFO_RESPONSE_CODE, &status);

    std::string curl_error;
    if (result != CURLE_OK) {
        curl_error =
            error_buffer[0] ? error_buffer : curl_easy_strerror(result);
    }
    curl_slist_free_all(headers);
    curl_easy_cleanup(handle);

    if (result != CURLE_OK) {
        throw std::runtime_error("cannot reach Ollama at " + url + ": " +
                                 curl_error);
    }
    if (status != 200) {
        throw std::runtime_error("Ollama returned HTTP " +
                                 std::to_string(status) + " from " + url +
                                 ": " + rag::truncate_utf8(response, 500));
    }
    return response;
}

void require_chat_model(const OllamaOptions &options) {
    const std::string body = nlohmann::json{{"name", options.model}}.dump();
    std::string response;
    try {
        response = http_post_json(endpoint(options.base_url, "/api/show"), body,
                                  std::min(options.timeout_seconds, 30));
    } catch (const std::exception &) {
        // Older Ollama versions may not expose /api/show; let the chat call
        // produce the real error.
        return;
    }
    const nlohmann::json info = nlohmann::json::parse(response, nullptr, false);
    if (info.is_discarded() || !info.contains("template") ||
        !info["template"].is_string()) {
        return;
    }
    const std::string tmpl = info["template"].get<std::string>();
    const bool chat_template =
        tmpl.find(".System") != std::string::npos ||
        tmpl.find(".Messages") != std::string::npos ||
        tmpl.find("messages") != std::string::npos ||
        tmpl.find("<|im_start|>") != std::string::npos ||
        tmpl.find("<|start_header_id|>") != std::string::npos;
    if (!chat_template) {
        throw std::runtime_error("Ollama model '" + options.model +
                                 "' has no chat template (template: " +
                                 rag::truncate_utf8(tmpl, 120) +
                                 "). rag-ask needs an instruction/chat model, "
                                 "for example qwen2.5:3b-instruct");
    }
}

} // namespace

std::string ollama_chat(const std::string &system_prompt,
                        const std::string &user_prompt,
                        const OllamaOptions &options) {
    if (options.model.empty()) {
        throw std::runtime_error("Ollama model is empty");
    }
    global_curl_init();
    require_chat_model(options);

    nlohmann::json request;
    request["model"] = options.model;
    request["stream"] = false;
    request["messages"] = nlohmann::json::array({
        {{"role", "system"}, {"content", system_prompt}},
        {{"role", "user"}, {"content", user_prompt}},
    });
    request["options"] = {
        {"temperature", options.temperature},
        {"num_predict", options.max_answer_tokens},
        {"num_ctx", options.context_tokens},
    };
    const std::string body = request.dump();
    const std::string response = http_post_json(
        endpoint(options.base_url, "/api/chat"), body, options.timeout_seconds);

    const nlohmann::json reply =
        nlohmann::json::parse(response, nullptr, false);
    if (reply.is_discarded()) {
        throw std::runtime_error("Ollama returned invalid JSON");
    }
    if (reply.contains("error")) {
        throw std::runtime_error("Ollama error: " +
                                 reply["error"].get<std::string>());
    }
    if (!reply.contains("message") || !reply["message"].contains("content")) {
        throw std::runtime_error("Ollama response has no message content");
    }
    std::string content = reply["message"]["content"].get<std::string>();
    if (rag::trim(content).empty()) {
        throw std::runtime_error("Ollama returned an empty answer");
    }
    return content;
}

} // namespace ragask
