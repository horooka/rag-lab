#pragma once

#include <string>

namespace ragask {

struct OllamaOptions {
    std::string base_url = "http://127.0.0.1:11434";
    std::string model;
    int timeout_seconds = 300;
    int max_answer_tokens = 512;
    int context_tokens = 8192;
    double temperature = 0.1;
};

// Sends a non-streaming /api/chat request to Ollama and returns the assistant
// message. Throws on connection, HTTP or protocol errors.
std::string ollama_chat(const std::string& system_prompt,
                        const std::string& user_prompt,
                        const OllamaOptions& options);

}  // namespace ragask
