#include "rag/query.hpp"

#include <cctype>
#include <string>
#include <string_view>

namespace rag {

namespace {

bool is_ident_char(unsigned char c) {
    return std::isalnum(c) != 0 || c == '_';
}

bool is_subtoken_char(unsigned char c) {
    return std::isalnum(c) != 0 || c >= 0x80;
}

bool is_upper(unsigned char c) {
    return c >= 'A' && c <= 'Z';
}

bool is_lower(unsigned char c) {
    return c >= 'a' && c <= 'z';
}

bool has_camel_boundary(std::string_view token) {
    for (size_t i = 1; i < token.size(); ++i) {
        const auto prev = static_cast<unsigned char>(token[i - 1]);
        const auto current = static_cast<unsigned char>(token[i]);
        if (!is_upper(current)) {
            continue;
        }
        if (is_lower(prev)) {
            return true;
        }
        if (is_upper(prev) && i + 1 < token.size() &&
            is_lower(static_cast<unsigned char>(token[i + 1]))) {
            return true;
        }
    }
    return false;
}

}  // namespace

std::vector<std::string> identifier_subtokens(std::string_view text) {
    std::vector<std::string> result;
    std::string current;
    auto flush = [&]() {
        if (!current.empty()) {
            result.push_back(std::move(current));
            current.clear();
        }
    };

    char previous_original = 0;
    for (size_t i = 0; i < text.size(); ++i) {
        const auto c = static_cast<unsigned char>(text[i]);
        if (!is_subtoken_char(c)) {
            flush();
            previous_original = 0;
            continue;
        }
        if (!current.empty() && is_upper(c)) {
            const auto prev = static_cast<unsigned char>(previous_original);
            const bool next_lower =
                i + 1 < text.size() &&
                is_lower(static_cast<unsigned char>(text[i + 1]));
            if (is_lower(prev) || (is_upper(prev) && next_lower)) {
                flush();
            }
        }
        current.push_back(static_cast<char>(
            is_upper(c) ? static_cast<unsigned char>(c - 'A' + 'a') : c));
        previous_original = static_cast<char>(c);
    }
    flush();
    return result;
}

std::string expand_text_for_fts(std::string_view text) {
    std::string output;
    output.reserve(text.size() * 2);
    std::string token;
    auto flush_token = [&]() {
        if (token.empty()) {
            return;
        }
        output += token;
        if (has_camel_boundary(token)) {
            const auto subtokens = identifier_subtokens(token);
            output.push_back(' ');
            for (size_t i = 0; i < subtokens.size(); ++i) {
                if (i > 0) {
                    output.push_back(' ');
                }
                output += subtokens[i];
            }
        }
        token.clear();
    };

    for (char raw : text) {
        const auto c = static_cast<unsigned char>(raw);
        if (is_ident_char(c)) {
            token.push_back(raw);
        } else {
            flush_token();
            output.push_back(raw);
        }
    }
    flush_token();
    return output;
}

}  // namespace rag
