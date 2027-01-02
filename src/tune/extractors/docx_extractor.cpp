#include "rag/extractor.hpp"

#include <algorithm>
#include <cctype>
#include <cstdint>
#include <optional>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <utility>
#include <vector>

#include <pugixml.hpp>
#include <zip.h>

#include "rag/util.hpp"

namespace rag {

namespace {

std::string_view local_name(std::string_view name) {
    const auto pos = name.find(':');
    return pos == std::string_view::npos ? name : name.substr(pos + 1);
}

bool is_element(const pugi::xml_node &node, std::string_view name) {
    return node.type() == pugi::node_element && local_name(node.name()) == name;
}

std::string attr_value(const pugi::xml_node &node, std::string_view name) {
    for (const auto &attr : node.attributes()) {
        if (local_name(attr.name()) == name) {
            return attr.value();
        }
    }
    return {};
}

pugi::xml_node child_element(const pugi::xml_node &node,
                             std::string_view name) {
    for (const auto &child : node.children()) {
        if (is_element(child, name)) {
            return child;
        }
    }
    return {};
}

pugi::xml_node find_descendant(const pugi::xml_node &node,
                               std::string_view name) {
    for (const auto &child : node.children()) {
        if (child.type() != pugi::node_element) {
            continue;
        }
        if (local_name(child.name()) == name) {
            return child;
        }
        if (auto found = find_descendant(child, name)) {
            return found;
        }
    }
    return {};
}

struct ZipArchiveDeleter {
        void operator()(zip_t *archive) const {
            if (archive != nullptr) {
                zip_discard(archive);
            }
        }
};

using ZipArchive = std::unique_ptr<zip_t, ZipArchiveDeleter>;

struct ZipBudget {
        size_t total = 0;
};

std::optional<std::string> read_zip_entry(zip_t *archive, const char *name,
                                          const DocxOptions &options,
                                          ZipBudget &budget, bool required) {
    const zip_int64_t index = zip_name_locate(archive, name, 0);
    if (index < 0) {
        if (required) {
            throw std::runtime_error(std::string("docx: missing ") + name);
        }
        return std::nullopt;
    }

    zip_stat_t stat;
    zip_stat_init(&stat);
    if (zip_stat_index(archive, static_cast<zip_uint64_t>(index), 0, &stat) !=
        0) {
        throw std::runtime_error(std::string("docx: cannot stat ") + name +
                                 ": " + zip_strerror(archive));
    }
    if ((stat.valid & ZIP_STAT_SIZE) && stat.size > options.max_entry_bytes) {
        throw std::runtime_error(std::string("docx: entry too large: ") + name);
    }
    if ((stat.valid & ZIP_STAT_SIZE) &&
        budget.total + stat.size > options.max_total_uncompressed_bytes) {
        throw std::runtime_error(
            "docx: uncompressed size limit exceeded while reading " +
            std::string(name));
    }

    zip_file_t *file =
        zip_fopen_index(archive, static_cast<zip_uint64_t>(index), 0);
    if (file == nullptr) {
        throw std::runtime_error(std::string("docx: cannot open ") + name +
                                 ": " + zip_strerror(archive));
    }

    std::string content;
    if (stat.valid & ZIP_STAT_SIZE) {
        content.reserve(static_cast<size_t>(stat.size));
    }
    char buffer[16384];
    while (true) {
        const zip_int64_t count = zip_fread(file, buffer, sizeof(buffer));
        if (count < 0) {
            const std::string message = zip_strerror(archive);
            zip_fclose(file);
            throw std::runtime_error(std::string("docx: cannot read ") + name +
                                     ": " + message);
        }
        if (count == 0) {
            break;
        }
        const auto amount = static_cast<size_t>(count);
        if (content.size() + amount > options.max_entry_bytes) {
            zip_fclose(file);
            throw std::runtime_error(std::string("docx: entry too large: ") +
                                     name);
        }
        if (budget.total + amount > options.max_total_uncompressed_bytes) {
            zip_fclose(file);
            throw std::runtime_error(
                "docx: uncompressed size limit exceeded while reading " +
                std::string(name));
        }
        content.append(buffer, amount);
        budget.total += amount;
    }
    zip_fclose(file);
    return content;
}

void load_xml(pugi::xml_document &document, const std::string &bytes,
              const char *description) {
    const pugi::xml_parse_result result =
        document.load_buffer(bytes.data(), bytes.size());
    if (!result) {
        throw std::runtime_error(std::string("docx: invalid ") + description +
                                 ": " + result.description());
    }
}

int parse_heading_number(const std::string &value) {
    const std::string lower = lower_ascii(trim(value));
    if (lower.empty()) {
        return 0;
    }
    size_t pos = 0;
    while (pos < lower.size() &&
           std::isdigit(static_cast<unsigned char>(lower[pos]))) {
        ++pos;
    }
    if (pos == 0 || pos != lower.size()) {
        return 0;
    }
    try {
        const int number = std::stoi(lower);
        return std::clamp(number, 1, 6);
    } catch (const std::exception &) {
        return 0;
    }
}

int heading_level_from_style_name(const std::string &name) {
    const std::string lower = lower_ascii(trim(name));
    if (lower == "title") {
        return 1;
    }
    if (lower == "subtitle") {
        return 2;
    }
    if (starts_with(lower, "heading")) {
        std::string rest = trim(lower.substr(7));
        while (!rest.empty() && (rest.front() == ' ' || rest.front() == '-')) {
            rest.erase(rest.begin());
        }
        return parse_heading_number(rest);
    }
    return 0;
}

int outline_level(const pugi::xml_node &paragraph_properties) {
    const pugi::xml_node outline =
        child_element(paragraph_properties, "outlineLvl");
    if (!outline) {
        return 0;
    }
    const std::string value = trim(attr_value(outline, "val"));
    if (value.empty()) {
        return 0;
    }
    try {
        const int level = std::stoi(value);
        if (level >= 0 && level <= 8) {
            return std::clamp(level + 1, 1, 6);
        }
    } catch (const std::exception &) {
    }
    return 0;
}

std::unordered_map<std::string, int>
parse_heading_styles(const pugi::xml_node &styles) {
    std::unordered_map<std::string, int> levels;
    for (const auto &style : styles.children()) {
        if (!is_element(style, "style")) {
            continue;
        }
        const std::string type = lower_ascii(attr_value(style, "type"));
        if (!type.empty() && type != "paragraph") {
            continue;
        }
        const std::string style_id = attr_value(style, "styleId");
        if (style_id.empty()) {
            continue;
        }
        int level = 0;
        const pugi::xml_node p_pr = child_element(style, "pPr");
        if (p_pr) {
            level = outline_level(p_pr);
        }
        if (level == 0) {
            const pugi::xml_node name = child_element(style, "name");
            if (name) {
                level = heading_level_from_style_name(attr_value(name, "val"));
            }
        }
        if (level == 0) {
            level = heading_level_from_style_name(style_id);
        }
        if (level > 0) {
            levels.emplace(style_id, level);
        }
    }
    return levels;
}

int paragraph_heading_level(
    const pugi::xml_node &paragraph,
    const std::unordered_map<std::string, int> &styles) {
    const pugi::xml_node p_pr = child_element(paragraph, "pPr");
    if (!p_pr) {
        return 0;
    }
    const int outline = outline_level(p_pr);
    if (outline > 0) {
        return outline;
    }
    const pugi::xml_node style = child_element(p_pr, "pStyle");
    if (!style) {
        return 0;
    }
    const std::string style_id = attr_value(style, "val");
    const auto found = styles.find(style_id);
    if (found != styles.end()) {
        return found->second;
    }
    return heading_level_from_style_name(style_id);
}

bool paragraph_is_list_item(const pugi::xml_node &paragraph) {
    const pugi::xml_node p_pr = child_element(paragraph, "pPr");
    return p_pr && child_element(p_pr, "numPr");
}

void collect_inline_text(const pugi::xml_node &node, std::string &out) {
    for (const auto &child : node.children()) {
        if (child.type() != pugi::node_element) {
            continue;
        }
        const std::string_view local = local_name(child.name());
        if (local == "t") {
            out += child.text().get();
        } else if (local == "tab") {
            out += '\t';
        } else if (local == "br" || local == "cr") {
            out += '\n';
        } else if (local == "noBreakHyphen") {
            out += '-';
        } else if (local == "delText" || local == "instrText" ||
                   local == "drawing" || local == "pict" || local == "object" ||
                   local == "footnoteReference" ||
                   local == "endnoteReference" || local == "commentReference" ||
                   local == "p") {
            continue;
        } else {
            collect_inline_text(child, out);
        }
    }
}

std::string paragraph_text(const pugi::xml_node &paragraph) {
    std::string text;
    collect_inline_text(paragraph, text);
    return trim(text);
}

std::string replace_newlines(std::string value) {
    std::string out;
    out.reserve(value.size());
    for (char c : value) {
        out.push_back((c == '\n' || c == '\r') ? ' ' : c);
    }
    return out;
}

std::string collect_cell_text(const pugi::xml_node &cell) {
    std::string out;
    for (const auto &child : cell.children()) {
        if (is_element(child, "p")) {
            const std::string text = paragraph_text(child);
            if (!text.empty()) {
                if (!out.empty()) {
                    out += ' ';
                }
                out += text;
            }
        } else if (is_element(child, "tbl")) {
            continue;
        } else if (is_element(child, "sdt") ||
                   is_element(child, "sdtContent") ||
                   is_element(child, "customXml")) {
            const std::string nested = collect_cell_text(child);
            if (!nested.empty()) {
                if (!out.empty()) {
                    out += ' ';
                }
                out += nested;
            }
        }
    }
    return collapse_ws(replace_newlines(out));
}

std::string escape_markdown_cell(std::string value) {
    std::string out;
    out.reserve(value.size() + 4);
    for (char c : value) {
        if (c == '|') {
            out += "\\|";
        } else if (c == '\n' || c == '\r') {
            out.push_back(' ');
        } else {
            out.push_back(c);
        }
    }
    return out;
}

class DocxMarkdownWriter {
    public:
        DocxMarkdownWriter(const std::unordered_map<std::string, int> &styles,
                           const DocxOptions &options)
            : styles_(styles), options_(options) {}

        void run(const pugi::xml_node &body) { process_container(body, 0); }

        std::string take_text() { return std::move(text_); }
        std::vector<ExtractedBlock> take_blocks() { return std::move(blocks_); }

    private:
        std::string current_anchor() const {
            std::string anchor;
            for (const auto &entry : headings_) {
                if (!anchor.empty()) {
                    anchor += " > ";
                }
                anchor += entry.second;
            }
            return anchor;
        }

        void append_block(const std::string &block, const std::string &kind,
                          int level = 0, const std::string &plain = {}) {
            if (trim(block).empty()) {
                return;
            }
            if (!text_.empty()) {
                text_ += "\n\n";
            }
            text_ += block;
            if (text_.size() > options_.max_text_bytes) {
                throw std::runtime_error(
                    "docx: extracted text exceeds size limit");
            }
            ExtractedBlock item;
            item.kind = kind;
            item.text = plain.empty() ? block : plain;
            item.level = level;
            item.anchor = current_anchor();
            blocks_.push_back(std::move(item));
        }

        void process_container(const pugi::xml_node &container, int depth) {
            if (depth > 128) {
                throw std::runtime_error("docx: XML nesting is too deep");
            }
            for (const auto &child : container.children()) {
                if (child.type() != pugi::node_element) {
                    continue;
                }
                const std::string_view local = local_name(child.name());
                if (local == "p") {
                    emit_paragraph(child);
                } else if (local == "tbl") {
                    emit_table(child);
                } else if (local == "sdt" || local == "sdtContent" ||
                           local == "customXml") {
                    process_container(child, depth + 1);
                }
            }
        }

        void emit_paragraph(const pugi::xml_node &paragraph) {
            const std::string text = paragraph_text(paragraph);
            if (text.empty()) {
                return;
            }
            const int level = paragraph_heading_level(paragraph, styles_);
            if (level > 0) {
                const std::string heading = replace_newlines(text);
                while (!headings_.empty() && headings_.back().first >= level) {
                    headings_.pop_back();
                }
                headings_.emplace_back(level, heading);
                append_block(std::string(static_cast<size_t>(level), '#') +
                                 " " + heading,
                             "heading", level, heading);
                return;
            }
            if (paragraph_is_list_item(paragraph)) {
                append_block("- " + text, "list", 0, text);
                return;
            }
            append_block(text, "paragraph", 0, text);
        }

        void emit_table(const pugi::xml_node &table) {
            std::vector<std::vector<std::string>> rows;
            size_t columns = 0;
            for (const auto &row : table.children()) {
                if (!is_element(row, "tr")) {
                    continue;
                }
                std::vector<std::string> cells;
                for (const auto &cell : row.children()) {
                    if (!is_element(cell, "tc")) {
                        continue;
                    }
                    cells.push_back(
                        escape_markdown_cell(collect_cell_text(cell)));
                }
                if (cells.empty()) {
                    continue;
                }
                columns = std::max(columns, cells.size());
                rows.push_back(std::move(cells));
            }
            if (rows.empty()) {
                return;
            }

            std::string markdown;
            auto append_row = [&](const std::vector<std::string> &cells) {
                markdown += "|";
                for (size_t i = 0; i < columns; ++i) {
                    markdown += " ";
                    if (i < cells.size()) {
                        markdown += cells[i];
                    }
                    markdown += " |";
                }
                markdown += "\n";
            };
            append_row(rows.front());
            markdown += "|";
            for (size_t i = 0; i < columns; ++i) {
                markdown += " --- |";
            }
            markdown += "\n";
            for (size_t i = 1; i < rows.size(); ++i) {
                append_row(rows[i]);
            }
            append_block(trim(markdown), "table");
        }

        const std::unordered_map<std::string, int> &styles_;
        const DocxOptions &options_;
        std::string text_;
        std::vector<ExtractedBlock> blocks_;
        std::vector<std::pair<int, std::string>> headings_;
};

std::string extract_core_title(const pugi::xml_node &root) {
    const pugi::xml_node title = find_descendant(root, "title");
    if (!title) {
        return {};
    }
    return trim(title.text().get());
}

} // namespace

DocxExtractor::DocxExtractor(DocxOptions options) : options_(options) {}

ExtractedDocument DocxExtractor::extract(const SourceFile &file,
                                         std::string_view raw_bytes) {
    (void)file;
    if (raw_bytes.empty()) {
        throw std::runtime_error("docx: empty input");
    }

    zip_error_t error;
    zip_error_init(&error);
    zip_source_t *source = zip_source_buffer_create(
        raw_bytes.data(), static_cast<zip_uint64_t>(raw_bytes.size()), 0,
        &error);
    if (source == nullptr) {
        const std::string message = zip_error_strerror(&error);
        zip_error_fini(&error);
        throw std::runtime_error("docx: " + message);
    }
    zip_t *raw_archive = zip_open_from_source(source, ZIP_RDONLY, &error);
    if (raw_archive == nullptr) {
        const std::string message = zip_error_strerror(&error);
        zip_error_fini(&error);
        zip_source_free(source);
        throw std::runtime_error("docx: cannot open archive: " + message);
    }
    zip_error_fini(&error);
    ZipArchive archive(raw_archive);

    const zip_int64_t entries = zip_get_num_entries(archive.get(), 0);
    if (entries > static_cast<zip_int64_t>(options_.max_entries)) {
        throw std::runtime_error("docx: archive has too many entries");
    }

    ZipBudget budget;
    const std::optional<std::string> document_xml = read_zip_entry(
        archive.get(), "word/document.xml", options_, budget, true);
    const std::optional<std::string> styles_xml = read_zip_entry(
        archive.get(), "word/styles.xml", options_, budget, false);
    const std::optional<std::string> core_xml = read_zip_entry(
        archive.get(), "docProps/core.xml", options_, budget, false);

    pugi::xml_document document;
    load_xml(document, *document_xml, "word/document.xml");
    const pugi::xml_node doc_root = document.document_element();
    if (!doc_root || local_name(doc_root.name()) != "document") {
        throw std::runtime_error(
            "docx: word/document.xml has no document root");
    }
    const pugi::xml_node body = child_element(doc_root, "body");
    if (!body) {
        throw std::runtime_error("docx: word/document.xml has no body");
    }

    std::unordered_map<std::string, int> styles;
    if (styles_xml) {
        pugi::xml_document styles_document;
        load_xml(styles_document, *styles_xml, "word/styles.xml");
        if (styles_document.document_element()) {
            styles = parse_heading_styles(styles_document.document_element());
        }
    }

    DocxMarkdownWriter writer(styles, options_);
    writer.run(body);

    ExtractedDocument result;
    result.text = writer.take_text();
    result.blocks = writer.take_blocks();
    result.extractor = "docx";
    if (core_xml) {
        pugi::xml_document core_document;
        load_xml(core_document, *core_xml, "docProps/core.xml");
        if (core_document.document_element()) {
            result.title = extract_core_title(core_document.document_element());
        }
    }
    return result;
}

} // namespace rag
