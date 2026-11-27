#include "matisse/tools/validate/merges.hpp"

#include <algorithm>
#include <cstddef>
#include <format>
#include <optional>
#include <ostream>
#include <ranges>
#include <span>
#include <stdexcept>
#include <string>
#include <string_view>
#include <unordered_map>
#include <utility>
#include <vector>

#include "matisse/load/definition.hpp"
#include "matisse/validate/merges.hpp"
#include "matisse/validate/report.hpp"

namespace matisse::tools::validate
{
namespace
{
/**
 * @brief The values a byte takes, every candidate of width one.
 */
constexpr std::size_t byte_values{256};

/**
 * @brief The indent the report's own lines take where they sit in the JSON document.
 */
constexpr std::string_view report_indent{"  "};

/**
 * @brief The candidate windows drawn from an input for a merge table without a pre-tokenizer.
 */
struct Drawn
{
    /**
     * @brief The windows: every byte the input holds, then its most frequent pairs, then its most frequent triples,
     *        each width the most frequent first.
     */
    std::vector<std::string> windows{};

    /**
     * @brief How many bytes are drawn.
     */
    std::size_t bytes{};

    /**
     * @brief How many pairs are drawn.
     */
    std::size_t pairs{};

    /**
     * @brief How many triples are drawn.
     */
    std::size_t triples{};
};

/**
 * @brief Returns an input's windows of one width that occur most often, the most frequent first and a tie in the order
 *        of the bytes, so that every run draws the same.
 * @param input The input.
 * @param width The windows' width.
 * @param count How many are drawn at most.
 * @return The windows.
 */
[[nodiscard]] std::vector<std::string> most_frequent(
        const std::string_view input, const std::size_t width, const std::size_t count)
{
    std::unordered_map<std::string_view, std::size_t> occurrences{};

    for (std::size_t at{0}; at + width <= input.size(); ++at)
    {
        ++occurrences[input.substr(at, width)];
    }

    std::vector<std::pair<std::string_view, std::size_t>> ranked{occurrences.begin(), occurrences.end()};

    const auto more_frequent{[]<typename Entry>(const Entry& left, const Entry& right) {
        const auto& [left_window, left_count]{left};

        const auto& [right_window, right_count]{right};

        return left_count != right_count ? left_count > right_count : left_window < right_window;
    }};

    std::ranges::sort(ranked, more_frequent);

    std::vector<std::string> windows{};

    for (const auto& [window, occurrence_count] : ranked | std::views::take(count))
    {
        windows.emplace_back(window);
    }

    return windows;
}

/**
 * @brief Draws the candidate windows of a merge table without a pre-tokenizer from an input: every byte it holds and
 *        its most frequent pairs and triples.
 * @param input The input.
 * @param count How many pairs and how many triples are drawn at most.
 * @return The windows and how many of each width.
 */
[[nodiscard]] Drawn drawn_candidates(const std::string_view input, const std::size_t count)
{
    const auto bytes{most_frequent(input, 1, byte_values)};

    const auto pairs{most_frequent(input, 2, count)};

    const auto triples{most_frequent(input, 3, count)};

    std::vector<std::string> windows{bytes};

    windows.insert(windows.end(), pairs.begin(), pairs.end());

    windows.insert(windows.end(), triples.begin(), triples.end());

    return {.windows = std::move(windows), .bytes = bytes.size(), .pairs = pairs.size(), .triples = triples.size()};
}

/**
 * @brief Writes a refused definition: its file's heading and the refusal as text, or the JSON document with the refusal
 *        and no report, its tokenizer the one `--tiktoken` names and null for a tokenizer.json.
 * @param out The stream.
 * @param options The command line.
 * @param refused Why the definition was refused.
 */
void write_refused(std::ostream& out, const Options& options, const std::string_view refused)
{
    using matisse::validate::json_string;

    if (!options.json)
    {
        out << std::format("== {}\nrefused: {}\n", options.file, refused);

        return;
    }

    const auto tokenizer{options.tiktoken.empty() ? std::string{"null"} : json_string(options.tiktoken)};

    out << std::format(
            "{{\n  \"path\": {},\n  \"tokenizer\": {},\n  \"refused\": {},\n  \"tokens\": null,\n"
            "  \"special_tokens\": null,\n  \"report\": null\n}}\n",
            json_string(options.file), tokenizer, json_string(refused));
}

/**
 * @brief Returns a JSON object of several lines indented to where it sits as a member of the document, every line but
 *        the first taking the indent.
 * @param object The object.
 * @return The object, indented.
 */
[[nodiscard]] std::string indented(std::string object)
{
    // Each search resumes past the indent just inserted.
    for (auto at{object.find('\n')}; at != std::string::npos; at = object.find('\n', at + 1 + report_indent.size()))
    {
        object.insert(at + 1, report_indent);
    }

    return object;
}

/**
 * @brief Writes the windows decided of a merge table as the JSON document: the file's path, a null tokenizer, its token
 *        counts, a null report, the candidates drawn and the windows decided.
 * @param out The stream.
 * @param options The command line.
 * @param definition The definition read.
 * @param drawn The candidates drawn.
 * @param windows The windows decided.
 */
void write_merges_json(
        std::ostream& out, const Options& options, const matisse::load::Definition& definition, const Drawn& drawn,
        const std::span<const matisse::validate::Merge_window> windows)
{
    using matisse::validate::json_string;

    const auto& [candidates, bytes, pairs, triples]{drawn};

    out << std::format(
            "{{\n  \"path\": {},\n  \"tokenizer\": null,\n  \"refused\": null,\n  \"tokens\": {},\n"
            "  \"special_tokens\": {},\n  \"report\": null,\n",
            json_string(options.file), definition.spellings.size(), definition.specials.size());

    out << std::format(
            "  \"candidates\": {{\"input\": {}, \"bytes\": {}, \"pairs\": {}, \"triples\": {}}},\n",
            json_string(options.input), bytes, pairs, triples);

    const auto document{indented(matisse::validate::merges_json(windows))};

    out << R"(  "merges": )" << document << "\n}\n";
}

/**
 * @brief Writes the windows decided of a merge table as text: the file's heading, the table's token counts, the
 *        candidates drawn, and the windows decided.
 * @param out The stream.
 * @param options The command line.
 * @param definition The definition read.
 * @param drawn The candidates drawn.
 * @param windows The windows decided.
 */
void write_merges_text(
        std::ostream& out, const Options& options, const matisse::load::Definition& definition, const Drawn& drawn,
        const std::span<const matisse::validate::Merge_window> windows)
{
    using matisse::validate::plural;

    const auto& [candidates, bytes, pairs, triples]{drawn};

    const auto tokens{definition.spellings.size()};

    const auto specials{definition.specials.size()};

    out << std::format(
            "== {}\n-- merge table without a pre-tokenizer: {} token{}, {} special token{}\n", options.file, tokens,
            plural(tokens), specials, plural(specials));

    out << std::format(
            "-- candidates from {}: {} byte{}, {} pair{} and {} triple{}\n", options.input, bytes, plural(bytes), pairs,
            plural(pairs), triples, plural(triples));

    out << matisse::validate::render_merges(windows);
}

} // namespace

bool run_merges(
        const Options& options, const matisse::load::Definition& definition, const std::optional<std::string>& input,
        std::ostream& out)
{
    if (!input)
    {
        throw std::invalid_argument{std::format(
                "the merge table of {} has no pre-tokenizer, and its candidate windows are drawn from --input, "
                "which is not given",
                options.file)};
    }

    const auto drawn{drawn_candidates(*input, options.candidates)};

    std::vector<matisse::validate::Merge_window> windows{};

    try
    {
        windows = matisse::validate::validate_merges(definition, drawn.windows);
    }
    catch (const std::invalid_argument& error)
    {
        write_refused(out, options, error.what());

        return false;
    }

    if (options.json)
    {
        write_merges_json(out, options, definition, drawn, windows);
    }
    else
    {
        write_merges_text(out, options, definition, drawn, windows);
    }

    return true;
}

} // namespace matisse::tools::validate
