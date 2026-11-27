#include <algorithm>
#include <cstdlib>
#include <exception>
#include <format>
#include <fstream>
#include <iostream>
#include <iterator>
#include <optional>
#include <sstream>
#include <stdexcept>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#include "matisse/load/definition.hpp"
#include "matisse/lookup/tokenizers.hpp"
#include "matisse/tools/validate/command_line.hpp"
#include "matisse/tools/validate/merges.hpp"
#include "matisse/validate/report.hpp"
#include "matisse/validate/supply.hpp"

using matisse::tools::validate::Options;
using matisse::tools::validate::parse_options;
using matisse::tools::validate::run_merges;

namespace
{
/**
 * @brief The indent the report's own lines take where they sit in the JSON document.
 */
constexpr std::string_view report_indent{"  "};

/**
 * @brief The exit status on a command-line error, or on a file or an input the command cannot read.
 */
constexpr int exit_command_error{2};

/**
 * @brief What every diagnostic the command writes to the standard error opens with.
 */
constexpr std::string_view diagnostic_prefix{"matisse-validate: "};

/**
 * @brief The usage text: the command line the validator takes, what each option does, and what each exit status means.
 */
constexpr std::string_view usage_text{R"(usage: matisse-validate [options] FILE

Reads a tokenizer definition, a Hugging Face tokenizer.json or a tiktoken rank file, and reports which windows of its
pre-tokenizer's classes certify a cut, at which origin and with which right context, under the factorization and the
policy certificate. A tokenizer.json whose pre-tokenizer is a ByteLevel without its regex splits nothing, and the
windows of its merge table are decided instead, on candidates drawn from --input.

  --tiktoken PATTERN    read FILE as a tiktoken rank file whose pre-tokenizer is PATTERN, gpt2, cl100k, o200k,
                        llama3, tekken, qwen2, starcoder, deepseek_v3 or deepseek_coder, since the file names none;
                        without it FILE is a tokenizer.json, read under the tokenizer whose pattern its pre-tokenizer
                        runs
  --windows N           the widest window decided, 2 to 5, 5 unless given; not read for a merge table
  --input FILE          measure each inventory's certified-anchor supply on this file: the anchors, per kibibyte, the
                        gaps between them, the share of the pre-token boundaries they reach and the longest piece; for
                        a merge table without a pre-tokenizer, draw the candidate windows from it, every byte it holds
                        and its most frequent pairs and triples
  --candidates N        for a merge table, how many of the input's most frequent pairs and of its most frequent
                        triples are drawn, 1000 unless given
  --json                one JSON document instead of text

Exit status is 0 when the definition was read and reported, 1 when it was refused, and 2 on a command-line error or on
a file or an input the command cannot read.
)"};

/**
 * @brief A definition read, with the tokenizer whose pattern it is read under.
 */
struct Read
{
    /**
     * @brief The tokenizer, std::nullopt for a tokenizer.json whose pre-tokenizer splits nothing.
     */
    std::optional<matisse::lookup::Tokenizer> tokenizer{};

    /**
     * @brief The definition.
     */
    matisse::load::Definition definition{};
};

/**
 * @brief The certified-anchor supply of both inventories of a report on the input.
 */
struct Measured
{
    /**
     * @brief The factorization inventory's supply.
     */
    matisse::validate::Supply factorization{};

    /**
     * @brief The policy inventory's supply.
     */
    matisse::validate::Supply policy{};
};

/**
 * @brief Returns the whole of a file.
 * @param path The file's path.
 * @return Its text.
 * @throws std::runtime_error If it cannot be opened.
 */
[[nodiscard]] std::string contents(const std::string& path)
{
    std::ifstream stream{path, std::ios::binary};

    if (!stream)
    {
        throw std::runtime_error{std::format("cannot read {}", path)};
    }

    return {std::istreambuf_iterator<char>{stream}, std::istreambuf_iterator<char>{}};
}

/**
 * @brief Reads the definition: a rank file under the tokenizer `--tiktoken` names, or a tokenizer.json under the
 *        tokenizer whose pattern its pre-tokenizer runs, found by the spelling the file carries among the spellings the
 *        tokenizer lists, or under none when its pre-tokenizer splits nothing.
 * @param options The command line.
 * @return The definition and its tokenizer.
 * @throws std::invalid_argument If the loader refuses the file, or no tokenizer matisse describes lists the spelling of
 *         the pattern a tokenizer.json's pre-tokenizer runs.
 * @throws std::runtime_error If the file cannot be read.
 */
[[nodiscard]] Read read_definition(const Options& options)
{
    if (!options.tiktoken.empty())
    {
        // The name was checked against the lookup when the command line was read.
        auto tokenizer{*matisse::lookup::tokenizer(options.tiktoken)};

        auto definition{matisse::load::read_tiktoken(options.file, tokenizer.specials)};

        return {.tokenizer = std::move(tokenizer), .definition = std::move(definition)};
    }

    const auto spelling{matisse::load::tokenizer_json_spelling(options.file)};

    if (spelling.empty())
    {
        auto definition{matisse::load::read_tokenizer_json(options.file, spelling)};

        return {.tokenizer = std::nullopt, .definition = std::move(definition)};
    }

    auto described{matisse::lookup::tokenizers()};

    const auto reads{[&spelling](const matisse::lookup::Tokenizer& tokenizer) {
        return std::ranges::contains(tokenizer.spellings, spelling);
    }};

    const auto found{std::ranges::find_if(described, reads)};

    if (found == described.end())
    {
        throw std::invalid_argument{std::format(
                R"(the pre-tokenizer of {} runs the pattern "{}", and no tokenizer matisse describes has that pattern)",
                options.file, spelling)};
    }

    auto definition{matisse::load::read_tokenizer_json(options.file, spelling)};

    return {.tokenizer = std::move(*found), .definition = std::move(definition)};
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
 * @brief Measures the certified-anchor supply of both inventories of a report on the input.
 * @param report The report.
 * @param input The input's text.
 * @param path The input's path, as given.
 * @return The supply of each inventory.
 * @throws std::runtime_error If the input is not well-formed UTF-8, the message naming the input and the byte offset.
 */
[[nodiscard]] Measured measured(
        const matisse::validate::Report& report, const std::string_view input, const std::string_view path)
{
    using matisse::validate::Inventory;

    try
    {
        auto factorization{matisse::validate::supply(report, Inventory::factorization, input)};

        auto policy{matisse::validate::supply(report, Inventory::policy, input)};

        return Measured{.factorization = std::move(factorization), .policy = std::move(policy)};
    }
    catch (const std::invalid_argument& error)
    {
        throw std::runtime_error{std::format("cannot read {}: {}", path, error.what())};
    }
}

/**
 * @brief Writes a report as the JSON document: the file's path, the tokenizer it was read as, its token counts, the
 *        report, and the supply when an input was measured.
 * @param out The stream.
 * @param options The command line.
 * @param read The definition read and its tokenizer.
 * @param report The report.
 * @param supplies The supply of each inventory on the input, none when none was given.
 */
void write_json(
        std::ostream& out, const Options& options, const Read& read, const matisse::validate::Report& report,
        const std::optional<Measured>& supplies)
{
    using matisse::validate::json_string;

    const auto& [tokenizer, definition]{read};

    out << std::format(
            "{{\n  \"path\": {},\n  \"tokenizer\": {},\n  \"refused\": null,\n  \"tokens\": {},\n"
            "  \"special_tokens\": {},\n",
            json_string(options.file), json_string(tokenizer->name), definition.spellings.size(),
            definition.specials.size());

    const auto document{indented(matisse::validate::json(report))};

    out << R"(  "report": )" << document;

    if (supplies)
    {
        const auto& [factorization, policy]{*supplies};

        out << ",\n" << R"(  "supply": )" << matisse::validate::supply_json(factorization, policy, options.input);
    }

    out << "\n}\n";
}

/**
 * @brief Writes a report as text: the file's heading, the tokenizer it was read as with its token counts, the report,
 *        and the supply section when an input was measured.
 * @param out The stream.
 * @param options The command line.
 * @param read The definition read and its tokenizer.
 * @param report The report.
 * @param supplies The supply of each inventory on the input, none when none was given.
 */
void write_text(
        std::ostream& out, const Options& options, const Read& read, const matisse::validate::Report& report,
        const std::optional<Measured>& supplies)
{
    using matisse::validate::plural;

    const auto& [tokenizer, definition]{read};

    const auto tokens{definition.spellings.size()};

    const auto specials{definition.specials.size()};

    out << std::format(
            "== {}\n-- tokenizer {}: {} token{}, {} special token{}\n", options.file, tokenizer->name, tokens,
            plural(tokens), specials, plural(specials));

    out << matisse::validate::render(report);

    if (supplies)
    {
        const auto& [factorization, policy]{*supplies};

        out << matisse::validate::supply_section(factorization, policy, options.input);
    }
}

/**
 * @brief Reads the definition, decides its pattern's report, measures the supply on the input when one was given, and
 *        writes what was found; a merge table without a pre-tokenizer has its windows decided instead.
 * @param options The command line.
 * @param out The stream.
 * @return Whether the definition was read, false when it was refused.
 * @throws std::invalid_argument If a merge table without a pre-tokenizer is read and no input was given.
 * @throws std::runtime_error If the file or the input cannot be read.
 */
[[nodiscard]] bool run(const Options& options, std::ostream& out)
{
    // An empty input is measured like any other: it holds no anchor, which the supply says.
    std::optional<std::string> input{};

    if (!options.input.empty())
    {
        input = contents(options.input);
    }

    std::optional<Read> read{};

    try
    {
        read = read_definition(options);
    }
    catch (const std::invalid_argument& error)
    {
        write_refused(out, options, error.what());

        return false;
    }

    if (!read->tokenizer)
    {
        return run_merges(options, read->definition, input, out);
    }

    const auto report{matisse::validate::validate(read->tokenizer->pattern, options.width)};

    std::optional<Measured> supplies{};

    if (input)
    {
        supplies = measured(report, *input, options.input);
    }

    if (options.json)
    {
        write_json(out, options, *read, report, supplies);
    }
    else
    {
        write_text(out, options, *read, report, supplies);
    }

    return true;
}

} // namespace

/**
 * @brief Runs the validator: reads the definition, decides its report and writes it to the standard output whole, the
 *        refusal in its place when the loader refuses the definition, or a diagnostic to the standard error.
 * @param argc The argument count.
 * @param argv The arguments: the options and the definition's file, as the usage text gives them.
 * @return EXIT_SUCCESS when the definition was read and reported, EXIT_FAILURE when it was refused, and 2 on a
 *         command-line error or on a file or an input the command cannot read.
 */
int main(const int argc, char** argv)
{
    const std::vector<std::string_view> arguments{argv + 1, argv + argc};

    try
    {
        const auto options{parse_options(arguments)};

        // Written whole once the report is decided, so that an error leaves no part of a document behind.
        std::ostringstream out{};

        const auto read{run(options, out)};

        std::cout << out.str();

        return read ? EXIT_SUCCESS : EXIT_FAILURE;
    }
    catch (const std::invalid_argument& error)
    {
        std::cerr << std::format("{}{}\n\n{}", diagnostic_prefix, error.what(), usage_text);

        return exit_command_error;
    }
    catch (const std::exception& error)
    {
        std::cerr << std::format("{}{}\n", diagnostic_prefix, error.what());

        return exit_command_error;
    }
}
