#ifndef MATISSE_TOOLS_VALIDATE_INCLUDE_MATISSE_TOOLS_VALIDATE_COMMAND_LINE_HPP
#define MATISSE_TOOLS_VALIDATE_INCLUDE_MATISSE_TOOLS_VALIDATE_COMMAND_LINE_HPP

#include <cstddef>
#include <span>
#include <string>
#include <string_view>

#include "matisse/validate/report.hpp"

/**
 * @file
 * @brief The command line as matisse-validate reads it: what it asked for, Options, read by parse_options(), and how
 *        many candidates a merge table draws unless `--candidates` gives another count, default_candidates.
 */
namespace matisse::tools::validate
{
/**
 * @brief How many of an input's most frequent pairs and of its most frequent triples are drawn as candidates for a
 *        merge table without a pre-tokenizer unless `--candidates` gives another count.
 *
 * Under GPT-2's table it draws 2,177 candidates from twitter.json, which the command decides in 0.7 s, where all 19,434
 * of the input's windows of one to three bytes take 7.4 s.
 */
inline constexpr std::size_t default_candidates{1000};

/**
 * @brief What the command line asked for.
 */
struct Options
{
    /**
     * @brief The definition's file.
     */
    std::string file{};

    /**
     * @brief The name of the pattern a tiktoken rank file is read under, empty for a tokenizer.json, which names its
     *        own.
     */
    std::string tiktoken{};

    /**
     * @brief The widest window decided.
     */
    std::size_t width{matisse::validate::default_width};

    /**
     * @brief The path of the input the certified-anchor supply is measured on, or the candidate windows of a merge
     *        table without a pre-tokenizer are drawn from, none when empty.
     */
    std::string input{};

    /**
     * @brief How many of the input's most frequent pairs and of its most frequent triples are drawn as candidates.
     */
    std::size_t candidates{default_candidates};

    /**
     * @brief Whether the output is JSON rather than text.
     */
    bool json{false};
};

/**
 * @brief Reads the command line.
 * @param arguments The arguments after the program's name.
 * @return The options.
 * @throws std::invalid_argument If an option is unknown or lacks its value, or no file or a second one is named.
 */
[[nodiscard]] Options parse_options(std::span<const std::string_view> arguments);

} // namespace matisse::tools::validate

#endif // MATISSE_TOOLS_VALIDATE_INCLUDE_MATISSE_TOOLS_VALIDATE_COMMAND_LINE_HPP
