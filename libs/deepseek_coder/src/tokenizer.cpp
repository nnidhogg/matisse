#include "matisse/deepseek_coder/tokenizer.hpp"

#include <array>
#include <string>
#include <string_view>
#include <vector>

#include <munch/regex/regex.hpp>
#include <munch/regex/set.hpp>
#include <munch/regex/utf8.hpp>

namespace matisse::deepseek_coder
{
namespace
{
using munch::regex::any_of;
using munch::regex::concat;
using munch::regex::kleene;
using munch::regex::optional;
using munch::regex::plus;
using munch::regex::Regex;
using munch::regex::Set;
using munch::regex::utf8::Code_point_range;

#include "bracket_ranges.inc"
#include "class_ranges.inc"
#include "numeric_ranges.inc"

/**
 * @brief The symbol of every class, ascending: the white space outside the bracket that is no literal, the line breaks
 *        and the punctuation outside the bracket, then the five classes written by stand-ins, everything else and the
 *        bracket's letters, everything else, punctuation and white space, then the code points `char::is_numeric` holds
 *        and the letters outside the bracket.
 */
constexpr std::string_view symbols{"\t\n!#$%&'0A"};

/**
 * @brief Every class symbol but the white space and everything else outside the bracket, `\t` and `#`, the gate of a
 *        run of them that ends in everything else.
 */
constexpr std::string_view after_run_symbols{"\n!$%&'0A"};

/**
 * @brief Every class symbol but the white space and everything else outside the bracket and the letters and
 *        punctuation, the gate of a run outside the bracket that ends in white space.
 */
constexpr std::string_view after_white_space_run_symbols{"\n%'0"};

/**
 * @brief The white space outside the bracket, `\t`, the gate of a run before its last white space.
 */
constexpr std::string_view white_space_symbols{"\t"};

/**
 * @brief Every class symbol but the bracket's white space and everything else, `'` and `%`, the gate of a run of them
 *        that ends in everything else.
 */
constexpr std::string_view after_bracket_run_symbols{"\t\n!#$&0A"};

/**
 * @brief Every class symbol but the bracket's white space and everything else and the letters and punctuation, the gate
 *        of a run inside the bracket that ends in white space.
 */
constexpr std::string_view after_bracket_white_space_run_symbols{"\t\n#0"};

/**
 * @brief The bracket's white space, `'`, the gate of a run before its last white space.
 */
constexpr std::string_view bracket_white_space_symbols{"'"};

/**
 * @brief The line feed and the carriage return, `[\r\n]`, which the pattern reads alike, one class.
 */
constexpr std::array<Code_point_range, 2> line_break_points{{
        {.first = U'\n', .last = U'\n'},
        {.first = U'\r', .last = U'\r'},
}};

/**
 * @brief The fourth Split's bracket, U+0800 to U+4E00, U+4E00 to U+9FA5 and U+AC00 to U+D7FF.
 */
constexpr std::array<Code_point_range, 2> bracket_points{{
        {.first = 0x0800, .last = 0x9FA5},
        {.first = 0xAC00, .last = 0xD7FF},
}};

/**
 * @brief Returns the sets the classes read, in the order a code point is classed by them: the line breaks, the code
 *        points `char::is_numeric` holds, the bracket's white space, letters and punctuation, which the bracket after
 *        them leaves everything else it holds, then the white space, the letters and the punctuation.
 * @return The sets.
 */
[[nodiscard]] std::vector<pretok::Code_point_set> sets()
{
    return {
            {.symbol = '\n', .ranges = {line_break_points.begin(), line_break_points.end()}},
            {.symbol = '0', .ranges = {numeric_ranges.begin(), numeric_ranges.end()}},
            {.symbol = '\'', .ranges = {bracket_white_space_ranges.begin(), bracket_white_space_ranges.end()}},
            {.symbol = '$', .ranges = {bracket_letter_ranges.begin(), bracket_letter_ranges.end()}},
            {.symbol = '&', .ranges = {bracket_punctuation_ranges.begin(), bracket_punctuation_ranges.end()}},
            {.symbol = '%', .ranges = {bracket_points.begin(), bracket_points.end()}},
            {.symbol = '\t', .ranges = {white_space_ranges.begin(), white_space_ranges.end()}},
            {.symbol = 'A', .ranges = {letter_ranges.begin(), letter_ranges.end()}},
            {.symbol = '!', .ranges = {punctuation_ranges.begin(), punctuation_ranges.end()}},
    };
}

/**
 * @brief Returns DeepSeek Coder's alphabet: the line breaks and the bracket are literals, the bracket's code points
 *        classed by the Unicode sets within it, and the rest of the code points are classed by `char::is_numeric` and
 *        the Unicode sets or are `#`.
 * @return The alphabet.
 */
[[nodiscard]] pretok::Alphabet alphabet()
{
    return {.symbols = std::string{symbols},
            .sets = sets(),
            .other = '#',
            .unicode_version = std::string{class_unicode_version}};
}

/**
 * @brief Returns one symbol of `[\r\n]`: `\n`.
 * @return The line break.
 */
[[nodiscard]] Regex line_break()
{
    return any_of(Set{'\n'});
}

/**
 * @brief Returns one symbol of the code points the Digits isolates: `0`.
 * @return The number.
 */
[[nodiscard]] Regex number()
{
    return any_of(Set{'0'});
}

/**
 * @brief Returns one symbol of the white space outside the bracket, `\s`, but the line breaks: `\t`.
 * @return The white space.
 */
[[nodiscard]] Regex white_space()
{
    return any_of(Set{'\t'});
}

/**
 * @brief Returns one symbol of the letters outside the bracket, `\p{L}`: `A`.
 * @return The letter.
 */
[[nodiscard]] Regex letter()
{
    return any_of(Set{'A'});
}

/**
 * @brief Returns one symbol of the punctuation outside the bracket, `\p{P}`: `!`.
 * @return The punctuation.
 */
[[nodiscard]] Regex punctuation()
{
    return any_of(Set{'!'});
}

/**
 * @brief Returns one symbol of the white space or everything else outside the bracket: `\t` or `#`.
 * @return The symbol.
 */
[[nodiscard]] Regex white_space_or_other()
{
    return any_of(Set{'\t', '#'});
}

/**
 * @brief Returns one symbol of everything else outside the bracket: `#`.
 * @return The symbol.
 */
[[nodiscard]] Regex other()
{
    return any_of(Set{'#'});
}

/**
 * @brief Returns one symbol of the bracket's white space: `'`.
 * @return The white space.
 */
[[nodiscard]] Regex bracket_white_space()
{
    return any_of(Set{'\''});
}

/**
 * @brief Returns one symbol of the bracket's letters: `$`.
 * @return The letter.
 */
[[nodiscard]] Regex bracket_letter()
{
    return any_of(Set{'$'});
}

/**
 * @brief Returns one symbol of the bracket's punctuation: `&`.
 * @return The punctuation.
 */
[[nodiscard]] Regex bracket_punctuation()
{
    return any_of(Set{'&'});
}

/**
 * @brief Returns one symbol of the bracket's white space or everything else it holds: `'` or `%`.
 * @return The symbol.
 */
[[nodiscard]] Regex bracket_white_space_or_other()
{
    return any_of(Set{'\'', '%'});
}

/**
 * @brief Returns one symbol of everything else the bracket holds: `%`.
 * @return The symbol.
 */
[[nodiscard]] Regex bracket_other()
{
    return any_of(Set{'%'});
}

/**
 * @brief Returns DeepSeek Coder's pattern alternative by alternative over its classes, each below the step or
 *        alternative of spelling() it describes: the line breaks are `\n` and the numbers `0`, and outside the bracket
 *        and inside it the white space is `\t` and `'`, the letters `A` and `$`, the punctuation `!` and `&` and
 *        everything else `#` and `%`. A whole run of white space and everything else passes only before no symbol of
 *        the run, and only before no letter or punctuation where it ends in white space, a run less its last white
 *        space only before that white space, and every other alternative is ungated, its gate every symbol.
 * @return The alternatives, in the order of the one pattern.
 */
[[nodiscard]] std::vector<pretok::Alternative> alternatives()
{
    return {
            // `[\r\n]`, the first Split
            {.language = line_break(), .gate = std::string{symbols}},
            // The Digits
            {.language = number(), .gate = std::string{symbols}},
            // `\s?\p{L}+` outside the bracket
            {.language = concat(optional(white_space()), plus(letter())), .gate = std::string{symbols}},
            // `\s?\p{P}+` outside the bracket
            {.language = concat(optional(white_space()), plus(punctuation())), .gate = std::string{symbols}},
            // A whole run of white space and everything else outside the bracket that ends in everything else
            {.language = concat(kleene(white_space_or_other()), other()), .gate = std::string{after_run_symbols}},
            // A whole run outside the bracket whose last white space no letter or punctuation takes
            {.language = concat(kleene(white_space_or_other()), white_space()),
             .gate = std::string{after_white_space_run_symbols}},
            // A run outside the bracket less its last white space, which a letter or punctuation takes
            {.language = plus(white_space_or_other()), .gate = std::string{white_space_symbols}},
            // That white space, when the letter or punctuation is inside the bracket
            {.language = white_space(), .gate = std::string{symbols}},
            // `\s?\p{L}+` inside the bracket
            {.language = concat(optional(bracket_white_space()), plus(bracket_letter())), .gate = std::string{symbols}},
            // `\s?\p{P}+` inside the bracket
            {.language = concat(optional(bracket_white_space()), plus(bracket_punctuation())),
             .gate = std::string{symbols}},
            // A whole run of white space and everything else inside the bracket that ends in everything else
            {.language = concat(kleene(bracket_white_space_or_other()), bracket_other()),
             .gate = std::string{after_bracket_run_symbols}},
            // A whole run inside the bracket whose last white space no letter or punctuation takes
            {.language = concat(kleene(bracket_white_space_or_other()), bracket_white_space()),
             .gate = std::string{after_bracket_white_space_run_symbols}},
            // A run inside the bracket less its last white space, which a letter or punctuation takes
            {.language = plus(bracket_white_space_or_other()), .gate = std::string{bracket_white_space_symbols}},
            // That white space, when the letter or punctuation is outside the bracket
            {.language = bracket_white_space(), .gate = std::string{symbols}},
    };
}

} // namespace

pretok::Pattern pattern()
{
    return {.alphabet = alphabet(), .alternatives = alternatives()};
}

std::string_view spelling()
{
    // A raw carriage return and line feed in the first regex, as the file holds them, and a line feed between steps.
    return "[\r\n]\n"
           R"(\s?\p{L}+)"
           "\n"
           R"(\s?\p{P}+)"
           "\n"
           "[\u4E00-\u9FA5\u0800-\u4E00\uAC00-\uD7FF]+\n"
           "a Digits of single digits";
}

std::vector<load::Special_token> specials()
{
    return {};
}

} // namespace matisse::deepseek_coder
