#include "matisse/deepseek_v3/tokenizer.hpp"

#include <array>
#include <string>
#include <string_view>
#include <vector>

#include <munch/regex/regex.hpp>
#include <munch/regex/set.hpp>
#include <munch/regex/utf8.hpp>

namespace matisse::deepseek_v3
{
namespace
{
using munch::regex::any_of;
using munch::regex::concat;
using munch::regex::kleene;
using munch::regex::optional;
using munch::regex::plus;
using munch::regex::range;
using munch::regex::Regex;
using munch::regex::Set;
using munch::regex::text;
using munch::regex::utf8::Code_point_range;

#include "bracket_ranges.inc"
#include "class_ranges.inc"

/**
 * @brief The symbol of every class, ascending: the white space that is no literal, the line breaks, the space and the
 *        ASCII punctuation and symbols, then the six classes written by stand-ins, everything else, the other
 *        punctuation and symbols, the other letters and marks, and the bracket's unassigned code points, letters and
 *        marks, and punctuation and symbols, then the numbers and the ASCII letters.
 */
constexpr std::string_view symbols{"\t\n !#$%&'(0A"};

/**
 * @brief The class symbols of the white space, `\s`, of the numbers and of the bracket, the gate of `(?!\S)` where a
 *        piece of the first two Splits ends before a number or the bracket.
 */
constexpr std::string_view white_space_number_and_bracket_symbols{"\t\n &'(0"};

/**
 * @brief Every class symbol but those of the letters and marks outside the bracket, `A` and `%`, the gate of a stretch
 *        no alternative matches outside the bracket.
 */
constexpr std::string_view before_no_letter_symbols{"\t\n !#$&'(0"};

/**
 * @brief Every class symbol but that of the bracket's letters and marks, `'`, the gate of a stretch no alternative
 *        matches inside the bracket.
 */
constexpr std::string_view before_no_bracket_letter_symbols{"\t\n !#$%&(0A"};

/**
 * @brief The line feed and the carriage return, `[\r\n]`, which the pattern reads alike, one class.
 */
constexpr std::array<Code_point_range, 2> line_break_points{{
        {.first = U'\n', .last = U'\n'},
        {.first = U'\r', .last = U'\r'},
}};

/**
 * @brief The space, a literal.
 */
constexpr std::array<Code_point_range, 1> space_points{{{.first = U' ', .last = U' '}}};

/**
 * @brief The 32 ASCII punctuation and symbols of the third Split's first bracket,
 *        `[!"#$%&'()*+,\-./:;<=>?@\[\\\]^_`{|}~]`.
 */
constexpr std::array<Code_point_range, 4> ascii_punctuation_points{{
        {.first = U'!', .last = U'/'},
        {.first = U':', .last = U'@'},
        {.first = U'[', .last = U'`'},
        {.first = U'{', .last = U'~'},
}};

/**
 * @brief The ASCII letters, `[A-Za-z]`.
 */
constexpr std::array<Code_point_range, 2> ascii_letter_points{{
        {.first = U'A', .last = U'Z'},
        {.first = U'a', .last = U'z'},
}};

/**
 * @brief The second Split's bracket of kana and ideographs, U+3040 to U+309F, U+30A0 to U+30FF and U+4E00 to U+9FA5.
 */
constexpr std::array<Code_point_range, 2> bracket_points{{
        {.first = 0x3040, .last = 0x30FF},
        {.first = 0x4E00, .last = 0x9FA5},
}};

/**
 * @brief Returns the sets the classes read, in the order a code point is classed by them: the literals, the bracket's
 *        punctuation and symbols and its unassigned code points, which the bracket after them leaves its letters and
 *        marks, then the white space, the letters and marks, the punctuation and symbols, and the numbers.
 * @return The sets.
 */
[[nodiscard]] std::vector<pretok::Code_point_set> sets()
{
    return {
            {.symbol = '\n', .ranges = {line_break_points.begin(), line_break_points.end()}},
            {.symbol = ' ', .ranges = {space_points.begin(), space_points.end()}},
            {.symbol = '!', .ranges = {ascii_punctuation_points.begin(), ascii_punctuation_points.end()}},
            {.symbol = 'A', .ranges = {ascii_letter_points.begin(), ascii_letter_points.end()}},
            {.symbol = '(', .ranges = {bracket_punctuation_ranges.begin(), bracket_punctuation_ranges.end()}},
            {.symbol = '(', .ranges = {bracket_symbol_ranges.begin(), bracket_symbol_ranges.end()}},
            {.symbol = '&', .ranges = {bracket_unassigned_ranges.begin(), bracket_unassigned_ranges.end()}},
            {.symbol = '\'', .ranges = {bracket_points.begin(), bracket_points.end()}},
            {.symbol = '\t', .ranges = {white_space_ranges.begin(), white_space_ranges.end()}},
            {.symbol = '%', .ranges = {letter_ranges.begin(), letter_ranges.end()}},
            {.symbol = '%', .ranges = {mark_ranges.begin(), mark_ranges.end()}},
            {.symbol = '$', .ranges = {punctuation_ranges.begin(), punctuation_ranges.end()}},
            {.symbol = '$', .ranges = {symbol_ranges.begin(), symbol_ranges.end()}},
            {.symbol = '0', .ranges = {number_ranges.begin(), number_ranges.end()}},
    };
}

/**
 * @brief Returns DeepSeek-V3's alphabet: the line breaks, the space, the ASCII punctuation and symbols, the ASCII
 *        letters and the bracket of kana and ideographs are literals, the bracket's code points classed by the Unicode
 *        sets within it, and the rest of the code points are classed by the Unicode sets or are `#`.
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
 * @brief Returns one symbol of the numbers, `\p{N}`: `0`.
 * @return The number.
 */
[[nodiscard]] Regex number()
{
    return any_of(Set{'0'});
}

/**
 * @brief Returns one symbol of the ASCII punctuation and symbols: `!`.
 * @return The symbol.
 */
[[nodiscard]] Regex ascii_punctuation()
{
    return any_of(Set{'!'});
}

/**
 * @brief Returns one symbol of the ASCII letters, `[A-Za-z]`: `A`.
 * @return The letter.
 */
[[nodiscard]] Regex ascii_letter()
{
    return any_of(Set{'A'});
}

/**
 * @brief Returns one symbol of `[^\r\n\p{L}\p{P}\p{S}]` outside the bracket and no number, which may lead a run of
 *        letters and marks: `\t`, the space or `#`.
 * @return The symbol.
 */
[[nodiscard]] Regex lead()
{
    return any_of(Set{'\t', ' ', '#'});
}

/**
 * @brief Returns one symbol of the letters and marks outside the bracket, `[\p{L}\p{M}]`: `A` or `%`.
 * @return The letter or mark.
 */
[[nodiscard]] Regex letter()
{
    return any_of(Set{'A', '%'});
}

/**
 * @brief Returns the space, a literal, as the one class symbol it is.
 * @return The space.
 */
[[nodiscard]] Regex space()
{
    return text(" ");
}

/**
 * @brief Returns one symbol of the punctuation and symbols outside the bracket, `[\p{P}\p{S}]`: `!` or `$`.
 * @return The punctuation or symbol.
 */
[[nodiscard]] Regex punctuation()
{
    return any_of(Set{'!', '$'});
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
 * @brief Returns one symbol of the white space, `\s`: `\t`, `\n` or the space.
 * @return The white space.
 */
[[nodiscard]] Regex white_space()
{
    return any_of(Set{'\t', '\n', ' '});
}

/**
 * @brief Returns one symbol of the bracket's unassigned code points, which may lead a run of its letters and marks:
 *        `&`.
 * @return The symbol.
 */
[[nodiscard]] Regex bracket_unassigned()
{
    return any_of(Set{'&'});
}

/**
 * @brief Returns one symbol of the bracket's letters and marks: `'`.
 * @return The letter or mark.
 */
[[nodiscard]] Regex bracket_letter()
{
    return any_of(Set{'\''});
}

/**
 * @brief Returns one symbol of the bracket's punctuation and symbols: `(`.
 * @return The punctuation or symbol.
 */
[[nodiscard]] Regex bracket_punctuation()
{
    return any_of(Set{'('});
}

/**
 * @brief Returns one symbol of everything else, outside the bracket: `#`.
 * @return The symbol.
 */
[[nodiscard]] Regex other()
{
    return any_of(Set{'#'});
}

/**
 * @brief Returns DeepSeek-V3's pattern alternative by alternative over its classes, each below the step or alternative
 *        of spelling() it describes: the white space is `\t`, `\n` and the space, the letters and marks are `A` and `%`
 *        outside the bracket and `'` inside it, the punctuation and symbols `!` and `$` outside it and `(` inside it,
 *        the numbers `0`, the bracket's unassigned code points `&` and everything else `#`. The run `\s+(?!\S)` passes
 *        only before white space, a number or the bracket, the two runs of code points no alternative matches only
 *        before no letter or mark of their side, and every other alternative is ungated, its gate every symbol.
 * @return The alternatives, in the order of the one pattern.
 */
[[nodiscard]] std::vector<pretok::Alternative> alternatives()
{
    return {
            // `\p{N}{1,3}`, the first Split
            {.language = range(number(), 1, 3), .gate = std::string{symbols}},
            // `[!"#$%&'()*+,\-./:;<=>?@\[\\\]^_`{|}~][A-Za-z]+`
            {.language = concat(ascii_punctuation(), plus(ascii_letter())), .gate = std::string{symbols}},
            // `[^\r\n\p{L}\p{P}\p{S}]?[\p{L}\p{M}]+` outside the bracket, a number never its first code point
            {.language = concat(optional(lead()), plus(letter())), .gate = std::string{symbols}},
            // ` ?[\p{P}\p{S}]+[\r\n]*` outside the bracket
            {.language = concat(optional(space()), plus(punctuation()), kleene(line_break())),
             .gate = std::string{symbols}},
            // `\s*[\r\n]+`
            {.language = concat(kleene(white_space()), plus(line_break())), .gate = std::string{symbols}},
            // `\s+(?!\S)`, where a piece of the first two Splits ends before a number or the bracket too
            {.language = plus(white_space()), .gate = std::string{white_space_number_and_bracket_symbols}},
            // `\s+`
            {.language = plus(white_space()), .gate = std::string{symbols}},
            // `[^\r\n\p{L}\p{P}\p{S}]?[\p{L}\p{M}]+` inside the bracket
            {.language = concat(optional(bracket_unassigned()), plus(bracket_letter())), .gate = std::string{symbols}},
            // ` ?[\p{P}\p{S}]+[\r\n]*` inside the bracket
            {.language = plus(bracket_punctuation()), .gate = std::string{symbols}},
            // A stretch no alternative matches outside the bracket, before no letter or mark
            {.language = plus(other()), .gate = std::string{before_no_letter_symbols}},
            // A stretch no alternative matches inside the bracket, before no letter or mark of it
            {.language = plus(bracket_unassigned()), .gate = std::string{before_no_bracket_letter_symbols}},
    };
}

} // namespace

pretok::Pattern pattern()
{
    return {.alphabet = alphabet(), .alternatives = alternatives()};
}

std::string_view spelling()
{
    // A raw carriage return and line feed in the third regex, as the file holds them, and a line feed between regexes.
    return "\\p{N}{1,3}\n"
           "[\u4E00-\u9FA5\u3040-\u309F\u30A0-\u30FF]+\n"
           R"([!"#$%&'()*+,\-./:;<=>?@\[\\\]^_`{|}~][A-Za-z]+|)"
           "[^\r\n\\p{L}\\p{P}\\p{S}]?[\\p{L}\\p{M}]+| ?[\\p{P}\\p{S}]+[\r\n]*|\\s*[\r\n]+|\\s+(?!\\S)|\\s+";
}

std::vector<load::Special_token> specials()
{
    return {};
}

} // namespace matisse::deepseek_v3
