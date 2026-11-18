#include "matisse/tekken/tokenizer.hpp"

#include <array>
#include <string>
#include <string_view>
#include <vector>

#include <munch/regex/regex.hpp>
#include <munch/regex/set.hpp>
#include <munch/regex/utf8.hpp>

namespace matisse::tekken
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
using munch::regex::text;
using munch::regex::utf8::Code_point_range;

#include "class_ranges.inc"

/**
 * @brief The symbol of every class, ascending: the white space that is no literal, the line feed, the carriage return,
 *        the space, everything else, then the four classes with no ASCII member, each written by a byte of everything
 *        else, the other letters, the title case letters, the modifier letters and the marks, then the slash, the
 *        numbers, the upper case letters and the lower case letters.
 */
constexpr std::string_view symbols{"\t\n\r !#$%&/0Aa"};

/**
 * @brief The class symbols of the white space, `\s`, the gate of `(?!\S)`.
 */
constexpr std::string_view white_space_symbols{"\t\n\r "};

/**
 * @brief The line feed, a literal.
 */
constexpr std::array<Code_point_range, 1> line_feed_points{{{.first = U'\n', .last = U'\n'}}};

/**
 * @brief The carriage return, a literal.
 */
constexpr std::array<Code_point_range, 1> carriage_return_points{{{.first = U'\r', .last = U'\r'}}};

/**
 * @brief The space, a literal.
 */
constexpr std::array<Code_point_range, 1> space_points{{{.first = U' ', .last = U' '}}};

/**
 * @brief The slash, a literal.
 */
constexpr std::array<Code_point_range, 1> slash_points{{{.first = U'/', .last = U'/'}}};

/**
 * @brief Returns the sets the classes read, in the order a code point is classed by them: the literals, the white
 *        space, the letters by their general category, the marks and the numbers.
 * @return The sets.
 */
[[nodiscard]] std::vector<pretok::Code_point_set> sets()
{
    return {
            {.symbol = '\n', .ranges = {line_feed_points.begin(), line_feed_points.end()}},
            {.symbol = '\r', .ranges = {carriage_return_points.begin(), carriage_return_points.end()}},
            {.symbol = ' ', .ranges = {space_points.begin(), space_points.end()}},
            {.symbol = '/', .ranges = {slash_points.begin(), slash_points.end()}},
            {.symbol = '\t', .ranges = {white_space_ranges.begin(), white_space_ranges.end()}},
            {.symbol = 'A', .ranges = {upper_ranges.begin(), upper_ranges.end()}},
            {.symbol = 'a', .ranges = {lower_ranges.begin(), lower_ranges.end()}},
            {.symbol = '#', .ranges = {other_letter_ranges.begin(), other_letter_ranges.end()}},
            {.symbol = '$', .ranges = {title_ranges.begin(), title_ranges.end()}},
            {.symbol = '%', .ranges = {modifier_ranges.begin(), modifier_ranges.end()}},
            {.symbol = '&', .ranges = {mark_ranges.begin(), mark_ranges.end()}},
            {.symbol = '0', .ranges = {number_ranges.begin(), number_ranges.end()}},
    };
}

/**
 * @brief Returns Tekken's alphabet: the carriage return, the line feed, the space and the slash are literals, and the
 *        rest of the code points are classed by the Unicode sets, the letters by the general category the pattern
 *        reads them by, or are `!`.
 * @return The alphabet.
 */
[[nodiscard]] pretok::Alphabet alphabet()
{
    return {.symbols = std::string{symbols},
            .sets = sets(),
            .other = '!',
            .unicode_version = std::string{class_unicode_version}};
}

/**
 * @brief Returns one symbol of `[^\r\n\p{L}\p{N}]`, which may lead a run of letters: `\t`, the space, `!`, the marks
 *        `&` or the slash.
 * @return The symbol.
 */
[[nodiscard]] Regex lead()
{
    return any_of(Set{'\t', ' ', '!', '&', '/'});
}

/**
 * @brief Returns one symbol of the upper case side, `[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]`: `A`, `#`, `$`, `%` or `&`.
 * @return The symbol.
 */
[[nodiscard]] Regex upper()
{
    return any_of(Set{'A', '#', '$', '%', '&'});
}

/**
 * @brief Returns one symbol of the lower case side, `[\p{Ll}\p{Lm}\p{Lo}\p{M}]`: `a`, `#`, `%` or `&`.
 * @return The symbol.
 */
[[nodiscard]] Regex lower()
{
    return any_of(Set{'a', '#', '%', '&'});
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
 * @brief Returns the space, a literal, as the one class symbol it is.
 * @return The space.
 */
[[nodiscard]] Regex space()
{
    return text(" ");
}

/**
 * @brief Returns one symbol of `[^\s\p{L}\p{N}]`: `!`, `&` or the slash.
 * @return The symbol.
 */
[[nodiscard]] Regex other()
{
    return any_of(Set{'!', '&', '/'});
}

/**
 * @brief Returns one symbol of `[\r\n/]`: the carriage return, the line feed or the slash.
 * @return The symbol.
 */
[[nodiscard]] Regex line_break_or_slash()
{
    return any_of(Set{'\r', '\n', '/'});
}

/**
 * @brief Returns one symbol of the white space, `\s`: `\t`, `\n`, `\r` or the space.
 * @return The white space.
 */
[[nodiscard]] Regex white_space()
{
    return any_of(Set{'\t', '\n', '\r', ' '});
}

/**
 * @brief Returns one symbol of `[\r\n]`: the carriage return or the line feed.
 * @return The line break.
 */
[[nodiscard]] Regex line_break()
{
    return any_of(Set{'\r', '\n'});
}

/**
 * @brief Returns Tekken's pattern alternative by alternative over its classes, each below the vendor's alternative it
 *        describes: `[^\r\n\p{L}\p{N}]` is `\t`, the space, `!`, the marks `&` and the slash, `[^\s\p{L}\p{N}]` is `!`,
 *        `&` and the slash, the upper case side `[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]` is `A`, `#`, `$`, `%` and `&`, the
 *        lower case side `[\p{Ll}\p{Lm}\p{Lo}\p{M}]` is `a`, `#`, `%` and `&`, the numbers are `0` and the white space
 *        `\t`, `\n`, `\r` and the space. The run `\s+(?!\S)` passes only before white space, and every other
 *        alternative is ungated, its gate every symbol.
 * @return The alternatives, in the order of the published pattern.
 */
[[nodiscard]] std::vector<pretok::Alternative> alternatives()
{
    return {
            // `[^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]*[\p{Ll}\p{Lm}\p{Lo}\p{M}]+`
            {.language = concat(optional(lead()), kleene(upper()), plus(lower())), .gate = std::string{symbols}},
            // `[^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]+[\p{Ll}\p{Lm}\p{Lo}\p{M}]*`
            {.language = concat(optional(lead()), plus(upper()), kleene(lower())), .gate = std::string{symbols}},
            // `\p{N}`
            {.language = number(), .gate = std::string{symbols}},
            // ` ?[^\s\p{L}\p{N}]+[\r\n/]*`
            {.language = concat(optional(space()), plus(other()), kleene(line_break_or_slash())),
             .gate = std::string{symbols}},
            // `\s*[\r\n]+`
            {.language = concat(kleene(white_space()), plus(line_break())), .gate = std::string{symbols}},
            // `\s+(?!\S)`
            {.language = plus(white_space()), .gate = std::string{white_space_symbols}},
            // `\s+`
            {.language = plus(white_space()), .gate = std::string{symbols}},
    };
}

} // namespace

pretok::Pattern pattern()
{
    return {.alphabet = alphabet(), .alternatives = alternatives()};
}

std::string_view spelling()
{
    return R"([^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]*[\p{Ll}\p{Lm}\p{Lo}\p{M}]+|)"
           R"([^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]+[\p{Ll}\p{Lm}\p{Lo}\p{M}]*|)"
           R"(\p{N}| ?[^\s\p{L}\p{N}]+[\r\n/]*|\s*[\r\n]+|\s+(?!\S)|\s+)";
}

std::vector<load::Special_token> specials()
{
    return {};
}

} // namespace matisse::tekken
