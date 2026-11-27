#include "matisse/normalize/nfc.hpp"

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <format>
#include <optional>
#include <ranges>
#include <span>
#include <stdexcept>
#include <string>
#include <string_view>
#include <vector>

namespace matisse::normalize
{
namespace
{
/**
 * @brief A run of code points of one nonzero canonical combining class.
 */
struct Combining_class_range
{
    /**
     * @brief The first code point.
     */
    char32_t first{};

    /**
     * @brief The last code point.
     */
    char32_t last{};

    /**
     * @brief The class.
     */
    std::uint8_t value{};
};

/**
 * @brief The full canonical decomposition of a code point: where its code points stand in decomposed_points.
 */
struct Decomposition
{
    /**
     * @brief The code point decomposed.
     */
    char32_t point{};

    /**
     * @brief The index of its first code point in decomposed_points.
     */
    std::uint16_t first{};

    /**
     * @brief The number of its code points.
     */
    std::uint8_t length{};
};

/**
 * @brief A primary composite by its two parts.
 */
struct Composition
{
    /**
     * @brief The first part, a starter.
     */
    char32_t first{};

    /**
     * @brief The second part.
     */
    char32_t second{};

    /**
     * @brief The composite.
     */
    char32_t composite{};
};

/**
 * @brief A range of code points, first and last included.
 */
struct Point_range
{
    /**
     * @brief The first code point.
     */
    char32_t first{};

    /**
     * @brief The last code point.
     */
    char32_t last{};
};

#include "normalization_tables.inc"

/**
 * @brief The first Hangul syllable.
 */
constexpr char32_t syllable_base{0xAC00};

/**
 * @brief The number of Hangul syllables, 19 leading consonants times 21 vowels times 28 trailing consonants or none, as
 *        Unicode 9.0.0's section 3.12 counts them.
 */
constexpr char32_t syllable_count{11172};

/**
 * @brief The first leading consonant.
 */
constexpr char32_t leading_base{0x1100};

/**
 * @brief The number of leading consonants.
 */
constexpr char32_t leading_count{19};

/**
 * @brief The first vowel.
 */
constexpr char32_t vowel_base{0x1161};

/**
 * @brief The number of vowels.
 */
constexpr char32_t vowel_count{21};

/**
 * @brief The code point before the first trailing consonant, which stands for none.
 */
constexpr char32_t trailing_base{0x11A7};

/**
 * @brief The number of trailing consonants, none among them.
 */
constexpr char32_t trailing_count{28};

/**
 * @brief The syllables of one leading consonant, every vowel with every trailing consonant or none.
 */
constexpr char32_t syllables_per_leading{vowel_count * trailing_count};

/**
 * @brief A code point and its canonical combining class, as the decomposition orders them.
 */
struct Classed_point
{
    /**
     * @brief The code point.
     */
    char32_t point{};

    /**
     * @brief Its class.
     */
    std::uint8_t combining_class{};
};

/**
 * @brief Returns the length of the well-formed UTF-8 sequence at an index, zero when none stands there: an ASCII byte,
 *        or a lead byte of the shape 110xxxxx, 1110xxxx or 11110xxx followed by as many continuation bytes as its shape
 *        says, the overlong, surrogate and beyond-U+10FFFF encodings excluded as the standard excludes them, which the
 *        second byte's narrower range after a lead of E0, ED, F0 or F4 rules out.
 * @param text The text.
 * @param at The index, within the text.
 * @return One to four, or zero.
 */
[[nodiscard]] constexpr std::size_t well_formed_length(const std::string_view text, const std::size_t at) noexcept
{
    const auto lead{static_cast<unsigned char>(text[at])};

    const auto length{
            lead < 0x80U                  ? 1UZ :
            lead >= 0xC2U && lead < 0xE0U ? 2UZ :
            lead >= 0xE0U && lead < 0xF0U ? 3UZ :
            lead >= 0xF0U && lead < 0xF5U ? 4UZ :
                                            0UZ};

    if (length == 0 || at + length > text.size())
    {
        return 0;
    }

    for (std::size_t index{1}; index < length; ++index)
    {
        if ((static_cast<unsigned char>(text[at + index]) & 0xC0U) != 0x80U)
        {
            return 0;
        }
    }

    const auto second{static_cast<unsigned char>(text[at + (length > 1 ? 1 : 0)])};

    const auto malformed{
            (lead == 0xE0U && second < 0xA0U) || (lead == 0xEDU && second >= 0xA0U) ||
            (lead == 0xF0U && second < 0x90U) || (lead == 0xF4U && second >= 0x90U)};

    return malformed ? 0 : length;
}

/**
 * @brief Returns the code point a well-formed UTF-8 sequence encodes.
 * @param sequence The sequence, as well_formed_length() validates it.
 * @return The code point.
 */
[[nodiscard]] constexpr char32_t decoded(const std::string_view sequence) noexcept
{
    const auto lead{static_cast<unsigned char>(sequence.front())};

    if (sequence.size() == 1)
    {
        return lead;
    }

    // The length marker is the sequence's length in high one bits and a zero below them.
    const auto marker_bits{sequence.size() + 1};

    char32_t point{lead & (0xFFU >> marker_bits)};

    for (const char byte : sequence.substr(1))
    {
        point = (point << 6U) | (static_cast<unsigned char>(byte) & 0x3FU);
    }

    return point;
}

/**
 * @brief Returns the code points of a text.
 * @param text The text.
 * @return The code points.
 * @throws std::invalid_argument If the text is not well-formed UTF-8; the message names the byte offset.
 */
[[nodiscard]] std::vector<char32_t> points_of(const std::string_view text)
{
    std::vector<char32_t> points{};

    for (std::size_t at{0}; at < text.size();)
    {
        const auto length{well_formed_length(text, at)};

        if (length == 0)
        {
            throw std::invalid_argument{std::format("nfc: the text is not UTF-8 at byte {}", at)};
        }

        const auto point{decoded(text.substr(at, length))};

        points.push_back(point);

        at += length;
    }

    return points;
}

/**
 * @brief Returns a code point's canonical combining class.
 * @param point The code point.
 * @return The class, zero for a code point the tables hold none for.
 */
[[nodiscard]] std::uint8_t combining_class(const char32_t point) noexcept
{
    const auto above{std::ranges::upper_bound(combining_classes, point, {}, &Combining_class_range::first)};

    if (above == combining_classes.begin())
    {
        return 0;
    }

    const auto& [first, last, value]{*std::prev(above)};

    return point <= last ? value : 0;
}

/**
 * @brief Returns whether a range of a sorted table holds a code point.
 * @param ranges The table, ascending and apart.
 * @param point The code point.
 * @return True when a range holds it.
 */
[[nodiscard]] bool holds(const std::span<const Point_range> ranges, const char32_t point) noexcept
{
    const auto above{std::ranges::upper_bound(ranges, point, {}, &Point_range::first)};

    return above != ranges.begin() && point <= std::prev(above)->last;
}

/**
 * @brief Returns whether a code point begins a boundary of NFC: of combining class zero, and neither excluded from
 *        composition nor the second part of a composite.
 * @param point The code point.
 * @return True when it does.
 */
[[nodiscard]] bool begins_boundary(const char32_t point) noexcept
{
    return combining_class(point) == 0 && !holds(no_boundary_ranges, point);
}

/**
 * @brief Appends a code point's full canonical decomposition to a sequence, each code point with its class: a Hangul
 *        syllable's leading consonant, vowel and trailing consonant by arithmetic, a code point the tables decompose by
 *        its decomposition, and any other as it is.
 * @param point The code point.
 * @param sequence The sequence, appended to.
 */
void append_decomposition(const char32_t point, std::vector<Classed_point>& sequence)
{
    const auto append{[&sequence](const char32_t part) {
        sequence.push_back({.point = part, .combining_class = combining_class(part)});
    }};

    if (point >= syllable_base && point < syllable_base + syllable_count)
    {
        const auto index{point - syllable_base};

        append(leading_base + index / syllables_per_leading);

        append(vowel_base + index % syllables_per_leading / trailing_count);

        if (const auto trailing{index % trailing_count}; trailing > 0)
        {
            append(trailing_base + trailing);
        }

        return;
    }

    const auto found{std::ranges::lower_bound(decompositions, point, {}, &Decomposition::point)};

    if (found == decompositions.end() || found->point != point)
    {
        append(point);

        return;
    }

    const auto parts{std::span{decomposed_points}.subspan(found->first, found->length)};

    for (const auto part : parts)
    {
        append(part);
    }
}

/**
 * @brief Returns the composite of two code points, as the crate's compose() gives it: a Hangul leading consonant and
 *        vowel, a Hangul syllable without a trailing consonant and a trailing consonant from U+11A8 on, or a primary
 *        composite.
 * @param first The first code point, a starter.
 * @param second The second.
 * @return The composite, std::nullopt when the two compose to none.
 */
[[nodiscard]] std::optional<char32_t> composite_of(const char32_t first, const char32_t second) noexcept
{
    const auto is_leading{first >= leading_base && first < leading_base + leading_count};

    const auto is_vowel{second >= vowel_base && second < vowel_base + vowel_count};

    if (is_leading && is_vowel)
    {
        const auto syllable{(first - leading_base) * syllables_per_leading + (second - vowel_base) * trailing_count};

        return syllable_base + syllable;
    }

    const auto is_syllable{first >= syllable_base && first < syllable_base + syllable_count};

    const auto is_trailing{second > trailing_base && second < trailing_base + trailing_count};

    if (is_syllable && is_trailing && (first - syllable_base) % trailing_count == 0)
    {
        return first + (second - trailing_base);
    }

    const auto key{[](const Composition& composition) { return std::pair{composition.first, composition.second}; }};

    const auto found{std::ranges::lower_bound(compositions, std::pair{first, second}, {}, key)};

    if (found == compositions.end() || found->first != first || found->second != second)
    {
        return std::nullopt;
    }

    return found->composite;
}

/**
 * @brief Returns a decomposed sequence composed as the crate's Recompositions composes it: the last starter kept as the
 *        composee, each later code point composed into it when the code point before it is the composee or of a lower
 *        class, held after it otherwise, and a starter that does not compose taking the composee's place.
 * @param sequence The sequence, canonically ordered.
 * @return The code points.
 */
[[nodiscard]] std::vector<char32_t> composed(const std::span<const Classed_point> sequence)
{
    std::vector<char32_t> out{};

    // The index of the composee in out, and the class of the last code point held after it, none while there is none.
    std::optional<std::size_t> composee{};

    std::optional<std::uint8_t> last_class{};

    for (const auto& [point, point_class] : sequence)
    {
        if (!composee)
        {
            out.push_back(point);

            if (point_class == 0)
            {
                composee = out.size() - 1;
            }

            continue;
        }

        const auto blocked{last_class && *last_class >= point_class};

        const auto composite{blocked ? std::nullopt : composite_of(out[*composee], point)};

        if (composite)
        {
            out[*composee] = *composite;

            continue;
        }

        out.push_back(point);

        if (point_class == 0)
        {
            composee = out.size() - 1;

            last_class = std::nullopt;

            continue;
        }

        last_class = point_class;
    }

    return out;
}

/**
 * @brief Appends the UTF-8 encoding of a code point to a text.
 * @param point The code point, a Unicode scalar value.
 * @param text The text, appended to.
 */
void append_utf8(const char32_t point, std::string& text)
{
    if (point < 0x80)
    {
        text += static_cast<char>(point);
    }
    else if (point < 0x800)
    {
        text += static_cast<char>(0xC0U | (point >> 6U));
        text += static_cast<char>(0x80U | (point & 0x3FU));
    }
    else if (point < 0x10000)
    {
        text += static_cast<char>(0xE0U | (point >> 12U));
        text += static_cast<char>(0x80U | ((point >> 6U) & 0x3FU));
        text += static_cast<char>(0x80U | (point & 0x3FU));
    }
    else
    {
        text += static_cast<char>(0xF0U | (point >> 18U));
        text += static_cast<char>(0x80U | ((point >> 12U) & 0x3FU));
        text += static_cast<char>(0x80U | ((point >> 6U) & 0x3FU));
        text += static_cast<char>(0x80U | (point & 0x3FU));
    }
}

} // namespace

std::string nfc(const std::string_view text)
{
    const auto points{points_of(text)};

    if (std::ranges::all_of(points, begins_boundary))
    {
        return std::string{text};
    }

    std::vector<Classed_point> sequence{};

    for (const auto point : points)
    {
        append_decomposition(point, sequence);
    }

    // Each run of code points of nonzero class is sorted by class, stably, which is the canonical order.
    const auto starter{[](const Classed_point& point) { return point.combining_class == 0; }};

    for (auto run{sequence.begin()}; run != sequence.end();)
    {
        const auto run_end{std::find_if(run, sequence.end(), starter)};

        std::ranges::stable_sort(run, run_end, {}, &Classed_point::combining_class);

        run = run_end == sequence.end() ? run_end : std::next(run_end);
    }

    std::string out{};

    for (const auto point : composed(sequence))
    {
        append_utf8(point, out);
    }

    return out;
}

std::size_t last_boundary(const std::string_view text) noexcept
{
    std::size_t last{0};

    for (std::size_t at{0}; at < text.size();)
    {
        const auto length{std::max(well_formed_length(text, at), 1UZ)};

        const auto point{decoded(text.substr(at, length))};

        if (begins_boundary(point))
        {
            last = at;
        }

        at += length;
    }

    return last;
}

} // namespace matisse::normalize
