#include "matisse/encode/prefix_keeper.hpp"

#include <algorithm>
#include <cstddef>
#include <format>
#include <optional>
#include <span>
#include <stdexcept>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

namespace matisse::encode
{
namespace
{
/**
 * @brief Returns a spelling as a refusal quotes it: a printable ASCII byte as itself, the quote and the backslash
 *        escaped, and every other byte as `\xHH`, so that a spelling outside ASCII reads the same in every terminal.
 * @param spelling The spelling's bytes.
 * @return The spelling, quoted.
 */
[[nodiscard]] std::string quoted_spelling(const std::string_view spelling)
{
    constexpr unsigned char first_printable{0x20};
    constexpr unsigned char last_printable{0x7E};

    std::string out{'"'};

    for (const auto byte : spelling)
    {
        const auto value{static_cast<unsigned char>(byte)};

        const auto printable{value >= first_printable && value <= last_printable};

        if (byte == '"' || byte == '\\')
        {
            out += std::format(R"(\{})", byte);
        }
        else if (printable)
        {
            out += byte;
        }
        else
        {
            out += std::format(R"(\x{:02X})", value);
        }
    }

    out += '"';

    return out;
}

/**
 * @brief Returns whether a byte continues a UTF-8 sequence rather than beginning one.
 * @param byte The byte.
 * @return True for a continuation byte, `10xxxxxx`.
 */
[[nodiscard]] constexpr bool is_continuation(const unsigned char byte) noexcept
{
    return (byte & 0xC0U) == 0x80U;
}

/**
 * @brief Returns the start of the code point of a UTF-8 text that an offset lies inside, or the offset itself where a
 *        code point begins there or at the text's end.
 * @param text The text.
 * @param at The offset, at most the text's size.
 * @return The offset, at the start of a code point or at the text's end.
 */
[[nodiscard]] std::size_t point_floor(const std::string_view text, const std::size_t at) noexcept
{
    auto byte{at};

    while (byte > 0 && byte < text.size() && is_continuation(static_cast<unsigned char>(text[byte])))
    {
        --byte;
    }

    return byte;
}

} // namespace

Prefix_keeper::Prefix_keeper(const Encoder& encoder) : encoder_{encoder}
{
    require_spelled();
}

void Prefix_keeper::require_spelled() const
{
    if (!encoder_.definition().normalizer.empty())
    {
        throw std::invalid_argument{
                "Prefix_keeper: the definition has a normalizer, under which the ids spell the text normalized"};
    }

    const auto& cuts{encoder_.cuts()};

    const auto& tokens{cuts.tokens()};

    for (const auto& [spelling, id, normalized, lstrip, rstrip] : tokens)
    {
        if (!lstrip && !rstrip)
        {
            continue;
        }

        throw std::invalid_argument{std::format(
                "Prefix_keeper: the token {} at id {} is marked {}, so that its occurrence takes white space its id "
                "does not spell",
                quoted_spelling(spelling), id, lstrip ? "lstrip" : "rstrip")};
    }

    for (const auto& [spelling, id, normalized, lstrip, rstrip] : tokens)
    {
        // A token with the id whose spelling is a proper suffix of this one's ends its bytes after the first.
        const auto after_first{std::string_view{spelling}.substr(1)};

        const auto suffix{cuts.token_of(id, after_first)};

        if (!suffix)
        {
            continue;
        }

        const auto& shorter{tokens[*suffix].spelling};

        throw std::invalid_argument{std::format(
                "Prefix_keeper: the tokens {} and {} share the id {}, and the second ends the first, so that the text "
                "does not tell which the id stands for",
                quoted_spelling(spelling), quoted_spelling(shorter), id)};
    }

    // Well-formed UTF-8 holds every byte but C0, C1 and F5 to FF.
    const auto in_utf8{[](const unsigned byte) { return byte < 0xC0U || (byte >= 0xC2U && byte <= 0xF4U); }};

    constexpr unsigned byte_count{256};

    for (unsigned byte{0}; byte < byte_count; ++byte)
    {
        const std::string piece{static_cast<char>(byte)};

        if (!in_utf8(byte) || !encoder_.merger().drops(piece))
        {
            continue;
        }

        throw std::invalid_argument{std::format(
                R"(Prefix_keeper: the byte \x{:02X}, which well-formed UTF-8 holds, is no token, and the merge drops )"
                "it from its piece",
                byte)};
    }
}

Kept_prefix Prefix_keeper::kept_prefix(
        const std::string_view text, const std::span<const load::Token_id_t> ids, const std::size_t changed) const
{
    const auto change{point_floor(text, changed)};

    const auto before{text.substr(0, change)};

    const auto& cuts{encoder_.cuts()};

    const auto first_hold{cuts.held_from(before, 0, Cut_finder::Passes::unmarked).value_or(change)};

    const auto [settled_end, hold]{settled_of(text, ids, first_hold)};

    // Where a token cut out ends at or after the hold the stretch is empty and the token's end is the cut.
    const auto stretch_end{std::max(settled_end, hold)};

    const auto stretch{text.substr(settled_end, stretch_end - settled_end)};

    const auto& class_table{encoder_.class_table()};

    const auto anchor{encoder_.windows().last_anchor(class_table, stretch)};

    const auto cut{settled_end + anchor.value_or(0)};

    const auto kept{ids_up_to(text, ids, cut)};

    return {.ids = kept, .bytes = cut};
}

std::pair<std::size_t, std::size_t> Prefix_keeper::settled_of(
        const std::string_view text, const std::span<const load::Token_id_t> ids, const std::size_t first_hold) const
{
    const auto& cuts{encoder_.cuts()};

    const auto& tokens{cuts.tokens()};

    // With no token cut out no id marks an occurrence, and the walk would read every id for none.
    if (tokens.empty())
    {
        return {0, first_hold};
    }

    // The occurrences crossed that begin before the first hold, the latest first.
    std::vector<Cut_finder::Occurrence> crossed{};

    std::size_t first_pass_end{0};

    auto end{text.size()};

    for (auto index{ids.size()}; index > 0; --index)
    {
        const auto [begin, token]{begin_of(text, ids, index, end)};

        const auto id_end{end};

        end = begin;

        if (!token || begin >= first_hold)
        {
            continue;
        }

        crossed.push_back({.begin = begin, .end = id_end, .token = *token, .at = begin});

        // The last occurrence of the first pass that begins before the hold bounds the stretch the second pass reads.
        if (!tokens[*token].normalized)
        {
            first_pass_end = id_end;

            break;
        }
    }

    const auto before_hold{text.substr(0, first_hold)};

    const auto second_hold{
            first_pass_end < first_hold ? cuts.held_from(before_hold, first_pass_end, Cut_finder::Passes::marked) :
                                          std::nullopt};

    const auto hold{second_hold.value_or(first_hold)};

    const auto settled{std::ranges::find_if(
            crossed, [hold](const std::size_t begin) { return begin < hold; }, &Cut_finder::Occurrence::begin)};

    if (settled == crossed.end())
    {
        return {0, hold};
    }

    return {settled->end, hold};
}

std::pair<std::size_t, std::optional<std::size_t>> Prefix_keeper::begin_of(
        const std::string_view text, const std::span<const load::Token_id_t> ids, const std::size_t index,
        const std::size_t end) const
{
    const auto id{ids[index - 1]};

    const auto& cuts{encoder_.cuts()};

    const auto token{cuts.token_of(id, text.substr(0, end))};

    const auto& spellings{encoder_.definition().spellings};

    if (!token && (id >= spellings.size() || spellings[id].empty()))
    {
        throw std::invalid_argument{std::format(
                "Prefix_keeper::kept_prefix: the id {} at index {} is neither an ordinary token nor a token cut out "
                "whose spelling the text holds there",
                id, index - 1)};
    }

    const auto length{token ? cuts.tokens()[*token].spelling.size() : spellings[id].size()};

    const auto begin{end - length};

    return {begin, token};
}

std::size_t Prefix_keeper::ids_up_to(
        const std::string_view text, const std::span<const load::Token_id_t> ids, const std::size_t cut) const
{
    auto index{ids.size()};

    auto end{text.size()};

    while (index > 0 && end > cut)
    {
        const auto [begin, token]{begin_of(text, ids, index, end)};

        end = begin;

        --index;
    }

    return index;
}

} // namespace matisse::encode
