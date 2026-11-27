#include "matisse/encode/cut_finder.hpp"

#include <algorithm>
#include <array>
#include <cstddef>
#include <functional>
#include <numeric>
#include <optional>
#include <ranges>
#include <span>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

namespace matisse::encode
{
namespace
{
/**
 * @brief The UTF-8 of every code point of Unicode's White_Space, which the regex crate's `\s` matches: the ASCII tab to
 *        carriage return and the space, U+0085, U+00A0, U+1680, U+2000 to U+200A, U+2028, U+2029, U+202F, U+205F and
 *        U+3000, a property no Unicode version has changed since 6.3.
 */
constexpr std::array<std::string_view, 25> white_space{
        "\t",           "\n",           "\v",           "\f",           "\r",           " ",
        "\xC2\x85",     "\xC2\xA0",     "\xE1\x9A\x80", "\xE2\x80\x80", "\xE2\x80\x81", "\xE2\x80\x82",
        "\xE2\x80\x83", "\xE2\x80\x84", "\xE2\x80\x85", "\xE2\x80\x86", "\xE2\x80\x87", "\xE2\x80\x88",
        "\xE2\x80\x89", "\xE2\x80\x8A", "\xE2\x80\xA8", "\xE2\x80\xA9", "\xE2\x80\xAF", "\xE2\x81\x9F",
        "\xE3\x80\x80"};

/**
 * @brief Returns the start of the run of white space code points that ends at a byte of a text, from a floor on.
 * @param text The text, UTF-8 before the byte.
 * @param end The byte the run ends at.
 * @param floor The byte the run does not reach back past.
 * @return The run's first byte, the end itself when no white space ends there.
 */
[[nodiscard]] std::size_t white_space_start(const std::string_view text, const std::size_t end, const std::size_t floor)
{
    auto start{end};

    while (true)
    {
        const auto before{text.substr(floor, start - floor)};

        const auto ends{std::ranges::find_if(
                white_space, [before](const std::string_view point) { return before.ends_with(point); })};

        if (ends == white_space.end())
        {
            return start;
        }

        start -= ends->size();
    }
}

/**
 * @brief Returns the end of the run of white space code points that begins at a byte of a text.
 * @param text The text.
 * @param begin The byte the run begins at.
 * @return The byte after the run, the beginning itself when no white space begins there.
 */
[[nodiscard]] std::size_t white_space_end(const std::string_view text, const std::size_t begin)
{
    auto end{begin};

    while (true)
    {
        const auto after{text.substr(end)};

        const auto begins{std::ranges::find_if(
                white_space, [after](const std::string_view point) { return after.starts_with(point); })};

        if (begins == white_space.end())
        {
            return end;
        }

        end += begins->size();
    }
}

/**
 * @brief Returns the length of the UTF-8 sequence a lead byte begins, read from its high bits alone.
 * @param lead The lead byte of a well-formed sequence.
 * @return One to four.
 */
[[nodiscard]] constexpr std::size_t sequence_length(const unsigned char lead) noexcept
{
    if (lead < 0x80U)
    {
        return 1;
    }

    if (lead < 0xE0U)
    {
        return 2;
    }

    if (lead < 0xF0U)
    {
        return 3;
    }

    return 4;
}

/**
 * @brief Returns the bytes of a text before a UTF-8 sequence its last bytes begin and do not complete, a lead byte of a
 *        well-formed sequence followed by fewer continuation bytes than it calls for.
 * @param bytes The text.
 * @return The length of the text less that sequence, the whole text when it ends at a code point.
 */
[[nodiscard]] std::size_t complete_length(const std::string_view bytes) noexcept
{
    const auto from{bytes.size() < 4 ? 0UZ : bytes.size() - 3};

    for (auto at{bytes.size()}; at > from; --at)
    {
        const auto byte{static_cast<unsigned char>(bytes[at - 1])};

        const auto continues{(byte & 0xC0U) == 0x80U};

        if (continues)
        {
            continue;
        }

        const auto lead_at{at - 1};

        const auto leads{byte >= 0xC2U && byte <= 0xF4U};

        const auto incomplete{leads && lead_at + sequence_length(byte) > bytes.size()};

        return incomplete ? lead_at : bytes.size();
    }

    return bytes.size();
}

} // namespace

Cut_finder::Cut_finder(std::vector<load::Special_token> tokens)
    : tokens_{std::move(tokens)}
    , unmarked_{pass_of(tokens_, false)}
    , marked_{pass_of(tokens_, true)}
    , by_id_{by_id_of(tokens_)}
{}

Cut_finder::Pass Cut_finder::pass_of(const std::span<const load::Special_token> tokens, const bool normalized)
{
    std::vector<std::string> spellings{};

    std::vector<std::size_t> indices{};

    std::size_t longest{0};

    auto lstrip{false};

    for (const auto& [index, token] : std::views::enumerate(tokens))
    {
        if (token.normalized != normalized)
        {
            continue;
        }

        spellings.push_back(token.spelling);

        indices.push_back(static_cast<std::size_t>(index));

        longest = std::max(longest, token.spelling.size());

        lstrip = lstrip || token.lstrip;
    }

    return {.finder = Spelling_finder{spellings}, .tokens = std::move(indices), .longest = longest, .lstrip = lstrip};
}

std::vector<std::size_t> Cut_finder::by_id_of(const std::span<const load::Special_token> tokens)
{
    std::vector<std::size_t> by_id(tokens.size());

    std::iota(by_id.begin(), by_id.end(), 0UZ);

    const auto id_of{[tokens](const std::size_t index) { return tokens[index].id; }};

    std::ranges::stable_sort(by_id, std::less{}, id_of);

    return by_id;
}

std::vector<Cut_finder::Occurrence> Cut_finder::occurrences(const std::string_view text) const
{
    const auto first_pass{pass_occurrences(text, false)};

    return with_second_pass(text, first_pass);
}

std::vector<Cut_finder::Occurrence> Cut_finder::pass_occurrences(const std::string_view text, const bool marked) const
{
    std::vector<Occurrence> found{};

    find(text, 0, text.size(), marked ? marked_ : unmarked_, found);

    return found;
}

std::vector<Cut_finder::Occurrence> Cut_finder::with_second_pass(
        const std::string_view text, const std::span<const Occurrence> first_pass) const
{
    if (marked_.tokens.empty())
    {
        return {first_pass.begin(), first_pass.end()};
    }

    std::vector<Occurrence> found{};

    std::size_t stretch_begin{0};

    for (const auto& occurrence : first_pass)
    {
        find(text, stretch_begin, occurrence.begin, marked_, found);

        found.push_back(occurrence);

        stretch_begin = occurrence.end;
    }

    find(text, stretch_begin, text.size(), marked_, found);

    return found;
}

void Cut_finder::find(
        const std::string_view text, const std::size_t begin, const std::size_t end, const Pass& pass,
        std::vector<Occurrence>& found) const
{
    if (pass.tokens.empty())
    {
        return;
    }

    const auto stretch{text.substr(begin, end - begin)};

    std::size_t from{0};

    while (const auto match{pass.finder.first(stretch, from)})
    {
        const auto [at, spelling]{*match};

        const auto token{pass.tokens[spelling]};

        const auto& [token_spelling, id, normalized, lstrip, rstrip]{tokens_[token]};

        const auto match_end{at + token_spelling.size()};

        // The white space on the left is taken back to the end of the previous occurrence, where the search went on.
        const auto span_begin{lstrip ? white_space_start(stretch, at, from) : at};

        const auto span_end{rstrip ? white_space_end(stretch, match_end) : match_end};

        found.push_back({.begin = begin + span_begin, .end = begin + span_end, .token = token, .at = begin + at});

        from = span_end;
    }
}

std::optional<std::size_t> Cut_finder::span_held_from(
        const std::string_view text, const std::size_t from, const Passes passes) const
{
    const auto held{held_from(text, from, passes)};

    const auto unmarked_lstrip{passes != Passes::marked && unmarked_.lstrip};

    const auto marked_lstrip{passes != Passes::unmarked && marked_.lstrip};

    const auto lstrip{unmarked_lstrip || marked_lstrip};

    if (!lstrip)
    {
        return held;
    }

    // A token marked lstrip can begin at the prefix or after the text, a sequence the text ends inside among it.
    const auto anchor{held ? *held : complete_length(text)};

    const auto start{white_space_start(text, anchor, from)};

    if (start == text.size())
    {
        return std::nullopt;
    }

    return start;
}

std::optional<std::size_t> Cut_finder::held_from(
        const std::string_view text, const std::size_t from, const Passes passes) const
{
    const auto unmarked{passes == Passes::marked ? std::optional<std::size_t>{} : open_from(text, from, unmarked_)};

    const auto marked{passes == Passes::unmarked ? std::optional<std::size_t>{} : open_from(text, from, marked_)};

    if (!unmarked || !marked)
    {
        return unmarked ? unmarked : marked;
    }

    return std::min(*unmarked, *marked);
}

std::optional<std::size_t> Cut_finder::open_from(const std::string_view text, const std::size_t from, const Pass& pass)
{
    if (pass.longest < 2)
    {
        return std::nullopt;
    }

    // A proper prefix is shorter than the longest spelling, so it begins in the last bytes that leaves.
    const auto back_from{text.size() < pass.longest ? 0UZ : text.size() - pass.longest + 1};

    const auto start{std::max(from, back_from)};

    const auto length{pass.finder.open_end(text.substr(start))};

    if (length == 0)
    {
        return std::nullopt;
    }

    return text.size() - length;
}

std::optional<std::size_t> Cut_finder::token_of(const load::Token_id_t id, const std::string_view before) const
{
    const auto id_of{[this](const std::size_t index) { return tokens_[index].id; }};

    const auto with_id{std::ranges::equal_range(by_id_, id, std::less{}, id_of)};

    const auto ends{[this, before](const std::size_t index) { return before.ends_with(tokens_[index].spelling); }};

    const auto found{std::ranges::find_if(with_id, ends)};

    if (found == with_id.end())
    {
        return std::nullopt;
    }

    return *found;
}

std::span<const load::Special_token> Cut_finder::tokens() const noexcept
{
    return tokens_;
}

} // namespace matisse::encode
