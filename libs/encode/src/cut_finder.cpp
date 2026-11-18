#include "matisse/encode/cut_finder.hpp"

#include <algorithm>
#include <cstddef>
#include <optional>
#include <ranges>
#include <span>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

namespace matisse::encode
{
Cut_finder::Cut_finder(std::vector<load::Special_token> tokens)
    : tokens_{std::move(tokens)}, unmarked_{pass_of(tokens_, false)}, marked_{pass_of(tokens_, true)}
{}

Cut_finder::Pass Cut_finder::pass_of(const std::span<const load::Special_token> tokens, const bool normalized)
{
    std::vector<std::string> spellings{};

    std::vector<std::size_t> indices{};

    std::size_t longest{0};

    for (const auto& [index, token] : std::views::enumerate(tokens))
    {
        if (token.normalized != normalized)
        {
            continue;
        }

        spellings.push_back(token.spelling);

        indices.push_back(static_cast<std::size_t>(index));

        longest = std::max(longest, token.spelling.size());
    }

    return {.finder = Spelling_finder{spellings}, .tokens = std::move(indices), .longest = longest};
}

std::vector<Cut_finder::Occurrence> Cut_finder::occurrences(const std::string_view text) const
{
    std::vector<Occurrence> first_pass{};

    find(text, 0, text.size(), unmarked_, first_pass);

    if (marked_.tokens.empty())
    {
        return first_pass;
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

        const auto match_end{at + tokens_[token].spelling.size()};

        found.push_back({.begin = begin + at, .end = begin + match_end, .token = token});

        from = match_end;
    }
}

std::optional<std::size_t> Cut_finder::held_from(
        const std::string_view text, const std::size_t from, const bool unmarked_alone) const
{
    const auto unmarked{open_from(text, from, unmarked_)};

    if (unmarked_alone)
    {
        return unmarked;
    }

    const auto marked{open_from(text, from, marked_)};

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

std::span<const load::Special_token> Cut_finder::tokens() const noexcept
{
    return tokens_;
}

} // namespace matisse::encode
