#include "matisse/encode/token_finder.hpp"

#include <algorithm>
#include <functional>
#include <ranges>
#include <span>
#include <string>
#include <string_view>
#include <vector>

#include "matisse/pretok/verifier.hpp"

namespace matisse::encode
{
Token_finder::Token_finder(const load::Definition& definition, const Merger& merger, const pretok::Pattern& pattern)
    : verifier_{pretok::split_verifier(pattern), pattern.alphabet}
    , spellings_sorted_{sorted_of(definition.spellings)}
    , unformed_sorted_{unformed_of(definition, merger, spellings_sorted_)}
{}

std::vector<load::Token_id_t> Token_finder::sorted_of(const std::span<const std::string> spellings)
{
    std::vector<load::Token_id_t> sorted{};

    for (const auto [id, spelling] : std::views::enumerate(spellings))
    {
        if (!spelling.empty())
        {
            sorted.push_back(static_cast<load::Token_id_t>(id));
        }
    }

    const auto spelling_of{[spellings](const load::Token_id_t id) { return std::string_view{spellings[id]}; }};

    std::ranges::stable_sort(sorted, std::less{}, spelling_of);

    return sorted;
}

std::vector<load::Token_id_t> Token_finder::unformed_of(
        const load::Definition& definition, const Merger& merger, const std::span<const load::Token_id_t> sorted)
{
    std::vector<load::Token_id_t> unformed{};

    if (!definition.whole_piece_lookup)
    {
        return unformed;
    }

    for (const auto id : sorted)
    {
        const auto& spelling{definition.spellings[id]};

        if (spelling.size() < 2)
        {
            continue;
        }

        const auto merged{merger.merged(spelling)};

        const auto forms_itself{merged.size() == 1 && merged.front() == id};

        if (!forms_itself)
        {
            unformed.push_back(id);
        }
    }

    return unformed;
}

const Verifier_table& Token_finder::verifier() const noexcept
{
    return verifier_;
}

bool Token_finder::begins_unformed(const std::span<const std::string> spellings, const std::string_view text) const
{
    const std::span<const load::Token_id_t> unformed{unformed_sorted_};

    const auto found{first_not_before(spellings, unformed, text)};

    return found != unformed.end() && spellings[*found].starts_with(text);
}

std::span<const load::Token_id_t>::iterator Token_finder::first_not_before(
        const std::span<const std::string> spellings, const std::span<const load::Token_id_t> sorted,
        const std::string_view key)
{
    const auto spelling_of{[&spellings](const load::Token_id_t id) { return std::string_view{spellings[id]}; }};

    return std::ranges::lower_bound(sorted, key, std::less{}, spelling_of);
}

std::span<const load::Token_id_t> Token_finder::spellings_sorted() const noexcept
{
    return spellings_sorted_;
}

bool Token_finder::is_token(const std::span<const std::string> spellings, const std::string_view text) const
{
    const auto sorted{spellings_sorted()};

    const auto found{first_not_before(spellings, sorted, text)};

    return found != sorted.end() && spellings[*found] == text;
}

} // namespace matisse::encode
