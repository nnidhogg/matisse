#include "matisse/pretok/classes.hpp"

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <format>
#include <map>
#include <ranges>
#include <span>
#include <stdexcept>
#include <string>
#include <string_view>
#include <vector>

#include <munch/regex/utf8.hpp>

namespace matisse::pretok
{
namespace
{
/**
 * @brief The code points U+0000 to U+10FFFF, the surrogates among them, so that a code point indexes the table.
 */
constexpr std::size_t code_point_count{0x110000};

/**
 * @brief The distinct blocks a byte indexes.
 */
constexpr std::size_t most_blocks{256};

} // namespace

Class_table::Class_table(const Alphabet& alphabet)
{
    const auto& [symbols, sets, other, unicode_version]{alphabet};

    // The sets are painted last to first, so that the last paint of a code point is by the first set holding it.
    std::string painted(code_point_count, other);

    for (const auto& [symbol, ranges] : sets | std::views::reverse)
    {
        for (const auto& [first, last] : ranges)
        {
            const auto count{last + 1 - first};

            const auto range_cells{std::span{painted}.subspan(first, count)};

            std::ranges::fill(range_cells, symbol);
        }
    }

    const std::string_view cells{painted};

    // The index of every distinct block, the count of the blocks before it.
    std::map<std::string_view, std::size_t> seen{};

    for (std::size_t start{0}; start < code_point_count; start += block_points)
    {
        const auto block{cells.substr(start, block_points)};

        const auto [found, inserted]{seen.try_emplace(block, seen.size())};

        if (inserted)
        {
            blocks_.insert(blocks_.end(), block.begin(), block.end());
        }

        const auto& [kept, index]{*found};

        block_of_.push_back(static_cast<std::uint8_t>(index));
    }

    if (seen.size() > most_blocks)
    {
        throw std::invalid_argument{std::format(
                "Class_table: the alphabet has {} distinct blocks of code points, more than the {} a byte indexes",
                seen.size(), most_blocks)};
    }

    const auto ascii_cells{cells.substr(0, ascii_.size())};

    std::ranges::copy(ascii_cells, ascii_.begin());

    for (const auto [index, symbol] : std::views::enumerate(symbols))
    {
        class_of_symbol_[static_cast<unsigned char>(symbol)] = static_cast<Class_t>(index);
    }
}

std::string Class_table::symbols(const std::string_view text) const
{
    std::string class_string{};

    // A code point takes at least one byte, so the class string is no longer than the text.
    class_string.reserve(text.size());

    for (std::size_t at{0}; at < text.size();)
    {
        const auto lead{static_cast<unsigned char>(text[at])};

        // ASCII is read here, with no call, and every other code point through classed().
        if (lead < ascii_.size())
        {
            class_string += ascii_[lead];

            ++at;

            continue;
        }

        const auto [class_symbol, length]{classed(text, at)};

        class_string += class_symbol;

        at += length;
    }

    return class_string;
}

void Class_table::refuse(const std::size_t at)
{
    throw std::invalid_argument{std::format("classes_of: the text is not UTF-8 at byte {}", at)};
}

std::vector<Class_t> Class_table::classes(const std::string_view text) const
{
    const auto class_string{symbols(text)};

    std::vector<Class_t> classes{};

    classes.reserve(class_string.size());

    for (const auto class_symbol : class_string)
    {
        classes.push_back(class_of_symbol_[static_cast<unsigned char>(class_symbol)]);
    }

    return classes;
}

std::vector<Class_t> classes_of(const Alphabet& alphabet, const std::string_view text)
{
    const Class_table table{alphabet};

    return table.classes(text);
}

} // namespace matisse::pretok
