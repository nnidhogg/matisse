#include "matisse/encode/spelling_finder.hpp"

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <deque>
#include <map>
#include <optional>
#include <ranges>
#include <span>
#include <string>
#include <string_view>
#include <vector>

namespace matisse::encode
{
Spelling_finder::Spelling_finder(const std::span<const std::string> spellings)
{
    // The children of every node by byte, as the trie is grown, the root first.
    std::vector<std::map<unsigned char, std::uint32_t>> children(1);

    nodes_.push_back({.failure = 0, .depth = 0, .output = no_node, .spelling = no_node});

    for (const auto& [index, spelling] : std::views::enumerate(spellings))
    {
        std::uint32_t node{0};

        for (const auto byte : spelling)
        {
            const auto value{static_cast<unsigned char>(byte)};

            const auto new_node{static_cast<std::uint32_t>(nodes_.size())};

            const auto [found, inserted]{children[node].try_emplace(value, new_node)};

            if (inserted)
            {
                const auto depth{nodes_[node].depth + 1};

                nodes_.push_back({.failure = 0, .depth = depth, .output = no_node, .spelling = no_node});

                children.emplace_back();
            }

            const auto& [key, target]{*found};

            node = target;
        }

        nodes_[node].spelling = static_cast<std::uint32_t>(index);
    }

    for (const auto& [node, edges] : std::views::enumerate(children))
    {
        nodes_[node].edges_begin = static_cast<std::uint32_t>(edges_.size());

        for (const auto [byte, target] : edges)
        {
            edges_.push_back({.byte = byte, .target = target});
        }

        nodes_[node].edges_end = static_cast<std::uint32_t>(edges_.size());
    }

    // Breadth first, every node's failure link is set before its children's, which follow from it.
    std::deque<std::uint32_t> pending{0};

    while (!pending.empty())
    {
        const auto node{pending.front()};

        pending.pop_front();

        for (const auto [byte, target] : children[node])
        {
            const auto failure{node == 0 ? 0U : step(nodes_[node].failure, byte)};

            auto& reached{nodes_[target]};

            reached.failure = failure;

            reached.output = reached.spelling != no_node ? target : nodes_[failure].output;

            pending.push_back(target);
        }
    }
}

std::optional<Spelling_finder::Match> Spelling_finder::first(
        const std::string_view text, const std::size_t from) const noexcept
{
    std::optional<Match> found{};

    std::uint32_t node{0};

    for (auto at{from}; at < text.size(); ++at)
    {
        node = step(node, static_cast<unsigned char>(text[at]));

        const auto end{at + 1};

        const auto& [failure, depth, output, spelling, edges_begin, edges_end]{nodes_[node]};

        if (output != no_node)
        {
            const auto begin{end - nodes_[output].depth};

            // At one byte a later occurrence is a longer one.
            if (!found || begin <= found->at)
            {
                found = Match{.at = begin, .spelling = nodes_[output].spelling};
            }
        }

        // Every occurrence that ends later begins at or after the first byte of the node's prefix.
        if (found && found->at < end - depth)
        {
            return found;
        }
    }

    return found;
}

std::size_t Spelling_finder::open_end(const std::string_view text) const noexcept
{
    std::uint32_t node{0};

    for (const auto byte : text)
    {
        node = step(node, static_cast<unsigned char>(byte));
    }

    for (; node != 0; node = nodes_[node].failure)
    {
        const auto& [failure, depth, output, spelling, edges_begin, edges_end]{nodes_[node]};

        if (edges_begin != edges_end)
        {
            return depth;
        }
    }

    return 0;
}

std::uint32_t Spelling_finder::step(std::uint32_t node, const unsigned char byte) const noexcept
{
    while (true)
    {
        const auto next{child(node, byte)};

        if (next != no_node)
        {
            return next;
        }

        if (node == 0)
        {
            return 0;
        }

        node = nodes_[node].failure;
    }
}

std::uint32_t Spelling_finder::child(const std::uint32_t node, const unsigned char byte) const noexcept
{
    const auto& [failure, depth, output, spelling, edges_begin, edges_end]{nodes_[node]};

    const std::span edges{edges_.begin() + edges_begin, edges_.begin() + edges_end};

    const auto found{std::ranges::lower_bound(edges, byte, {}, &Edge::byte)};

    if (found == edges.end() || found->byte != byte)
    {
        return no_node;
    }

    return found->target;
}

} // namespace matisse::encode
