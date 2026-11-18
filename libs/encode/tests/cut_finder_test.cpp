#include "matisse/encode/cut_finder.hpp"

#include <algorithm>
#include <cstddef>
#include <gtest/gtest.h>
#include <optional>
#include <random>
#include <set>
#include <string>
#include <string_view>
#include <vector>

using namespace matisse::encode;
using matisse::load::Special_token;
using matisse::load::Token_id_t;

namespace
{
/**
 * @brief Returns a random string over an alphabet of pieces, of a number of pieces drawn between two bounds.
 * @param random The generator.
 * @param pieces The pieces, a byte or a code point's bytes each.
 * @param shortest The fewest pieces drawn.
 * @param longest The most pieces drawn.
 * @return The string.
 */
std::string random_string(
        std::mt19937& random, const std::vector<std::string_view>& pieces, const std::size_t shortest,
        const std::size_t longest)
{
    std::uniform_int_distribution<std::size_t> length{shortest, longest};

    std::uniform_int_distribution<std::size_t> piece{0, pieces.size() - 1};

    std::string out{};

    for (auto left{length(random)}; left > 0; --left)
    {
        out += pieces[piece(random)];
    }

    return out;
}

/**
 * @brief Returns random tokens of distinct nonempty spellings over an alphabet of pieces, each marked `normalized` or
 *        not at random.
 * @param random The generator.
 * @param pieces The pieces.
 * @param count The most tokens drawn; a repeated spelling is dropped.
 * @return The tokens, their ids their indices.
 */
std::vector<Special_token> random_tokens(
        std::mt19937& random, const std::vector<std::string_view>& pieces, const std::size_t count)
{
    std::bernoulli_distribution marked{0.5};

    std::vector<Special_token> tokens{};

    std::set<std::string> seen{};

    for (std::size_t drawn{0}; drawn < count; ++drawn)
    {
        auto spelling{random_string(random, pieces, 1, 4)};

        if (!seen.insert(spelling).second)
        {
            continue;
        }

        const auto id{static_cast<Token_id_t>(tokens.size())};

        tokens.push_back({.spelling = std::move(spelling), .id = id, .normalized = marked(random)});
    }

    return tokens;
}

/**
 * @brief Appends the occurrences of one pass in a stretch by brute force: at every byte from the stretch's start, the
 *        longest spelling of the pass that begins there, the search going on after it.
 * @param tokens The tokens.
 * @param normalized Whether the pass is that of the tokens with the mark.
 * @param text The text.
 * @param begin The stretch's first byte.
 * @param end The byte after the stretch.
 * @param found The occurrences, appended to.
 */
void brute_pass(
        const std::vector<Special_token>& tokens, const bool normalized, const std::string_view text,
        const std::size_t begin, const std::size_t end, std::vector<Cut_finder::Occurrence>& found)
{
    const auto stretch{text.substr(0, end)};

    for (auto at{begin}; at < end;)
    {
        std::optional<std::size_t> longest{};

        for (std::size_t index{0}; index < tokens.size(); ++index)
        {
            const auto& [spelling, id, marked]{tokens[index]};

            const auto longer{!longest || spelling.size() > tokens[*longest].spelling.size()};

            if (marked == normalized && stretch.substr(at).starts_with(spelling) && longer)
            {
                longest = index;
            }
        }

        if (!longest)
        {
            ++at;

            continue;
        }

        const auto length{tokens[*longest].spelling.size()};

        found.push_back({.begin = at, .end = at + length, .token = *longest});

        at += length;
    }
}

/**
 * @brief Returns the occurrences of the tokens in a text by brute force, in Hugging Face's two passes: those without
 *        the mark in the whole text, then those with it in each stretch the first pass leaves.
 * @param tokens The tokens.
 * @param text The text.
 * @return The occurrences, ascending.
 */
std::vector<Cut_finder::Occurrence> brute_occurrences(
        const std::vector<Special_token>& tokens, const std::string_view text)
{
    std::vector<Cut_finder::Occurrence> first_pass{};

    brute_pass(tokens, false, text, 0, text.size(), first_pass);

    std::vector<Cut_finder::Occurrence> found{};

    std::size_t begin{0};

    for (const auto& occurrence : first_pass)
    {
        brute_pass(tokens, true, text, begin, occurrence.begin, found);

        found.push_back(occurrence);

        begin = occurrence.end;
    }

    brute_pass(tokens, true, text, begin, text.size(), found);

    return found;
}

/**
 * @brief Returns the earliest byte at or after another from which the rest of a text is a nonempty proper prefix of a
 *        counted token's spelling, by trying every byte.
 * @param tokens The tokens.
 * @param text The text.
 * @param from The byte the search begins at.
 * @param unmarked_alone Whether only the tokens without the mark are counted.
 * @return The byte, std::nullopt when none.
 */
std::optional<std::size_t> brute_held_from(
        const std::vector<Special_token>& tokens, const std::string_view text, const std::size_t from,
        const bool unmarked_alone)
{
    for (auto at{from}; at < text.size(); ++at)
    {
        const auto rest{text.substr(at)};

        const auto begins{[&](const Special_token& token) {
            const auto counted{!unmarked_alone || !token.normalized};

            return counted && rest.size() < token.spelling.size() && token.spelling.starts_with(rest);
        }};

        if (std::ranges::any_of(tokens, begins))
        {
            return at;
        }
    }

    return std::nullopt;
}

} // namespace

TEST(Cut_finder_test, A_token_without_the_mark_is_cut_out_before_a_marked_one_that_begins_earlier)
{
    const std::vector<Special_token> tokens{
            {.spelling = "ab", .id = 0, .normalized = true},
            {.spelling = "bc", .id = 1, .normalized = false}};

    const Cut_finder finder{tokens};

    const auto found{finder.occurrences("abcab")};

    ASSERT_EQ(found.size(), 2);
    EXPECT_EQ(found[0].begin, 1);
    EXPECT_EQ(found[0].token, 1);
    EXPECT_EQ(found[1].begin, 3);
    EXPECT_EQ(found[1].token, 0);
}

TEST(Cut_finder_test, The_occurrences_and_held_bytes_are_brute_force_s_on_seeded_random_tokens_and_texts)
{
    const std::vector<std::string_view> pieces{"a", "b", "<", " ", "é"};

    std::mt19937 random{43};

    for (std::size_t set{0}; set < 400; ++set)
    {
        const auto tokens{random_tokens(random, pieces, 1 + set % 7)};

        const Cut_finder finder{tokens};

        for (std::size_t count{0}; count < 40; ++count)
        {
            const auto text{random_string(random, pieces, 0, 14)};

            const auto expected{brute_occurrences(tokens, text)};

            const auto found{finder.occurrences(text)};

            ASSERT_EQ(found.size(), expected.size()) << text;

            for (std::size_t index{0}; index < found.size(); ++index)
            {
                ASSERT_EQ(found[index].begin, expected[index].begin) << text;
                ASSERT_EQ(found[index].end, expected[index].end) << text;
                ASSERT_EQ(found[index].token, expected[index].token) << text;
            }

            for (std::size_t from{0}; from <= text.size(); ++from)
            {
                for (const auto unmarked_alone : {false, true})
                {
                    const auto held{finder.held_from(text, from, unmarked_alone)};

                    ASSERT_EQ(held, brute_held_from(tokens, text, from, unmarked_alone)) << text << " from " << from;
                }
            }
        }
    }
}
