#include "matisse/encode/spelling_finder.hpp"

#include <cstddef>
#include <gtest/gtest.h>
#include <optional>
#include <random>
#include <set>
#include <string>
#include <string_view>
#include <vector>

using namespace matisse::encode;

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
 * @brief Returns a random set of distinct nonempty spellings over an alphabet of pieces.
 * @param random The generator.
 * @param pieces The pieces.
 * @param count The most spellings drawn; a repeated one is dropped.
 * @return The spellings, in the order drawn.
 */
std::vector<std::string> random_spellings(
        std::mt19937& random, const std::vector<std::string_view>& pieces, const std::size_t count)
{
    std::vector<std::string> spellings{};

    std::set<std::string> seen{};

    for (std::size_t drawn{0}; drawn < count; ++drawn)
    {
        auto spelling{random_string(random, pieces, 1, 4)};

        const auto [where, inserted]{seen.insert(spelling)};

        if (inserted)
        {
            spellings.push_back(std::move(spelling));
        }
    }

    return spellings;
}

/**
 * @brief Returns the leftmost-longest occurrence of a set of spellings at or after a byte by trying every byte from it
 *        and every spelling there.
 * @param spellings The spellings.
 * @param text The text.
 * @param from The byte the search begins at.
 * @return The occurrence, std::nullopt when none.
 */
std::optional<Spelling_finder::Match> brute_first(
        const std::vector<std::string>& spellings, const std::string_view text, const std::size_t from)
{
    for (auto at{from}; at < text.size(); ++at)
    {
        std::optional<Spelling_finder::Match> longest{};

        for (std::size_t index{0}; index < spellings.size(); ++index)
        {
            const auto& spelling{spellings[index]};

            const auto longer{!longest || spelling.size() > spellings[longest->spelling].size()};

            if (text.substr(at).starts_with(spelling) && longer)
            {
                longest = Spelling_finder::Match{.at = at, .spelling = index};
            }
        }

        if (longest)
        {
            return longest;
        }
    }

    return std::nullopt;
}

/**
 * @brief Returns the length of the longest end of a text that is a nonempty proper prefix of a spelling, by trying
 *        every end.
 * @param spellings The spellings.
 * @param text The text.
 * @return The length, zero when none.
 */
std::size_t brute_open_end(const std::vector<std::string>& spellings, const std::string_view text)
{
    for (std::size_t at{0}; at < text.size(); ++at)
    {
        const auto rest{text.substr(at)};

        for (const auto& spelling : spellings)
        {
            if (rest.size() < spelling.size() && spelling.starts_with(rest))
            {
                return rest.size();
            }
        }
    }

    return 0;
}

} // namespace

TEST(Spelling_finder_test, The_earliest_occurrence_is_found_and_the_longest_of_those_that_begin_at_one_byte)
{
    const std::vector<std::string> spellings{"bcd", "abc", "ab", "b", "cdef"};

    const Spelling_finder finder{spellings};

    const auto at{[&](const std::string_view text, const std::size_t from) {
        const auto found{finder.first(text, from)};

        return found ? std::optional{std::pair{found->at, spellings[found->spelling]}} : std::nullopt;
    }};

    EXPECT_EQ(at("abcdef", 0), (std::pair<std::size_t, std::string>{0, "abc"}));
    EXPECT_EQ(at("abcdef", 1), (std::pair<std::size_t, std::string>{1, "bcd"}));
    EXPECT_EQ(at("abcdef", 2), (std::pair<std::size_t, std::string>{2, "cdef"}));
    EXPECT_EQ(at("xab", 0), (std::pair<std::size_t, std::string>{1, "ab"}));
    EXPECT_EQ(at("xxb", 0), (std::pair<std::size_t, std::string>{2, "b"}));
    EXPECT_EQ(at("cde", 0), std::nullopt);
    EXPECT_EQ(at("", 0), std::nullopt);
}

TEST(Spelling_finder_test, The_open_end_is_the_longest_end_of_a_text_that_a_spelling_continues)
{
    const std::vector<std::string> spellings{"<|end|>", "<|e", "ab"};

    const Spelling_finder finder{spellings};

    EXPECT_EQ(finder.open_end("x<|en"), 4);
    EXPECT_EQ(finder.open_end("x<|e"), 3);
    EXPECT_EQ(finder.open_end("x<|end|>"), 0);
    EXPECT_EQ(finder.open_end("xa"), 1);
    EXPECT_EQ(finder.open_end("xab"), 0);
    EXPECT_EQ(finder.open_end(""), 0);
}

TEST(Spelling_finder_test, The_finder_gives_brute_force_s_occurrences_and_open_ends_on_seeded_random_sets_and_texts)
{
    const std::vector<std::string_view> pieces{"a", "b", "<", ">", " ", "é", "\xC3"};

    std::mt19937 random{41};

    const auto expect_from{[](const Spelling_finder& finder, const std::vector<std::string>& spellings,
                              const std::string& text, const std::size_t from) {
        const auto expected{brute_first(spellings, text, from)};

        const auto found{finder.first(text, from)};

        ASSERT_EQ(found.has_value(), expected.has_value()) << text << " from " << from;

        if (expected)
        {
            ASSERT_EQ(found->at, expected->at) << text << " from " << from;
            ASSERT_EQ(found->spelling, expected->spelling) << text << " from " << from;
        }

        const auto end{std::string_view{text}.substr(from)};

        ASSERT_EQ(finder.open_end(end), brute_open_end(spellings, end)) << end;
    }};

    for (std::size_t set{0}; set < 400; ++set)
    {
        const auto spellings{random_spellings(random, pieces, 1 + set % 9)};

        const Spelling_finder finder{spellings};

        for (std::size_t count{0}; count < 40; ++count)
        {
            const auto text{random_string(random, pieces, 0, 16)};

            for (std::size_t from{0}; from <= text.size(); ++from)
            {
                ASSERT_NO_FATAL_FAILURE(expect_from(finder, spellings, text, from));
            }
        }
    }
}

TEST(Spelling_finder_test, A_finder_of_no_spellings_finds_nothing_and_no_end_is_open)
{
    const Spelling_finder finder{std::vector<std::string>{}};

    EXPECT_EQ(finder.first("abc", 0), std::nullopt);
    EXPECT_EQ(finder.open_end("abc"), 0);
}
