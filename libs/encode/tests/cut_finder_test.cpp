#include "matisse/encode/cut_finder.hpp"

#include <algorithm>
#include <array>
#include <cstddef>
#include <gtest/gtest.h>
#include <optional>
#include <random>
#include <ranges>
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

        const auto [where, inserted]{seen.insert(spelling)};

        if (!inserted)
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
            const auto& [spelling, id, marked, lstrip, rstrip]{tokens[index]};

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
 * @param passes The passes whose tokens are counted.
 * @return The byte, std::nullopt when none.
 */
std::optional<std::size_t> brute_held_from(
        const std::vector<Special_token>& tokens, const std::string_view text, const std::size_t from,
        const Cut_finder::Passes passes)
{
    for (auto at{from}; at < text.size(); ++at)
    {
        const auto rest{text.substr(at)};

        const auto begins{[&](const Special_token& token) {
            const auto counted{
                    passes == Cut_finder::Passes::both || (passes == Cut_finder::Passes::marked) == token.normalized};

            return counted && rest.size() < token.spelling.size() && token.spelling.starts_with(rest);
        }};

        if (std::ranges::any_of(tokens, begins))
        {
            return at;
        }
    }

    return std::nullopt;
}

/**
 * @brief Returns whether a code point is of Unicode's White_Space, as the regex crate's `\s` reads it.
 * @param point The code point.
 * @return True when it is.
 */
bool is_white_space(const char32_t point)
{
    const std::set<char32_t> white_space{0x09,   0x0A,   0x0B,   0x0C,   0x0D,   0x20,   0x85,   0xA0,   0x1680,
                                         0x2000, 0x2001, 0x2002, 0x2003, 0x2004, 0x2005, 0x2006, 0x2007, 0x2008,
                                         0x2009, 0x200A, 0x2028, 0x2029, 0x202F, 0x205F, 0x3000};

    return white_space.contains(point);
}

/**
 * @brief Returns the code point a well-formed UTF-8 sequence begins at a byte of a text, and its length.
 * @param text The text.
 * @param at The byte, a lead byte.
 * @return The code point and its length.
 */
std::pair<char32_t, std::size_t> point_at(const std::string_view text, const std::size_t at)
{
    const auto lead{static_cast<unsigned char>(text[at])};

    const auto length{lead < 0x80U ? 1UZ : lead < 0xE0U ? 2UZ : lead < 0xF0U ? 3UZ : 4UZ};

    char32_t point{length == 1 ? lead : static_cast<char32_t>(lead & (0xFFU >> (length + 1)))};

    for (std::size_t index{1}; index < length; ++index)
    {
        point = (point << 6U) | static_cast<char32_t>(static_cast<unsigned char>(text[at + index]) & 0x3FU);
    }

    return {point, length};
}

/**
 * @brief Appends the occurrences of one pass in a stretch as Hugging Face's added vocabulary finds them, by brute
 *        force: at every byte the longest spelling of the pass that begins there, a token marked lstrip taking the
 *        white space before it back to the end of the previous occurrence, one marked rstrip the white space after it
 *        to the stretch's end, and the search going on after the match.
 * @param tokens The tokens.
 * @param normalized Whether the pass is that of the tokens with the mark.
 * @param text The text, UTF-8.
 * @param begin The stretch's first byte.
 * @param end The byte after the stretch.
 * @param found The occurrences, appended to.
 */
void brute_stripping_pass(
        const std::vector<Special_token>& tokens, const bool normalized, const std::string_view text,
        const std::size_t begin, const std::size_t end, std::vector<Cut_finder::Occurrence>& found)
{
    // The bytes at which the stretch's code points begin, its end last.
    std::vector<std::size_t> starts{};

    for (auto at{begin}; at < end;)
    {
        starts.push_back(at);

        const auto [code_point, length]{point_at(text, at)};

        at += length;
    }

    starts.push_back(end);

    const auto white_at{[&](const std::size_t point) {
        const auto [code_point, length]{point_at(text, starts[point])};

        return is_white_space(code_point);
    }};

    std::size_t previous_end{0};

    for (std::size_t point{0}; point + 1 < starts.size();)
    {
        std::optional<std::size_t> longest{};

        const auto rest{text.substr(starts[point], end - starts[point])};

        for (std::size_t index{0}; index < tokens.size(); ++index)
        {
            const auto& token{tokens[index]};

            const auto longer{!longest || token.spelling.size() > tokens[*longest].spelling.size()};

            if (token.normalized == normalized && rest.starts_with(token.spelling) && longer)
            {
                longest = index;
            }
        }

        if (!longest)
        {
            ++point;

            continue;
        }

        const auto& [spelling, id, marked, lstrip, rstrip]{tokens[*longest]};

        const auto found_end{std::ranges::find(starts, starts[point] + spelling.size())};

        const auto match_end{static_cast<std::size_t>(found_end - starts.begin())};

        auto first{point};

        while (lstrip && first > previous_end && white_at(first - 1))
        {
            --first;
        }

        auto last{match_end};

        while (rstrip && last + 1 < starts.size() && white_at(last))
        {
            ++last;
        }

        found.push_back({.begin = starts[first], .end = starts[last], .token = *longest, .at = starts[point]});

        previous_end = last;

        point = match_end;
    }
}

/**
 * @brief Returns whether a token marked rstrip and a token of its pass that begins with white space are cut out
 *        together, which read_tokenizer_json() refuses.
 * @param tokens The tokens.
 * @return True when such a pair is there.
 */
bool strips_into_another(const std::vector<Special_token>& tokens)
{
    const auto begins_white{[](const Special_token& token) {
        const auto [code_point, length]{point_at(token.spelling, 0)};

        return is_white_space(code_point);
    }};

    for (const auto& stripping : tokens)
    {
        const auto same_pass_white{[&](const Special_token& token) {
            return token.normalized == stripping.normalized && begins_white(token);
        }};

        if (stripping.rstrip && std::ranges::any_of(tokens, same_pass_white))
        {
            return true;
        }
    }

    return false;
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

            const auto froms{std::views::iota(0UZ, text.size() + 1)};

            constexpr std::array all_passes{
                    Cut_finder::Passes::both, Cut_finder::Passes::unmarked, Cut_finder::Passes::marked};

            for (const auto [from, passes] : std::views::cartesian_product(froms, all_passes))
            {
                const auto held{finder.held_from(text, from, passes)};

                ASSERT_EQ(held, brute_held_from(tokens, text, from, passes)) << text << " from " << from;
            }
        }
    }
}

TEST(Cut_finder_test, Tokens_that_strip_white_space_take_it_as_hugging_face_s_added_vocabulary_does_on_random_tokens)
{
    // The space, a tab and the ideographic space U+3000 beside letters, a mark and é, so that runs of white space of
    // one, two and three bytes stand on either side of the spellings and inside them.
    const std::vector<std::string_view> pieces{"a", "b", "<", " ", "\t", "\xE3\x80\x80", "é"};

    std::mt19937 random{47};

    std::bernoulli_distribution flag{0.5};

    std::size_t compared{0};

    for (std::size_t set{0}; set < 600; ++set)
    {
        auto tokens{random_tokens(random, pieces, 1 + set % 6)};

        for (auto& token : tokens)
        {
            token.lstrip = flag(random);

            token.rstrip = flag(random);
        }

        if (strips_into_another(tokens))
        {
            continue;
        }

        const Cut_finder finder{tokens};

        for (std::size_t count{0}; count < 40; ++count)
        {
            const auto text{random_string(random, pieces, 0, 12)};

            std::vector<Cut_finder::Occurrence> first_pass{};

            brute_stripping_pass(tokens, false, text, 0, text.size(), first_pass);

            std::vector<Cut_finder::Occurrence> expected{};

            std::size_t begin{0};

            for (const auto& occurrence : first_pass)
            {
                brute_stripping_pass(tokens, true, text, begin, occurrence.begin, expected);

                expected.push_back(occurrence);

                begin = occurrence.end;
            }

            brute_stripping_pass(tokens, true, text, begin, text.size(), expected);

            const auto found{finder.occurrences(text)};

            ASSERT_EQ(found.size(), expected.size()) << text;

            for (std::size_t index{0}; index < found.size(); ++index)
            {
                ASSERT_EQ(found[index].begin, expected[index].begin) << text;
                ASSERT_EQ(found[index].end, expected[index].end) << text;
                ASSERT_EQ(found[index].at, expected[index].at) << text;
                ASSERT_EQ(found[index].token, expected[index].token) << text;
            }

            ++compared;
        }
    }

    EXPECT_GE(compared, 8000U);
}
