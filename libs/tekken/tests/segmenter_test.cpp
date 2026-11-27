#include "matisse/pretok/segmenter.hpp"

#include <algorithm>
#include <array>
#include <charconv>
#include <cstddef>
#include <cstdint>
#include <fstream>
#include <gtest/gtest.h>
#include <random>
#include <sstream>
#include <string>
#include <string_view>
#include <tuple>
#include <utility>
#include <vector>

#include "matisse/tekken/tokenizer.hpp"

using namespace matisse::pretok;

namespace
{
/**
 * @brief What the segmentation fixture holds, counted as it is checked.
 */
struct Fixture_counts
{
    /**
     * @brief The universe lines.
     */
    std::size_t universes{0};

    /**
     * @brief The segment lines, one per class string.
     */
    std::size_t segments{0};

    /**
     * @brief The corpus lines, which the corpus probe checks.
     */
    std::size_t corpora{0};
};

/**
 * @brief The segmentation fixture under check: Tekken's segmenter, whether the current universe is Tekken's, and the
 *        counts of its lines so far.
 */
struct Fixture_check
{
    /**
     * @brief Tekken's segmenter.
     */
    Segmenter segmenter{matisse::tekken::pattern()};

    /**
     * @brief Whether the current universe is Tekken's, false before the first universe line.
     */
    bool inside{};

    /**
     * @brief The lines checked so far, by kind.
     */
    Fixture_counts counts{};
};

/**
 * @brief Returns the bytes a lowercase hex field spells, two digits per byte, "-" spelling the empty text.
 * @param field The hex digits.
 * @return The bytes.
 */
std::string bytes_of(const std::string_view field)
{
    std::string bytes{};

    if (field == "-")
    {
        return bytes;
    }

    for (std::size_t at{0}; at + 1 < field.size(); at += 2)
    {
        unsigned value{};

        std::ignore = std::from_chars(field.data() + at, field.data() + at + 2, value, 16);

        bytes += static_cast<char>(value);
    }

    return bytes;
}

/**
 * @brief Returns the text a class string stands for: every symbol of a class with an ASCII member is one of its
 *        members, and each of the four symbols of the classes with none is replaced by its class's least code point.
 * @param symbols The class string.
 * @return The text, well-formed UTF-8.
 */
std::string text_of(const std::string_view symbols)
{
    std::string text{};

    constexpr std::array<std::pair<char, std::string_view>, 4> least{{
            {'#', "\u00AA"},
            {'$', "\u01C5"},
            {'%', "\u02B0"},
            {'&', "\u0300"},
    }};

    for (const auto symbol : symbols)
    {
        const auto found{std::ranges::find(least, symbol, &std::pair<char, std::string_view>::first)};

        if (found == least.end())
        {
            text += symbol;

            continue;
        }

        const auto& [found_symbol, spelling]{*found};

        text += spelling;
    }

    return text;
}

/**
 * @brief Returns the code point offsets of byte offsets into a UTF-8 text.
 * @param text The text.
 * @param ends The byte offsets, each at the start of a code point or the text's end.
 * @return The offsets in code points.
 */
std::vector<std::size_t> points_of(const std::string_view text, const std::vector<std::size_t>& ends)
{
    const auto begins_one{[](const char byte) { return (static_cast<unsigned char>(byte) & 0xC0U) != 0x80U; }};

    std::vector<std::size_t> points{};

    for (const auto end : ends)
    {
        const auto prefix{text.substr(0, end)};

        const auto prefix_points{std::ranges::count_if(prefix, begins_one)};

        points.push_back(static_cast<std::size_t>(prefix_points));
    }

    return points;
}

/**
 * @brief Returns the UTF-8 sequence of a code point.
 * @param point The code point, a scalar value.
 * @return Its one to four bytes.
 */
std::string utf8_of(const char32_t point)
{
    std::string bytes{};

    if (point < 0x80)
    {
        bytes += static_cast<char>(point);
    }
    else if (point < 0x800)
    {
        bytes += static_cast<char>(0xC0U | (point >> 6U));
        bytes += static_cast<char>(0x80U | (point & 0x3FU));
    }
    else if (point < 0x10000)
    {
        bytes += static_cast<char>(0xE0U | (point >> 12U));
        bytes += static_cast<char>(0x80U | ((point >> 6U) & 0x3FU));
        bytes += static_cast<char>(0x80U | (point & 0x3FU));
    }
    else
    {
        bytes += static_cast<char>(0xF0U | (point >> 18U));
        bytes += static_cast<char>(0x80U | ((point >> 12U) & 0x3FU));
        bytes += static_cast<char>(0x80U | ((point >> 6U) & 0x3FU));
        bytes += static_cast<char>(0x80U | (point & 0x3FU));
    }

    return bytes;
}

/**
 * @brief Returns a seeded random text of code points drawn in runs from ASCII, its white space and punctuation among
 *        them, and from several scripts, marks, spaces and the emoji outside it.
 * @param random The random sequence.
 * @param runs The number of runs joined.
 * @return The text, well-formed UTF-8.
 */
std::string random_text(std::mt19937& random, const std::size_t runs)
{
    // The line feed and the tab, the space, punctuation, the apostrophe, digits and letters of ASCII; Latin-1 with the
    // no-break space, Greek, Cyrillic, Arabic, Devanagari, combining marks, general punctuation and its spaces, kana,
    // CJK and the emoji.
    constexpr std::array<std::pair<char32_t, char32_t>, 17> ranges{
            {{0x09, 0x0D},
             {0x20, 0x20},
             {0x21, 0x2F},
             {0x27, 0x27},
             {0x30, 0x39},
             {0x41, 0x5A},
             {0x61, 0x7A},
             {0xA0, 0xFF},
             {0x391, 0x3C9},
             {0x410, 0x44F},
             {0x621, 0x64A},
             {0x905, 0x939},
             {0x300, 0x36F},
             {0x2000, 0x206F},
             {0x3041, 0x3096},
             {0x4E00, 0x4FFF},
             {0x1F600, 0x1F64F}}};

    std::uniform_int_distribution<std::size_t> range{0, ranges.size() - 1};

    std::uniform_int_distribution<std::size_t> run_length{1, 5};

    std::string text{};

    for (std::size_t run{0}; run < runs; ++run)
    {
        const auto [first, last]{ranges[range(random)]};

        std::uniform_int_distribution<std::uint32_t> point{first, last};

        for (auto left{run_length(random)}; left > 0; --left)
        {
            text += utf8_of(point(random));
        }
    }

    return text;
}

/**
 * @brief Returns the end of every piece of a text as the segmenter's piece_end() finds them, one after another from the
 *        text's start.
 * @param segmenter The segmenter.
 * @param text The text, well-formed UTF-8.
 * @return The byte offset after each piece, ascending.
 */
std::vector<std::size_t> walked(const Segmenter& segmenter, const std::string_view text)
{
    std::vector<std::size_t> ends{};

    for (std::size_t start{0}; start < text.size();)
    {
        start = segmenter.piece_end(text, start);

        ends.push_back(start);
    }

    return ends;
}

/**
 * @brief Starts a universe line's universe, Tekken's when it names tekken.
 * @param check The fixture under check.
 * @param fields The line after its first word.
 */
void start_universe(Fixture_check& check, std::istringstream& fields)
{
    std::string name{};

    fields >> name;

    check.inside = name == "tekken";

    if (check.inside)
    {
        ++check.counts.universes;
    }
}

/**
 * @brief Checks a segment line: Tekken's segmenter ends the pieces of the text its class string, written in hex, stands
 *        for at its offsets, counted in code points.
 * @param check The fixture under check.
 * @param fields The line after its first word.
 * @param context The line.
 */
void expect_segment(Fixture_check& check, std::istringstream& fields, const std::string& context)
{
    std::string text{};

    fields >> text;

    std::vector<std::size_t> ends{};

    for (std::size_t end{}; fields >> end;)
    {
        ends.push_back(end);
    }

    const auto spelled{text_of(bytes_of(text))};

    EXPECT_EQ(points_of(spelled, check.segmenter.boundaries(spelled)), ends) << context;
    EXPECT_EQ(points_of(spelled, walked(check.segmenter, spelled)), ends) << context;

    ++check.counts.segments;
}

/**
 * @brief Checks one fixture line against Tekken's segmenter, a comment or blank line checking nothing, a line of
 *        another universe skipped and a corpus line only counted.
 * @param check The fixture under check.
 * @param line The line.
 */
void expect_fixture_line(Fixture_check& check, const std::string& line)
{
    std::istringstream fields{line};

    std::string kind{};

    if (!(fields >> kind) || kind.starts_with('#'))
    {
        return;
    }

    if (kind == "universe")
    {
        start_universe(check, fields);
    }
    else if (!check.inside)
    {
        return;
    }
    else if (kind == "corpus")
    {
        ++check.counts.corpora;
    }
    else if (kind == "segment")
    {
        expect_segment(check, fields, line);
    }
    else
    {
        ADD_FAILURE() << "unknown fixture line: " << line;
    }
}

} // namespace

TEST(Segmenter_test, Tekken_ends_the_pieces_of_a_text_where_its_engine_does)
{
    const Segmenter tekken{matisse::tekken::pattern()};

    // Tekken ends a run of white space at its last line feed, parts a contraction from its word in either case, reads
    // every number alone, takes slashes after a line break and splits a word where lower case turns upper.
    EXPECT_EQ(tekken.boundaries("a \n\t b"), (std::vector<std::size_t>{1, 3, 4, 6}));
    EXPECT_EQ(tekken.boundaries("don't DON'T"), (std::vector<std::size_t>{3, 5, 9, 11}));
    EXPECT_EQ(tekken.boundaries("1234567"), (std::vector<std::size_t>{1, 2, 3, 4, 5, 6, 7}));
    EXPECT_EQ(tekken.boundaries("x  "), (std::vector<std::size_t>{1, 3}));
    EXPECT_EQ(tekken.boundaries("a/\n/b"), (std::vector<std::size_t>{1, 4, 5}));
    EXPECT_EQ(tekken.boundaries("helloWorld \u01C5a"), (std::vector<std::size_t>{5, 10, 14}));
}

TEST(Segmenter_test, The_boundaries_are_byte_offsets_into_the_text)
{
    const Segmenter tekken{matisse::tekken::pattern()};

    EXPECT_EQ(tekken.boundaries("\u00A0\u00A0x"), (std::vector<std::size_t>{2, 5}));
}

TEST(Segmenter_test, Piece_end_finds_the_boundaries_one_at_a_time_on_text_inside_and_outside_ASCII)
{
    const Segmenter tekken{matisse::tekken::pattern()};

    // White space runs before letters, digits and a line feed, contractions, letters of five scripts, a no-break space,
    // a combining mark and an emoji, the texts ending in a space, a letter, a line feed and punctuation.
    constexpr std::array<std::string_view, 6> texts{
            "Hello  world\n\n  don't DON'T 1234567 x  ",
            "h\u00E9llo w\u00F6rld \u65E5\u672C\u8A9E \u043F\u0440\u0438\u0432\u0435\u0442",
            "\u00A0\u00A0x\u0301 \U0001F600's  \t\r\n",
            " \u0645\u0631\u062D\u0628\u0627 12 \u0928\u092E\u0938\u094D\u0924\u0947!",
            "a",
            "   "};

    for (const auto text : texts)
    {
        EXPECT_EQ(walked(tekken, text), tekken.boundaries(text)) << text;
    }
}

TEST(Segmenter_test, Piece_end_finds_the_boundaries_one_at_a_time_on_seeded_random_texts_of_several_scripts)
{
    const Segmenter tekken{matisse::tekken::pattern()};

    std::mt19937 random{17};

    for (std::size_t count{0}; count < 2000; ++count)
    {
        const auto text{random_text(random, 12)};

        EXPECT_EQ(walked(tekken, text), tekken.boundaries(text)) << text;
    }
}

TEST(Segmenter_test, The_segmenter_gives_the_engine_s_segmentation_of_every_class_string_of_the_fixture)
{
    std::ifstream file{std::string{SOURCE_DIR} + "/libs/pretok/tests/data/segmentation_reference.txt"};

    ASSERT_TRUE(file.is_open());

    Fixture_check check{};

    for (std::string line{}; std::getline(file, line);)
    {
        expect_fixture_line(check, line);
    }

    EXPECT_EQ(check.counts.universes, 1U);
    EXPECT_EQ(check.counts.segments, 30941U);
    EXPECT_EQ(check.counts.corpora, 3U);
}
