#include "matisse/pretok/classes.hpp"

#include <algorithm>
#include <array>
#include <charconv>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <format>
#include <fstream>
#include <gtest/gtest.h>
#include <iterator>
#include <ranges>
#include <span>
#include <sstream>
#include <string>
#include <string_view>
#include <tuple>
#include <utility>
#include <vector>

#include <munch/regex/utf8.hpp>

#include "matisse/common/sha256.hpp"
#include "matisse/deepseek_coder/tokenizer.hpp"

using namespace matisse::pretok;

namespace
{
/**
 * @brief What the classes fixture holds, counted as it is checked.
 */
struct Fixture_counts
{
    /**
     * @brief The universe lines.
     */
    std::size_t universes{0};

    /**
     * @brief The class lines.
     */
    std::size_t classes{0};

    /**
     * @brief The ranges lines.
     */
    std::size_t ranges{0};

    /**
     * @brief The at lines, one per code point on either side of a change of class.
     */
    std::size_t points{0};
};

/**
 * @brief The classes fixture under check: whether the current universe is DeepSeek Coder's, and the counts of its lines
 *        so far.
 */
struct Fixture_check
{
    /**
     * @brief Whether the current universe is DeepSeek Coder's, false before the first universe line.
     */
    bool inside{};

    /**
     * @brief The lines checked so far, by kind.
     */
    Fixture_counts counts{};
};

/**
 * @brief A checked-in table of DeepSeek Coder's src: the file that holds it and its name there.
 */
struct Table
{
    /**
     * @brief The file, class_ranges.inc, bracket_ranges.inc or numeric_ranges.inc, empty for no table.
     */
    std::string_view source{};

    /**
     * @brief The table's name in the file.
     */
    std::string_view name{};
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
 * @brief Returns the UTF-8 encoding of a code point.
 * @param point The code point, a scalar value.
 * @return Its one to four bytes.
 */
std::string encoded(const char32_t point)
{
    if (point < 0x80)
    {
        return {static_cast<char>(point)};
    }

    if (point < 0x800)
    {
        return {static_cast<char>(0xC0 | (point >> 6)), static_cast<char>(0x80 | (point & 0x3F))};
    }

    if (point < 0x10000)
    {
        return {static_cast<char>(0xE0 | (point >> 12)), static_cast<char>(0x80 | ((point >> 6) & 0x3F)),
                static_cast<char>(0x80 | (point & 0x3F))};
    }

    return {static_cast<char>(0xF0 | (point >> 18)), static_cast<char>(0x80 | ((point >> 12) & 0x3F)),
            static_cast<char>(0x80 | ((point >> 6) & 0x3F)), static_cast<char>(0x80 | (point & 0x3F))};
}

/**
 * @brief Returns the lines of a checked-in table as the fixture digests them, "FIRST LAST\n" per range in lowercase
 *        hex.
 * @param table The table.
 * @return The lines, and how many ranges they hold.
 */
std::pair<std::string, std::size_t> table_lines(const Table& table)
{
    const auto& [source, name]{table};

    std::ifstream file{std::format("{}/libs/deepseek_coder/src/{}", SOURCE_DIR, source)};

    std::string lines{};

    std::size_t count{0};

    bool inside{};

    for (std::string line{}; std::getline(file, line);)
    {
        if (!inside)
        {
            inside = line.contains(std::format(" {}{{", name));

            continue;
        }

        unsigned long first{};

        unsigned long last{};

        const auto parsed{std::sscanf(line.c_str(), " {.first = 0x%lX, .last = 0x%lX}", &first, &last)};

        if (parsed != 2)
        {
            break;
        }

        lines += std::format("{:x} {:x}\n", first, last);

        ++count;
    }

    return {lines, count};
}

/**
 * @brief Checks a unicode line: DeepSeek Coder's class tables are generated from the version it names.
 * @param fields The line after its first word.
 * @param context The line.
 */
void expect_unicode(std::istringstream& fields, const std::string& context)
{
    std::string version{};

    fields >> version;

    EXPECT_EQ(matisse::deepseek_coder::pattern().alphabet.unicode_version, version) << context;
}

/**
 * @brief Starts a universe line's universe, DeepSeek Coder's when it names deepseek_coder.
 * @param check The fixture under check.
 * @param fields The line after its first word.
 */
void start_universe(Fixture_check& check, std::istringstream& fields)
{
    std::string name{};

    fields >> name;

    check.inside = name == "deepseek_coder";

    if (check.inside)
    {
        ++check.counts.universes;
    }
}

/**
 * @brief Checks a class line: the class at its index has the symbol it names, written in hex.
 * @param check The fixture under check.
 * @param fields The line after its first word.
 * @param context The line.
 */
void expect_class(Fixture_check& check, std::istringstream& fields, const std::string& context)
{
    std::size_t index{};

    std::string symbol{};

    fields >> index >> symbol;

    EXPECT_EQ(std::string{matisse::deepseek_coder::pattern().alphabet.symbols.at(index)}, bytes_of(symbol)) << context;

    ++check.counts.classes;
}

/**
 * @brief Returns the checked-in table of a set a ranges line names.
 * @param name The set's name in the fixture: letters, punctuation, white_space, numeric, `char::is_numeric`, or
 *        bracket_letters, bracket_punctuation or bracket_white_space, the letters, punctuation and white space of the
 *        bracket.
 * @return The table, with no source for any other name.
 */
Table table_named(const std::string_view name)
{
    constexpr std::array<std::pair<std::string_view, Table>, 7> tables{{
            {"letters", {.source = "class_ranges.inc", .name = "letter_ranges"}},
            {"punctuation", {.source = "class_ranges.inc", .name = "punctuation_ranges"}},
            {"white_space", {.source = "class_ranges.inc", .name = "white_space_ranges"}},
            {"numeric", {.source = "numeric_ranges.inc", .name = "numeric_ranges"}},
            {"bracket_letters", {.source = "bracket_ranges.inc", .name = "bracket_letter_ranges"}},
            {"bracket_punctuation", {.source = "bracket_ranges.inc", .name = "bracket_punctuation_ranges"}},
            {"bracket_white_space", {.source = "bracket_ranges.inc", .name = "bracket_white_space_ranges"}},
    }};

    const auto found{std::ranges::find(tables, name, &std::pair<std::string_view, Table>::first)};

    if (found == tables.end())
    {
        return {};
    }

    const auto& [found_name, table]{*found};

    return table;
}

/**
 * @brief Checks a ranges line: DeepSeek Coder's checked-in table of the set it names, the letters, the punctuation, the
 *        white space, `char::is_numeric`, or the bracket's letters, punctuation or white space, holds its number of
 *        ranges and its digest.
 * @param check The fixture under check.
 * @param fields The line after its first word.
 * @param context The line.
 */
void expect_ranges(Fixture_check& check, std::istringstream& fields, const std::string& context)
{
    std::string name{};

    std::size_t count{};

    std::string digest{};

    fields >> name >> count >> digest;

    const auto table{table_named(name)};

    ASSERT_FALSE(table.source.empty()) << context;

    const auto [lines, ranges]{table_lines(table)};

    EXPECT_EQ(ranges, count) << context;
    EXPECT_EQ(matisse::common::sha256(lines), digest) << context;

    ++check.counts.ranges;
}

/**
 * @brief Checks an at line: the code point it names in hex is of the class at its index.
 * @param check The fixture under check.
 * @param fields The line after its first word.
 * @param context The line.
 */
void expect_point(Fixture_check& check, std::istringstream& fields, const std::string& context)
{
    std::string point_field{};

    std::size_t index{};

    fields >> point_field >> index;

    std::uint32_t point{};

    std::ignore = std::from_chars(point_field.data(), point_field.data() + point_field.size(), point, 16);

    const auto classes{classes_of(matisse::deepseek_coder::pattern().alphabet, encoded(point))};

    ASSERT_EQ(classes.size(), 1U) << context;
    EXPECT_EQ(classes.front(), index) << context;

    ++check.counts.points;
}

/**
 * @brief Checks one fixture line against DeepSeek Coder's tables and classes, a comment or blank line checking nothing
 *        and a line of another universe skipped.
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

    if (kind == "unicode")
    {
        expect_unicode(fields, line);
    }
    else if (kind == "universe")
    {
        start_universe(check, fields);
    }
    else if (!check.inside)
    {
        return;
    }
    else if (kind == "class")
    {
        expect_class(check, fields, line);
    }
    else if (kind == "ranges")
    {
        expect_ranges(check, fields, line);
    }
    else if (kind == "at")
    {
        expect_point(check, fields, line);
    }
    else
    {
        ADD_FAILURE() << "unknown fixture line: " << line;
    }
}

/**
 * @brief Returns whether a table of ranges, ascending and apart, holds a code point.
 * @param ranges The table.
 * @param point The code point.
 * @return True when a range holds it.
 */
bool holds(const std::span<const munch::regex::utf8::Code_point_range> ranges, const char32_t point)
{
    const auto above{std::ranges::upper_bound(ranges, point, {}, &munch::regex::utf8::Code_point_range::first)};

    if (above == ranges.begin())
    {
        return false;
    }

    return point <= std::prev(above)->last;
}

/**
 * @brief Returns the symbol of a code point's class as the alphabet defines it, searching every set in turn: the symbol
 *        of the first set holding it, or the symbol of everything else.
 * @param alphabet The alphabet.
 * @param point The code point.
 * @return The symbol.
 */
char symbol_of(const Alphabet& alphabet, const char32_t point)
{
    for (const auto& [symbol, ranges] : alphabet.sets)
    {
        if (holds(ranges, point))
        {
            return symbol;
        }
    }

    return alphabet.other;
}

} // namespace

TEST(Classes_test,
     Deepseek_coder_has_its_class_count_and_symbols_and_a_symbol_with_an_ascii_member_is_a_member_of_its_class)
{
    const auto alphabet{matisse::deepseek_coder::pattern().alphabet};

    const auto symbols{alphabet.symbols};

    EXPECT_EQ(symbols.size(), 10U);
    EXPECT_EQ(symbols, "\t\n!#$%&'0A");

    // Everything else and the four classes with no ASCII member are written by stand-ins, bytes of the punctuation and
    // of everything else, and read here by their least code points: U+0000 a control, and the bracket's U+0800 a
    // letter, U+0816 a mark, of everything else, U+0830 a punctuation and U+1680 a white space. U+0000 is given with
    // the view's length.
    const std::string_view members{"\t\n!\0\u0800\u0816\u0830\u16800A", 18};

    const auto classes{classes_of(alphabet, members)};

    ASSERT_EQ(classes.size(), symbols.size());

    for (std::size_t index{0}; index < classes.size(); ++index)
    {
        EXPECT_EQ(classes[index], index) << symbols[index];
    }

    const auto punctuation{static_cast<Class_t>(symbols.find('!'))};

    const auto other{static_cast<Class_t>(symbols.find('#'))};

    EXPECT_EQ(
            classes_of(alphabet, "#$%&'"),
            (std::vector<Class_t>{punctuation, other, punctuation, punctuation, punctuation}));
}

TEST(Classes_test, The_bracket_s_white_space_letters_and_punctuation_are_classes_apart_and_its_numbers_are_numbers)
{
    const auto alphabet{matisse::deepseek_coder::pattern().alphabet};

    // The bracket's first letter, a mark, a punctuation, the Ogham space and the ideographic space, its ideographs and
    // Hangul, an unassigned code point and a Devanagari digit, and beside the bracket a symbol and an ideograph.
    const auto classes{
            classes_of(alphabet, "\u0800\u0816\u0830\u1680\u3000\u4E00\u9FA5\uAC00\uD7FF\u0966\u07FF\u9FA6")};

    const auto letter{static_cast<Class_t>(alphabet.symbols.find('$'))};
    const auto other{static_cast<Class_t>(alphabet.symbols.find('%'))};
    const auto punctuation{static_cast<Class_t>(alphabet.symbols.find('&'))};
    const auto white_space{static_cast<Class_t>(alphabet.symbols.find('\''))};
    const auto number{static_cast<Class_t>(alphabet.symbols.find('0'))};
    const auto outside_other{static_cast<Class_t>(alphabet.symbols.find('#'))};
    const auto outside_letter{static_cast<Class_t>(alphabet.symbols.find('A'))};

    EXPECT_EQ(
            classes, (std::vector<Class_t>{
                             letter, other, punctuation, white_space, white_space, letter, letter, letter, other,
                             number, outside_other, outside_letter}));
}

TEST(Classes_test, The_tables_and_the_classes_give_the_reference_answers_at_every_change_of_class_of_the_fixture)
{
    std::ifstream file{std::string{SOURCE_DIR} + "/libs/pretok/tests/data/classes_reference.txt"};

    ASSERT_TRUE(file.is_open());

    Fixture_check check{};

    for (std::string line{}; std::getline(file, line);)
    {
        expect_fixture_line(check, line);
    }

    EXPECT_EQ(check.counts.universes, 1U);
    EXPECT_EQ(check.counts.classes, 10U);
    EXPECT_EQ(check.counts.ranges, 7U);
    EXPECT_EQ(check.counts.points, 3227U);
}

TEST(Classes_test, The_class_table_gives_every_scalar_value_the_symbol_of_the_first_set_holding_it)
{
    const auto alphabet{matisse::deepseek_coder::pattern().alphabet};

    // Every scalar value once, in order, so that the table's ASCII path and its blocks are read at every code point.
    std::string text{};

    std::vector<char32_t> points{};

    for (char32_t point{0}; point < 0x110000; ++point)
    {
        if (point >= 0xD800 && point <= 0xDFFF)
        {
            continue;
        }

        text += encoded(point);

        points.push_back(point);
    }

    const Class_table table{alphabet};

    const auto symbols{table.symbols(text)};

    ASSERT_EQ(points.size(), 1112064U);
    ASSERT_EQ(symbols.size(), points.size());

    for (const auto [index, point] : std::views::enumerate(points))
    {
        const auto expected{symbol_of(alphabet, point)};

        ASSERT_EQ(symbols[static_cast<std::size_t>(index)], expected)
                << std::format("U+{:04X}", static_cast<std::uint32_t>(point));
    }
}
