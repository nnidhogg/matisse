#include "matisse/normalize/nfc.hpp"

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <format>
#include <fstream>
#include <gtest/gtest.h>
#include <iterator>
#include <map>
#include <optional>
#include <random>
#include <set>
#include <sstream>
#include <stdexcept>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#include "matisse/common/sha256.hpp"

using namespace matisse::normalize;

namespace
{
/**
 * @brief The 9.0.0 database as the reference reads it: the class of every code point of a nonzero class, the canonical
 *        mapping of every code point that has one, and the code points CompositionExclusions.txt lists.
 */
struct Database
{
    /**
     * @brief The canonical combining classes, zero left out.
     */
    std::map<char32_t, int> classes{};

    /**
     * @brief The canonical mappings, one level each.
     */
    std::map<char32_t, std::vector<char32_t>> mappings{};

    /**
     * @brief The code points CompositionExclusions.txt lists.
     */
    std::set<char32_t> listed_exclusions{};
};

/**
 * @brief Returns the path of a file of the 9.0.0 database in the tests' data directory.
 * @param name The file's name.
 * @return The path.
 */
std::string data_path(const std::string_view name)
{
    return std::format("{}/libs/normalize/tests/data/{}", SOURCE_DIR, name);
}

/**
 * @brief Returns the whole of a file.
 * @param path The file's path.
 * @return Its bytes.
 */
std::string contents(const std::string& path)
{
    std::ifstream stream{path, std::ios::binary};

    return {std::istreambuf_iterator<char>{stream}, std::istreambuf_iterator<char>{}};
}

/**
 * @brief Returns the fields of a line split at a separator.
 * @param line The line.
 * @param separator The separator.
 * @return The fields, empty ones among them.
 */
std::vector<std::string> fields_of(const std::string& line, const char separator)
{
    std::vector<std::string> fields{};

    std::string field{};

    std::istringstream stream{line};

    while (std::getline(stream, field, separator))
    {
        fields.push_back(field);
    }

    if (!line.empty() && line.back() == separator)
    {
        fields.emplace_back();
    }

    return fields;
}

/**
 * @brief Returns the code points a field of space-separated hex numbers spells.
 * @param field The field.
 * @return The code points.
 */
std::vector<char32_t> points_of(const std::string& field)
{
    std::vector<char32_t> points{};

    std::istringstream stream{field};

    for (std::string hex{}; stream >> hex;)
    {
        const auto value{std::stoul(hex, nullptr, 16)};

        points.push_back(static_cast<char32_t>(value));
    }

    return points;
}

/**
 * @brief Returns the 9.0.0 database read from UnicodeData.txt and CompositionExclusions.txt.
 * @return The database, read once for every test of this file.
 */
const Database& database()
{
    static const Database read{[] {
        Database database{};

        std::ifstream data{data_path("UnicodeData.txt")};

        for (std::string line{}; std::getline(data, line);)
        {
            const auto fields{fields_of(line, ';')};

            const auto point{static_cast<char32_t>(std::stoul(fields[0], nullptr, 16))};

            const auto combining{std::stoi(fields[3])};

            if (combining != 0)
            {
                database.classes[point] = combining;
            }

            const auto& mapping{fields[5]};

            if (!mapping.empty() && !mapping.starts_with('<'))
            {
                database.mappings[point] = points_of(mapping);
            }
        }

        std::ifstream exclusions{data_path("CompositionExclusions.txt")};

        for (std::string line{}; std::getline(exclusions, line);)
        {
            const auto data_part{line.substr(0, line.find('#'))};

            const auto points{points_of(data_part)};

            database.listed_exclusions.insert(points.begin(), points.end());
        }

        return database;
    }()};

    return read;
}

/**
 * @brief Returns a code point's canonical combining class in the reference's database.
 * @param point The code point.
 * @return The class.
 */
int class_of(const char32_t point)
{
    const auto& classes{database().classes};

    const auto found{classes.find(point)};

    if (found == classes.end())
    {
        return 0;
    }

    const auto& [key, combining_class]{*found};

    return combining_class;
}

/**
 * @brief Returns the full canonical decomposition of a code point, as UAX #15 defines it: a Hangul syllable split by
 *        the arithmetic of the standard's section 3.12, any other code point's mapping decomposed again, part by part.
 * @param point The code point.
 * @return The decomposition.
 */
std::vector<char32_t> reference_decomposition(const char32_t point)
{
    constexpr char32_t syllables{0xAC00};
    constexpr char32_t syllable_count{11172};

    if (point >= syllables && point < syllables + syllable_count)
    {
        const auto index{point - syllables};

        std::vector<char32_t> parts{0x1100 + index / 588, 0x1161 + index % 588 / 28};

        if (index % 28 != 0)
        {
            parts.push_back(0x11A7 + index % 28);
        }

        return parts;
    }

    const auto& mappings{database().mappings};

    const auto found{mappings.find(point)};

    if (found == mappings.end())
    {
        return {point};
    }

    const auto& [key, mapping]{*found};

    std::vector<char32_t> parts{};

    for (const auto part : mapping)
    {
        const auto inner{reference_decomposition(part)};

        parts.insert(parts.end(), inner.begin(), inner.end());
    }

    return parts;
}

/**
 * @brief Returns whether a code point is excluded from composition, Full_Composition_Exclusion as UAX #44 derives it:
 *        listed in CompositionExclusions.txt, a singleton, or a non-starter decomposition.
 * @param point The code point.
 * @return True when it is.
 */
bool excluded(const char32_t point)
{
    const auto& [classes, mappings, listed]{database()};

    const auto found{mappings.find(point)};

    if (found == mappings.end())
    {
        return false;
    }

    const auto& [key, mapping]{*found};

    const auto non_starter{class_of(point) != 0 || class_of(mapping.front()) != 0};

    return listed.contains(point) || mapping.size() == 1 || non_starter;
}

/**
 * @brief Returns the primary composite of two code points, as UAX #15 defines it: a Hangul leading consonant and vowel,
 *        an LV syllable and a trailing consonant, or a code point whose canonical mapping is the pair and which is not
 *        excluded from composition.
 * @param first The first code point.
 * @param second The second.
 * @return The composite, std::nullopt when there is none.
 */
std::optional<char32_t> reference_composite(const char32_t first, const char32_t second)
{
    if (first >= 0x1100 && first < 0x1113 && second >= 0x1161 && second < 0x1176)
    {
        return 0xAC00 + ((first - 0x1100) * 21 + (second - 0x1161)) * 28;
    }

    const auto lv{first >= 0xAC00 && first < 0xAC00 + 11172 && (first - 0xAC00) % 28 == 0};

    if (lv && second > 0x11A7 && second < 0x11C3)
    {
        return first + (second - 0x11A7);
    }

    // The composites of a pair, every code point whose mapping it is, indexed once.
    static const auto composites{[] {
        std::map<std::pair<char32_t, char32_t>, char32_t> pairs{};

        for (const auto& [point, mapping] : database().mappings)
        {
            if (mapping.size() == 2 && !excluded(point))
            {
                pairs.emplace(std::pair{mapping[0], mapping[1]}, point);
            }
        }

        return pairs;
    }()};

    const auto found{composites.find({first, second})};

    if (found == composites.end())
    {
        return std::nullopt;
    }

    const auto& [key, composite]{*found};

    return composite;
}

/**
 * @brief Returns the NFC of code points as UAX #15 states it, written plainly: the full canonical decomposition of
 *        each, the canonical ordering by exchanging every adjacent pair of nonzero classes out of order until none is,
 *        and the canonical composition, each code point composed with the last starter before it when nothing between
 *        them is of class zero or of a class at least its own.
 * @param points The code points.
 * @return The NFC.
 */
std::vector<char32_t> reference_nfc(const std::vector<char32_t>& points)
{
    std::vector<char32_t> sequence{};

    for (const auto point : points)
    {
        const auto parts{reference_decomposition(point)};

        sequence.insert(sequence.end(), parts.begin(), parts.end());
    }

    for (auto exchanged{true}; exchanged;)
    {
        exchanged = false;

        for (std::size_t at{0}; at + 1 < sequence.size(); ++at)
        {
            const auto left{class_of(sequence[at])};

            const auto right{class_of(sequence[at + 1])};

            if (right != 0 && left > right)
            {
                std::swap(sequence[at], sequence[at + 1]);

                exchanged = true;
            }
        }
    }

    for (std::size_t at{1}; at < sequence.size();)
    {
        auto starter{at};

        while (starter > 0 && class_of(sequence[starter - 1]) != 0)
        {
            --starter;
        }

        if (starter == 0 && class_of(sequence[0]) != 0)
        {
            ++at;

            continue;
        }

        --starter;

        const auto current{class_of(sequence[at])};

        const auto blocks{[&](const char32_t between) {
            const auto between_class{class_of(between)};

            return between_class == 0 || between_class >= current;
        }};

        const auto first_between{sequence.begin() + static_cast<std::ptrdiff_t>(starter) + 1};

        const auto blocked{std::any_of(first_between, sequence.begin() + static_cast<std::ptrdiff_t>(at), blocks)};

        const auto composite{blocked ? std::nullopt : reference_composite(sequence[starter], sequence[at])};

        if (!composite)
        {
            ++at;

            continue;
        }

        sequence[starter] = *composite;

        sequence.erase(sequence.begin() + static_cast<std::ptrdiff_t>(at));
    }

    return sequence;
}

/**
 * @brief Returns the UTF-8 encoding of code points.
 * @param points The code points, Unicode scalar values.
 * @return The bytes.
 */
std::string utf8_of(const std::vector<char32_t>& points)
{
    std::string bytes{};

    for (const auto point : points)
    {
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
    }

    return bytes;
}

/**
 * @brief Returns the code points the composition tests draw from: every part of every primary composite, every code
 *        point of a nonzero class, the Hangul jamo and a syllable of each shape, a code point excluded from composition
 *        of each kind, letters and a space.
 * @return The code points, each once.
 */
std::vector<char32_t> drawn_points()
{
    std::set<char32_t> points{U'a',   U'e',   U'A',   U' ',   0x1100, 0x1112, 0x1161, 0x1175, 0x11A7, 0x11A8,
                              0x11C2, 0xAC00, 0xAC01, 0xD7A3, 0x0958, 0x2126, 0x0344, 0x0F73, 0x212B, 0x00C5};

    for (const auto& [point, mapping] : database().mappings)
    {
        if (mapping.size() == 2)
        {
            points.insert(mapping.begin(), mapping.end());

            points.insert(point);
        }
    }

    for (const auto& [point, combining] : database().classes)
    {
        points.insert(point);
    }

    return {points.begin(), points.end()};
}

/**
 * @brief Returns seeded random sequences of the drawn code points, one to a bound long, so that starters, marks of
 *        every class in and out of order and the parts of composites stand together.
 * @param seed The seed.
 * @param count The number of sequences.
 * @param longest The longest sequence.
 * @return The sequences.
 */
std::vector<std::vector<char32_t>> drawn_sequences(
        const std::uint32_t seed, const std::size_t count, const std::size_t longest)
{
    const auto points{drawn_points()};

    std::mt19937 random{seed};

    std::uniform_int_distribution<std::size_t> pick{0, points.size() - 1};

    std::uniform_int_distribution<std::size_t> length{1, longest};

    std::vector<std::vector<char32_t>> sequences{};

    for (std::size_t made{0}; made < count; ++made)
    {
        std::vector<char32_t> sequence{};

        for (auto left{length(random)}; left > 0; --left)
        {
            sequence.push_back(points[pick(random)]);
        }

        sequences.push_back(std::move(sequence));
    }

    return sequences;
}

/**
 * @brief Returns whether a code point begins a boundary by the reference: of class zero, not excluded from composition
 *        and the second part of no composite, which is NFC_Quick_Check Yes among the starters.
 * @param point The code point.
 * @return True when it does.
 */
bool reference_boundary(const char32_t point)
{
    // The second part of every composite, the Hangul vowels and trailing consonants among them.
    static const auto seconds{[] {
        std::set<char32_t> found{};

        for (const auto& [point, mapping] : database().mappings)
        {
            if (mapping.size() == 2 && !excluded(point))
            {
                found.insert(mapping[1]);
            }
        }

        for (char32_t jamo{0x1161}; jamo < 0x1176; ++jamo)
        {
            found.insert(jamo);
        }

        for (char32_t jamo{0x11A8}; jamo < 0x11C3; ++jamo)
        {
            found.insert(jamo);
        }

        return found;
    }()};

    return class_of(point) == 0 && !excluded(point) && !seconds.contains(point);
}

} // namespace

TEST(Nfc_test, The_tables_are_generated_from_the_9_0_0_database_the_tests_hold)
{
    const auto tables{contents(std::format("{}/libs/normalize/src/normalization_tables.inc", SOURCE_DIR))};

    EXPECT_TRUE(tables.contains("from the Unicode 9.0.0 database")) << tables.substr(0, 200);

    for (const std::string_view name : {"UnicodeData.txt", "CompositionExclusions.txt"})
    {
        const auto path{data_path(name)};

        const auto digest{matisse::common::sha256(contents(path))};

        EXPECT_TRUE(tables.contains(std::format("9.0.0/ucd/{}\n// Source SHA-256: {}", name, digest))) << name;
    }
}

TEST(Nfc_test, Every_scalar_value_alone_is_composed_as_the_reference_composes_it)
{
    std::size_t changed{0};

    for (char32_t point{0}; point < 0x110000; ++point)
    {
        if (point >= 0xD800 && point <= 0xDFFF)
        {
            continue;
        }

        const std::vector<char32_t> alone{point};

        const auto expected{utf8_of(reference_nfc(alone))};

        const auto text{utf8_of(alone)};

        ASSERT_EQ(nfc(text), expected) << std::format("U+{:04X}", static_cast<std::uint32_t>(point));

        changed += expected != text ? 1 : 0;
    }

    // The singletons, the composites excluded from composition and the non-starter decompositions, the 1,120 code
    // points of Full_Composition_Exclusion.
    EXPECT_EQ(changed, 1120U);
}

TEST(Nfc_test, Seeded_sequences_of_starters_marks_and_the_parts_of_composites_are_composed_as_the_reference_composes)
{
    for (const auto& sequence : drawn_sequences(41, 200000, 8))
    {
        const auto text{utf8_of(sequence)};

        ASSERT_EQ(nfc(text), utf8_of(reference_nfc(sequence))) << text;
    }
}

TEST(Nfc_test, Every_line_of_the_normalization_test_of_9_0_0_holds_for_nfc)
{
    std::ifstream file{data_path("NormalizationTest.txt")};

    ASSERT_TRUE(file.is_open());

    std::size_t lines{0};

    for (std::string line{}; std::getline(file, line);)
    {
        if (line.empty() || line.starts_with('#') || line.starts_with('@'))
        {
            continue;
        }

        const auto before_comment{line.substr(0, line.find('#'))};

        const auto columns{fields_of(before_comment, ';')};

        ASSERT_GE(columns.size(), 5U) << line;

        std::vector<std::string> texts{};

        for (std::size_t column{0}; column < 5; ++column)
        {
            const auto points{points_of(columns[column])};

            texts.push_back(utf8_of(points));
        }

        // c2 == NFC(c1) == NFC(c2) == NFC(c3), and c4 == NFC(c4) == NFC(c5).
        EXPECT_EQ(nfc(texts[0]), texts[1]) << line;
        EXPECT_EQ(nfc(texts[1]), texts[1]) << line;
        EXPECT_EQ(nfc(texts[2]), texts[1]) << line;
        EXPECT_EQ(nfc(texts[3]), texts[3]) << line;
        EXPECT_EQ(nfc(texts[4]), texts[3]) << line;

        ++lines;
    }

    EXPECT_EQ(lines, 18722U);
}

TEST(Nfc_test, A_code_point_begins_a_boundary_exactly_where_the_reference_says_it_does)
{
    std::size_t starters{0};

    for (char32_t point{0}; point < 0x110000; ++point)
    {
        if (point >= 0xD800 && point <= 0xDFFF)
        {
            continue;
        }

        const auto text{utf8_of({U'a', point})};

        const auto expected{reference_boundary(point) ? 1U : 0U};

        ASSERT_EQ(last_boundary(text), expected) << std::format("U+{:04X}", static_cast<std::uint32_t>(point));

        starters += class_of(point) == 0 && !reference_boundary(point) ? 1 : 0;
    }

    EXPECT_EQ(starters, 1187U);
}

TEST(Nfc_test, The_nfc_of_a_text_is_the_nfc_of_its_two_sides_at_every_boundary)
{
    const auto sequences{drawn_sequences(43, 100000, 6)};

    for (std::size_t index{0}; index + 1 < sequences.size(); index += 2)
    {
        auto joined{sequences[index]};

        joined.insert(joined.end(), sequences[index + 1].begin(), sequences[index + 1].end());

        const auto text{utf8_of(joined)};

        const auto boundary{last_boundary(text)};

        const auto before{std::string_view{text}.substr(0, boundary)};

        const auto after{std::string_view{text}.substr(boundary)};

        ASSERT_EQ(nfc(text), nfc(before) + nfc(after)) << text << " at " << boundary;
    }
}

TEST(Nfc_test, A_text_that_is_not_utf_8_is_refused_naming_the_byte)
{
    EXPECT_THROW(std::ignore = nfc("ab\xC3"), std::invalid_argument);

    try
    {
        std::ignore = nfc("a\xCC\x81\xFF");

        ADD_FAILURE() << "an ill-formed text was taken";
    }
    catch (const std::invalid_argument& refusal)
    {
        EXPECT_STREQ(refusal.what(), "nfc: the text is not UTF-8 at byte 3");
    }
}

TEST(Nfc_test, Hangul_composes_by_arithmetic_and_a_mark_after_a_composite_is_reordered_before_it_composes)
{
    EXPECT_EQ(nfc("\u1100\u1161\u11A8"), "\uAC01");
    EXPECT_EQ(nfc("\uAC00\u11A7"), "\uAC00\u11A7");
    EXPECT_EQ(nfc("e\u0301"), "\u00E9");
    EXPECT_EQ(nfc("\u212B"), "\u00C5");
    EXPECT_EQ(nfc("e\u0301\u0323"), "\u1EB9\u0301");
    EXPECT_EQ(nfc("\u0301e"), "\u0301e");
    EXPECT_EQ(nfc(""), "");
}
