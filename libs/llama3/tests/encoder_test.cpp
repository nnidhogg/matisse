#include "matisse/encode/encoder.hpp"

#include <algorithm>
#include <array>
#include <charconv>
#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <gtest/gtest.h>
#include <iterator>
#include <limits>
#include <map>
#include <numeric>
#include <optional>
#include <random>
#include <ranges>
#include <set>
#include <span>
#include <sstream>
#include <string>
#include <string_view>
#include <tuple>
#include <utility>
#include <vector>

#include "matisse/common/sha256.hpp"
#include "matisse/encode/backtracker.hpp"
#include "matisse/encode/join_table.hpp"
#include "matisse/encode/merger.hpp"
#include "matisse/encode/piece_cache.hpp"
#include "matisse/encode/prefix_keeper.hpp"
#include "matisse/encode/spelling_table.hpp"
#include "matisse/encode/stream_encoder.hpp"
#include "matisse/encode/window_index.hpp"
#include "matisse/llama3/tokenizer.hpp"
#include "matisse/load/definition.hpp"
#include "matisse/pretok/classes.hpp"
#include "matisse/pretok/segmenter.hpp"
#include "matisse/validate/report.hpp"

using namespace matisse::encode;
using matisse::load::Definition;
using matisse::load::Token_id_t;
using matisse::validate::Inventory;

namespace
{
/**
 * @brief The SHA-256 of llama3.tiktoken as pinned.
 */
constexpr std::string_view llama3_digest{"82e9d31979e92ab929cd544440f129d9ecd797b69e327f80f17e1c50d5551b55"};

/**
 * @brief The corpora of the test strategy, small enough to encode whole in a test, on which the vendors' ids are
 *        Hugging Face's among them.
 */
constexpr std::array<std::string_view, 3> strategy_corpora{
        "twitter.json", "munch-python@15b2863c.txt", "munch-cpp@15b2863c.txt"};

/**
 * @brief The rank of no join, above every rank.
 */
constexpr std::uint32_t no_rank{std::numeric_limits<std::uint32_t>::max()};

/**
 * @brief What the known-answer fixture holds, counted as it is checked.
 */
struct Fixture_counts
{
    /**
     * @brief The universe lines.
     */
    std::size_t universes{0};

    /**
     * @brief The encode lines.
     */
    std::size_t encodings{0};

    /**
     * @brief The corpus lines, which the corpus probe checks.
     */
    std::size_t corpora{0};
};

/**
 * @brief The known-answer fixture under check: whether the current universe is Llama 3's, and the counts of its lines
 *        so far.
 */
struct Fixture_check
{
    /**
     * @brief Whether the current universe is Llama 3's, false before the first universe line.
     */
    bool inside{};

    /**
     * @brief The lines checked so far, by kind.
     */
    Fixture_counts counts{};
};

/**
 * @brief A corpus the vendor fixture names: its file name in the corpus directory, its bytes, its documents, the parts
 *        its NUL bytes separate, and the SHA-256 of its bytes.
 */
struct Vendor_corpus
{
    /**
     * @brief The file name.
     */
    std::string name{};

    /**
     * @brief The bytes.
     */
    std::size_t bytes{};

    /**
     * @brief The documents.
     */
    std::size_t documents{};

    /**
     * @brief The SHA-256 of the bytes.
     */
    std::string digest{};
};

/**
 * @brief The vendors' ids of a corpus under a universe's definition: their count and their SHA-256 as little-endian
 *        32-bit words, the documents' ids concatenated.
 */
struct Vendor_ids
{
    /**
     * @brief The count of the ids.
     */
    std::size_t count{};

    /**
     * @brief The SHA-256 of the ids.
     */
    std::string digest{};
};

/**
 * @brief The vendor fixture as the tests of Llama 3 read it: its universe lines naming the universe read, every corpus,
 *        and the vendors' ids of each under the universe's definition, by the corpus's file name.
 */
struct Vendor_fixture
{
    /**
     * @brief The universe lines naming the universe read.
     */
    std::size_t universes{0};

    /**
     * @brief The corpora, in the fixture's order.
     */
    std::vector<Vendor_corpus> corpora{};

    /**
     * @brief The vendors' ids, by the corpus's file name.
     */
    std::map<std::string, Vendor_ids> ids{};
};

/**
 * @brief The tables the backtracking takes beside a definition's spellings: the id of every byte and the joins of the
 *        rank rule, every split of a spelling into two spellings joining at the spelling's rank, which is its id.
 */
struct Rank_tables
{
    /**
     * @brief The id of every byte, by its value, every byte a token of the rank file.
     */
    std::array<std::optional<Token_id_t>, 256> byte_ids{};

    /**
     * @brief The joins, keyed by the ids of their parts.
     */
    Join_table joins;
};

/**
 * @brief Returns the whole of a file.
 * @param path The file's path.
 * @return Its bytes.
 */
std::string contents(const std::filesystem::path& path)
{
    std::ifstream stream{path, std::ios::binary};

    return {std::istreambuf_iterator<char>{stream}, std::istreambuf_iterator<char>{}};
}

/**
 * @brief Returns the path of a pinned vocabulary file in the directory MATISSE_VOCAB_DIR names.
 * @param name The file's name.
 * @return The path, std::nullopt when no directory is named or it does not hold the file.
 */
std::optional<std::filesystem::path> pinned(const std::string_view name)
{
    const std::filesystem::path directory{VOCAB_DIR};

    if (directory.empty() || !std::filesystem::exists(directory / name))
    {
        return std::nullopt;
    }

    return directory / name;
}

/**
 * @brief Returns Llama 3's pinned rank file read with the vendor's special tokens, after checking it against its
 *        digest.
 * @return The definition, std::nullopt when the vocabulary directory does not hold the file.
 */
std::optional<Definition> pinned_llama3()
{
    const auto path{pinned("llama3.tiktoken")};

    if (!path)
    {
        return std::nullopt;
    }

    EXPECT_EQ(matisse::common::sha256(contents(*path)), llama3_digest);

    const auto specials{matisse::llama3::specials()};

    return matisse::load::read_tiktoken(*path, specials);
}

/**
 * @brief Returns Llama 3's report at the default width, decided once for every test of this file.
 * @return The report.
 */
const matisse::validate::Report& decided_report()
{
    static const auto report{matisse::validate::validate(matisse::llama3::pattern())};

    return report;
}

/**
 * @brief Returns Llama 3's encoder, the report decided once and its factorization inventory kept.
 * @param definition Llama 3's definition.
 * @param allowed The special tokens allowed.
 * @return The encoder.
 */
Encoder llama3_encoder(Definition definition, const std::vector<std::string>& allowed = {})
{
    return {std::move(definition), decided_report(), matisse::validate::Inventory::factorization, allowed};
}

/**
 * @brief Returns the ids of a text with no allowed special token, each piece Llama 3's pattern segments looked up whole
 *        or merged, with no cache.
 * @param merger Llama 3's merger.
 * @param text The text.
 * @return The ids.
 */
std::vector<Token_id_t> uncached_ids(const Merger& merger, const std::string_view text)
{
    const matisse::pretok::Segmenter segmenter{matisse::llama3::pattern()};

    std::vector<Token_id_t> ids{};

    std::size_t start{0};

    for (const auto end : segmenter.boundaries(text))
    {
        const auto piece{text.substr(start, end - start)};

        start = end;

        if (const auto whole{merger.whole_piece(piece)})
        {
            ids.push_back(*whole);

            continue;
        }

        const auto merged{merger.merged(piece)};

        ids.insert(ids.end(), merged.begin(), merged.end());
    }

    return ids;
}

/**
 * @brief Returns the spellings of the vendor's special tokens of Llama 3.
 * @return The spellings.
 */
std::vector<std::string> special_spellings()
{
    std::vector<std::string> spellings{};

    for (const auto& [spelling, id, normalized, lstrip, rstrip] : matisse::llama3::specials())
    {
        spellings.push_back(spelling);
    }

    return spellings;
}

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
 * @brief Starts a universe line's universe, Llama 3's when it names llama3.
 * @param check The fixture under check.
 * @param fields The line after its first word.
 */
void start_universe(Fixture_check& check, std::istringstream& fields)
{
    std::string name{};

    fields >> name;

    check.inside = name == "llama3";

    if (check.inside)
    {
        ++check.counts.universes;
    }
}

/**
 * @brief Checks an encode line: Llama 3's encoder gives its text, written in hex, its ids, and decodes them back.
 * @param check The fixture under check.
 * @param encoder Llama 3's encoder.
 * @param fields The line after its first word.
 * @param context The line.
 */
void expect_encoding(
        Fixture_check& check, const Encoder& encoder, std::istringstream& fields, const std::string& context)
{
    std::string text{};

    fields >> text;

    std::vector<Token_id_t> ids{};

    for (Token_id_t id{}; fields >> id;)
    {
        ids.push_back(id);
    }

    const auto bytes{bytes_of(text)};

    EXPECT_EQ(encoder.encode(bytes), ids) << context;
    EXPECT_EQ(encoder.decode(ids), bytes) << context;

    ++check.counts.encodings;
}

/**
 * @brief Checks one fixture line with Llama 3's encoder, a comment or blank line checking nothing, a line of another
 *        universe skipped and a corpus line only counted.
 * @param check The fixture under check.
 * @param encoder Llama 3's encoder.
 * @param line The line.
 */
void expect_fixture_line(Fixture_check& check, const Encoder& encoder, const std::string& line)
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
    else if (kind == "encode")
    {
        expect_encoding(check, encoder, fields, line);
    }
    else
    {
        ADD_FAILURE() << "unknown fixture line: " << line;
    }
}

/**
 * @brief Returns the vendor fixture read for a universe: the corpus lines before the first universe line, and the ids
 *        lines of the universe, a line of another universe skipped and a line of another kind a failure.
 * @param named The universe, llama3, or cl100k for cl100k's vocabulary read under Llama 3's pattern.
 * @return The fixture.
 */
Vendor_fixture vendor_fixture(const std::string_view named)
{
    std::ifstream file{std::string{SOURCE_DIR} + "/libs/load/tests/data/vendors_reference.txt"};

    EXPECT_TRUE(file.is_open());

    Vendor_fixture fixture{};

    std::string universe{};

    for (std::string line{}; std::getline(file, line);)
    {
        std::istringstream fields{line};

        std::string kind{};

        if (!(fields >> kind) || kind.starts_with('#'))
        {
            continue;
        }

        if (kind == "universe")
        {
            fields >> universe;

            if (universe == named)
            {
                ++fixture.universes;
            }

            continue;
        }

        std::string name{};

        if (kind == "corpus" && universe.empty())
        {
            std::size_t bytes{};
            std::size_t documents{};
            std::string digest{};

            fields >> name >> bytes >> documents >> digest;

            fixture.corpora.push_back(
                    Vendor_corpus{.name = name, .bytes = bytes, .documents = documents, .digest = digest});

            continue;
        }

        if (universe != named)
        {
            continue;
        }

        if (kind != "ids")
        {
            ADD_FAILURE() << "unknown fixture line: " << line;

            continue;
        }

        std::size_t count{};
        std::string digest{};

        fields >> name >> count >> digest;

        fixture.ids[name] = Vendor_ids{.count = count, .digest = digest};
    }

    return fixture;
}

/**
 * @brief Returns the path of a corpus in the directory MATISSE_CORPUS_DIR names.
 * @param name The corpus's file name.
 * @return The path, std::nullopt when no directory is named or it does not hold the corpus.
 */
std::optional<std::filesystem::path> corpus_path(const std::string_view name)
{
    const std::filesystem::path directory{CORPUS_DIR};

    if (directory.empty() || !std::filesystem::exists(directory / name))
    {
        return std::nullopt;
    }

    return directory / name;
}

/**
 * @brief Adds a run of ids to a digest as little-endian 32-bit words, the fixtures' digest of ids.
 * @param hash The digest.
 * @param ids The ids.
 */
void add_ids(matisse::common::Sha256& hash, const std::span<const Token_id_t> ids)
{
    for (const auto id : ids)
    {
        const std::array word{
                static_cast<char>(id & 0xFFU), static_cast<char>((id >> 8U) & 0xFFU),
                static_cast<char>((id >> 16U) & 0xFFU), static_cast<char>(id >> 24U)};

        hash.add({word.data(), word.size()});
    }
}

/**
 * @brief Returns the UTF-8 encoding of a code point.
 * @param point The code point, a Unicode scalar value.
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
 * @brief Returns a seeded random text of the shapes the pattern meets: white space runs before letters and punctuation,
 *        newlines followed by tab runs, long letter runs, contractions in both cases, digits, the special tokens'
 *        spellings whole and broken, and code points drawn from several scripts and the emoji.
 * @param random The random sequence.
 * @param fragments The number of fragments joined.
 * @return The text, well-formed UTF-8.
 */
std::string random_text(std::mt19937& random, const std::size_t fragments)
{
    constexpr std::array<std::string_view, 22> shapes{
            " ",
            "  ",
            "   a",
            "\t\t!",
            "\t !",
            "\n\n\t\t",
            "\r\n",
            "Hello",
            " world",
            "don't",
            "DON'T",
            "'s",
            "'LL",
            " 1234567",
            "!!",
            "<|begin_of_text|>",
            "<|eot_",
            "id|>",
            "<|start_header_id|>",
            "<|reserved_special_token_250|>",
            "abcdefghijklmnopqrstuvwxyz",
            " ?!"};

    // Latin-1, Latin Extended-A, Greek, Cyrillic, Arabic, Devanagari, Hangul, kana, CJK and the emoji.
    constexpr std::array<std::pair<char32_t, char32_t>, 10> scripts{{
            {0xC0, 0xFF},
            {0x100, 0x17F},
            {0x391, 0x3C9},
            {0x410, 0x44F},
            {0x621, 0x64A},
            {0x905, 0x939},
            {0xAC00, 0xD7A3},
            {0x3041, 0x30FF},
            {0x4E00, 0x9FFF},
            {0x1F600, 0x1F64F},
    }};

    std::uniform_int_distribution<std::size_t> shape{0, shapes.size() + scripts.size() - 1};

    std::string text{};

    for (std::size_t count{0}; count < fragments; ++count)
    {
        const auto drawn{shape(random)};

        if (drawn < shapes.size())
        {
            text += shapes[drawn];

            continue;
        }

        const auto [first, last]{scripts[drawn - shapes.size()]};

        std::uniform_int_distribution<char32_t> point{first, last};

        text += utf8_of(point(random));
    }

    return text;
}

/**
 * @brief Returns the chunk counts the self-consistency checks ask for: one to sixteen, sixty-four, and one more than
 *        the text's bytes, which takes every cut the rule offers.
 * @param text The text.
 * @return The counts.
 */
std::vector<std::size_t> chunk_counts(const std::string_view text)
{
    std::vector<std::size_t> counts{};

    for (std::size_t chunks{1}; chunks <= 16; ++chunks)
    {
        counts.push_back(chunks);
    }

    counts.push_back(64);

    counts.push_back(text.size() + 1);

    return counts;
}

/**
 * @brief Expects every anchor of a text, read as one stretch, to be a boundary of the pattern's segmentation of it.
 * @param index The window index of an inventory.
 * @param class_table The class table of the pattern's alphabet.
 * @param segmenter The pattern's segmenter.
 * @param text The text, well-formed UTF-8.
 */
void expect_anchors_are_boundaries(
        const Window_index& index, const matisse::pretok::Class_table& class_table,
        const matisse::pretok::Segmenter& segmenter, const std::string_view text)
{
    const auto pieces{segmenter.boundaries(text)};

    for (std::size_t at{0}; at < text.size(); ++at)
    {
        const auto begins_code_point{(static_cast<unsigned char>(text[at]) & 0xC0U) != 0x80U};

        if (begins_code_point && index.first_anchor(class_table, text, at) == at)
        {
            EXPECT_TRUE(std::ranges::contains(pieces, at)) << text << " anchor " << at;
        }
    }
}

/**
 * @brief Returns the tables of a definition under the rank rule, built as the merger builds them.
 * @param definition The definition, read from a rank file.
 * @return The tables.
 */
Rank_tables rank_tables_of(const Definition& definition)
{
    const auto& spellings{definition.spellings};

    const Spelling_table ids{spellings};

    std::array<std::optional<Token_id_t>, 256> byte_ids{};

    for (std::size_t value{0}; value < byte_ids.size(); ++value)
    {
        const std::string byte{static_cast<char>(value)};

        byte_ids[value] = ids.find(byte);
    }

    Join_table::Joins_t joins{};

    for (std::size_t id{0}; id < spellings.size(); ++id)
    {
        const std::string_view whole{spellings[id]};

        const auto product{static_cast<Token_id_t>(id)};

        for (std::size_t split{1}; split < whole.size(); ++split)
        {
            const auto left{ids.find(whole.substr(0, split))};

            const auto right{ids.find(whole.substr(split))};

            if (!left || !right)
            {
                continue;
            }

            joins.emplace(Join_table::key_of(*left, *right), Join_table::Join{.rank = product, .product = product});
        }
    }

    return {.byte_ids = byte_ids, .joins = Join_table{joins}};
}

/**
 * @brief Returns the ids of a piece under the plain loop over the rank rule's joins: join the adjacent pair of least
 *        rank, the leftmost on a tie, until no pair has a join.
 * @param piece The piece, at least one byte.
 * @param tables The definition's tables.
 * @return The ids.
 */
std::vector<Token_id_t> plain_merge(const std::string_view piece, const Rank_tables& tables)
{
    std::vector<Token_id_t> parts{};

    for (const auto byte : piece)
    {
        parts.push_back(*tables.byte_ids[static_cast<unsigned char>(byte)]);
    }

    while (true)
    {
        auto best_rank{no_rank};

        std::size_t best_at{0};

        for (std::size_t at{0}; at + 1 < parts.size(); ++at)
        {
            const auto join{tables.joins.find(parts[at], parts[at + 1])};

            if (join && join->rank < best_rank)
            {
                best_rank = join->rank;

                best_at = at;
            }
        }

        if (best_rank == no_rank)
        {
            return parts;
        }

        parts[best_at] = best_rank;

        parts.erase(parts.begin() + static_cast<std::ptrdiff_t>(best_at) + 1);
    }
}

/**
 * @brief Returns seeded random ends of the pushes of a text, each push 0 to a bound of bytes long, so that pushes end
 *        inside UTF-8 sequences and inside spellings and some push nothing.
 * @param random The random sequence.
 * @param size The text's size.
 * @param widest The longest push.
 * @return The byte after each push, ascending to the text's size.
 */
std::vector<std::size_t> random_cuts(std::mt19937& random, const std::size_t size, const std::size_t widest)
{
    std::uniform_int_distribution<std::size_t> width{0, widest};

    std::vector<std::size_t> cuts{};

    for (std::size_t at{0}; at < size;)
    {
        at = std::min(size, at + width(random));

        cuts.push_back(at);
    }

    return cuts;
}

/**
 * @brief Pushes a text to a stream in parts and expects every push to return ids that extend a prefix of encode() of
 *        the whole text, and the ids of all pushes and finish() to be encode() of it.
 * @param encoder The encoder.
 * @param text The text.
 * @param cuts The byte after each push.
 */
void expect_streamed(const Encoder& encoder, const std::string_view text, const std::span<const std::size_t> cuts)
{
    const auto expected{encoder.encode(text)};

    Stream_encoder stream{encoder};

    std::vector<Token_id_t> returned{};

    std::size_t start{0};

    for (const auto cut : cuts)
    {
        const auto ids{stream.push(text.substr(start, cut - start))};

        returned.insert(returned.end(), ids.begin(), ids.end());

        start = cut;

        ASSERT_LE(returned.size(), expected.size()) << text << " after " << cut;

        const auto expected_prefix{std::span{expected}.first(returned.size())};

        ASSERT_TRUE(std::ranges::equal(returned, expected_prefix)) << text << " after " << cut;
    }

    const auto rest{stream.finish()};

    returned.insert(returned.end(), rest.begin(), rest.end());

    EXPECT_EQ(returned, expected) << text;
}

/**
 * @brief Expects the kept prefix of a text at a change to hold for new texts that agree with it before the change: the
 *        kept byte is at most the change and the kept ids spell the text up to it, and each new text encodes as the
 *        kept ids followed by encode() of its bytes from the kept byte on, so that its ids begin with the kept ones.
 * @param encoder The encoder.
 * @param text The text.
 * @param changed The first byte at which a new text may differ.
 * @param new_texts The new texts, each agreeing with the text before the change.
 * @return The number of ids kept.
 */
std::size_t expect_kept(
        const Encoder& encoder, const std::string_view text, const std::size_t changed,
        const std::span<const std::string> new_texts)
{
    const auto ids{encoder.encode(text)};

    const Prefix_keeper keeper{encoder};

    const auto [kept, bytes]{keeper.kept_prefix(text, ids, changed)};

    EXPECT_LE(bytes, changed) << text;

    const auto kept_count{std::min(kept, ids.size())};

    const auto kept_ids{std::span{ids}.first(kept_count)};

    EXPECT_EQ(encoder.decode(kept_ids), text.substr(0, bytes)) << text << " changed at " << changed;

    for (const auto& new_text : new_texts)
    {
        const auto expected{encoder.encode(new_text)};

        const auto begins_with_kept{std::ranges::mismatch(kept_ids, expected).in1 == kept_ids.end()};

        EXPECT_TRUE(begins_with_kept) << text << " to " << new_text;

        const auto rest{encoder.encode(std::string_view{new_text}.substr(bytes))};

        std::vector<Token_id_t> spliced{kept_ids.begin(), kept_ids.end()};

        spliced.insert(spliced.end(), rest.begin(), rest.end());

        EXPECT_EQ(spliced, expected) << text << " changed at " << changed << " to " << new_text;
    }

    return kept;
}

/**
 * @brief Returns the number of ids a stream returns after reading a text, before it is finished.
 * @param encoder The encoder.
 * @param text The text, well-formed UTF-8.
 * @return The number of ids.
 */
std::size_t streamed_count(const Encoder& encoder, const std::string_view text)
{
    Stream_encoder stream{encoder};

    return stream.push(text).size();
}

/**
 * @brief Expects the kept prefix of a text to hold at a seeded random change at a code point, for the truncation, the
 *        text itself, an append or the rest replaced, an insertion and a code point deleted or replaced, the kept ids
 *        at most a stream's after the text up to the change, and at the byte inside the code point there that a nudge
 *        of its last byte changes, the first at which the two texts differ.
 * @param encoder The encoder.
 * @param random The random sequence.
 * @param text The text, well-formed UTF-8.
 */
void expect_random_edit(const Encoder& encoder, std::mt19937& random, const std::string_view text)
{
    const auto begins_point{[](const char byte) { return (static_cast<unsigned char>(byte) & 0xC0U) != 0x80U; }};

    std::vector<std::size_t> starts{};

    for (std::size_t at{0}; at <= text.size(); ++at)
    {
        if (at == text.size() || begins_point(text[at]))
        {
            starts.push_back(at);
        }
    }

    std::uniform_int_distribution<std::size_t> start{0, starts.size() - 1};

    const auto change{starts[start(random)]};

    const auto next{std::ranges::upper_bound(starts, change)};

    const auto after{next == starts.end() ? text.size() : *next};

    const std::string head{text.substr(0, change)};

    const std::string tail{text.substr(change)};

    const std::string rest{text.substr(after)};

    const auto inserted{random_text(random, 3)};

    const std::vector<std::string> new_texts{
            head, std::string{text}, head + inserted, head + inserted + tail, head + rest, head + inserted + rest};

    const auto kept{expect_kept(encoder, text, change, new_texts)};

    EXPECT_LE(kept, streamed_count(encoder, head)) << text << " changed at " << change;

    // The last byte of a code point of two or more bytes flipped in its lowest bit stays a continuation byte.
    if (after - change < 2)
    {
        return;
    }

    std::string nudged{text};

    nudged[after - 1] = static_cast<char>(static_cast<unsigned char>(nudged[after - 1]) ^ 1U);

    const std::vector<std::string> completed{nudged, nudged.substr(0, after) + inserted};

    std::ignore = expect_kept(encoder, text, after - 1, completed);
}

/**
 * @brief Returns the first bytes of a file, at most a bound, with the code point the bound cuts dropped.
 * @param path The file's path.
 * @param bytes The bound.
 * @return The bytes, whole code points of a well-formed file.
 */
std::string head_of(const std::filesystem::path& path, const std::size_t bytes)
{
    std::ifstream stream{path, std::ios::binary};

    std::string head(bytes, '\0');

    stream.read(head.data(), static_cast<std::streamsize>(bytes));

    const auto read_count{stream.gcount()};

    head.resize(static_cast<std::size_t>(read_count));

    const auto begins_point{[](const char byte) { return (static_cast<unsigned char>(byte) & 0xC0U) != 0x80U; }};

    const auto last{std::ranges::find_if(head.rbegin(), head.rend(), begins_point)};

    const auto last_start{last == head.rend() ? 0UZ : static_cast<std::size_t>(head.rend() - last - 1)};

    head.erase(last_start);

    return head;
}

} // namespace

TEST(Encoder_test, The_published_known_answer_this_is_a_test_sentence_is_2028_374_264_1296_11914_13)
{
    auto definition{pinned_llama3()};

    if (!definition)
    {
        GTEST_SKIP() << "MATISSE_VOCAB_DIR names no directory holding llama3.tiktoken";
    }

    const auto encoder{llama3_encoder(std::move(*definition))};

    EXPECT_EQ(encoder.encode("This is a test sentence."), (std::vector<Token_id_t>{2028, 374, 264, 1296, 11914, 13}));
}

TEST(Encoder_test, Every_known_answer_of_the_fixture_is_the_encoding_of_its_text_and_decodes_back_to_it)
{
    auto definition{pinned_llama3()};

    if (!definition)
    {
        GTEST_SKIP() << "MATISSE_VOCAB_DIR names no directory holding llama3.tiktoken";
    }

    const auto encoder{llama3_encoder(std::move(*definition))};

    std::ifstream file{std::string{SOURCE_DIR} + "/libs/load/tests/data/known_answers_reference.txt"};

    ASSERT_TRUE(file.is_open());

    Fixture_check check{};

    for (std::string line{}; std::getline(file, line);)
    {
        expect_fixture_line(check, encoder, line);
    }

    EXPECT_EQ(check.counts.universes, 1U);
    EXPECT_EQ(check.counts.encodings, 16U);
    EXPECT_EQ(check.counts.corpora, 3U);
}

TEST(Encoder_test, Every_corpus_of_the_vendor_fixture_the_corpus_directory_holds_encodes_to_the_vendors_ids)
{
    auto definition{pinned_llama3()};

    if (!definition)
    {
        GTEST_SKIP() << "MATISSE_VOCAB_DIR names no directory holding llama3.tiktoken";
    }

    const auto [universes, corpora, vendor_ids]{vendor_fixture("llama3")};

    EXPECT_EQ(universes, 1U);
    EXPECT_EQ(corpora.size(), 14U);
    EXPECT_EQ(vendor_ids.size(), 14U);

    const auto encoder{llama3_encoder(std::move(*definition))};

    std::string absent{};

    for (const auto& [name, bytes, documents, digest] : corpora)
    {
        const auto path{corpus_path(name)};

        if (!path)
        {
            absent += absent.empty() ? name : ", " + name;

            continue;
        }

        const auto text{contents(*path)};

        EXPECT_EQ(text.size(), bytes) << name;
        EXPECT_EQ(matisse::common::sha256(text), digest) << name;

        matisse::common::Sha256 hash{};

        std::size_t count{0};
        std::size_t parts{0};

        // Each document is pushed to the stream in parts of a mebibyte and finish() ends it, the ids returned since the
        // last finish() being encode()'s of the document; each push and the ids it returns stay bounded whatever the
        // corpus's size, though the corpus itself is read whole above.
        constexpr std::size_t push_bytes{1UZ << 20U};

        Stream_encoder stream{encoder};

        for (const auto part : std::views::split(text, '\0'))
        {
            const std::string_view document{part.begin(), part.end()};

            for (std::size_t at{0}; at < document.size(); at += push_bytes)
            {
                const auto ids{stream.push(document.substr(at, push_bytes))};

                add_ids(hash, ids);

                count += ids.size();
            }

            const auto rest{stream.finish()};

            add_ids(hash, rest);

            count += rest.size();
            ++parts;
        }

        const auto vendor{vendor_ids.find(name)};

        ASSERT_NE(vendor, vendor_ids.end()) << name;

        const auto& [vendor_name, vendor_entry]{*vendor};

        const auto& [vendor_count, vendor_digest]{vendor_entry};

        EXPECT_EQ(parts, documents) << name;
        EXPECT_EQ(count, vendor_count) << name;
        EXPECT_EQ(hash.digest(), vendor_digest) << name;
    }

    if (!absent.empty())
    {
        GTEST_SKIP() << "MATISSE_CORPUS_DIR names no directory holding " << absent;
    }
}

TEST(Encoder_test, An_allowed_special_token_is_its_id_and_one_not_allowed_is_ordinary_text)
{
    auto definition{pinned_llama3()};

    if (!definition)
    {
        GTEST_SKIP() << "MATISSE_VOCAB_DIR names no directory holding llama3.tiktoken";
    }

    const auto allowing{llama3_encoder(*definition, {"<|eot_id|>"})};

    const auto refusing{llama3_encoder(std::move(*definition))};

    // The Python reference's ids of "<|eot_id|>" as text, tiktoken's, which an encoder allowing no special token gives.
    const std::vector<Token_id_t> as_text{27, 91, 68, 354, 851, 91, 29};

    EXPECT_EQ(allowing.encode("a<|eot_id|>b"), (std::vector<Token_id_t>{64, 128009, 65}));
    EXPECT_EQ(allowing.encode("<|eot_id|>"), std::vector<Token_id_t>{128009});
    EXPECT_EQ(refusing.encode("<|eot_id|>"), as_text);
    EXPECT_EQ(
            allowing.decode(std::vector<Token_id_t>{128000, 128255}),
            "<|begin_of_text|><|reserved_special_token_250|>");
}

TEST(Encoder_test, The_ids_are_those_of_no_cache_and_decode_spells_the_text_back_on_seeded_random_texts)
{
    auto definition{pinned_llama3()};

    if (!definition)
    {
        GTEST_SKIP() << "MATISSE_VOCAB_DIR names no directory holding llama3.tiktoken";
    }

    const auto allowing{llama3_encoder(*definition, special_spellings())};

    const auto refusing{llama3_encoder(*definition)};

    const Merger merger{*definition};

    std::mt19937 random{7};

    for (std::size_t count{0}; count < 300; ++count)
    {
        const auto text{random_text(random, 60)};

        const auto ids{refusing.encode(text)};

        EXPECT_EQ(ids, uncached_ids(merger, text)) << text;
        EXPECT_EQ(refusing.decode(ids), text);
        EXPECT_EQ(allowing.decode(allowing.encode(text)), text);
    }
}

TEST(Encoder_test, The_ids_are_those_of_no_cache_on_a_text_whose_distinct_pieces_fill_the_cache_past_its_bound)
{
    auto definition{pinned_llama3()};

    if (!definition)
    {
        GTEST_SKIP() << "MATISSE_VOCAB_DIR names no directory holding llama3.tiktoken";
    }

    // Twenty thousand words of eight to fourteen letters, almost all distinct and few of them tokens, so that most are
    // merged and a cache of 16,384 pieces stops filling at its bound.
    constexpr std::string_view letters{"abcdefghijklmnopqrstuvwxyz"};

    std::mt19937 random{9};

    std::uniform_int_distribution<std::size_t> length{8, 14};

    std::uniform_int_distribution<std::size_t> letter{0, letters.size() - 1};

    std::string text{};

    std::set<std::string> merged_words{};

    const Merger merger{*definition};

    for (std::size_t count{0}; count < 20000; ++count)
    {
        std::string word{" "};

        for (auto left{length(random)}; left > 0; --left)
        {
            word += letters[letter(random)];
        }

        text += word;

        if (!merger.whole_piece(word))
        {
            merged_words.insert(std::move(word));
        }
    }

    constexpr std::size_t bound{16384};

    ASSERT_GT(merged_words.size(), bound);

    const auto encoder{llama3_encoder(*definition)};

    Piece_cache cache{encoder, bound};

    EXPECT_EQ(encoder.encode(text, cache), uncached_ids(merger, text));
}

TEST(Encoder_test, Encode_parallel_gives_encode_s_ids_under_both_inventories_and_every_anchor_ends_a_piece)
{
    auto definition{pinned_llama3()};

    if (!definition)
    {
        GTEST_SKIP() << "MATISSE_VOCAB_DIR names no directory holding llama3.tiktoken";
    }

    const auto pattern{matisse::llama3::pattern()};

    const auto& report{decided_report()};

    const matisse::pretok::Segmenter segmenter{pattern};

    const matisse::pretok::Class_table class_table{pattern.alphabet};

    constexpr std::array inventories{Inventory::factorization, Inventory::policy};

    const std::vector<std::vector<std::string>> allowed_lists{{}, special_spellings()};

    for (const auto [inventory, allowed] : std::views::cartesian_product(inventories, allowed_lists))
    {
        const Encoder encoder{*definition, report, inventory, allowed};

        const Window_index index{inventory == Inventory::factorization ? report.factorization : report.policy};

        std::mt19937 random{23};

        for (std::size_t count{0}; count < 60; ++count)
        {
            const auto text{random_text(random, 60)};

            const auto ids{encoder.encode(text)};

            for (const auto chunks : chunk_counts(text))
            {
                EXPECT_EQ(encoder.encode_parallel(text, chunks), ids) << text << " in " << chunks;
            }

            expect_anchors_are_boundaries(index, class_table, segmenter, text);
        }
    }
}

TEST(Encoder_test, A_cut_in_white_space_holds_with_the_right_context_each_inventory_decided)
{
    auto definition{pinned_llama3()};

    if (!definition)
    {
        GTEST_SKIP() << "MATISSE_VOCAB_DIR names no directory holding llama3.tiktoken";
    }

    const auto& report{decided_report()};

    const Encoder factorization{*definition, report, Inventory::factorization, {}};

    const Encoder policy{*definition, report, Inventory::policy, {}};

    // The right-context fixture's counterexamples: a worker reading one code point less past the cut before the
    // punctuation, or the one between the tabs, reads the tabs as one piece.
    const std::string before_punctuation{"aaaa\t\t!aaaaa"};

    const std::string between_tabs{"aaaa\t\tAaaaa"};

    EXPECT_EQ(report.factorization.right_context, 1U);
    EXPECT_EQ(report.policy.right_context, 2U);
    EXPECT_EQ(factorization.chunk_boundaries(before_punctuation, 2), (std::vector<std::size_t>{0, 6, 12}));
    EXPECT_EQ(factorization.encode_parallel(before_punctuation, 2), factorization.encode(before_punctuation));
    EXPECT_EQ(policy.chunk_boundaries(between_tabs, 2), (std::vector<std::size_t>{0, 5, 11}));
    EXPECT_EQ(policy.encode_parallel(between_tabs, 2), policy.encode(between_tabs));
}

TEST(Encoder_test,
     Llama3_s_backtracking_gives_way_beside_a_token_out_of_order_and_the_pieces_it_takes_merge_as_the_rule)
{
    // .:.: at 100421 is joined last from .:., at 105051, and :, so a split has a part of higher rank than its token,
    // its own merge does not join in order of rank, and the backtracking gives way where the pair test would be asked
    // about it.
    auto definition{pinned_llama3()};

    if (!definition)
    {
        GTEST_SKIP() << "MATISSE_VOCAB_DIR names no directory holding llama3.tiktoken";
    }

    const auto tables{rank_tables_of(*definition)};

    const auto backtracker{Backtracker::of(definition->spellings, tables.byte_ids, tables.joins)};

    EXPECT_EQ(backtracker.merged(".:.:"), std::optional{std::vector<Token_id_t>{100421}});
    EXPECT_FALSE(backtracker.merged(".:.:x").has_value());

    const Merger merger{*definition};

    EXPECT_EQ(merger.merged(".:.:"), std::vector<Token_id_t>{100421});
    EXPECT_EQ(plain_merge(".:.:", tables), std::vector<Token_id_t>{100421});
    EXPECT_EQ(merger.merged(".:.:x"), plain_merge(".:.:x", tables));

    // Pieces of 100 to 200 bytes of the seeded random texts, either side of the scan's threshold, and pieces of one to
    // forty code points of Cyrillic and CJK, wholly outside ASCII, which the merge backtracks.
    std::mt19937 random{31};

    for (std::size_t count{0}; count < 200; ++count)
    {
        const auto text{random_text(random, 120)};

        const auto bytes{100 + count % 101};

        const auto piece{std::string_view{text}.substr(0, bytes)};

        EXPECT_EQ(merger.merged(piece), plain_merge(piece, tables)) << piece;
    }

    std::uniform_int_distribution<std::size_t> length{1, 40};

    std::uniform_int_distribution<char32_t> cyrillic{0x410, 0x44F};

    std::uniform_int_distribution<char32_t> cjk{0x4E00, 0x9FFF};

    for (std::size_t count{0}; count < 200; ++count)
    {
        std::string piece{};

        for (auto left{length(random)}; left > 0; --left)
        {
            const auto point{count % 2 == 0 ? cyrillic(random) : cjk(random)};

            piece += utf8_of(point);
        }

        EXPECT_EQ(merger.merged(piece), plain_merge(piece, tables)) << piece;
    }
}

TEST(Encoder_test, A_stream_pushed_in_parts_of_every_size_returns_prefixes_of_encode_and_concatenates_to_it)
{
    auto definition{pinned_llama3()};

    if (!definition)
    {
        GTEST_SKIP() << "MATISSE_VOCAB_DIR names no directory holding llama3.tiktoken";
    }

    const std::array encoders{llama3_encoder(*definition, special_spellings()), llama3_encoder(*definition)};

    std::mt19937 random{17};

    for (std::size_t count{0}; count < 40; ++count)
    {
        const auto text{random_text(random, 40)};

        std::vector<std::size_t> one_byte_cuts(text.size());

        std::iota(one_byte_cuts.begin(), one_byte_cuts.end(), 1UZ);

        for (const auto& encoder : encoders)
        {
            const auto cuts{random_cuts(random, text.size(), 24)};

            expect_streamed(encoder, text, cuts);
            expect_streamed(encoder, text, one_byte_cuts);
            expect_streamed(encoder, text, std::array{text.size()});
        }
    }
}

TEST(Encoder_test, The_pinned_llama3_tokenizer_json_encodes_the_test_strategy_s_corpora_to_hugging_face_s_ids)
{
    const auto path{pinned("llama3-tokenizer.json")};

    if (!path)
    {
        GTEST_SKIP() << "MATISSE_VOCAB_DIR names no directory holding llama3-tokenizer.json";
    }

    const auto [universes, corpora, vendor_ids]{vendor_fixture("llama3")};

    EXPECT_EQ(universes, 1U);

    auto definition{matisse::load::read_tokenizer_json(*path, matisse::llama3::spelling())};

    const auto encoder{llama3_encoder(std::move(definition))};

    std::string absent{};

    for (const auto name : strategy_corpora)
    {
        const auto corpus{corpus_path(name)};

        if (!corpus)
        {
            absent += absent.empty() ? std::string{name} : ", " + std::string{name};

            continue;
        }

        const auto ids{encoder.encode(contents(*corpus))};

        matisse::common::Sha256 hash{};

        add_ids(hash, ids);

        const auto& [count, digest]{vendor_ids.at(std::string{name})};

        EXPECT_EQ(ids.size(), count) << name;
        EXPECT_EQ(hash.digest(), digest) << name;
    }

    if (!absent.empty())
    {
        GTEST_SKIP() << "MATISSE_CORPUS_DIR names no directory holding " << absent;
    }
}

TEST(Encoder_test, The_pinned_cl100k_tokenizer_json_under_llama3_s_pattern_encodes_the_corpora_to_hugging_face_s_ids)
{
    const auto path{pinned("cl100k-tokenizer.json")};

    if (!path)
    {
        GTEST_SKIP() << "MATISSE_VOCAB_DIR names no directory holding cl100k-tokenizer.json";
    }

    // Xenova's conversion of cl100k carries Llama 3's pattern, and the fixture's Hugging Face ids under cl100k are its.
    const auto [universes, corpora, vendor_ids]{vendor_fixture("cl100k")};

    EXPECT_EQ(universes, 1U);

    auto definition{matisse::load::read_tokenizer_json(*path, matisse::llama3::spelling())};

    const auto encoder{llama3_encoder(std::move(definition))};

    std::string absent{};

    for (const auto name : strategy_corpora)
    {
        const auto corpus{corpus_path(name)};

        if (!corpus)
        {
            absent += absent.empty() ? std::string{name} : ", " + std::string{name};

            continue;
        }

        const auto ids{encoder.encode(contents(*corpus))};

        matisse::common::Sha256 hash{};

        add_ids(hash, ids);

        const auto& [count, digest]{vendor_ids.at(std::string{name})};

        EXPECT_EQ(ids.size(), count) << name;
        EXPECT_EQ(hash.digest(), digest) << name;
    }

    if (!absent.empty())
    {
        GTEST_SKIP() << "MATISSE_CORPUS_DIR names no directory holding " << absent;
    }
}

TEST(Encoder_test, The_counterexample_acquisitio_keeps_no_id_where_a_back_off_of_one_keeps_ids_the_new_text_lacks)
{
    auto definition{pinned_llama3()};

    if (!definition)
    {
        GTEST_SKIP() << "MATISSE_VOCAB_DIR names no directory holding llama3.tiktoken";
    }

    const auto encoder{llama3_encoder(std::move(*definition))};

    const std::string text{" acquisitio"};

    const auto ids{encoder.encode(text)};

    // A one-byte append replaces every id of the text by one, so a back-off of one id keeps ids the new text lacks.
    EXPECT_EQ(ids, (std::vector<Token_id_t>{1645, 9383, 275, 822}));
    EXPECT_EQ(encoder.encode(" acquisition"), (std::vector<Token_id_t>{24279}));
    EXPECT_EQ(streamed_count(encoder, text), 0U);

    const Prefix_keeper keeper{encoder};

    const auto [kept, bytes]{keeper.kept_prefix(text, ids, text.size())};

    EXPECT_EQ(kept, 0U);
    EXPECT_EQ(bytes, 0U);

    std::ignore = expect_kept(encoder, text, text.size(), std::vector<std::string>{" acquisition", " acquisitions"});
}

TEST(Encoder_test, The_white_space_families_and_the_largest_completion_of_the_table_keep_a_prefix_of_every_new_text)
{
    auto definition{pinned_llama3()};

    if (!definition)
    {
        GTEST_SKIP() << "MATISSE_VOCAB_DIR names no directory holding llama3.tiktoken";
    }

    const auto encoder{llama3_encoder(std::move(*definition))};

    // A newline and tabs followed by a letter or a newline, where the pattern moves the boundary after the newline.
    for (std::size_t tabs{1}; tabs <= 64; tabs *= 2)
    {
        const auto text{"\n" + std::string(tabs, '\t')};

        std::ignore = expect_kept(encoder, text, text.size(), std::vector<std::string>{text + "A", text + "\n"});
    }

    // A word followed by spaces and then a letter.
    for (std::size_t spaces{2}; spaces <= 128; spaces *= 2)
    {
        const auto text{"word" + std::string(spaces, ' ')};

        std::ignore = expect_kept(encoder, text, text.size(), std::vector<std::string>{text + "A", text + " "});
    }

    // The completion of a token that needs the longest back-off over the table: ".:" fifteen times and a ".", thirteen
    // ids, which the one id of the token replaces.
    const std::string text{".:.:.:.:.:.:.:.:.:.:.:.:.:.:.:."};

    const std::string completed{text + ":"};

    EXPECT_EQ(encoder.encode(text).size(), 13U);
    EXPECT_EQ(encoder.encode(completed), std::vector<Token_id_t>{125437});

    std::ignore = expect_kept(encoder, text, text.size(), std::vector<std::string>{completed});
}

TEST(Encoder_test, Every_proper_prefix_of_sampled_tokens_completed_to_the_token_keeps_a_prefix_of_the_token_s_ids)
{
    auto definition{pinned_llama3()};

    if (!definition)
    {
        GTEST_SKIP() << "MATISSE_VOCAB_DIR names no directory holding llama3.tiktoken";
    }

    const auto spellings{definition->spellings};

    const auto encoder{llama3_encoder(std::move(*definition))};

    std::size_t completions{0};

    // Every token of a hundred and one whose bytes are text and encode as the token itself, each proper prefix that
    // ends at a code point completed to the token, alone and after a word.
    for (std::size_t id{0}; id < spellings.size(); id += 101)
    {
        const auto& spelling{spellings[id]};

        std::vector<Token_id_t> ids{};

        try
        {
            ids = encoder.encode(spelling);
        }
        catch (const std::invalid_argument&)
        {
            // A token that ends or begins inside a code point is no text.
            continue;
        }

        if (ids != std::vector<Token_id_t>{static_cast<Token_id_t>(id)})
        {
            continue;
        }

        for (std::size_t length{1}; length < spelling.size(); ++length)
        {
            if ((static_cast<unsigned char>(spelling[length]) & 0xC0U) == 0x80U)
            {
                continue;
            }

            for (const std::string_view lead : {"", "the"})
            {
                const auto prefix{std::string{lead} + spelling.substr(0, length)};

                const auto whole{std::string{lead} + spelling};

                std::ignore = expect_kept(encoder, prefix, prefix.size(), std::vector<std::string>{whole});

                ++completions;
            }
        }
    }

    EXPECT_GT(completions, 1000U);
}

TEST(Encoder_test, Kept_prefix_holds_for_seeded_random_edits_of_random_texts_with_and_without_special_tokens)
{
    auto definition{pinned_llama3()};

    if (!definition)
    {
        GTEST_SKIP() << "MATISSE_VOCAB_DIR names no directory holding llama3.tiktoken";
    }

    const std::array encoders{llama3_encoder(*definition, special_spellings()), llama3_encoder(*definition)};

    std::mt19937 random{67};

    for (std::size_t count{0}; count < 300; ++count)
    {
        const auto text{random_text(random, 60)};

        for (const auto& encoder : encoders)
        {
            for (std::size_t edit{0}; edit < 4; ++edit)
            {
                expect_random_edit(encoder, random, text);
            }
        }
    }
}

TEST(Encoder_test, Kept_prefix_holds_for_seeded_random_edits_of_excerpts_of_the_corpora_the_corpus_directory_holds)
{
    auto definition{pinned_llama3()};

    if (!definition)
    {
        GTEST_SKIP() << "MATISSE_VOCAB_DIR names no directory holding llama3.tiktoken";
    }

    const std::array encoders{llama3_encoder(*definition, special_spellings()), llama3_encoder(*definition)};

    const auto [universes, corpora, vendor_ids]{vendor_fixture("llama3")};

    std::mt19937 random{71};

    std::size_t read{0};

    for (const auto& [name, bytes, documents, digest] : corpora)
    {
        const auto path{corpus_path(name)};

        if (!path)
        {
            continue;
        }

        // The first mebibytes of the corpus, excerpts of up to two kibibytes cut at code points.
        const auto head{head_of(*path, 4UZ << 20U)};

        std::uniform_int_distribution<std::size_t> start{0, head.size()};

        std::uniform_int_distribution<std::size_t> length{1, 2048};

        for (std::size_t count{0}; count < 40; ++count)
        {
            auto from{std::min(start(random), head.size())};

            auto to{std::min(head.size(), from + length(random))};

            while (from > 0 && (static_cast<unsigned char>(head[from]) & 0xC0U) == 0x80U)
            {
                --from;
            }

            while (to < head.size() && (static_cast<unsigned char>(head[to]) & 0xC0U) == 0x80U)
            {
                ++to;
            }

            const auto excerpt{std::string_view{head}.substr(from, to - from)};

            for (const auto& encoder : encoders)
            {
                expect_random_edit(encoder, random, excerpt);
            }
        }

        ++read;
    }

    if (read == 0)
    {
        GTEST_SKIP() << "MATISSE_CORPUS_DIR names no directory holding a corpus of the vendor fixture";
    }
}

TEST(Encoder_test, A_special_token_s_spelling_cut_short_keeps_a_prefix_of_the_ids_of_its_completion_allowed_or_not)
{
    auto definition{pinned_llama3()};

    if (!definition)
    {
        GTEST_SKIP() << "MATISSE_VOCAB_DIR names no directory holding llama3.tiktoken";
    }

    const auto spellings{special_spellings()};

    const std::array encoders{llama3_encoder(*definition, spellings), llama3_encoder(*definition)};

    // Every proper prefix of every seventh special token behind a word, completed to it and followed by more.
    for (std::size_t index{0}; index < spellings.size(); index += 7)
    {
        const auto& spelling{spellings[index]};

        for (std::size_t length{1}; length < spelling.size(); ++length)
        {
            const auto text{"abc " + spelling.substr(0, length)};

            const std::vector<std::string> new_texts{"abc " + spelling, "abc " + spelling + " x", text + "x"};

            for (const auto& encoder : encoders)
            {
                std::ignore = expect_kept(encoder, text, text.size(), new_texts);
            }
        }
    }
}
