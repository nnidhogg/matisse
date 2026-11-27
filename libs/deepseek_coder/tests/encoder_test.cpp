#include "matisse/encode/encoder.hpp"

#include <algorithm>
#include <array>
#include <cstddef>
#include <filesystem>
#include <fstream>
#include <gtest/gtest.h>
#include <iterator>
#include <numeric>
#include <optional>
#include <random>
#include <ranges>
#include <set>
#include <span>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#include "matisse/common/sha256.hpp"
#include "matisse/deepseek_coder/tokenizer.hpp"
#include "matisse/encode/merger.hpp"
#include "matisse/encode/piece_cache.hpp"
#include "matisse/encode/stream_encoder.hpp"
#include "matisse/encode/window_index.hpp"
#include "matisse/load/definition.hpp"
#include "matisse/pretok/classes.hpp"
#include "matisse/pretok/segmenter.hpp"
#include "matisse/validate/report.hpp"

using namespace matisse::encode;
using matisse::load::Definition;
using matisse::load::Special_token;
using matisse::load::Token_id_t;
using matisse::validate::Inventory;

namespace
{
/**
 * @brief The SHA-256 of GPT-2's encoder.json as pinned, gpt2-vocab.json in the vocabulary directory, the vocabulary the
 *        encoder is tested with under DeepSeek Coder's pattern, as under StarCoder's, whose Digits it shares, since no
 *        vocabulary of DeepSeek Coder's is pinned.
 */
constexpr std::string_view gpt2_encoder_digest{"196139668be63f3b5d6574427317ae82f612a97c5d1cdaf36ed2256dbf636783"};

/**
 * @brief The SHA-256 of GPT-2's vocab.bpe as pinned, gpt2-merges.txt in the vocabulary directory.
 */
constexpr std::string_view gpt2_vocab_digest{"1ce1664773c50f3e0cc8842619a93edc4624525b728b188a9e0be33b7726adc5"};

/**
 * @brief Four of the added tokens of DeepSeek Coder's tokenizer.json, read as special tokens, given ids past GPT-2's
 *        ordinary tokens.
 */
constexpr std::array<std::pair<std::string_view, Token_id_t>, 4> control_tokens{{
        {"<\uFF5Cfim\u2581begin\uFF5C>", 50257},
        {"<\uFF5Cfim\u2581end\uFF5C>", 50258},
        {"<|User|>", 50259},
        {"<|EOT|>", 50260},
}};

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
 * @brief Returns the special tokens the tests give GPT-2's definition, four of DeepSeek Coder's added tokens.
 * @return The special tokens, by id ascending.
 */
std::vector<Special_token> control_specials()
{
    std::vector<Special_token> specials{};

    for (const auto& [spelling, id] : control_tokens)
    {
        specials.push_back({.spelling = std::string{spelling}, .id = id});
    }

    return specials;
}

/**
 * @brief Returns GPT-2's pinned files read with four of DeepSeek Coder's added tokens as special tokens, after checking
 *        each against its digest.
 * @return The definition, std::nullopt when the vocabulary directory does not hold the files.
 */
std::optional<Definition> pinned_vocabulary()
{
    const auto encoder{pinned("gpt2-vocab.json")};
    const auto vocab{pinned("gpt2-merges.txt")};

    if (!encoder || !vocab)
    {
        return std::nullopt;
    }

    EXPECT_EQ(matisse::common::sha256(contents(*encoder)), gpt2_encoder_digest);
    EXPECT_EQ(matisse::common::sha256(contents(*vocab)), gpt2_vocab_digest);

    auto definition{matisse::load::read_gpt2(*encoder, *vocab)};

    definition.specials = control_specials();

    return definition;
}

/**
 * @brief Returns DeepSeek Coder's report at the default width, decided once for every test of this file.
 * @return The report.
 */
const matisse::validate::Report& decided_report()
{
    static const auto report{matisse::validate::validate(matisse::deepseek_coder::pattern())};

    return report;
}

/**
 * @brief Returns the encoder of a definition under DeepSeek Coder's pattern, the report decided once and its
 *        factorization inventory kept.
 * @param definition The definition.
 * @param allowed The special tokens allowed.
 * @return The encoder.
 */
Encoder deepseek_coder_encoder(Definition definition, const std::vector<std::string>& allowed = {})
{
    return {std::move(definition), decided_report(), matisse::validate::Inventory::factorization, allowed};
}

/**
 * @brief Returns the ids of a text with no allowed special token, each piece DeepSeek Coder's pattern segments looked
 *        up whole or merged, with no cache.
 * @param merger The definition's merger.
 * @param text The text.
 * @return The ids.
 */
std::vector<Token_id_t> uncached_ids(const Merger& merger, const std::string_view text)
{
    const matisse::pretok::Segmenter segmenter{matisse::deepseek_coder::pattern()};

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
 * @brief Returns the spellings of the four added tokens of DeepSeek Coder's the tests read.
 * @return The spellings.
 */
std::vector<std::string> special_spellings()
{
    std::vector<std::string> spellings{};

    for (const auto& [spelling, id] : control_tokens)
    {
        spellings.emplace_back(spelling);
    }

    return spellings;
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
 * @brief Returns a seeded random text of the shapes the pattern meets: white space runs before letters, punctuation and
 *        numbers, newlines followed by tab runs, long letter runs, contractions in both cases, runs of digits and a
 *        superscript, symbols after a space, the ideographic space before Hangul and punctuation, a Devanagari letter
 *        and mark, the special tokens' spellings whole and broken, and code points drawn from several scripts and the
 *        emoji.
 * @param random The random sequence.
 * @param fragments The number of fragments joined.
 * @return The text, well-formed UTF-8.
 */
std::string random_text(std::mt19937& random, const std::size_t fragments)
{
    constexpr std::array<std::string_view, 26> shapes{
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
            "<\uFF5Cfim\u2581begin\uFF5C>",
            "<\uFF5Cfim\u2581",
            "end\uFF5C>",
            "<|User|>",
            "<|Assistant|>",
            "abcdefghijklmnopqrstuvwxyz",
            " ?!",
            "  9\u00B2",
            " $+",
            "\u3000\uAC00\u3001",
            "\u0915\u093F"};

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

} // namespace

TEST(Encoder_test, The_ids_are_those_of_no_cache_and_decode_spells_the_text_back_on_seeded_random_texts)
{
    auto definition{pinned_vocabulary()};

    if (!definition)
    {
        GTEST_SKIP() << "MATISSE_VOCAB_DIR names no directory holding gpt2-vocab.json and gpt2-merges.txt";
    }

    const auto allowing{deepseek_coder_encoder(*definition, special_spellings())};

    const auto refusing{deepseek_coder_encoder(*definition)};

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
    auto definition{pinned_vocabulary()};

    if (!definition)
    {
        GTEST_SKIP() << "MATISSE_VOCAB_DIR names no directory holding gpt2-vocab.json and gpt2-merges.txt";
    }

    // Twenty thousand words of eight to fourteen letters, almost all distinct and few of them tokens, so that most are
    // merged and a cache of 16,384 pieces stops filling at its bound.
    std::mt19937 random{9};

    std::uniform_int_distribution<std::size_t> length{8, 14};

    constexpr std::string_view letters{"abcdefghijklmnopqrstuvwxyz"};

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

    const auto encoder{deepseek_coder_encoder(*definition)};

    Piece_cache cache{encoder, bound};

    EXPECT_EQ(encoder.encode(text, cache), uncached_ids(merger, text));
}

TEST(Encoder_test, Encode_parallel_gives_encode_s_ids_under_both_inventories_and_every_anchor_ends_a_piece)
{
    auto definition{pinned_vocabulary()};

    if (!definition)
    {
        GTEST_SKIP() << "MATISSE_VOCAB_DIR names no directory holding gpt2-vocab.json and gpt2-merges.txt";
    }

    const auto pattern{matisse::deepseek_coder::pattern()};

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
    auto definition{pinned_vocabulary()};

    if (!definition)
    {
        GTEST_SKIP() << "MATISSE_VOCAB_DIR names no directory holding gpt2-vocab.json and gpt2-merges.txt";
    }

    const auto& report{decided_report()};

    const Encoder factorization{*definition, report, Inventory::factorization, {}};

    const Encoder policy{*definition, report, Inventory::policy, {}};

    EXPECT_EQ(report.factorization.right_context, 1U);
    EXPECT_EQ(report.policy.right_context, 2U);

    // The right-context fixture's counterexamples: a worker reading one code point less past the cut before U+0800, a
    // letter of the bracket, or the one between the tabs before the punctuation, reads the tabs as one piece.
    const std::string before_bracket{"aaaa\t\t\u0800aaaa"};

    EXPECT_EQ(factorization.chunk_boundaries(before_bracket, 2), (std::vector<std::size_t>{0, 6, 13}));
    EXPECT_EQ(factorization.encode_parallel(before_bracket, 2), factorization.encode(before_bracket));

    const std::string between_tabs{"aaaa\t\t!aaaa"};

    EXPECT_EQ(policy.chunk_boundaries(between_tabs, 2), (std::vector<std::size_t>{0, 5, 11}));
    EXPECT_EQ(policy.encode_parallel(between_tabs, 2), policy.encode(between_tabs));
}

TEST(Encoder_test, A_stream_pushed_in_parts_of_every_size_returns_prefixes_of_encode_and_concatenates_to_it)
{
    auto definition{pinned_vocabulary()};

    if (!definition)
    {
        GTEST_SKIP() << "MATISSE_VOCAB_DIR names no directory holding gpt2-vocab.json and gpt2-merges.txt";
    }

    const std::array encoders{
            deepseek_coder_encoder(*definition, special_spellings()), deepseek_coder_encoder(*definition)};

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
