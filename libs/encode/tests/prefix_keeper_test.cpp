#include "matisse/encode/prefix_keeper.hpp"

#include <algorithm>
#include <array>
#include <cstddef>
#include <format>
#include <gtest/gtest.h>
#include <random>
#include <span>
#include <stdexcept>
#include <string>
#include <string_view>
#include <tuple>
#include <utility>
#include <vector>

#include <munch/regex/regex.hpp>
#include <munch/regex/set.hpp>
#include <munch/regex/utf8.hpp>

#include "matisse/encode/encoder.hpp"
#include "matisse/encode/stream_encoder.hpp"
#include "matisse/validate/report.hpp"

using namespace matisse::encode;
using matisse::load::Definition;
using matisse::load::Merge_rule;
using matisse::load::Special_token;
using matisse::load::Token_id_t;
using matisse::pretok::Alphabet;
using matisse::pretok::Alternative;
using matisse::pretok::Code_point_set;
using matisse::pretok::Pattern;
using munch::regex::any_of;
using munch::regex::concat;
using munch::regex::optional;
using munch::regex::plus;
using munch::regex::Set;
using munch::regex::text;
using munch::regex::utf8::Code_point_range;

namespace
{
/**
 * @brief The code point of the space.
 */
constexpr std::array<Code_point_range, 1> space_points{{{.first = U' ', .last = U' '}}};

/**
 * @brief The letters of the test pattern: Latin, Latin-1 and Latin Extended, Greek, Cyrillic, kana and CJK ideographs.
 */
constexpr std::array<Code_point_range, 7> letter_points{{
        {.first = U'A', .last = U'Z'},
        {.first = U'a', .last = U'z'},
        {.first = U'À', .last = U'ɏ'},
        {.first = U'Ͱ', .last = U'Ͽ'},
        {.first = U'Ѐ', .last = U'ӿ'},
        {.first = U'぀', .last = U'ヿ'},
        {.first = U'一', .last = U'鿿'},
}};

/**
 * @brief The sets the test alphabet reads, the space and the letters.
 */
const std::vector<Code_point_set> sets{
        {.symbol = ' ', .ranges = {space_points.begin(), space_points.end()}},
        {.symbol = 'a', .ranges = {letter_points.begin(), letter_points.end()}},
};

/**
 * @brief An alphabet of three classes: the space, the letters, and everything else.
 */
const Alphabet alphabet{.symbols = " !a", .sets = sets, .other = '!'};

/**
 * @brief A pattern in GPT-2's shape over the three classes: a letter run or a run of everything else, each after an
 *        optional space, a run of spaces that only a space or the end follows, as GPT-2's `\s+(?!\S)`, and a run of
 *        spaces.
 */
const std::vector<Alternative> alternatives{
        {.language = concat(optional(text(" ")), plus(text("a"))), .gate = " !a"},
        {.language = concat(optional(text(" ")), plus(any_of(Set{'!'}))), .gate = " !a"},
        {.language = plus(text(" ")), .gate = " "},
        {.language = plus(text(" ")), .gate = " !a"},
};

/**
 * @brief The test pattern.
 */
const Pattern pattern{.alphabet = alphabet, .alternatives = alternatives};

/**
 * @brief Returns a definition under the rank rule: the single bytes, then every string of two and three letters over a,
 *        b and c and every space followed by one of them, ranked in a seeded random order, with three special tokens
 *        after them, the last a single byte.
 * @return The definition.
 */
Definition test_definition()
{
    constexpr std::string_view letters{"abc"};

    std::vector<std::string> merged{};

    for (const auto first : letters)
    {
        merged.push_back(std::string{' '} + first);

        for (const auto second : letters)
        {
            merged.push_back(std::string{first} + second);

            for (const auto third : letters)
            {
                merged.push_back(std::string{first} + second + third);
            }
        }
    }

    std::mt19937 random{11};

    std::ranges::shuffle(merged, random);

    std::vector<std::string> spellings{};

    for (unsigned value{0}; value < 256; ++value)
    {
        spellings.emplace_back(1, static_cast<char>(value));
    }

    spellings.insert(spellings.end(), merged.begin(), merged.end());

    const auto first_special{static_cast<Token_id_t>(spellings.size())};

    std::vector<Special_token> specials{
            {.spelling = "<|end|>", .id = first_special},
            {.spelling = "<|end|><|end|>", .id = first_special + 1},
            {.spelling = "!", .id = first_special + 2}};

    return {.merge_rule = Merge_rule::ranks,
            .whole_piece_lookup = true,
            .spellings = std::move(spellings),
            .merges = {},
            .specials = std::move(specials)};
}

/**
 * @brief Returns the encoder of a definition under the test pattern.
 * @param definition The definition.
 * @param allowed The special tokens allowed.
 * @return The encoder.
 */
Encoder encoder_of(Definition definition, const std::vector<std::string>& allowed = {})
{
    const auto report{matisse::validate::validate(pattern)};

    return {std::move(definition), report, matisse::validate::Inventory::factorization, allowed};
}

/**
 * @brief Returns a seeded random text of the shapes the pattern and the special tokens meet: letter runs over a, b and
 *        c, runs of spaces, tabs and newlines, punctuation, multilingual letters, emoji, digits, and the spellings of
 *        the special tokens, some of them broken.
 * @param random The random sequence.
 * @param fragments The number of fragments joined.
 * @return The text, well-formed UTF-8.
 */
std::string random_text(std::mt19937& random, const std::size_t fragments)
{
    constexpr std::array<std::string_view, 24> shapes{
            "a",      "b",         "c",     "abc",        " ab",     " cab",           "  ",    "   ",
            "\t\t",   "\n\n",      " \n\t", "!",          "?!",      "12345",          "héllo", " wörld",
            "日本語", " Ελληνικά", "рус",   "\U0001F642", "<|end|>", "<|end|><|end|>", "<|en",  "|>"};

    std::uniform_int_distribution<std::size_t> shape{0, shapes.size() - 1};

    std::string text{};

    for (std::size_t count{0}; count < fragments; ++count)
    {
        text += shapes[shape(random)];
    }

    return text;
}

/**
 * @brief Returns whether a byte continues a UTF-8 sequence rather than beginning one.
 * @param byte The byte.
 * @return True for a continuation byte.
 */
bool is_continuation(const char byte)
{
    return (static_cast<unsigned char>(byte) & 0xC0U) == 0x80U;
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
 * @brief Returns a text with the last byte of its code point at a byte flipped in its lowest bit, which keeps it a
 *        continuation byte and the code point well-formed and makes that byte the first at which the two differ; the
 *        text itself where the code point is a single byte.
 * @param text The text, well-formed UTF-8.
 * @param at The start of the code point.
 * @return The text nudged.
 */
std::string nudged(const std::string_view text, const std::size_t at)
{
    auto last{at + 1};

    while (last < text.size() && is_continuation(text[last]))
    {
        ++last;
    }

    std::string out{text};

    if (last - at > 1)
    {
        out[last - 1] = static_cast<char>(static_cast<unsigned char>(out[last - 1]) ^ 1U);
    }

    return out;
}

/**
 * @brief Returns every string of up to a number of fragments, the empty one first.
 * @param fragments The fragments.
 * @param depth The most fragments joined.
 * @return The strings.
 */
std::vector<std::string> strings_up_to(const std::span<const std::string_view> fragments, const std::size_t depth)
{
    std::vector<std::string> all{""};

    std::vector<std::string> layer{""};

    for (std::size_t joined{0}; joined < depth; ++joined)
    {
        std::vector<std::string> next{};

        for (const auto& string : layer)
        {
            for (const auto fragment : fragments)
            {
                next.push_back(string + std::string{fragment});
            }
        }

        all.insert(all.end(), next.begin(), next.end());

        layer = std::move(next);
    }

    return all;
}

/**
 * @brief Returns the refusal a Prefix_keeper makes of an encoder's definition when it is built, empty when it makes
 *        none.
 * @param encoder The encoder.
 * @return The refusal's message.
 */
std::string keeper_refusal(const Encoder& encoder)
{
    try
    {
        std::ignore = Prefix_keeper{encoder};
    }
    catch (const std::invalid_argument& refusal)
    {
        return refusal.what();
    }

    return {};
}

/**
 * @brief Returns the refusal kept_prefix() makes of a text and its ids under a keeper, empty when it makes none.
 * @param keeper The keeper.
 * @param text The text.
 * @param changed The first byte at which a new text may differ.
 * @param ids The ids of the text, none unless given.
 * @return The refusal's message.
 */
std::string kept_prefix_refusal(
        const Prefix_keeper& keeper, const std::string_view text, const std::size_t changed,
        const std::span<const Token_id_t> ids = {})
{
    try
    {
        std::ignore = keeper.kept_prefix(text, ids, changed);
    }
    catch (const std::invalid_argument& refusal)
    {
        return refusal.what();
    }

    return {};
}

} // namespace

TEST(Prefix_keeper_test,
     The_kept_ids_begin_every_new_text_s_ids_and_the_rest_is_encode_of_its_bytes_from_the_cut_on_edits)
{
    const std::array encoders{encoder_of(test_definition()), encoder_of(test_definition(), {"<|end|>", "!"})};

    std::mt19937 random{61};

    for (std::size_t count{0}; count < 600; ++count)
    {
        const auto text{random_text(random, 30)};

        std::vector<std::size_t> starts{};

        for (std::size_t at{0}; at <= text.size(); ++at)
        {
            if (at == text.size() || !is_continuation(text[at]))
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

        // The truncation, the text itself, an append or the rest replaced, an insertion, and a code point deleted or
        // replaced.
        const std::vector<std::string> new_texts{
                head, text, head + inserted, head + inserted + tail, head + rest, head + inserted + rest};

        // The code point at the change nudged in its last byte, which is then the first byte the two texts differ at.
        const auto other{nudged(text, change)};

        const auto differs{std::ranges::mismatch(text, other).in1 - text.begin()};

        const auto first_differing{static_cast<std::size_t>(differs)};

        const std::vector<std::string> completed{other, other.substr(0, after) + inserted};

        for (const auto& encoder : encoders)
        {
            const auto kept{expect_kept(encoder, text, change, new_texts)};

            EXPECT_LE(kept, streamed_count(encoder, head)) << text << " changed at " << change;

            if (other != text)
            {
                std::ignore = expect_kept(encoder, text, first_differing, completed);
            }
        }
    }
}

TEST(Prefix_keeper_test, The_kept_ids_begin_the_ids_of_every_continuation_of_up_to_three_fragments_at_every_change)
{
    const std::array encoders{encoder_of(test_definition()), encoder_of(test_definition(), {"<|end|>", "!"})};

    constexpr std::array<std::string_view, 9> fragments{"a", "bc", " ", "  ", "!", "?", "<|en", "d|>", "é"};

    // Every text of up to three fragments, every change at a code point, and every continuation of up to three.
    const auto texts{strings_up_to(fragments, 3)};

    const auto continuations{strings_up_to(fragments, 3)};

    for (const auto& text : texts)
    {
        for (std::size_t change{0}; change <= text.size(); ++change)
        {
            if (change < text.size() && is_continuation(text[change]))
            {
                continue;
            }

            std::vector<std::string> new_texts{};

            for (const auto& continuation : continuations)
            {
                new_texts.push_back(text.substr(0, change) + continuation);
            }

            for (const auto& encoder : encoders)
            {
                std::ignore = expect_kept(encoder, text, change, new_texts);
            }
        }
    }
}

TEST(Prefix_keeper_test, A_token_cut_out_inside_which_a_later_spelling_can_begin_is_kept_whole_and_its_end_is_the_cut)
{
    auto definition{test_definition()};

    auto next{definition.specials.back().id};

    for (const auto spelling : {"<|a|>", "|>xyz"})
    {
        definition.specials.push_back({.spelling = spelling, .id = ++next});
    }

    const auto encoder{encoder_of(definition, {"<|a|>", "|>xyz"})};

    const Prefix_keeper keeper{encoder};

    const std::string text{"<|a|>"};

    const auto ids{encoder.encode(text)};

    // The hold begins at |>, inside <|a|>, which no continuation can move, so the token is kept and its end is the cut.
    const auto [kept, bytes]{keeper.kept_prefix(text, ids, text.size())};

    EXPECT_EQ(kept, 1U);
    EXPECT_EQ(bytes, 5U);

    const std::vector<std::string> new_texts{"<|a|>", "<|a|>xyz", "<|a|>xy", "<|a|>|>xyz"};

    std::ignore = expect_kept(encoder, text, text.size(), new_texts);
}

TEST(Prefix_keeper_test,
     Two_special_tokens_that_share_an_id_are_told_apart_by_the_text_where_the_kept_prefix_reads_them)
{
    auto definition{test_definition()};

    const auto end{definition.specials.front().id};

    definition.specials.push_back({.spelling = "<x>", .id = end});

    const auto encoder{encoder_of(definition, {"<|end|>", "<x>"})};

    const Prefix_keeper keeper{encoder};

    constexpr std::array<std::string_view, 5> fragments{"a", " b", "<x>", "<|end|>", "<"};

    // The id the two share spells either, so the walk back reads which one the text holds where the id ends.
    for (const std::string text : {"a<x>b<|end|>c", "<|end|><x> ab", "<x><x>"})
    {
        const auto ids{encoder.encode(text)};

        for (std::size_t change{0}; change <= text.size(); ++change)
        {
            const auto [kept, bytes]{keeper.kept_prefix(text, ids, change)};

            ASSERT_LE(bytes, change) << text;

            for (const auto& continuation : strings_up_to(fragments, 2))
            {
                const auto new_text{text.substr(0, change) + continuation};

                const auto rest{encoder.encode(std::string_view{new_text}.substr(bytes))};

                std::vector<Token_id_t> spliced{ids.begin(), ids.begin() + static_cast<std::ptrdiff_t>(kept)};

                spliced.insert(spliced.end(), rest.begin(), rest.end());

                EXPECT_EQ(spliced, encoder.encode(new_text)) << text << " changed at " << change << " to " << new_text;
            }
        }
    }

    const auto [kept, bytes]{keeper.kept_prefix("a<x>b<|end|>c", encoder.encode("a<x>b<|end|>c"), 13)};

    EXPECT_EQ(kept, 4U);
    EXPECT_EQ(bytes, 12U);
}

TEST(Prefix_keeper_test, A_marked_token_that_a_held_unmarked_spelling_can_end_inside_is_held_in_the_second_pass)
{
    auto definition{test_definition()};

    auto next{definition.specials.back().id};

    definition.specials.push_back({.spelling = "cdX", .id = ++next});

    for (const auto spelling : {"ab", "abcd"})
    {
        definition.specials.push_back({.spelling = spelling, .id = ++next, .normalized = true});
    }

    const auto encoder{encoder_of(definition, {"cdX", "ab", "abcd"})};

    // In abcdX the unmarked cdX is cut out first and ab out of the stretch it leaves; in abcdY there is no cdX and the
    // second pass takes abcd, so ab is not kept: the second pass holds from ab, which begins abcd across the first
    // pass's hold at cd.
    EXPECT_EQ(expect_kept(encoder, "abcdX", 4, std::vector<std::string>{"abcdY", "abcdX", "abcd"}), 0U);
    EXPECT_EQ(expect_kept(encoder, "abcd", 4, std::vector<std::string>{"abcdX", "abcd"}), 0U);
    EXPECT_EQ(expect_kept(encoder, "ab ab", 5, std::vector<std::string>{"ab abcd", "ab ab"}), 1U);
}

TEST(Prefix_keeper_test, A_change_inside_a_code_point_is_read_from_the_start_of_the_code_point)
{
    const auto encoder{encoder_of(test_definition())};

    const Prefix_keeper keeper{encoder};

    // é is C3 A9 and è is C3 A8, so a change at the second byte of é may complete the code point otherwise.
    const std::string text{"ab \xC3\xA9"};

    const auto ids{encoder.encode(text)};

    const auto inside{keeper.kept_prefix(text, ids, 4)};

    const auto at_start{keeper.kept_prefix(text, ids, 3)};

    EXPECT_EQ(inside.ids, at_start.ids);
    EXPECT_EQ(inside.bytes, at_start.bytes);
    EXPECT_LE(inside.bytes, 3U);

    std::ignore = expect_kept(encoder, text, 4, std::vector<std::string>{"ab \xC3\xA8", "ab \xC3\xA9", "ab \xC3\xA8z"});
}

TEST(Prefix_keeper_test, Construction_refuses_a_normalizer_a_token_that_strips_white_space_and_a_byte_that_is_no_token)
{
    auto normalizing{test_definition()};

    normalizing.normalizer = {matisse::load::Normalization::nfc};

    EXPECT_TRUE(keeper_refusal(encoder_of(normalizing)).contains("has a normalizer"));

    const auto next{test_definition().specials.back().id + 1};

    for (const auto& [lstrip, rstrip, mark] : {std::tuple{true, false, "lstrip"}, std::tuple{false, true, "rstrip"}})
    {
        auto stripping{test_definition()};

        stripping.added = {{.spelling = "<t>", .id = next, .lstrip = lstrip, .rstrip = rstrip}};

        const auto refusal{keeper_refusal(encoder_of(stripping))};

        EXPECT_TRUE(refusal.contains(std::format(R"(the token "<t>" at id {} is marked {})", next, mark))) << refusal;
    }

    // Under the pair rule a byte that is no token, here 0xC3, is dropped from its piece.
    std::vector<std::string> spellings{};

    for (unsigned value{0}; value < 256; ++value)
    {
        spellings.emplace_back(1, static_cast<char>(value));
    }

    spellings[0xC3] = "\xC3\xC3";

    const Definition dropping{
            .merge_rule = Merge_rule::pairs,
            .whole_piece_lookup = false,
            .spellings = std::move(spellings),
            .merges = {},
            .specials = {}};

    const auto refusal{keeper_refusal(encoder_of(dropping))};

    EXPECT_TRUE(refusal.contains(R"(the byte \xC3, which well-formed UTF-8 holds, is no token)")) << refusal;

    const auto plain{encoder_of(test_definition())};

    EXPECT_TRUE(keeper_refusal(plain).empty());

    const Prefix_keeper keeper{plain};

    EXPECT_TRUE(kept_prefix_refusal(keeper, "ab", 2).empty());
}

TEST(Prefix_keeper_test, Kept_prefix_refuses_an_id_that_is_neither_an_ordinary_token_nor_a_token_cut_out_naming_it)
{
    const auto definition{test_definition()};

    const auto end{definition.specials.front().id};

    // The ids of an encoder that cuts out <|end|>, read by one that does not, under which its id is no token.
    const std::string text{"a<|end|>b"};

    const auto ids{encoder_of(definition, {"<|end|>"}).encode(text)};

    const auto encoder{encoder_of(definition)};

    const Prefix_keeper keeper{encoder};

    const auto refusal{kept_prefix_refusal(keeper, text, 1, ids)};

    EXPECT_TRUE(refusal.contains(std::format("the id {} at index 1 is neither an ordinary token", end))) << refusal;
}

TEST(Prefix_keeper_test, Kept_prefix_refuses_an_id_at_a_hole_of_the_vocabulary_that_no_token_cut_out_names)
{
    auto definition{test_definition()};

    const auto end{definition.specials.front().id};

    // The vocabulary reaches the id of <|end|> with a hole there, as Whisper's holds one under its special token.
    definition.spellings.resize(end + 1);

    const std::string text{"a<|end|>b"};

    const auto ids{encoder_of(definition, {"<|end|>"}).encode(text)};

    const auto encoder{encoder_of(definition)};

    const Prefix_keeper keeper{encoder};

    const auto refusal{kept_prefix_refusal(keeper, text, 1, ids)};

    EXPECT_TRUE(refusal.contains(std::format("the id {} at index 1 is neither an ordinary token", end))) << refusal;
}

TEST(Prefix_keeper_test, Construction_refuses_two_tokens_cut_out_that_share_an_id_where_one_spelling_ends_the_other)
{
    auto definition{test_definition()};

    const auto end{definition.specials.front().id};

    const auto next{definition.specials.back().id + 1};

    definition.specials.push_back({.spelling = "|end|>", .id = end});
    definition.specials.push_back({.spelling = "x<", .id = next});

    const auto encoder{encoder_of(definition, {"<|end|>", "|end|>", "x<"})};

    // In x<|end|> the token x< is cut out first, so the shared id stands for |end|>, whose bytes <|end|> ends in as
    // well: no text tells the two apart, and the definition is refused whatever the text.
    const auto refusal{keeper_refusal(encoder)};

    EXPECT_TRUE(refusal.contains(std::format(R"(the tokens "<|end|>" and "|end|>" share the id {})", end))) << refusal;
}

TEST(Prefix_keeper_test, Kept_prefix_refuses_bytes_it_classes_that_are_not_utf_8_as_classes_of_refuses_them)
{
    const auto encoder{encoder_of(test_definition())};

    const Prefix_keeper keeper{encoder};

    EXPECT_THROW(std::ignore = keeper.kept_prefix("ab\xFF", {}, 3), std::invalid_argument);
}
