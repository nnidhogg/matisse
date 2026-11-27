#include "matisse/encode/encoder.hpp"

#include <algorithm>
#include <array>
#include <cstddef>
#include <format>
#include <functional>
#include <gtest/gtest.h>
#include <optional>
#include <random>
#include <ranges>
#include <set>
#include <span>
#include <stdexcept>
#include <string>
#include <string_view>
#include <thread>
#include <tuple>
#include <type_traits>
#include <utility>
#include <vector>

#include <munch/regex/regex.hpp>
#include <munch/regex/set.hpp>
#include <munch/regex/utf8.hpp>

#include "matisse/encode/merger.hpp"
#include "matisse/encode/piece_cache.hpp"
#include "matisse/encode/stream_encoder.hpp"
#include "matisse/normalize/nfc.hpp"
#include "matisse/pretok/classes.hpp"
#include "matisse/pretok/segmenter.hpp"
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
using matisse::validate::Inventory;
using matisse::validate::Window_table;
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
 * @brief An alphabet of one class, every code point in it.
 */
const Alphabet one_symbol{.symbols = "a", .sets = {}, .other = 'a'};

/**
 * @brief A pattern over the one class whose every piece is one code point, so that a window of any width is certified
 *        at its last symbol.
 */
const std::vector<Alternative> single_alternatives{
        {.language = text("a"), .gate = "a"},
};

/**
 * @brief The single-symbol pattern over the one class.
 */
const Pattern single{.alphabet = one_symbol, .alternatives = single_alternatives};

/**
 * @brief A span of a text's bytes, an occurrence of a special token or a stretch between them: where it begins and the
 *        byte after it.
 */
struct Span
{
    /**
     * @brief The byte at which the span begins.
     */
    std::size_t begin{};

    /**
     * @brief The byte after the span.
     */
    std::size_t end{};
};

/**
 * @brief An anchor of a text, as brute force finds it: where it stands and where its stretch begins.
 */
struct Anchor
{
    /**
     * @brief The anchor's byte.
     */
    std::size_t at{};

    /**
     * @brief The first byte of the stretch between special tokens that holds it.
     */
    std::size_t stretch{};
};

/**
 * @brief Returns a definition under the rank rule: the single bytes, then every string of two and three letters over a,
 *        b and c and every space followed by one of them, ranked in a seeded random order, then the given tokens, with
 *        three special tokens after them, the last a single byte.
 * @param tokens Further multi-byte tokens, ranked last.
 * @return The definition.
 */
Definition test_definition(const std::vector<std::string>& tokens = {})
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

    spellings.insert(spellings.end(), tokens.begin(), tokens.end());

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
 * @param inventory The inventory whose cuts the encoder takes.
 * @return The encoder.
 */
Encoder encoder_of(
        Definition definition, const std::vector<std::string>& allowed = {},
        const Inventory inventory = Inventory::factorization)
{
    const auto report{matisse::validate::validate(pattern)};

    return {std::move(definition), report, inventory, allowed};
}

/**
 * @brief Returns the ids of a text with no special token in it, each piece the pattern segments looked up whole or
 *        merged, with no cache.
 * @param definition The definition.
 * @param text The text.
 * @return The ids.
 */
std::vector<Token_id_t> uncached_ids(const Definition& definition, const std::string_view text)
{
    const Merger merger{definition};

    const matisse::pretok::Segmenter segmenter{pattern};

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
 * @brief Returns the refusal an Encoder makes of an allowed spelling, empty when it makes none.
 * @param allowed The spellings allowed.
 * @return The refusal's message.
 */
std::string encoder_refusal(const std::vector<std::string>& allowed)
{
    try
    {
        std::ignore = encoder_of(test_definition(), allowed);
    }
    catch (const std::invalid_argument& refusal)
    {
        return refusal.what();
    }

    return {};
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
 * @brief Returns the occurrences of the allowed special tokens in a text by brute force: at every byte from the front,
 *        the longest allowed spelling that begins there, if any, the search going on after it.
 * @param text The text.
 * @param allowed The allowed spellings.
 * @return The occurrences, ascending.
 */
std::vector<Span> special_spans(const std::string_view text, const std::vector<std::string>& allowed)
{
    std::vector<Span> spans{};

    for (std::size_t at{0}; at < text.size();)
    {
        std::size_t longest{0};

        for (const auto& spelling : allowed)
        {
            if (text.substr(at).starts_with(spelling))
            {
                longest = std::max(longest, spelling.size());
            }
        }

        if (longest == 0)
        {
            ++at;

            continue;
        }

        spans.push_back({.begin = at, .end = at + longest});

        at += longest;
    }

    return spans;
}

/**
 * @brief Returns the length of the white space code point that begins at a byte of a text, of Unicode's White_Space as
 *        the regex crate's `\s` reads it, decoding the text there.
 * @param text The text, UTF-8.
 * @param at The byte, where a code point begins.
 * @return The code point's length, zero when it is no white space or the text ends there.
 */
std::size_t white_space_at(const std::string_view text, const std::size_t at)
{
    const std::set<char32_t> white_space{0x09,   0x0A,   0x0B,   0x0C,   0x0D,   0x20,   0x85,   0xA0,   0x1680,
                                         0x2000, 0x2001, 0x2002, 0x2003, 0x2004, 0x2005, 0x2006, 0x2007, 0x2008,
                                         0x2009, 0x200A, 0x2028, 0x2029, 0x202F, 0x205F, 0x3000};

    if (at >= text.size())
    {
        return 0;
    }

    const auto lead{static_cast<unsigned char>(text[at])};

    const auto length{lead < 0x80U ? 1UZ : lead < 0xE0U ? 2UZ : lead < 0xF0U ? 3UZ : 4UZ};

    char32_t point{length == 1 ? lead : static_cast<char32_t>(lead & (0xFFU >> (length + 1)))};

    for (std::size_t index{1}; index < length; ++index)
    {
        point = (point << 6U) | static_cast<char32_t>(static_cast<unsigned char>(text[at + index]) & 0x3FU);
    }

    return white_space.contains(point) ? length : 0;
}

/**
 * @brief Returns the occurrences of the tokens cut out of a text by brute force, in Hugging Face's two passes, as the
 *        design states them: those without the mark `normalized` cut out of the whole text, at every byte from the
 *        front the longest that begins there, a token marked lstrip taking the white space before it back to the end
 *        of the previous occurrence and one marked rstrip the white space after it, the search going on after the
 *        match, then those with the mark out of each stretch the first pass leaves, in the same way.
 * @param text The text.
 * @param tokens The tokens cut out.
 * @return Each occurrence with the index of its token, ascending.
 */
std::vector<std::pair<Span, std::size_t>> cut_spans(
        const std::string_view text, const std::vector<Special_token>& tokens)
{
    const auto longest_at{[&](const std::string_view stretch, const std::size_t at, const bool normalized) {
        std::optional<std::size_t> longest{};

        for (std::size_t index{0}; index < tokens.size(); ++index)
        {
            const auto& spelling{tokens[index].spelling};

            const auto longer{!longest || spelling.size() > tokens[*longest].spelling.size()};

            if (tokens[index].normalized == normalized && stretch.substr(at).starts_with(spelling) && longer)
            {
                longest = index;
            }
        }

        return longest;
    }};

    // One pass over a stretch, of the tokens with the mark or without it.
    const auto pass{[&](const std::size_t begin, const std::size_t end, const bool normalized) {
        std::vector<std::pair<Span, std::size_t>> found{};

        const auto stretch{text.substr(0, end)};

        // The starts of the code points the search has passed since the previous occurrence's match.
        std::vector<std::size_t> starts{};

        auto previous_end{begin};

        for (auto at{begin}; at < end;)
        {
            const auto longest{longest_at(stretch, at, normalized)};

            if (!longest && !is_continuation(stretch[at]))
            {
                starts.push_back(at);
            }

            if (!longest)
            {
                ++at;

                continue;
            }

            const auto& [spelling, id, marked, lstrip, rstrip]{tokens[*longest]};

            auto span_begin{at};

            auto back{starts.size()};

            while (lstrip && back > 0 && starts[back - 1] >= previous_end &&
                   white_space_at(stretch, starts[back - 1]) > 0)
            {
                --back;

                span_begin = starts[back];
            }

            auto span_end{at + spelling.size()};

            while (rstrip && white_space_at(stretch, span_end) > 0)
            {
                span_end += white_space_at(stretch, span_end);
            }

            found.push_back({{.begin = span_begin, .end = span_end}, *longest});

            previous_end = span_end;

            starts.clear();

            at += spelling.size();
        }

        return found;
    }};

    std::vector<std::pair<Span, std::size_t>> found{};

    std::size_t begin{0};

    for (const auto& occurrence : pass(0, text.size(), false))
    {
        const auto& [span, index]{occurrence};

        const auto inner{pass(begin, span.begin, true)};

        found.insert(found.end(), inner.begin(), inner.end());

        found.push_back(occurrence);

        begin = span.end;
    }

    const auto last{pass(begin, text.size(), true)};

    found.insert(found.end(), last.begin(), last.end());

    return found;
}

/**
 * @brief Returns the ids of a text by brute force: the tokens cut out as cut_spans() cuts them, each emitting its id,
 *        and each stretch between them segmented and merged with no cache.
 * @param definition The definition.
 * @param tokens The tokens cut out, the allowed special tokens and the added ones.
 * @param text The text.
 * @return The ids.
 */
std::vector<Token_id_t> reference_ids(
        const Definition& definition, const std::vector<Special_token>& tokens, const std::string_view text)
{
    std::vector<Token_id_t> ids{};

    std::size_t start{0};

    const auto append_stretch{[&](const std::size_t end) {
        const auto stretch{uncached_ids(definition, text.substr(start, end - start))};

        ids.insert(ids.end(), stretch.begin(), stretch.end());
    }};

    for (const auto& [span, token] : cut_spans(text, tokens))
    {
        append_stretch(span.begin);

        ids.push_back(tokens[token].id);

        start = span.end;
    }

    append_stretch(text.size());

    return ids;
}

/**
 * @brief Expects a stream to give a text's ids, pushed in two parts at every byte and then a byte at a time, every id
 *        returned a prefix of them after each push.
 * @param encoder The encoder.
 * @param text The text.
 * @param expected The ids.
 */
void expect_streamed(const Encoder& encoder, const std::string_view text, const std::vector<Token_id_t>& expected)
{
    const auto streamed_in{[&](const std::vector<std::string_view>& parts) {
        Stream_encoder stream{encoder};

        std::vector<Token_id_t> streamed{};

        for (const auto part : parts)
        {
            const auto ids{stream.push(part)};

            streamed.insert(streamed.end(), ids.begin(), ids.end());

            const auto final_so_far{std::ranges::mismatch(streamed, expected).in1 == streamed.end()};

            EXPECT_TRUE(final_so_far) << text << " after a part " << part;
        }

        const auto rest{stream.finish()};

        streamed.insert(streamed.end(), rest.begin(), rest.end());

        return streamed;
    }};

    for (std::size_t split{0}; split <= text.size(); ++split)
    {
        const auto streamed{streamed_in({text.substr(0, split), text.substr(split)})};

        EXPECT_EQ(streamed, expected) << text << " split at " << split;
    }

    std::vector<std::string_view> bytes{};

    for (std::size_t at{0}; at < text.size(); ++at)
    {
        bytes.push_back(text.substr(at, 1));
    }

    EXPECT_EQ(streamed_in(bytes), expected) << text << " a byte at a time";
}

/**
 * @brief Returns the stretches of a text between its special tokens.
 * @param text The text.
 * @param spans The occurrences of the allowed special tokens.
 * @return The stretches, empty ones included.
 */
std::vector<Span> stretches_of(const std::string_view text, const std::vector<Span>& spans)
{
    std::vector<Span> stretches{};

    std::size_t begin{0};

    for (const auto& span : spans)
    {
        stretches.push_back({.begin = begin, .end = span.begin});

        begin = span.end;
    }

    stretches.push_back({.begin = begin, .end = text.size()});

    return stretches;
}

/**
 * @brief Returns the anchors of one stretch of a text by brute force: the byte of t + o for every occurrence at t of
 *        every window of a table certified at o, the stretch's start left out.
 * @param table The window table.
 * @param text The text, well-formed UTF-8.
 * @param begin The byte at which the stretch starts.
 * @param end The byte after the stretch.
 * @return The anchors, ascending.
 */
std::set<std::size_t> stretch_anchors(
        const Window_table& table, const std::string_view text, const std::size_t begin, const std::size_t end)
{
    const auto stretch{text.substr(begin, end - begin)};

    std::string symbols{};

    for (const auto symbol : matisse::pretok::classes_of(alphabet, stretch))
    {
        symbols += alphabet.symbols[symbol];
    }

    std::vector<std::size_t> offsets{};

    for (const auto [at, byte] : std::views::enumerate(stretch))
    {
        if (!is_continuation(byte))
        {
            offsets.push_back(begin + static_cast<std::size_t>(at));
        }
    }

    offsets.push_back(end);

    std::set<std::size_t> found{};

    for (const auto& [window, origin] : table.windows)
    {
        for (auto at{symbols.find(window)}; at != std::string::npos; at = symbols.find(window, at + 1))
        {
            if (at + origin > 0)
            {
                found.insert(offsets[at + origin]);
            }
        }
    }

    return found;
}

/**
 * @brief Returns every anchor of a text by brute force: the anchors of every stretch between special tokens.
 * @param table The window table.
 * @param text The text, well-formed UTF-8.
 * @param spans The occurrences of the allowed special tokens.
 * @return The anchors, by stretch and within one ascending.
 */
std::vector<Anchor> anchors_of(const Window_table& table, const std::string_view text, const std::vector<Span>& spans)
{
    std::vector<Anchor> anchors{};

    for (const auto [begin, end] : stretches_of(text, spans))
    {
        const auto found{stretch_anchors(table, text, begin, end)};

        for (const auto at : found)
        {
            anchors.push_back({.at = at, .stretch = begin});
        }
    }

    return anchors;
}

/**
 * @brief Returns the number of code points of a UTF-8 text.
 * @param text The text.
 * @return The count.
 */
std::size_t code_points(const std::string_view text)
{
    const auto starts_point{std::not_fn(is_continuation)};

    const auto points{std::ranges::count_if(text, starts_point)};

    return static_cast<std::size_t>(points);
}

/**
 * @brief Returns the boundaries chunk_boundaries() promises, by brute force over every cut: from each equal-division
 *        target, the least edge of a special token or anchor at or after it and after the previous boundary, an anchor
 *        counted only at least the width less one code points after the previous boundary and its stretch's start.
 * @param text The text.
 * @param spans The occurrences of the allowed special tokens.
 * @param anchors The anchors.
 * @param width The window table's width.
 * @param chunks The number of chunks aimed for.
 * @return The boundaries.
 */
std::vector<std::size_t> promised_boundaries(
        const std::string_view text, const std::vector<Span>& spans, const std::vector<Anchor>& anchors,
        const std::size_t width, const std::size_t chunks)
{
    std::vector<std::size_t> boundaries{0};

    const auto usable{std::min(chunks, text.size())};

    for (std::size_t index{1}; index < usable; ++index)
    {
        const auto target{text.size() * index / usable};

        const auto previous{boundaries.back()};

        const auto floor{std::max(target, previous + 1)};

        std::optional<std::size_t> least{};

        const auto offer{[&](const std::size_t cut) {
            if (cut >= floor && cut < text.size() && (!least || cut < *least))
            {
                least = cut;
            }
        }};

        for (const auto& [begin, end] : spans)
        {
            offer(begin);

            offer(end);
        }

        for (const auto& [at, stretch] : anchors)
        {
            const auto from{std::max(previous, stretch)};

            if (at >= from && code_points(text.substr(from, at - from)) >= width - 1)
            {
                offer(at);
            }
        }

        if (!least)
        {
            break;
        }

        boundaries.push_back(*least);
    }

    boundaries.push_back(text.size());

    return boundaries;
}

/**
 * @brief Expects every interior boundary of a text to be a certified cut: an edge of a special token, or an anchor at a
 *        code point outside every special token and a boundary of the pattern's segmentation of its stretch.
 * @param text The text.
 * @param spans The occurrences of the allowed special tokens.
 * @param anchors The anchors.
 * @param boundaries The boundaries.
 */
void expect_certified(
        const std::string_view text, const std::vector<Span>& spans, const std::vector<Anchor>& anchors,
        const std::vector<std::size_t>& boundaries)
{
    const matisse::pretok::Segmenter segmenter{pattern};

    for (const auto cut : boundaries | std::views::drop(1) | std::views::take(boundaries.size() - 2))
    {
        const auto edge{
                std::ranges::any_of(spans, [cut](const Span& span) { return span.begin == cut || span.end == cut; })};

        const auto inside{
                std::ranges::any_of(spans, [cut](const Span& span) { return span.begin < cut && cut < span.end; })};

        const auto anchor{std::ranges::find(anchors, cut, &Anchor::at)};

        EXPECT_FALSE(inside) << text << " cut " << cut;
        EXPECT_FALSE(is_continuation(text[cut])) << text << " cut " << cut;

        if (edge)
        {
            continue;
        }

        ASSERT_NE(anchor, anchors.end()) << text << " cut " << cut;

        const auto stretch_end{std::ranges::find_if(spans, [cut](const Span& span) { return span.begin > cut; })};

        const auto end{stretch_end == spans.end() ? text.size() : stretch_end->begin};

        const auto pieces{segmenter.boundaries(text.substr(anchor->stretch, end - anchor->stretch))};

        EXPECT_TRUE(std::ranges::contains(pieces, cut - anchor->stretch)) << text << " cut " << cut;
    }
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

    const auto [kept, bytes]{encoder.kept_prefix(text, ids, changed)};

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
 * @brief Returns the refusal kept_prefix() makes of a text and its ids under an encoder, empty when it makes none.
 * @param encoder The encoder.
 * @param text The text.
 * @param changed The first byte at which a new text may differ.
 * @param ids The ids of the text, none unless given.
 * @return The refusal's message.
 */
std::string kept_prefix_refusal(
        const Encoder& encoder, const std::string_view text, const std::size_t changed,
        const std::span<const Token_id_t> ids = {})
{
    try
    {
        std::ignore = encoder.kept_prefix(text, ids, changed);
    }
    catch (const std::invalid_argument& refusal)
    {
        return refusal.what();
    }

    return {};
}

} // namespace

TEST(Encoder_test, Encode_looks_up_or_merges_every_piece_the_pattern_segments_and_decode_spells_the_text_back)
{
    const auto definition{test_definition()};

    const auto encoder{encoder_of(definition)};

    for (const std::string_view text : {"abcab cab", "  ab!!  c", "a\tb\n\nc", "héllo wörld"})
    {
        const auto ids{encoder.encode(text)};

        EXPECT_EQ(ids, uncached_ids(definition, text)) << text;
        EXPECT_EQ(encoder.decode(ids), text);
    }
}

TEST(Encoder_test, The_empty_text_has_no_ids_and_no_ids_spell_the_empty_text)
{
    const auto encoder{encoder_of(test_definition())};

    EXPECT_TRUE(encoder.encode("").empty());
    EXPECT_TRUE(encoder.decode({}).empty());
}

TEST(Encoder_test, An_allowed_special_token_is_cut_out_with_its_id_and_one_not_allowed_is_ordinary_text)
{
    const auto definition{test_definition()};

    const auto end{definition.specials.front().id};

    const auto allowing{encoder_of(definition, {"<|end|>"})};

    const auto refusing{encoder_of(definition)};

    const auto ab{allowing.encode("ab")};

    const auto c{allowing.encode(" c")};

    auto expected{ab};

    expected.push_back(end);

    expected.insert(expected.end(), c.begin(), c.end());

    EXPECT_EQ(allowing.encode("ab<|end|> c"), expected);
    EXPECT_EQ(refusing.encode("ab<|end|> c"), uncached_ids(definition, "ab<|end|> c"));
    EXPECT_EQ(allowing.decode(allowing.encode("ab<|end|> c")), "ab<|end|> c");
}

TEST(Encoder_test, Among_allowed_special_tokens_that_begin_at_one_byte_the_longest_is_cut)
{
    const auto definition{test_definition()};

    const auto end{definition.specials[0].id};

    const auto end_end{definition.specials[1].id};

    const auto encoder{encoder_of(definition, {"<|end|>", "<|end|><|end|>"})};

    EXPECT_EQ(encoder.encode("<|end|><|end|><|end|>"), (std::vector<Token_id_t>{end_end, end}));
}

TEST(Encoder_test, An_allowed_spelling_that_is_not_one_of_the_definition_s_special_tokens_is_refused)
{
    const auto refusal{encoder_refusal({"<|end|>", "<|start|>"})};

    EXPECT_TRUE(refusal.contains(R"(the allowed spelling "<|start|>" is not one of the definition's special tokens)"))
            << refusal;
    EXPECT_TRUE(encoder_refusal({"<|end|>"}).empty());
}

TEST(Encoder_test, An_allowed_special_token_whose_spelling_is_empty_is_refused_naming_its_id)
{
    auto definition{test_definition()};

    const auto empty{definition.specials.back().id + 1};

    definition.specials.push_back({.spelling = "", .id = empty});

    try
    {
        std::ignore = encoder_of(definition, {"<|end|>", ""});

        ADD_FAILURE() << "Encoder took an empty allowed spelling";
    }
    catch (const std::invalid_argument& refusal)
    {
        const std::string_view message{refusal.what()};

        EXPECT_TRUE(message.contains(std::format("the allowed special token at id {} has an empty spelling", empty)))
                << message;
    }

    EXPECT_NO_THROW(std::ignore = encoder_of(definition, {"<|end|>"}));
}

TEST(Encoder_test, An_allowed_special_token_whose_id_is_an_ordinary_token_s_is_refused_naming_its_spelling_and_id)
{
    auto definition{test_definition()};

    const auto ordinary{static_cast<Token_id_t>('a')};

    definition.specials.push_back({.spelling = "<x>", .id = ordinary});

    try
    {
        std::ignore = encoder_of(definition, {"<|end|>", "<x>"});

        ADD_FAILURE() << "Encoder took an allowed special token with an ordinary token's id";
    }
    catch (const std::invalid_argument& refusal)
    {
        const std::string_view message{refusal.what()};

        EXPECT_TRUE(message.contains(
                std::format(R"(the allowed special token "<x>" has the id {} of an ordinary token)", ordinary)))
                << message;
    }

    EXPECT_NO_THROW(std::ignore = encoder_of(definition, {"<|end|>"}));
}

TEST(Encoder_test, Two_special_tokens_that_share_an_id_each_encode_to_it_and_decode_gives_the_first_listed)
{
    // o200k_harmony's <|endofprompt|> and <|reserved_200018|> share the id 200018 in tiktoken's table, which decodes it
    // as the first.
    auto definition{test_definition()};

    const auto end{definition.specials.front().id};

    definition.specials.push_back({.spelling = "<x>", .id = end});

    const auto encoder{encoder_of(definition, {"<|end|>", "<x>"})};

    for (const std::string_view text : {"<x>", "a<x>b<|end|>c", "<|end|><x><x>", "<x<|end|>x>"})
    {
        const auto expected{encoder.encode(text)};

        for (const std::size_t chunks : {1UZ, 2UZ, 3UZ, 4UZ})
        {
            EXPECT_EQ(encoder.encode_parallel(text, chunks), expected) << text << " in " << chunks;
        }

        Stream_encoder stream{encoder};

        std::vector<Token_id_t> streamed{};

        for (const auto byte : text)
        {
            const auto ids{stream.push(std::string_view{&byte, 1})};

            streamed.insert(streamed.end(), ids.begin(), ids.end());
        }

        const auto rest{stream.finish()};

        streamed.insert(streamed.end(), rest.begin(), rest.end());

        EXPECT_EQ(streamed, expected) << text;
    }

    EXPECT_EQ(encoder.encode("<x>"), (std::vector<Token_id_t>{end}));
    EXPECT_EQ(encoder.encode("<|end|>"), (std::vector<Token_id_t>{end}));
    EXPECT_EQ(encoder.decode(encoder.encode("a<x>b")), "a<|end|>b");

    // Allowing only the second spelling cuts it alone, and the first is ordinary text.
    const auto second{encoder_of(definition, {"<x>"})};

    EXPECT_EQ(second.encode("<x>"), (std::vector<Token_id_t>{end}));
    EXPECT_EQ(second.encode("<|end|>"), uncached_ids(definition, "<|end|>"));
}

TEST(Encoder_test, A_special_token_listed_twice_with_two_ids_is_refused_allowed_or_not_naming_both_ids)
{
    auto definition{test_definition()};

    const auto end{definition.specials.front().id};

    const auto next{definition.specials.back().id + 1};

    definition.specials.push_back({.spelling = "<|end|>", .id = next});

    const std::vector<std::vector<std::string>> allowed_sets{{}, {"<|end|>"}};

    for (const auto& allowed : allowed_sets)
    {
        try
        {
            std::ignore = encoder_of(definition, allowed);

            ADD_FAILURE() << "Encoder took one special token listed with two ids";
        }
        catch (const std::invalid_argument& refusal)
        {
            const std::string_view message{refusal.what()};

            EXPECT_TRUE(message.contains(
                    std::format(R"(the special token "<|end|>" is listed twice, with the ids {} and {})", end, next)))
                    << message;
        }
    }

    EXPECT_NO_THROW(std::ignore = encoder_of(test_definition(), {"<|end|>"}));
}

TEST(Encoder_test, A_special_token_whose_spelling_is_not_utf_8_is_refused_allowed_or_not_naming_its_bytes)
{
    auto definition{test_definition()};

    const auto next{definition.specials.back().id + 1};

    // A continuation byte first: allowed, it would begin inside the sequence of a code point such as é, C3 A9.
    definition.specials.push_back({.spelling = "\xA9X", .id = next});

    const std::vector<std::vector<std::string>> allowed_sets{{}, {"\xA9X"}, {"<|end|>", "\xA9X"}};

    for (const auto& allowed : allowed_sets)
    {
        try
        {
            std::ignore = encoder_of(definition, allowed);

            ADD_FAILURE() << "Encoder took a special token whose spelling is not UTF-8";
        }
        catch (const std::invalid_argument& refusal)
        {
            const std::string_view message{refusal.what()};

            EXPECT_TRUE(message.contains(R"(the special token "\xA9X" is not UTF-8)")) << message;
        }
    }

    EXPECT_NO_THROW(std::ignore = encoder_of(test_definition(), {"<|end|>"}));
}

TEST(Encoder_test, A_special_token_spelled_from_a_code_point_s_bytes_is_encoded_alike_serially_in_parallel_and_streamed)
{
    auto definition{test_definition()};

    const auto next{definition.specials.back().id + 1};

    definition.specials.push_back({.spelling = "éx", .id = next});

    const auto encoder{encoder_of(definition, {"<|end|>", "éx"})};

    for (const std::string_view text : {"é", "éé", "éx", "aéxé", "é<|end|>éx éa"})
    {
        const auto expected{encoder.encode(text)};

        for (const std::size_t chunks : {1UZ, 2UZ, 3UZ, 4UZ})
        {
            EXPECT_EQ(encoder.encode_parallel(text, chunks), expected) << text << " in " << chunks;
        }

        Stream_encoder stream{encoder};

        std::vector<Token_id_t> streamed{};

        for (const auto byte : text)
        {
            const auto ids{stream.push(std::string_view{&byte, 1})};

            streamed.insert(streamed.end(), ids.begin(), ids.end());
        }

        const auto rest{stream.finish()};

        streamed.insert(streamed.end(), rest.begin(), rest.end());

        EXPECT_EQ(streamed, expected) << text;
        EXPECT_EQ(encoder.decode(expected), text);
    }
}

TEST(Encoder_test, Special_tokens_marked_normalized_are_cut_out_of_the_stretches_the_others_leave_however_encoded)
{
    auto definition{test_definition()};

    auto next{definition.specials.back().id};

    const std::vector<std::string> unmarked{"bc", "<t>"};

    const std::vector<std::string> marked{"ab", "abc", "c<", "t>a"};

    for (const auto& spelling : unmarked)
    {
        definition.specials.push_back({.spelling = spelling, .id = ++next});
    }

    for (const auto& spelling : marked)
    {
        definition.specials.push_back({.spelling = spelling, .id = ++next, .normalized = true});
    }

    auto allowed{unmarked};

    allowed.insert(allowed.end(), marked.begin(), marked.end());

    const auto encoder{encoder_of(definition, allowed)};

    const auto id_of{[&](const std::string_view spelling) {
        return std::ranges::find(definition.specials, spelling, &Special_token::spelling)->id;
    }};

    // Hugging Face cuts bc out of abc before ab, which begins earlier, and leaves a.
    EXPECT_EQ(encoder.encode("abc"), (std::vector{Token_id_t{'a'}, id_of("bc")}));
    EXPECT_EQ(encoder.encode("abd"), (std::vector{id_of("ab"), Token_id_t{'d'}}));

    // The ids by brute force: the unmarked tokens cut out of the text, then the marked ones out of each stretch left.
    const auto two_passes{[&](const std::string_view text) {
        std::vector<Token_id_t> ids{};

        const auto append_stretch{[&](const std::string_view stretch) {
            std::size_t start{0};

            for (const auto [begin, end] : special_spans(stretch, marked))
            {
                const auto before{uncached_ids(definition, stretch.substr(start, begin - start))};

                ids.insert(ids.end(), before.begin(), before.end());

                const auto spelling{stretch.substr(begin, end - begin)};

                ids.push_back(id_of(spelling));

                start = end;
            }

            const auto rest{uncached_ids(definition, stretch.substr(start))};

            ids.insert(ids.end(), rest.begin(), rest.end());
        }};

        std::size_t start{0};

        for (const auto [begin, end] : special_spans(text, unmarked))
        {
            append_stretch(text.substr(start, begin - start));

            const auto spelling{text.substr(begin, end - begin)};

            ids.push_back(id_of(spelling));

            start = end;
        }

        append_stretch(text.substr(start));

        return ids;
    }};

    std::mt19937 random{29};

    constexpr std::array<std::string_view, 12> shapes{"a",  "b",  "c",  "ab", "bc", "<t>",
                                                      "<t", ">a", "c<", " ",  "d",  "<"};

    std::uniform_int_distribution<std::size_t> shape{0, shapes.size() - 1};

    std::uniform_int_distribution<std::size_t> fragments{1, 9};

    for (std::size_t count{0}; count < 3000; ++count)
    {
        std::string text{};

        for (auto left{fragments(random)}; left > 0; --left)
        {
            text += shapes[shape(random)];
        }

        const auto expected{two_passes(text)};

        ASSERT_EQ(encoder.encode(text), expected) << text;

        for (const std::size_t chunks : {2UZ, 3UZ, 4UZ})
        {
            ASSERT_EQ(encoder.encode_parallel(text, chunks), expected) << text << " in " << chunks;
        }

        // Pushes of one, two and three bytes end inside every spelling and between any two of them.
        for (const std::size_t push : {1UZ, 2UZ, 3UZ})
        {
            Stream_encoder stream{encoder};

            std::vector<Token_id_t> streamed{};

            for (std::size_t at{0}; at < text.size(); at += push)
            {
                const auto ids{stream.push(std::string_view{text}.substr(at, push))};

                streamed.insert(streamed.end(), ids.begin(), ids.end());

                const auto final_so_far{std::ranges::mismatch(streamed, expected).in1 == streamed.end()};

                ASSERT_TRUE(final_so_far) << text << " after " << at + push << " bytes in pushes of " << push;
            }

            const auto rest{stream.finish()};

            streamed.insert(streamed.end(), rest.begin(), rest.end());

            ASSERT_EQ(streamed, expected) << text << " in pushes of " << push;
        }
    }
}

TEST(Encoder_test, Added_tokens_are_cut_out_whatever_is_allowed_as_two_passes_by_brute_force_cut_them_however_encoded)
{
    std::mt19937 random{53};

    // Spellings over a few letters, marks, a space and a code point of two bytes, so that they overlap, one begins
    // another and one ends inside another's, and the stretches between them hold pieces the pattern segments.
    constexpr std::array<std::string_view, 7> pieces{"a", "b", "<", ">", " ", "é", "!"};

    std::uniform_int_distribution<std::size_t> piece{0, pieces.size() - 1};

    std::uniform_int_distribution<std::size_t> length{1, 3};

    std::bernoulli_distribution marked{0.5};

    std::size_t compared{0};

    const auto expect_parallel{
            [](const Encoder& encoder, const std::string& text, const std::vector<Token_id_t>& expected) {
                for (const std::size_t chunks : {2UZ, 3UZ, text.size() + 1})
                {
                    ASSERT_EQ(encoder.encode_parallel(text, chunks), expected) << text << " in " << chunks;
                }
            }};

    for (std::size_t model{0}; model < 40; ++model)
    {
        auto definition{test_definition()};

        definition.specials.clear();

        auto next{static_cast<Token_id_t>(definition.spellings.size())};

        std::set<std::string> spelled{};

        const auto token_count{2 + model % 5};

        for (std::size_t drawn{0}; drawn < token_count; ++drawn)
        {
            std::string spelling{};

            for (auto left{length(random)}; left > 0; --left)
            {
                spelling += pieces[piece(random)];
            }

            const auto [where, inserted]{spelled.insert(spelling)};

            if (!inserted)
            {
                continue;
            }

            const Special_token token{.spelling = spelling, .id = next++, .normalized = marked(random)};

            auto& kind{drawn % 2 == 0 ? definition.added : definition.specials};

            kind.push_back(token);
        }

        std::vector<std::string> texts{};

        for (std::size_t count{0}; count < 30; ++count)
        {
            std::string text{};

            for (auto left{length(random) + length(random)}; left > 0; --left)
            {
                const auto fragment{piece(random)};

                const auto& tokens{fragment % 2 == 0 ? definition.added : definition.specials};

                const auto spelled_token{fragment < 4 && !tokens.empty()};

                text += spelled_token ? tokens[fragment % tokens.size()].spelling : std::string{pieces[fragment]};
            }

            texts.push_back(std::move(text));
        }

        // Every subset of the special tokens allowed.
        for (std::size_t subset{0}; subset < (1UZ << definition.specials.size()); ++subset)
        {
            std::vector<std::string> allowed{};

            std::vector<Special_token> cut{};

            const auto in_subset{[subset](const std::size_t index) { return (subset >> index & 1U) != 0; }};

            const auto indices{std::views::iota(0UZ, definition.specials.size())};

            for (const auto index : indices | std::views::filter(in_subset))
            {
                const auto& special{definition.specials[index]};

                allowed.push_back(special.spelling);

                cut.push_back(special);
            }

            cut.insert(cut.end(), definition.added.begin(), definition.added.end());

            const auto encoder{encoder_of(definition, allowed)};

            for (const auto& text : texts)
            {
                const auto expected{reference_ids(definition, cut, text)};

                ASSERT_EQ(encoder.encode(text), expected) << text;
                ASSERT_EQ(encoder.decode(expected), text);

                ASSERT_NO_FATAL_FAILURE(expect_parallel(encoder, text, expected));

                expect_streamed(encoder, text, expected);

                ++compared;
            }
        }
    }

    EXPECT_GE(compared, 3000U);
}

TEST(Encoder_test, Tokens_that_strip_white_space_are_cut_out_with_it_as_two_passes_by_brute_force_cut_them)
{
    std::mt19937 random{59};

    // White space of one, two and three bytes beside the letters and marks, so that runs of it stand on both sides of
    // the spellings, between two of them and inside them.
    constexpr std::array<std::string_view, 8> pieces{"a", "b", "<", ">", " ", "\t", "\xE3\x80\x80", "é"};

    std::uniform_int_distribution<std::size_t> piece{0, pieces.size() - 1};

    std::uniform_int_distribution<std::size_t> length{1, 3};

    std::bernoulli_distribution flag{0.5};

    std::size_t compared{0};

    const auto expect_parallel{
            [](const Encoder& encoder, const std::string& text, const std::vector<Token_id_t>& expected) {
                for (const std::size_t chunks : {2UZ, 3UZ, text.size() + 1})
                {
                    ASSERT_EQ(encoder.encode_parallel(text, chunks), expected) << text << " in " << chunks;
                }
            }};

    for (std::size_t model{0}; model < 120; ++model)
    {
        auto definition{test_definition()};

        definition.specials.clear();

        auto next{static_cast<Token_id_t>(definition.spellings.size())};

        std::set<std::string> spelled{};

        for (std::size_t drawn{0}; drawn < 2 + model % 4; ++drawn)
        {
            std::string spelling{};

            for (auto left{length(random)}; left > 0; --left)
            {
                spelling += pieces[piece(random)];
            }

            const auto [where, inserted]{spelled.insert(spelling)};

            if (!inserted)
            {
                continue;
            }

            const Special_token token{
                    .spelling = spelling,
                    .id = next++,
                    .normalized = flag(random),
                    .lstrip = flag(random),
                    .rstrip = flag(random)};

            auto& kind{drawn % 2 == 0 ? definition.added : definition.specials};

            kind.push_back(token);
        }

        // A token marked rstrip beside one of its pass that begins with white space, which the reader refuses.
        std::vector<Special_token> every{definition.specials};

        every.insert(every.end(), definition.added.begin(), definition.added.end());

        const auto refused{std::ranges::any_of(every, [&](const Special_token& stripping) {
            return stripping.rstrip && std::ranges::any_of(every, [&](const Special_token& token) {
                       return token.normalized == stripping.normalized && white_space_at(token.spelling, 0) > 0;
                   });
        })};

        if (refused)
        {
            continue;
        }

        std::vector<std::string> texts{};

        for (std::size_t count{0}; count < 24; ++count)
        {
            std::string text{};

            for (auto left{length(random) + length(random)}; left > 0; --left)
            {
                const auto fragment{piece(random)};

                const auto spelled_token{fragment < 3};

                text += spelled_token ? every[fragment % every.size()].spelling : std::string{pieces[fragment]};
            }

            texts.push_back(std::move(text));
        }

        for (std::size_t subset{0}; subset < (1UZ << definition.specials.size()); ++subset)
        {
            std::vector<std::string> allowed{};

            std::vector<Special_token> cut{};

            const auto in_subset{[subset](const std::size_t index) { return (subset >> index & 1U) != 0; }};

            const auto indices{std::views::iota(0UZ, definition.specials.size())};

            for (const auto index : indices | std::views::filter(in_subset))
            {
                const auto& special{definition.specials[index]};

                allowed.push_back(special.spelling);

                cut.push_back(special);
            }

            cut.insert(cut.end(), definition.added.begin(), definition.added.end());

            const auto encoder{encoder_of(definition, allowed)};

            for (const auto& text : texts)
            {
                const auto expected{reference_ids(definition, cut, text)};

                ASSERT_EQ(encoder.encode(text), expected) << text;

                ASSERT_NO_FATAL_FAILURE(expect_parallel(encoder, text, expected));

                expect_streamed(encoder, text, expected);

                ++compared;
            }
        }
    }

    EXPECT_GE(compared, 1500U);
}

TEST(Encoder_test, An_added_token_is_refused_when_empty_not_utf_8_listed_twice_or_at_an_ordinary_token_s_id)
{
    const auto next{test_definition().specials.back().id + 1};

    const auto end{test_definition().specials.front().id};

    const std::vector<std::pair<std::vector<Special_token>, std::string>> refusals{
            {{{.spelling = "", .id = next}}, std::format("the added token at id {} has an empty spelling", next)},
            {{{.spelling = "\xA9X", .id = next}}, R"(the added token "\xA9X" is not UTF-8)"},
            {{{.spelling = "<|end|>", .id = next}},
             std::format(R"(the added token "<|end|>" is listed twice, with the ids {} and {})", end, next)},
            {{{.spelling = "<t>", .id = next}, {.spelling = "<t>", .id = next + 1}},
             std::format(R"(the added token "<t>" is listed twice, with the ids {} and {})", next, next + 1)},
            {{{.spelling = "<t>", .id = Token_id_t{'a'}}},
             std::format(R"(the added token "<t>" has the id {} of an ordinary token)", Token_id_t{'a'})}};

    for (const auto& [added, expected] : refusals)
    {
        auto definition{test_definition()};

        definition.added = added;

        try
        {
            std::ignore = encoder_of(definition, {"<|end|>"});

            ADD_FAILURE() << "Encoder took the added token " << added.front().spelling;
        }
        catch (const std::invalid_argument& refusal)
        {
            const std::string_view message{refusal.what()};

            EXPECT_TRUE(message.contains(expected)) << message;
        }
    }

    auto definition{test_definition()};

    definition.added = {{.spelling = "<t>", .id = next}};

    const auto encoder{encoder_of(definition)};

    EXPECT_EQ(encoder.encode("a<t>"), (std::vector{Token_id_t{'a'}, next}));
    EXPECT_EQ(encoder.decode(std::vector<Token_id_t>{next}), "<t>");
}

TEST(Encoder_test, A_token_at_its_own_entry_or_at_a_hole_is_cut_out_looked_up_whole_and_decoded_however_encoded)
{
    // GPT-2's tokenizer.json holds <|endoftext|> as an ordinary token and the special token at one id, and DeepSeek's
    // gives an added token an id whose entry no piece spells, a hole.
    auto definition{test_definition({"abcab", "<>"})};

    definition.specials.clear();

    const auto own{static_cast<Token_id_t>(definition.spellings.size() - 1)};

    const auto hole{static_cast<Token_id_t>(definition.spellings.size())};

    definition.spellings.emplace_back();

    definition.spellings.emplace_back("ba ");

    definition.specials.push_back({.spelling = "<>", .id = own});

    definition.added.push_back({.spelling = "c c", .id = hole});

    std::vector<Special_token> cut{definition.specials.back(), definition.added.back()};

    for (const auto& allowed : {std::vector<std::string>{}, std::vector<std::string>{"<>"}})
    {
        const auto encoder{encoder_of(definition, allowed)};

        const auto tokens{allowed.empty() ? std::vector{cut.back()} : cut};

        for (const std::string_view text : {"<>", "a<>c c", "c cc c<>", "abcab<>ba ", "<<>>", "ba c c", "c<>c"})
        {
            const auto expected{reference_ids(definition, tokens, text)};

            EXPECT_EQ(encoder.encode(text), expected) << text;
            EXPECT_EQ(encoder.decode(expected), text) << text;

            for (const std::size_t chunks : {2UZ, 3UZ, text.size() + 1})
            {
                EXPECT_EQ(encoder.encode_parallel(text, chunks), expected) << text << " in " << chunks;
            }

            expect_streamed(encoder, text, expected);
        }

        // As text <> is a piece the pattern leaves whole, which the whole-piece lookup reads as the token at its id.
        EXPECT_EQ(encoder.encode("<>"), (std::vector<Token_id_t>{own})) << allowed.size();
    }

    EXPECT_EQ(encoder_of(definition).decode(std::vector<Token_id_t>{hole}), "c c");

    definition.specials.back().spelling = "<u>";

    try
    {
        std::ignore = encoder_of(definition, {"<u>"});

        ADD_FAILURE() << "Encoder took a special token at the id of an ordinary token spelled otherwise";
    }
    catch (const std::invalid_argument& refusal)
    {
        const std::string_view message{refusal.what()};

        EXPECT_TRUE(message.contains(std::format(
                R"(the allowed special token "<u>" has the id {} of an ordinary token spelled otherwise)", own)))
                << message;
    }
}

TEST(Encoder_test, Decode_refuses_an_id_that_is_neither_an_ordinary_nor_a_special_token_naming_it_and_its_index)
{
    const auto definition{test_definition()};

    const auto beyond{definition.specials.back().id + 1};

    const auto encoder{encoder_of(definition)};

    try
    {
        std::ignore = encoder.decode(std::vector<Token_id_t>{'a', beyond});

        ADD_FAILURE() << "decode() took an id beyond the definition";
    }
    catch (const std::out_of_range& refusal)
    {
        const std::string_view message{refusal.what()};

        EXPECT_TRUE(message.contains(std::format("the id {} at index 1 is neither", beyond))) << message;
    }
}

TEST(Encoder_test, A_text_that_is_not_utf_8_is_refused_as_the_segmenter_refuses_it)
{
    const auto encoder{encoder_of(test_definition())};

    EXPECT_THROW(std::ignore = encoder.encode("ab\xFF"), std::invalid_argument);
}

TEST(Encoder_test, A_piece_that_is_a_token_the_merge_does_not_form_is_one_id_only_where_the_whole_piece_lookup_says_so)
{
    // xyz is a token, but neither xy nor yz is one, so the merge leaves x y z.
    auto definition{test_definition({"xyz"})};

    const auto xyz{static_cast<Token_id_t>(definition.spellings.size() - 1)};

    EXPECT_EQ(encoder_of(definition).encode("xyz"), std::vector{xyz});

    definition.whole_piece_lookup = false;

    EXPECT_EQ(encoder_of(definition).encode("xyz"), (std::vector<Token_id_t>{'x', 'y', 'z'}));
}

TEST(Encoder_test, A_byte_that_is_no_token_is_dropped_from_its_piece_alike_serially_in_parallel_and_streamed)
{
    // Under the pair rule the lead byte of é and à, 0xC3, is no token: each piece the pattern segments is merged with
    // it dropped, so that the letters on either side of it join, and decode() spells the text without it.
    std::vector<std::string> spellings{};

    for (unsigned value{0}; value < 256; ++value)
    {
        spellings.emplace_back(1, static_cast<char>(value));
    }

    spellings[0xC3] = "\xC3\xC3";

    const std::vector<munch::verifier::Merge> merges{
            {.left = "a", .right = "b"},
            {.left = "ab", .right = "c"},
            {.left = " ", .right = "a"}};

    for (const auto& [left, right] : merges)
    {
        spellings.push_back(left + right);
    }

    const Definition definition{
            .merge_rule = Merge_rule::pairs,
            .whole_piece_lookup = false,
            .spellings = std::move(spellings),
            .merges = merges,
            .specials = {}};

    const auto encoder{encoder_of(definition)};

    const Merger merger{definition};

    const matisse::pretok::Segmenter segmenter{pattern};

    std::mt19937 random{29};

    constexpr std::array<std::string_view, 9> shapes{"ab",        "c",         " a", "\u00E9", "\u00E0b",
                                                     "a\u00E9bc", " \u00E9ab", "x",  "  "};

    std::uniform_int_distribution<std::size_t> shape{0, shapes.size() - 1};

    for (std::size_t count{0}; count < 200; ++count)
    {
        std::string text{};

        for (std::size_t fragment{0}; fragment < 8; ++fragment)
        {
            text += shapes[shape(random)];
        }

        std::vector<Token_id_t> expected{};

        std::size_t start{0};

        for (const auto end : segmenter.boundaries(text))
        {
            std::string kept{text.substr(start, end - start)};

            std::erase(kept, '\xC3');

            const auto merged{merger.merged(kept)};

            expected.insert(expected.end(), merged.begin(), merged.end());

            start = end;
        }

        auto without{text};

        std::erase(without, '\xC3');

        const auto ids{encoder.encode(text)};

        ASSERT_EQ(ids, expected) << text;
        EXPECT_EQ(encoder.decode(ids), without) << text;

        for (const auto chunks : chunk_counts(text))
        {
            EXPECT_EQ(encoder.encode_parallel(text, chunks), ids) << text << " in " << chunks;
        }

        expect_streamed(encoder, text, ids);
    }
}

TEST(Encoder_test, Under_nfc_each_stretch_the_unmarked_tokens_leave_is_normalized_apart_alike_however_encoded)
{
    // The added token ae, unmarked, is cut out of the raw text, so that a combining acute after it composes with
    // nothing; the added token "e\u0301z", marked, is matched by its spelling normalized, "\u00E9z", in the normalized
    // stretches; and everything else is normalized and encoded as the definition with no normalizer encodes its NFC.
    auto definition{test_definition()};

    const auto first_added{static_cast<Token_id_t>(definition.spellings.size() + definition.specials.size())};

    definition.added = {
            {.spelling = "ae", .id = first_added, .normalized = false},
            {.spelling = "e\u0301z", .id = first_added + 1, .normalized = true}};

    auto identity{definition};

    identity.added = {{.spelling = "\u00E9z", .id = first_added + 1, .normalized = false}};

    definition.normalizer = {matisse::load::Normalization::nfc};

    const auto encoder{encoder_of(definition)};

    const auto plain{encoder_of(identity)};

    const auto ae{first_added};

    const auto acute_ids{plain.encode("\u0301")};

    std::vector<Token_id_t> expected_ae{ae};

    expected_ae.insert(expected_ae.end(), acute_ids.begin(), acute_ids.end());

    EXPECT_EQ(encoder.encode("ae\u0301"), expected_ae);
    EXPECT_EQ(encoder.encode("e\u0301"), plain.encode("\u00E9"));
    EXPECT_EQ(encoder.encode("e\u0301z"), std::vector{first_added + 1});
    EXPECT_EQ(encoder.encode("\u1100\u1161\u11A8"), plain.encode("\uAC01"));
    EXPECT_EQ(encoder.normalized("ae\u0301 e\u0301"), "ae\u0301 \u00E9");
    EXPECT_EQ(encoder.decode(encoder.encode("e\u0301")), "\u00E9");

    constexpr std::array<std::string_view, 15> shapes{"e",      "\u0301", "\u0323", "ae",      "e\u0301z",
                                                      "z",      " ",      "  ",     "\u1100",  "\u1161",
                                                      "\u11A8", "\u212B", "abc",    "a\u0308", "!"};

    // Each strip of the unmarked token as well, which the stream holds the white space of in the raw bytes.
    for (const auto& [lstrip, rstrip] : {std::pair{false, false}, std::pair{true, false}, std::pair{false, true}})
    {
        auto stripping{definition};

        stripping.added[0].lstrip = lstrip;

        stripping.added[0].rstrip = rstrip;

        const auto stripped{encoder_of(stripping)};

        std::mt19937 random{31};

        std::uniform_int_distribution<std::size_t> shape{0, shapes.size() - 1};

        for (std::size_t count{0}; count < 300; ++count)
        {
            std::string text{};

            for (std::size_t fragment{0}; fragment < 10; ++fragment)
            {
                text += shapes[shape(random)];
            }

            // The reference: the unmarked token cut out of the raw text with the white space it takes, each stretch
            // normalized alone and encoded by the definition with no normalizer, whose added token is the marked one's
            // spelling normalized.
            std::vector<Token_id_t> expected{};

            std::size_t from{0};

            for (auto at{text.find("ae")}; at != std::string::npos; at = text.find("ae", from))
            {
                auto before{text.substr(from, at - from)};

                const auto kept{lstrip ? before.find_last_not_of(' ') + 1 : before.size()};

                before.erase(kept);

                const auto stretch{plain.encode(matisse::normalize::nfc(before))};

                expected.insert(expected.end(), stretch.begin(), stretch.end());

                expected.push_back(ae);

                const auto after_token{at + 2};

                const auto after_spaces{std::min(text.find_first_not_of(' ', after_token), text.size())};

                from = rstrip ? after_spaces : after_token;
            }

            const auto rest{text.substr(from)};

            const auto last{plain.encode(matisse::normalize::nfc(rest))};

            expected.insert(expected.end(), last.begin(), last.end());

            const auto ids{stripped.encode(text)};

            ASSERT_EQ(ids, expected) << text << " lstrip " << lstrip << " rstrip " << rstrip;

            const auto read_size{stripped.normalized(text).size()};

            for (const auto chunks : chunk_counts(text))
            {
                EXPECT_EQ(stripped.encode_parallel(text, chunks), ids) << text << " in " << chunks;
                EXPECT_EQ(stripped.chunk_boundaries(text, chunks).back(), read_size) << text << " in " << chunks;
            }

            expect_streamed(stripped, text, ids);
        }
    }
}

TEST(Encoder_test, Refuses_two_marked_tokens_spelled_alike_once_normalized_and_takes_them_under_the_identity)
{
    auto definition{test_definition()};

    const auto first_added{static_cast<Token_id_t>(definition.spellings.size() + definition.specials.size())};

    definition.added = {
            {.spelling = "é", .id = first_added, .normalized = true},
            {.spelling = "é", .id = first_added + 1, .normalized = true}};

    EXPECT_NO_THROW(std::ignore = encoder_of(definition));

    definition.normalizer = {matisse::load::Normalization::nfc};

    try
    {
        std::ignore = encoder_of(definition);

        ADD_FAILURE() << "Encoder took two marked tokens spelled alike once normalized";
    }
    catch (const std::invalid_argument& refusal)
    {
        const std::string_view message{refusal.what()};

        EXPECT_TRUE(message.contains(std::format(
                R"(the tokens with the ids {} and {} are both spelled "\xC3\xA9" once normalized)", first_added,
                first_added + 1)))
                << message;
    }
}

TEST(Encoder_test, The_ids_are_those_of_no_cache_on_a_text_whose_distinct_pieces_fill_the_cache_past_its_bound)
{
    // Twenty thousand words of eight to fourteen letters over a, b and c, almost all distinct and none a token, so
    // every one is merged and a cache of 16,384 pieces stops filling at its bound.
    constexpr std::string_view letters{"abc"};

    std::mt19937 random{3};

    std::uniform_int_distribution<std::size_t> length{8, 14};

    std::uniform_int_distribution<std::size_t> letter{0, letters.size() - 1};

    std::string text{};

    std::set<std::string> words{};

    for (std::size_t count{0}; count < 20000; ++count)
    {
        std::string word{" "};

        for (auto left{length(random)}; left > 0; --left)
        {
            word += letters[letter(random)];
        }

        text += word;

        words.insert(std::move(word));
    }

    constexpr std::size_t bound{16384};

    ASSERT_GT(words.size(), bound);

    const auto definition{test_definition()};

    const auto encoder{encoder_of(definition)};

    const auto expected{uncached_ids(definition, text)};

    EXPECT_EQ(encoder.encode(text), expected);

    // A kept cache of that bound, full after the first call, gives the same ids on the second.
    Piece_cache cache{encoder, bound};

    EXPECT_EQ(encoder.encode(text, cache), expected);
    EXPECT_EQ(encoder.encode(text, cache), expected);
}

TEST(Encoder_test, A_cache_kept_across_calls_gives_encode_s_ids_on_texts_whose_pieces_repeat_from_call_to_call)
{
    const auto encoder{encoder_of(test_definition(), {"<|end|>"})};

    std::mt19937 random{11};

    Piece_cache cache{encoder, piece_cache_capacity};

    for (std::size_t count{0}; count < 500; ++count)
    {
        const auto text{random_text(random, 20)};

        EXPECT_EQ(encoder.encode(text, cache), encoder.encode(text)) << text;
    }
}

TEST(Encoder_test, Threads_that_each_keep_a_cache_of_their_own_give_encode_s_ids_on_every_document)
{
    const auto encoder{encoder_of(test_definition())};

    std::mt19937 random{13};

    std::vector<std::string> documents{};

    for (std::size_t count{0}; count < 400; ++count)
    {
        documents.push_back(random_text(random, 20));
    }

    constexpr std::size_t threads{4};

    std::vector<std::vector<Token_id_t>> encoded(documents.size());

    // Each thread takes every fourth document and writes its own slots, so the threads share only the encoder and the
    // documents, both read.
    const auto work{[&](const std::size_t first) {
        Piece_cache cache{encoder, piece_cache_capacity};

        for (auto index{first}; index < documents.size(); index += threads)
        {
            encoded[index] = encoder.encode(documents[index], cache);
        }
    }};

    {
        std::vector<std::jthread> workers{};

        for (std::size_t worker{0}; worker < threads; ++worker)
        {
            workers.emplace_back(work, worker);
        }
    }

    for (const auto [index, document] : std::views::enumerate(documents))
    {
        EXPECT_EQ(encoded[static_cast<std::size_t>(index)], encoder.encode(document)) << document;
    }
}

TEST(Encoder_test, The_ids_are_those_of_no_cache_and_decode_spells_the_text_back_on_seeded_random_texts)
{
    const auto definition{test_definition()};

    const auto allowing{encoder_of(definition, {"<|end|>", "<|end|><|end|>"})};

    const auto refusing{encoder_of(definition)};

    std::mt19937 random{5};

    for (std::size_t count{0}; count < 500; ++count)
    {
        const auto text{random_text(random, 40)};

        const auto ids{refusing.encode(text)};

        EXPECT_EQ(ids, uncached_ids(definition, text)) << text;
        EXPECT_EQ(refusing.decode(ids), text);
        EXPECT_EQ(allowing.decode(allowing.encode(text)), text);
    }
}

TEST(Encoder_test, Chunk_boundaries_cuts_as_brute_force_over_every_certified_cut_says_and_only_at_certified_cuts)
{
    const auto definition{test_definition()};

    const auto report{matisse::validate::validate(pattern)};

    constexpr std::array inventories{Inventory::factorization, Inventory::policy};

    // The one-byte special token can stand at the text's end and next to another, so a cut can meet both.
    const std::vector<std::vector<std::string>> allowed_lists{{}, {"<|end|>", "<|end|><|end|>"}, {"<|end|>", "!"}};

    for (const auto [inventory, allowed] : std::views::cartesian_product(inventories, allowed_lists))
    {
        const auto& table{inventory == Inventory::factorization ? report.factorization : report.policy};

        const Encoder encoder{definition, report, inventory, allowed};

        std::mt19937 random{17};

        for (std::size_t count{0}; count < 200; ++count)
        {
            const auto text{random_text(random, 20)};

            const auto spans{special_spans(text, allowed)};

            const auto anchors{anchors_of(table, text, spans)};

            for (const auto chunks : chunk_counts(text))
            {
                const auto boundaries{encoder.chunk_boundaries(text, chunks)};

                EXPECT_EQ(boundaries, promised_boundaries(text, spans, anchors, table.width, chunks))
                        << text << " in " << chunks;

                expect_certified(text, spans, anchors, boundaries);
            }
        }
    }
}

TEST(Encoder_test, Encode_parallel_gives_the_ids_of_encode_at_every_chunk_count_and_every_cut_on_seeded_random_texts)
{
    const auto definition{test_definition()};

    const auto report{matisse::validate::validate(pattern)};

    constexpr std::array inventories{Inventory::factorization, Inventory::policy};

    const std::vector<std::vector<std::string>> allowed_lists{{}, {"<|end|>", "<|end|><|end|>"}, {"<|end|>", "!"}};

    for (const auto [inventory, allowed] : std::views::cartesian_product(inventories, allowed_lists))
    {
        const Encoder encoder{definition, report, inventory, allowed};

        std::mt19937 random{19};

        for (std::size_t count{0}; count < 100; ++count)
        {
            const auto text{random_text(random, 40)};

            const auto ids{encoder.encode(text)};

            for (const auto chunks : chunk_counts(text))
            {
                EXPECT_EQ(encoder.encode_parallel(text, chunks), ids) << text << " in " << chunks;
            }
        }
    }
}

TEST(Encoder_test, The_empty_text_and_tiny_texts_are_encoded_in_parallel_as_they_are_encoded)
{
    const auto encoder{encoder_of(test_definition(), {"<|end|>"})};

    EXPECT_EQ(encoder.chunk_boundaries("", 4), (std::vector<std::size_t>{0, 0}));

    for (const std::string_view text : {"", "a", "!", " ", "a!", "!a", " !", "<|end|>", "a<|end|>", "<|end|>!", "é!"})
    {
        for (std::size_t chunks{0}; chunks <= 8; ++chunks)
        {
            EXPECT_EQ(encoder.encode_parallel(text, chunks), encoder.encode(text)) << text << " in " << chunks;
        }
    }
}

TEST(Encoder_test, A_text_with_no_certified_cut_is_one_chunk_however_many_are_asked_for)
{
    const std::string letters(5000, 'b');

    for (const auto inventory : {Inventory::factorization, Inventory::policy})
    {
        const auto encoder{encoder_of(test_definition(), {}, inventory)};

        EXPECT_EQ(encoder.chunk_boundaries(letters, 8), (std::vector<std::size_t>{0, letters.size()}));
        EXPECT_EQ(encoder.encode_parallel(letters, 8), encoder.encode(letters));
    }
}

TEST(Encoder_test, An_allowed_special_token_is_a_cut_of_its_own_where_no_window_certifies_one)
{
    const auto encoder{encoder_of(test_definition(), {"<|end|>"})};

    const std::string text{"aaaaaaaa<|end|>aaaaaaaa"};

    // The first target falls in the letters before the token, which certify nothing, and the second at its end.
    EXPECT_EQ(encoder.chunk_boundaries(text, 3), (std::vector<std::size_t>{0, 8, 15, 23}));
    EXPECT_EQ(encoder.encode_parallel(text, 3), encoder.encode(text));
}

TEST(Encoder_test, Encode_parallel_rethrows_a_worker_s_refusal_of_a_text_that_is_not_utf_8)
{
    const auto encoder{encoder_of(test_definition())};

    std::string text{"ab\xFF"};

    for (std::size_t count{0}; count < 100; ++count)
    {
        text += "ab!";
    }

    // The walks from the targets read the text near them, so the text is cut, and the first chunk, which holds the
    // ill-formed byte, is encoded on a thread of its own.
    ASSERT_EQ(encoder.chunk_boundaries(text, 4).size(), 5U);
    EXPECT_THROW(std::ignore = encoder.encode_parallel(text, 4), std::invalid_argument);
}

TEST(Encoder_test, A_cut_in_white_space_holds_with_the_right_context_the_policy_inventory_decided)
{
    const auto definition{test_definition()};

    const auto report{matisse::validate::validate(pattern)};

    const Encoder encoder{definition, report, Inventory::policy, {}};

    // The report's counterexample: a worker reading one code point less past the cut between the spaces reads them as
    // one piece.
    const std::string text{"aaaa  !aaaa"};

    EXPECT_EQ(report.policy.right_context, 2U);
    EXPECT_EQ(encoder.chunk_boundaries(text, 2), (std::vector<std::size_t>{0, 5, 11}));
    EXPECT_EQ(encoder.encode_parallel(text, 2), encoder.encode(text));
}

TEST(Encoder_test, A_one_byte_special_token_at_the_text_s_end_leaves_no_empty_chunk)
{
    const auto encoder{encoder_of(test_definition(), {"!"})};

    EXPECT_EQ(encoder.chunk_boundaries("aaaaaaaa!", 3), (std::vector<std::size_t>{0, 8, 9}));
    EXPECT_EQ(encoder.chunk_boundaries("aaaaaaaa!!", 9), (std::vector<std::size_t>{0, 8, 9, 10}));
}

TEST(Encoder_test, Windows_wider_than_the_block_the_walk_classes_cut_at_their_spacing_and_give_the_ids_of_encode)
{
    const auto report{matisse::validate::validate(single, 257)};

    const Encoder encoder{test_definition(), report, Inventory::factorization, {}};

    const std::string text(1000, 'a');

    // Every cut stands at least 256 code points after the previous one, as far as the 256 bytes the walk classes at a
    // time, so the walk reads on past the block it starts in.
    EXPECT_EQ(encoder.chunk_boundaries(text, 4), (std::vector<std::size_t>{0, 256, 512, 768, 1000}));
    EXPECT_EQ(encoder.encode_parallel(text, 4), encoder.encode(text));
}

TEST(Encoder_test, An_encoder_segments_by_the_pattern_its_report_was_decided_of_and_takes_no_other)
{
    using matisse::validate::Report;

    // A report is made by validate() alone, and an encoder takes the pattern from it, so no report reaches an encoder
    // beside a pattern it was not decided of.
    static_assert(!std::is_constructible_v<Report, Window_table, Window_table, munch::verifier::Boundary_gap, Pattern>);
    static_assert(!std::is_constructible_v<
                  Encoder, Definition, const Report&, Inventory, const Pattern&, std::span<const std::string>>);

    const auto words{encoder_of(test_definition())};

    const Encoder points{test_definition(), matisse::validate::validate(single, 2), Inventory::factorization, {}};

    // The test pattern takes the letters as one piece, a token whole, and the single-symbol pattern each letter alone.
    EXPECT_EQ(words.encode("abc").size(), 1U);
    EXPECT_EQ(points.encode("abc"), (std::vector<Token_id_t>{'a', 'b', 'c'}));

    const std::string text{"abc ab!a ba  cab!!a"};

    for (std::size_t chunks{1}; chunks <= 8; ++chunks)
    {
        EXPECT_EQ(words.encode_parallel(text, chunks), words.encode(text)) << chunks;
        EXPECT_EQ(points.encode_parallel(text, chunks), points.encode(text)) << chunks;
    }
}

TEST(Encoder_test, An_encoder_is_copied_and_moved_but_never_assigned_so_a_cache_serves_one_definition_throughout)
{
    // A cache knows its encoder by address, so an assignment would leave it serving another definition's ids; neither
    // assignment compiles.
    static_assert(!std::is_copy_assignable_v<Encoder>);
    static_assert(!std::is_move_assignable_v<Encoder>);
    static_assert(std::is_copy_constructible_v<Encoder>);
    static_assert(std::is_move_constructible_v<Encoder>);

    const auto encoder{encoder_of(test_definition())};

    Piece_cache cache{encoder, piece_cache_capacity};

    const auto ids{encoder.encode("abc ab!a", cache)};

    const auto copied{encoder};

    EXPECT_EQ(copied.encode("abc ab!a"), ids);
    EXPECT_THROW(std::ignore = copied.encode("abc ab!a", cache), std::invalid_argument);
}

TEST(Encoder_test, A_cache_made_for_another_encoder_is_refused)
{
    // A cache borrows the encoder it is made for, so a temporary one is no encoder to make it for.
    static_assert(!std::is_constructible_v<Piece_cache, Encoder, std::size_t>);

    const auto encoder{encoder_of(test_definition())};

    const auto other{encoder_of(test_definition())};

    Piece_cache cache{other, piece_cache_capacity};

    try
    {
        std::ignore = encoder.encode("abc", cache);

        ADD_FAILURE() << "encode() took a cache made for another encoder";
    }
    catch (const std::invalid_argument& refusal)
    {
        const std::string_view message{refusal.what()};

        EXPECT_TRUE(message.contains("the piece cache was made for another encoder")) << message;
    }

    EXPECT_EQ(other.encode("abc", cache), other.encode("abc"));
}

TEST(Encoder_test, The_kept_ids_begin_every_new_text_s_ids_and_the_rest_is_encode_of_its_bytes_from_the_cut_on_edits)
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

TEST(Encoder_test, The_kept_ids_begin_the_ids_of_every_continuation_of_up_to_three_fragments_at_every_change)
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

TEST(Encoder_test, A_token_cut_out_inside_which_a_later_spelling_can_begin_is_kept_whole_and_its_end_is_the_cut)
{
    auto definition{test_definition()};

    auto next{definition.specials.back().id};

    for (const auto spelling : {"<|a|>", "|>xyz"})
    {
        definition.specials.push_back({.spelling = spelling, .id = ++next});
    }

    const auto encoder{encoder_of(definition, {"<|a|>", "|>xyz"})};

    const std::string text{"<|a|>"};

    const auto ids{encoder.encode(text)};

    // The hold begins at |>, inside <|a|>, which no continuation can move, so the token is kept and its end is the cut.
    const auto [kept, bytes]{encoder.kept_prefix(text, ids, text.size())};

    EXPECT_EQ(kept, 1U);
    EXPECT_EQ(bytes, 5U);

    const std::vector<std::string> new_texts{"<|a|>", "<|a|>xyz", "<|a|>xy", "<|a|>|>xyz"};

    std::ignore = expect_kept(encoder, text, text.size(), new_texts);
}

TEST(Encoder_test, Two_special_tokens_that_share_an_id_are_told_apart_by_the_text_where_the_kept_prefix_reads_them)
{
    auto definition{test_definition()};

    const auto end{definition.specials.front().id};

    definition.specials.push_back({.spelling = "<x>", .id = end});

    const auto encoder{encoder_of(definition, {"<|end|>", "<x>"})};

    constexpr std::array<std::string_view, 5> fragments{"a", " b", "<x>", "<|end|>", "<"};

    // The id the two share spells either, so the walk back reads which one the text holds where the id ends.
    for (const std::string text : {"a<x>b<|end|>c", "<|end|><x> ab", "<x><x>"})
    {
        const auto ids{encoder.encode(text)};

        for (std::size_t change{0}; change <= text.size(); ++change)
        {
            const auto [kept, bytes]{encoder.kept_prefix(text, ids, change)};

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

    const auto [kept, bytes]{encoder.kept_prefix("a<x>b<|end|>c", encoder.encode("a<x>b<|end|>c"), 13)};

    EXPECT_EQ(kept, 4U);
    EXPECT_EQ(bytes, 12U);
}

TEST(Encoder_test, A_marked_token_that_a_held_unmarked_spelling_can_end_inside_is_held_in_the_second_pass)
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

TEST(Encoder_test, A_change_inside_a_code_point_is_read_from_the_start_of_the_code_point)
{
    const auto encoder{encoder_of(test_definition())};

    // é is C3 A9 and è is C3 A8, so a change at the second byte of é may complete the code point otherwise.
    const std::string text{"ab \xC3\xA9"};

    const auto ids{encoder.encode(text)};

    const auto inside{encoder.kept_prefix(text, ids, 4)};

    const auto at_start{encoder.kept_prefix(text, ids, 3)};

    EXPECT_EQ(inside.ids, at_start.ids);
    EXPECT_EQ(inside.bytes, at_start.bytes);
    EXPECT_LE(inside.bytes, 3U);

    std::ignore = expect_kept(encoder, text, 4, std::vector<std::string>{"ab \xC3\xA8", "ab \xC3\xA9", "ab \xC3\xA8z"});
}

TEST(Encoder_test, Kept_prefix_refuses_a_normalizer_a_token_that_strips_white_space_and_a_byte_that_is_no_token)
{
    auto normalizing{test_definition()};

    normalizing.normalizer = {matisse::load::Normalization::nfc};

    EXPECT_TRUE(kept_prefix_refusal(encoder_of(normalizing), "ab", 2).contains("has a normalizer"));

    const auto next{test_definition().specials.back().id + 1};

    for (const auto& [lstrip, rstrip, mark] : {std::tuple{true, false, "lstrip"}, std::tuple{false, true, "rstrip"}})
    {
        auto stripping{test_definition()};

        stripping.added = {{.spelling = "<t>", .id = next, .lstrip = lstrip, .rstrip = rstrip}};

        const auto refusal{kept_prefix_refusal(encoder_of(stripping), "ab", 2)};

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

    const auto refusal{kept_prefix_refusal(encoder_of(dropping), "ab", 2)};

    EXPECT_TRUE(refusal.contains(R"(the byte \xC3, which well-formed UTF-8 holds, is no token)")) << refusal;

    const auto plain{test_definition()};

    EXPECT_TRUE(kept_prefix_refusal(encoder_of(plain), "ab", 2).empty());
}

TEST(Encoder_test, Kept_prefix_refuses_an_id_that_is_neither_an_ordinary_token_nor_a_token_cut_out_naming_it)
{
    const auto definition{test_definition()};

    const auto end{definition.specials.front().id};

    // The ids of an encoder that cuts out <|end|>, read by one that does not, under which its id is no token.
    const std::string text{"a<|end|>b"};

    const auto ids{encoder_of(definition, {"<|end|>"}).encode(text)};

    const auto refusal{kept_prefix_refusal(encoder_of(definition), text, 1, ids)};

    EXPECT_TRUE(refusal.contains(std::format("the id {} at index 1 is neither an ordinary token", end))) << refusal;
}

TEST(Encoder_test, Kept_prefix_refuses_an_id_at_a_hole_of_the_vocabulary_that_no_token_cut_out_names)
{
    auto definition{test_definition()};

    const auto end{definition.specials.front().id};

    // The vocabulary reaches the id of <|end|> with a hole there, as Whisper's holds one under its special token.
    definition.spellings.resize(end + 1);

    const std::string text{"a<|end|>b"};

    const auto ids{encoder_of(definition, {"<|end|>"}).encode(text)};

    const auto refusal{kept_prefix_refusal(encoder_of(definition), text, 1, ids)};

    EXPECT_TRUE(refusal.contains(std::format("the id {} at index 1 is neither an ordinary token", end))) << refusal;
}

TEST(Encoder_test, Kept_prefix_refuses_two_tokens_cut_out_that_share_an_id_where_one_spelling_ends_the_other)
{
    auto definition{test_definition()};

    const auto end{definition.specials.front().id};

    const auto next{definition.specials.back().id + 1};

    definition.specials.push_back({.spelling = "|end|>", .id = end});
    definition.specials.push_back({.spelling = "x<", .id = next});

    const auto encoder{encoder_of(definition, {"<|end|>", "|end|>", "x<"})};

    // x< is cut out first, so the shared id stands for |end|> here, whose bytes <|end|> ends in as well.
    const std::string text{"x<|end|>"};

    const auto refusal{kept_prefix_refusal(encoder, text, 0, encoder.encode(text))};

    EXPECT_TRUE(refusal.contains(std::format(R"(the tokens "<|end|>" and "|end|>" share the id {})", end))) << refusal;
}

TEST(Encoder_test, Kept_prefix_refuses_bytes_it_classes_that_are_not_utf_8_as_classes_of_refuses_them)
{
    const auto encoder{encoder_of(test_definition())};

    EXPECT_THROW(std::ignore = encoder.kept_prefix("ab\xFF", {}, 3), std::invalid_argument);
}
