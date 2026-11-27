#include "matisse/encode/encoder.hpp"

#include <algorithm>
#include <cstddef>
#include <exception>
#include <format>
#include <functional>
#include <iterator>
#include <mutex>
#include <optional>
#include <ranges>
#include <span>
#include <stdexcept>
#include <string>
#include <string_view>
#include <thread>
#include <utility>
#include <vector>

#include "matisse/normalize/nfc.hpp"
#include "matisse/pretok/verifier.hpp"

namespace matisse::encode
{
namespace
{
/**
 * @brief The equal-division targets of a text, the offsets size * index / parts for index 1, 2 and so on, in turn.
 *
 * The product overflows for a large text divided very finely, and so does any form that multiplies the remainder by the
 * index. Adding the quotient each step and carrying the remainder when it fills a whole divisor yields exactly the same
 * offsets and multiplies nothing, the target never exceeding the size and the carry never reaching the divisor; this is
 * munch's Lexer::Division_targets, duplicated rather than shared.
 */
class Division_targets
{
public:
    /**
     * @brief Constructs the walk over a text divided into parts, positioned before the first target.
     * @param size The text's size.
     * @param parts The number of parts; zero leaves every step at zero.
     */
    constexpr Division_targets(const std::size_t size, const std::size_t parts) noexcept
        : step_{parts == 0 ? 0UZ : size / parts}, remainder_{parts == 0 ? 0UZ : size % parts}, parts_{parts}
    {}

    /**
     * @brief Advances to the next target.
     * @return The next equal-division offset.
     */
    constexpr std::size_t next() noexcept
    {
        target_ += step_;

        carry_ += remainder_;

        if (carry_ >= parts_)
        {
            ++target_;

            carry_ -= parts_;
        }

        return target_;
    }

private:
    /**
     * @brief The quotient of the size by the parts, added at every step.
     */
    std::size_t step_;

    /**
     * @brief The remainder of the size by the parts, accumulated into the carry at every step.
     */
    std::size_t remainder_;

    /**
     * @brief The number of parts, the divisor the carry is reduced by.
     */
    std::size_t parts_;

    /**
     * @brief The latest target, zero before the first step.
     */
    std::size_t target_{0};

    /**
     * @brief The accumulated remainders not yet carried into the target, always below the divisor.
     */
    std::size_t carry_{0};
};

/**
 * @brief Returns a text normalized by a normalizer's steps in order, normalize::nfc() for each NFC step.
 * @param normalizer The steps.
 * @param text The text.
 * @return The text normalized, the text itself for no step.
 * @throws std::invalid_argument If a step refuses the text, as normalize::nfc() refuses one that is not UTF-8.
 */
[[nodiscard]] std::string normalized_by(
        const std::span<const load::Normalization> normalizer, const std::string_view text)
{
    std::string normalized{text};

    for (const auto step : normalizer)
    {
        switch (step)
        {
        case load::Normalization::nfc:
            normalized = normalize::nfc(normalized);

            break;
        }
    }

    return normalized;
}

/**
 * @brief Returns the window table of an inventory in a report.
 * @param report The report.
 * @param inventory The inventory.
 * @return The table.
 */
[[nodiscard]] const validate::Window_table& table_of(
        const validate::Report& report, const validate::Inventory inventory) noexcept
{
    return inventory == validate::Inventory::factorization ? report.factorization : report.policy;
}

/**
 * @brief Returns whether a byte continues a UTF-8 sequence rather than beginning one.
 * @param byte The byte.
 * @return True for a continuation byte, `10xxxxxx`.
 */
[[nodiscard]] constexpr bool is_continuation(const unsigned char byte) noexcept
{
    return (byte & 0xC0U) == 0x80U;
}

/**
 * @brief Returns the byte offset a number of code points after an offset of a UTF-8 text, or a limit when fewer stand
 *        before it.
 * @param text The text.
 * @param from The offset, at the start of a code point.
 * @param points The number of code points.
 * @param limit The offset not passed, at the start of a code point or at the text's end, at or after the offset.
 * @return The offset, at the start of a code point.
 */
[[nodiscard]] std::size_t byte_after(
        const std::string_view text, const std::size_t from, const std::size_t points, const std::size_t limit) noexcept
{
    auto byte{from};

    for (std::size_t point{0}; point < points && byte < limit; ++point)
    {
        ++byte;

        while (byte < limit && is_continuation(static_cast<unsigned char>(text[byte])))
        {
            ++byte;
        }
    }

    return byte;
}

/**
 * @brief Returns the first offset of a UTF-8 text at or after an offset at which a code point begins, or the text's
 *        end.
 * @param text The text.
 * @param at The offset, at most the text's size.
 * @return The offset.
 */
[[nodiscard]] std::size_t point_start(const std::string_view text, const std::size_t at) noexcept
{
    auto byte{at};

    while (byte < text.size() && is_continuation(static_cast<unsigned char>(text[byte])))
    {
        ++byte;
    }

    return byte;
}

/**
 * @brief Returns the length of the well-formed UTF-8 sequence at an index, zero when none stands there: an ASCII byte,
 *        or a lead byte of the shape 110xxxxx, 1110xxxx or 11110xxx followed by as many continuation bytes as its shape
 *        says, the overlong, surrogate and beyond-U+10FFFF encodings excluded as the standard excludes them, which the
 *        second byte's narrower range after a lead of E0, ED, F0 or F4 rules out.
 * @param text The text.
 * @param at The index, within the text.
 * @return One to four, or zero.
 */
[[nodiscard]] constexpr std::size_t well_formed_length(const std::string_view text, const std::size_t at) noexcept
{
    const auto lead{static_cast<unsigned char>(text[at])};

    const auto length{
            lead < 0x80U                  ? 1UZ :
            lead >= 0xC2U && lead < 0xE0U ? 2UZ :
            lead >= 0xE0U && lead < 0xF0U ? 3UZ :
            lead >= 0xF0U && lead < 0xF5U ? 4UZ :
                                            0UZ};

    if (length == 0 || at + length > text.size())
    {
        return 0;
    }

    for (std::size_t index{1}; index < length; ++index)
    {
        if (!is_continuation(static_cast<unsigned char>(text[at + index])))
        {
            return 0;
        }
    }

    const auto second{static_cast<unsigned char>(text[at + (length > 1 ? 1 : 0)])};

    const auto malformed{
            (lead == 0xE0U && second < 0xA0U) || (lead == 0xEDU && second >= 0xA0U) ||
            (lead == 0xF0U && second < 0x90U) || (lead == 0xF4U && second >= 0x90U)};

    return malformed ? 0 : length;
}

/**
 * @brief Returns whether a spelling is UTF-8 throughout, every sequence in it well-formed.
 * @param spelling The spelling's bytes.
 * @return True when every byte belongs to a well-formed sequence.
 */
[[nodiscard]] constexpr bool is_utf8(const std::string_view spelling) noexcept
{
    for (std::size_t at{0}; at < spelling.size();)
    {
        const auto length{well_formed_length(spelling, at)};

        if (length == 0)
        {
            return false;
        }

        at += length;
    }

    return true;
}

/**
 * @brief Returns a spelling as a refusal quotes it: a printable ASCII byte as itself, the quote and the backslash
 *        escaped, and every other byte as `\xHH`, so that a spelling outside ASCII reads the same in every terminal.
 * @param spelling The spelling's bytes.
 * @return The spelling, quoted.
 */
[[nodiscard]] std::string quoted_spelling(const std::string_view spelling)
{
    constexpr unsigned char first_printable{0x20};
    constexpr unsigned char last_printable{0x7E};

    std::string out{'"'};

    for (const auto byte : spelling)
    {
        const auto value{static_cast<unsigned char>(byte)};

        const auto printable{value >= first_printable && value <= last_printable};

        if (byte == '"' || byte == '\\')
        {
            out += std::format(R"(\{})", byte);
        }
        else if (printable)
        {
            out += byte;
        }
        else
        {
            out += std::format(R"(\x{:02X})", value);
        }
    }

    out += '"';

    return out;
}

/**
 * @brief Returns whether an id is an ordinary token's that spells other bytes than a spelling, so that decode() would
 *        read a special or added token at it as that token: an ordinary id that is no hole and whose bytes are not
 *        the spelling.
 * @param spellings The bytes of every ordinary token, by id, a hole empty.
 * @param id The id.
 * @param spelling The spelling.
 * @return True when the ordinary token at the id is spelled otherwise.
 */
[[nodiscard]] bool spelled_otherwise(
        const std::span<const std::string> spellings, const load::Token_id_t id, const std::string_view spelling)
{
    if (id >= spellings.size())
    {
        return false;
    }

    const std::string_view ordinary{spellings[id]};

    return !ordinary.empty() && ordinary != spelling;
}

/**
 * @brief Returns the start of the code point of a UTF-8 text that an offset lies inside, or the offset itself where a
 *        code point begins there or at the text's end.
 * @param text The text.
 * @param at The offset, at most the text's size.
 * @return The offset, at the start of a code point or at the text's end.
 */
[[nodiscard]] std::size_t point_floor(const std::string_view text, const std::size_t at) noexcept
{
    auto byte{at};

    while (byte > 0 && byte < text.size() && is_continuation(static_cast<unsigned char>(text[byte])))
    {
        --byte;
    }

    return byte;
}

} // namespace

Encoder::Encoder(
        load::Definition definition, const validate::Report& report, const validate::Inventory inventory,
        const std::span<const std::string> allowed)
    : definition_{std::move(definition)}
    , merger_{definition_}
    , segmenter_{report.pattern}
    , allowed_{allowed_of(definition_, allowed)}
    , cuts_{cut_tokens_of(definition_, allowed_)}
    , windows_{table_of(report, inventory)}
    , right_context_{table_of(report, inventory).right_context}
    , class_table_{report.pattern.alphabet}
    , verifier_{pretok::split_verifier(report.pattern), report.pattern.alphabet}
    , spellings_sorted_{sorted_of(definition_.spellings)}
    , unformed_sorted_{unformed_of(definition_, merger_, spellings_sorted_)}
{}

std::vector<load::Special_token> Encoder::allowed_of(
        const load::Definition& definition, const std::span<const std::string> allowed)
{
    const auto& specials{definition.specials};

    for (const auto [index, special] : std::views::enumerate(specials))
    {
        const auto earlier{specials | std::views::take(index)};

        const auto repeated{std::ranges::find(earlier, special.spelling, &load::Special_token::spelling)};

        if (repeated != earlier.end())
        {
            throw std::invalid_argument{std::format(
                    R"(Encoder: the special token "{}" is listed twice, with the ids {} and {})", special.spelling,
                    repeated->id, special.id)};
        }

        if (!is_utf8(special.spelling))
        {
            throw std::invalid_argument{
                    std::format("Encoder: the special token {} is not UTF-8", quoted_spelling(special.spelling))};
        }
    }

    std::vector<load::Special_token> chosen{};

    for (const auto& spelling : allowed)
    {
        const auto found{std::ranges::find(specials, spelling, &load::Special_token::spelling)};

        if (found == specials.end())
        {
            throw std::invalid_argument{std::format(
                    R"(Encoder: the allowed spelling "{}" is not one of the definition's special tokens)", spelling)};
        }

        if (spelling.empty())
        {
            throw std::invalid_argument{
                    std::format("Encoder: the allowed special token at id {} has an empty spelling", found->id)};
        }

        if (spelled_otherwise(definition.spellings, found->id, spelling))
        {
            throw std::invalid_argument{std::format(
                    R"(Encoder: the allowed special token "{}" has the id {} of an ordinary token spelled otherwise)",
                    spelling, found->id)};
        }

        chosen.push_back(*found);
    }

    return chosen;
}

std::vector<load::Special_token> Encoder::cut_tokens_of(
        const load::Definition& definition, const std::span<const load::Special_token> allowed)
{
    const auto& [merge_rule, whole_piece_lookup, spellings, merges, specials, added, normalizer]{definition};

    std::vector tokens(allowed.begin(), allowed.end());

    for (const auto [index, token] : std::views::enumerate(added))
    {
        const auto& [spelling, id, normalized, lstrip, rstrip]{token};

        if (spelling.empty())
        {
            throw std::invalid_argument{std::format("Encoder: the added token at id {} has an empty spelling", id)};
        }

        if (!is_utf8(spelling))
        {
            throw std::invalid_argument{
                    std::format("Encoder: the added token {} is not UTF-8", quoted_spelling(spelling))};
        }

        const auto earlier_added{added | std::views::take(index)};

        const auto special{std::ranges::find(specials, spelling, &load::Special_token::spelling)};

        const auto repeated{std::ranges::find(earlier_added, spelling, &load::Special_token::spelling)};

        if (special != specials.end() || repeated != earlier_added.end())
        {
            const auto other{special != specials.end() ? special->id : repeated->id};

            throw std::invalid_argument{std::format(
                    "Encoder: the added token {} is listed twice, with the ids {} and {}", quoted_spelling(spelling),
                    other, id)};
        }

        if (spelled_otherwise(spellings, id, spelling))
        {
            throw std::invalid_argument{std::format(
                    "Encoder: the added token {} has the id {} of an ordinary token spelled otherwise",
                    quoted_spelling(spelling), id)};
        }

        tokens.push_back(token);
    }

    // A token marked normalized is matched by its spelling normalized, as Hugging Face normalizes its content.
    for (auto& token : tokens)
    {
        if (token.normalized)
        {
            token.spelling = normalized_by(normalizer, token.spelling);
        }
    }

    for (const auto [index, token] : std::views::enumerate(tokens))
    {
        const auto same{[&token](const load::Special_token& other) {
            return other.normalized == token.normalized && other.spelling == token.spelling;
        }};

        const auto earlier{tokens | std::views::take(index)};

        const auto repeated{std::ranges::find_if(earlier, same)};

        if (repeated != earlier.end())
        {
            throw std::invalid_argument{std::format(
                    "Encoder: the tokens with the ids {} and {} are both spelled {} once normalized", repeated->id,
                    token.id, quoted_spelling(token.spelling))};
        }
    }

    return tokens;
}

std::vector<load::Token_id_t> Encoder::sorted_of(const std::span<const std::string> spellings)
{
    std::vector<load::Token_id_t> sorted{};

    for (const auto [id, spelling] : std::views::enumerate(spellings))
    {
        if (!spelling.empty())
        {
            sorted.push_back(static_cast<load::Token_id_t>(id));
        }
    }

    const auto spelling_of{[spellings](const load::Token_id_t id) { return std::string_view{spellings[id]}; }};

    std::ranges::stable_sort(sorted, std::less{}, spelling_of);

    return sorted;
}

std::vector<load::Token_id_t> Encoder::unformed_of(
        const load::Definition& definition, const Merger& merger, const std::span<const load::Token_id_t> sorted)
{
    std::vector<load::Token_id_t> unformed{};

    if (!definition.whole_piece_lookup)
    {
        return unformed;
    }

    for (const auto id : sorted)
    {
        const auto& spelling{definition.spellings[id]};

        if (spelling.size() < 2)
        {
            continue;
        }

        const auto merged{merger.merged(spelling)};

        const auto forms_itself{merged.size() == 1 && merged.front() == id};

        if (!forms_itself)
        {
            unformed.push_back(id);
        }
    }

    return unformed;
}

std::vector<load::Token_id_t> Encoder::encode(const std::string_view text) const
{
    Piece_cache cache{*this, piece_cache_capacity};

    return encode(text, cache);
}

std::vector<load::Token_id_t> Encoder::encode(const std::string_view text, Piece_cache& cache) const
{
    if (!cache.serves(*this))
    {
        throw std::invalid_argument{"Encoder::encode: the piece cache was made for another encoder"};
    }

    if (definition_.normalizer.empty())
    {
        const auto found{cuts_.occurrences(text)};

        return encode_chunk(text, found, 0, text.size(), cache);
    }

    const auto [read, found]{read_normalized(text)};

    return encode_chunk(read, found, 0, read.size(), cache);
}

std::vector<load::Token_id_t> Encoder::encode_chunk(
        const std::string_view text, const std::span<const Cut_finder::Occurrence> found, const std::size_t begin,
        const std::size_t end, Piece_cache& cache) const
{
    std::vector<load::Token_id_t> ids{};

    // A piece has one id or two most often, and pushing each is faster than inserting the run.
    const auto append{[&ids](const std::span<const load::Token_id_t> more) {
        for (const auto id : more)
        {
            ids.push_back(id);
        }
    }};

    const auto encode_piece{[&](const std::string_view piece) {
        if (const auto whole{merger_.whole_piece(piece)})
        {
            ids.push_back(*whole);

            return;
        }

        if (const auto cached{cache.find(piece)})
        {
            append(*cached);

            return;
        }

        auto merged{merger_.merged(piece)};

        append(merged);

        cache.store(piece, std::move(merged));
    }};

    // Encodes the pieces of a stretch, segmented as a complete input, that end at or before a byte of it.
    const auto encode_stretch{[&](const std::string_view stretch, const std::size_t kept) {
        for (std::size_t start{0}; start < stretch.size();)
        {
            const auto piece_end{segmenter_.piece_end(stretch, start)};

            if (piece_end > kept)
            {
                return;
            }

            encode_piece(stretch.substr(start, piece_end - start));

            start = piece_end;
        }
    }};

    const auto before_chunk{[begin](const Cut_finder::Occurrence& occurrence) { return occurrence.begin < begin; }};

    auto next{std::ranges::partition_point(found, before_chunk)};

    std::size_t start{begin};

    for (; next != found.end() && next->begin < end; ++next)
    {
        const auto [token_begin, token_end, token, at]{*next};

        const auto& [spelling, id, normalized, lstrip, rstrip]{cuts_.tokens()[token]};

        encode_stretch(text.substr(start, token_begin - start), token_begin - start);

        ids.push_back(id);

        start = token_end;
    }

    // The last stretch reads the right context past the chunk's end, unless a token cut out or the text's end comes
    // first.
    const auto stretch_end{next == found.end() ? text.size() : next->begin};

    const auto context_end{byte_after(text, end, right_context_, stretch_end)};

    encode_stretch(text.substr(start, context_end - start), end - start);

    return ids;
}

Encoder::Read_text Encoder::read_normalized(const std::string_view text) const
{
    const auto first_pass{cuts_.pass_occurrences(text, false)};

    std::string read{};

    std::vector<Cut_finder::Occurrence> moved{};

    std::size_t from{0};

    // Each stretch is normalized apart and each occurrence copied as it stands, its offsets moved to the text read.
    for (const auto& [begin, end, token, at] : first_pass)
    {
        read += normalized_by(definition_.normalizer, text.substr(from, begin - from));

        const auto read_begin{read.size()};

        read += text.substr(begin, end - begin);

        moved.push_back({.begin = read_begin, .end = read.size(), .token = token, .at = read_begin + (at - begin)});

        from = end;
    }

    read += normalized_by(definition_.normalizer, text.substr(from));

    auto found{cuts_.with_second_pass(read, moved)};

    return {.text = std::move(read), .found = std::move(found)};
}

std::string Encoder::normalized(const std::string_view text) const
{
    if (definition_.normalizer.empty())
    {
        return std::string{text};
    }

    return read_normalized(text).text;
}

std::vector<std::size_t> Encoder::chunk_boundaries(const std::string_view text, const std::size_t chunks) const
{
    if (definition_.normalizer.empty())
    {
        const auto found{cuts_.occurrences(text)};

        return boundaries_of(text, found, chunks);
    }

    const auto [read, found]{read_normalized(text)};

    return boundaries_of(read, found, chunks);
}

std::vector<std::size_t> Encoder::boundaries_of(
        const std::string_view text, const std::span<const Cut_finder::Occurrence> found,
        const std::size_t chunks) const
{
    std::vector<std::size_t> boundaries{0};

    // A chunk needs at least one byte, so asking for more chunks than bytes only adds targets that can find nothing.
    const auto usable{std::min(chunks, text.size())};

    Division_targets targets{text.size(), usable};

    for (std::size_t index{1}; index < usable; ++index)
    {
        const auto target{targets.next()};

        // Start at the target or one past the previous boundary, whichever is later, so that adjacent cuts each open a
        // chunk.
        const auto floor{std::max(target, boundaries.back() + 1)};

        const auto cut{next_cut(text, found, boundaries.back(), floor)};

        // A later target starts no earlier, so it finds no cut either.
        if (!cut)
        {
            break;
        }

        boundaries.push_back(*cut);
    }

    boundaries.push_back(text.size());

    return boundaries;
}

std::optional<std::size_t> Encoder::next_cut(
        const std::string_view text, const std::span<const Cut_finder::Occurrence> found, const std::size_t previous,
        const std::size_t floor) const
{
    const auto interior{[&text](const std::size_t cut) -> std::optional<std::size_t> {
        if (cut < text.size())
        {
            return cut;
        }

        return std::nullopt;
    }};

    // The first token cut out that ends after the floor: the floor is inside it, at its start, or before it.
    const auto ends_by_floor{[floor](const Cut_finder::Occurrence& occurrence) { return occurrence.end <= floor; }};

    const auto next{std::ranges::partition_point(found, ends_by_floor)};

    if (next != found.end() && next->begin == floor)
    {
        return floor;
    }

    if (next != found.end() && next->begin < floor)
    {
        return interior(next->end);
    }

    const auto stretch_begin{next == found.begin() ? 0UZ : std::ranges::prev(next)->end};

    const auto stretch_end{next == found.end() ? text.size() : next->begin};

    // A token cut out ends at the floor.
    if (floor == stretch_begin)
    {
        return interior(floor);
    }

    const auto spacing_from{std::max(previous, stretch_begin)};

    // The occurrence of the window that certifies an anchor begins at most the width less one code points before it.
    const auto spaced{byte_after(text, spacing_from, windows_.width() - 1, stretch_end)};

    const auto at_code_point{point_start(text, floor)};

    const auto from{std::max(at_code_point, spaced)};

    const auto stretch{text.substr(stretch_begin, stretch_end - stretch_begin)};

    if (const auto anchor{windows_.first_anchor(class_table_, stretch, from - stretch_begin)})
    {
        return stretch_begin + *anchor;
    }

    return interior(stretch_end);
}

std::vector<load::Token_id_t> Encoder::encode_parallel(const std::string_view text, const std::size_t chunks) const
{
    if (definition_.normalizer.empty())
    {
        const auto found{cuts_.occurrences(text)};

        return encode_chunks(text, found, chunks);
    }

    const auto [read, found]{read_normalized(text)};

    return encode_chunks(read, found, chunks);
}

std::vector<load::Token_id_t> Encoder::encode_chunks(
        const std::string_view text, const std::span<const Cut_finder::Occurrence> found,
        const std::size_t chunks) const
{
    const auto boundaries{boundaries_of(text, found, chunks)};

    const auto count{boundaries.size() - 1};

    std::vector<std::vector<load::Token_id_t>> encoded(count);

    std::mutex failure_mutex{};

    std::exception_ptr failure{};

    const auto encode_one{[&](const std::size_t chunk) {
        try
        {
            Piece_cache cache{*this, piece_cache_capacity};

            encoded[chunk] = encode_chunk(text, found, boundaries[chunk], boundaries[chunk + 1], cache);
        }
        catch (...)
        {
            const std::scoped_lock lock{failure_mutex};

            if (!failure)
            {
                failure = std::current_exception();
            }
        }
    }};

    {
        std::vector<std::jthread> workers{};

        workers.reserve(count - 1);

        for (std::size_t chunk{0}; chunk + 1 < count; ++chunk)
        {
            workers.emplace_back(encode_one, chunk);
        }

        encode_one(count - 1);
    }

    if (failure)
    {
        std::rethrow_exception(failure);
    }

    const auto sizes{encoded | std::views::transform(&std::vector<load::Token_id_t>::size)};

    const auto total{std::ranges::fold_left(sizes, 0UZ, std::plus{})};

    std::vector<load::Token_id_t> ids{};

    // The chunks' ids are copied once, into a vector that holds them all.
    ids.reserve(total);

    for (const auto& chunk_ids : encoded)
    {
        ids.insert(ids.end(), chunk_ids.begin(), chunk_ids.end());
    }

    return ids;
}

std::string Encoder::decode(const std::span<const load::Token_id_t> ids) const
{
    const auto& [merge_rule, whole_piece_lookup, spellings, merges, specials, added, normalizer]{definition_};

    std::string text{};

    for (const auto [index, id] : std::views::enumerate(ids))
    {
        if (id < spellings.size() && !spellings[id].empty())
        {
            text += spellings[id];

            continue;
        }

        const auto special{std::ranges::find(specials, id, &load::Special_token::id)};

        if (special != specials.end())
        {
            text += special->spelling;

            continue;
        }

        const auto added_token{std::ranges::find(added, id, &load::Special_token::id)};

        if (added_token == added.end())
        {
            throw std::out_of_range{std::format(
                    "Encoder::decode: the id {} at index {} is neither an ordinary, a special nor an added token of "
                    "the definition",
                    id, index)};
        }

        text += added_token->spelling;
    }

    return text;
}

Kept_prefix Encoder::kept_prefix(
        const std::string_view text, const std::span<const load::Token_id_t> ids, const std::size_t changed) const
{
    require_spelled();

    const auto change{point_floor(text, changed)};

    const auto before{text.substr(0, change)};

    const auto first_hold{cuts_.held_from(before, 0, Cut_finder::Passes::unmarked).value_or(change)};

    const auto [settled_end, hold]{settled_of(text, ids, first_hold)};

    // Where a token cut out ends at or after the hold the stretch is empty and the token's end is the cut.
    const auto stretch_end{std::max(settled_end, hold)};

    const auto stretch{text.substr(settled_end, stretch_end - settled_end)};

    const auto anchor{windows_.last_anchor(class_table_, stretch)};

    const auto cut{settled_end + anchor.value_or(0)};

    const auto kept{ids_up_to(text, ids, cut)};

    return {.ids = kept, .bytes = cut};
}

void Encoder::require_spelled() const
{
    if (!definition_.normalizer.empty())
    {
        throw std::invalid_argument{
                "Encoder::kept_prefix: the definition has a normalizer, under which the ids spell the text normalized"};
    }

    const auto& tokens{cuts_.tokens()};

    for (const auto& [spelling, id, normalized, lstrip, rstrip] : tokens)
    {
        if (!lstrip && !rstrip)
        {
            continue;
        }

        throw std::invalid_argument{std::format(
                "Encoder::kept_prefix: the token {} at id {} is marked {}, so that its occurrence takes white space "
                "its id does not spell",
                quoted_spelling(spelling), id, lstrip ? "lstrip" : "rstrip")};
    }

    for (const auto& [spelling, id, normalized, lstrip, rstrip] : tokens)
    {
        // A token with the id whose spelling is a proper suffix of this one's ends its bytes after the first.
        const auto after_first{std::string_view{spelling}.substr(1)};

        const auto suffix{cuts_.token_of(id, after_first)};

        if (!suffix)
        {
            continue;
        }

        const auto& shorter{tokens[*suffix].spelling};

        throw std::invalid_argument{std::format(
                "Encoder::kept_prefix: the tokens {} and {} share the id {}, and the second ends the first, so that "
                "the text does not tell which the id stands for",
                quoted_spelling(spelling), quoted_spelling(shorter), id)};
    }

    // Well-formed UTF-8 holds every byte but C0, C1 and F5 to FF.
    const auto in_utf8{[](const unsigned byte) { return byte < 0xC0U || (byte >= 0xC2U && byte <= 0xF4U); }};

    constexpr unsigned byte_count{256};

    for (unsigned byte{0}; byte < byte_count; ++byte)
    {
        const std::string piece{static_cast<char>(byte)};

        if (!in_utf8(byte) || !merger_.drops(piece))
        {
            continue;
        }

        throw std::invalid_argument{std::format(
                R"(Encoder::kept_prefix: the byte \x{:02X}, which well-formed UTF-8 holds, is no token, and the merge )"
                "drops it from its piece",
                byte)};
    }
}

std::pair<std::size_t, std::size_t> Encoder::settled_of(
        const std::string_view text, const std::span<const load::Token_id_t> ids, const std::size_t first_hold) const
{
    const auto& tokens{cuts_.tokens()};

    // With no token cut out no id marks an occurrence, and the walk would read every id for none.
    if (tokens.empty())
    {
        return {0, first_hold};
    }

    // The occurrences crossed that begin before the first hold, the latest first.
    std::vector<Cut_finder::Occurrence> crossed{};

    std::size_t first_pass_end{0};

    auto end{text.size()};

    for (auto index{ids.size()}; index > 0; --index)
    {
        const auto [begin, token]{begin_of(text, ids, index, end)};

        const auto id_end{end};

        end = begin;

        if (!token || begin >= first_hold)
        {
            continue;
        }

        crossed.push_back({.begin = begin, .end = id_end, .token = *token, .at = begin});

        // The last occurrence of the first pass that begins before the hold bounds the stretch the second pass reads.
        if (!tokens[*token].normalized)
        {
            first_pass_end = id_end;

            break;
        }
    }

    const auto before_hold{text.substr(0, first_hold)};

    const auto second_hold{
            first_pass_end < first_hold ? cuts_.held_from(before_hold, first_pass_end, Cut_finder::Passes::marked) :
                                          std::nullopt};

    const auto hold{second_hold.value_or(first_hold)};

    const auto settled{std::ranges::find_if(
            crossed, [hold](const std::size_t begin) { return begin < hold; }, &Cut_finder::Occurrence::begin)};

    if (settled == crossed.end())
    {
        return {0, hold};
    }

    return {settled->end, hold};
}

std::pair<std::size_t, std::optional<std::size_t>> Encoder::begin_of(
        const std::string_view text, const std::span<const load::Token_id_t> ids, const std::size_t index,
        const std::size_t end) const
{
    const auto id{ids[index - 1]};

    const auto token{cuts_.token_of(id, text.substr(0, end))};

    const auto& spellings{definition_.spellings};

    if (!token && (id >= spellings.size() || spellings[id].empty()))
    {
        throw std::invalid_argument{std::format(
                "Encoder::kept_prefix: the id {} at index {} is neither an ordinary token nor a token cut out whose "
                "spelling the text holds there",
                id, index - 1)};
    }

    const auto length{token ? cuts_.tokens()[*token].spelling.size() : spellings[id].size()};

    const auto begin{end - length};

    return {begin, token};
}

std::size_t Encoder::ids_up_to(
        const std::string_view text, const std::span<const load::Token_id_t> ids, const std::size_t cut) const
{
    auto index{ids.size()};

    auto end{text.size()};

    while (index > 0 && end > cut)
    {
        const auto [begin, token]{begin_of(text, ids, index, end)};

        end = begin;

        --index;
    }

    return index;
}

const load::Definition& Encoder::definition() const noexcept
{
    return definition_;
}

const Merger& Encoder::merger() const noexcept
{
    return merger_;
}

std::span<const load::Special_token> Encoder::allowed() const noexcept
{
    return allowed_;
}

const Cut_finder& Encoder::cuts() const noexcept
{
    return cuts_;
}

const pretok::Class_table& Encoder::class_table() const noexcept
{
    return class_table_;
}

const Verifier_table& Encoder::verifier() const noexcept
{
    return verifier_;
}

std::span<const load::Token_id_t> Encoder::spellings_sorted() const noexcept
{
    return spellings_sorted_;
}

std::span<const load::Token_id_t> Encoder::unformed_sorted() const noexcept
{
    return unformed_sorted_;
}

} // namespace matisse::encode
