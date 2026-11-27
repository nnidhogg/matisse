#include <algorithm>
#include <array>
#include <charconv>
#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <format>
#include <fstream>
#include <functional>
#include <iterator>
#include <limits>
#include <map>
#include <optional>
#include <span>
#include <stdexcept>
#include <string>
#include <string_view>
#include <system_error>
#include <utility>
#include <vector>

#include "matisse/load/definition.hpp"

namespace matisse::load
{
namespace
{
/**
 * @brief One past the last character of GPT-2's byte map: the 188 printable bytes stand for themselves and the other 68
 *        bytes, in order, for U+0100 to U+0143.
 */
constexpr char32_t map_end{0x144};

/**
 * @brief The byte each character of GPT-2's byte map stands for, by code point, std::nullopt where the map carries no
 *        character.
 */
using Byte_map_t = std::array<std::optional<unsigned char>, map_end>;

/**
 * @brief The white space read between encoder.json's tokens, the four characters JSON allows there, as Python's json
 *        reads them.
 */
constexpr std::string_view json_space{" \t\n\r"};

/**
 * @brief The white space read between a merge line's two parts, the 29 characters Python's str.split() splits at:
 *        those for which CPython 3.12's _PyUnicode_IsWhitespace() in Objects/unicodetype_db.h, generated from Unicode
 *        15.0.0, returns 1, the characters of general category Zs or bidirectional class WS, B or S, which is the
 *        Unicode White_Space property with U+001C to U+001F added. The byte map carries none of them.
 */
constexpr std::array<char32_t, 29> separators{0x0009, 0x000A, 0x000B, 0x000C, 0x000D, 0x001C, 0x001D, 0x001E,
                                              0x001F, 0x0020, 0x0085, 0x00A0, 0x1680, 0x2000, 0x2001, 0x2002,
                                              0x2003, 0x2004, 0x2005, 0x2006, 0x2007, 0x2008, 0x2009, 0x200A,
                                              0x2028, 0x2029, 0x202F, 0x205F, 0x3000};

/**
 * @brief The line of vocab.bpe that holds the merge of rank zero, after the version line.
 */
constexpr std::size_t first_merge_line{2};

/**
 * @brief The members of encoder.json as read, each spelling's bytes with its id, in the file's order.
 */
using Entries_t = std::vector<std::pair<std::string, Token_id_t>>;

/**
 * @brief A reader over encoder.json, the one flat JSON object of GPT-2's spellings and ids, read with JSON's escapes
 *        and each spelling's byte map undone.
 *
 * A refusal names the file and the byte offset where the reading stopped: what the object's syntax expected there, the
 * opening quote of an empty token, or the start of bytes that are not UTF-8 or of a character the byte map does not
 * carry.
 */
class Encoder_reader
{
public:
    /**
     * @brief Binds the reader to a file's bytes.
     * @param text The file's bytes.
     * @param name The file's path, for the refusals.
     */
    Encoder_reader(std::string_view text, std::string_view name) noexcept;

    /**
     * @brief Reads the whole object, its spellings placed by id.
     * @return The bytes of every token, by id.
     * @throws std::invalid_argument If the text is not one object of quoted spellings and decimal ids, a spelling is
     *         empty, is not UTF-8 or holds a character the byte map does not carry, or the ids are not dense from zero.
     */
    [[nodiscard]] std::vector<std::string> read();

private:
    /**
     * @brief Consumes a symbol after white space or refuses, naming what the syntax expected.
     * @param symbol The symbol required.
     * @param expected What the syntax expected, for the refusal.
     * @throws std::invalid_argument If the symbol does not stand there.
     */
    void expect(char symbol, std::string_view expected);

    /**
     * @brief Skips the white space at the current position, the space, tab, line feed and carriage return JSON allows.
     */
    void skip_space() noexcept;

    /**
     * @brief Refuses the file at the current position.
     * @param expected What the syntax expected there.
     * @throws std::invalid_argument Always.
     */
    [[noreturn]] void fail(std::string_view expected) const;

    /**
     * @brief Consumes a symbol after white space when it stands there.
     * @param symbol The symbol.
     * @return True when it stood there and was consumed.
     */
    [[nodiscard]] bool accept(char symbol) noexcept;

    /**
     * @brief Reads the object's members up to its closing brace: quoted spellings and their ids, separated by commas.
     * @return Every spelling with its id, in the file's order.
     * @throws std::invalid_argument If a member is not a quoted spelling, a colon and an id, a spelling is empty, is
     *         not UTF-8 or holds a character the byte map does not carry, or the members are not closed by a brace.
     */
    [[nodiscard]] Entries_t members();

    /**
     * @brief Reads a quoted spelling, each character's byte map undone.
     * @return The spelling's bytes, at least one.
     * @throws std::invalid_argument If no quote opens or closes it, an escape is not JSON's, its bytes are not UTF-8,
     *         a character is one the byte map does not carry, or it is empty.
     */
    [[nodiscard]] std::string spelling();

    /**
     * @brief Reads one character of a spelling, raw as UTF-8 or as a JSON escape.
     * @return The character's code point.
     * @throws std::invalid_argument If an escape is not JSON's or the bytes are not UTF-8.
     */
    [[nodiscard]] char32_t character();

    /**
     * @brief Reads a JSON escape after its backslash.
     * @return The code point the escape stands for.
     * @throws std::invalid_argument If the escape is not JSON's.
     */
    [[nodiscard]] char32_t escaped();

    /**
     * @brief Reads a `\uXXXX` escape after its backslash, four hexadecimal digits after the `u`.
     * @return The code point the escape stands for.
     * @throws std::invalid_argument If the escape is not `u` and four hexadecimal digits.
     */
    [[nodiscard]] char32_t hex_escape();

    /**
     * @brief Reads a decimal id after white space, as Python's json reads a JSON number as a non-negative integer:
     *        `-?(0|[1-9][0-9]*)` with no fraction and no exponent, its value at most the 32 bits of an id and zero
     *        when the minus sign stands, so that `-0` is zero; a fraction, an exponent or a digit after a leading
     *        zero is left unread and refused by the syntax after it.
     * @return The id.
     * @throws std::invalid_argument If no such number stands there.
     */
    [[nodiscard]] Token_id_t id();

    /**
     * @brief Returns the spellings placed by id.
     * @param entries Every spelling with its id.
     * @return The bytes of every token, by id.
     * @throws std::invalid_argument If the ids are not dense from zero.
     */
    [[nodiscard]] std::vector<std::string> by_id(Entries_t entries) const;

    /**
     * @brief The file's bytes.
     */
    std::string_view text_;

    /**
     * @brief The file's path, for the refusals.
     */
    std::string_view name_;

    /**
     * @brief The current position, a byte offset into the text.
     */
    std::size_t at_{0};
};

/**
 * @brief Returns whether a byte stands for itself in GPT-2's byte map: the printable bytes `!` to `~`, `¡` to `¬` and
 *        `®` to `ÿ`, as encoder.py's bytes_to_unicode() lists them.
 * @param byte The byte.
 * @return True when the byte's character is the byte itself.
 */
[[nodiscard]] constexpr bool is_printable(const unsigned byte) noexcept
{
    return (byte >= 0x21U && byte <= 0x7EU) || (byte >= 0xA1U && byte <= 0xACU) || (byte >= 0xAEU && byte <= 0xFFU);
}

/**
 * @brief Returns GPT-2's byte map inverted: encoder.py's bytes_to_unicode(), which gives every printable byte its own
 *        character and the others, in byte order, the characters from U+0100 on, read from character to byte.
 * @return The byte of every character the map carries.
 */
[[nodiscard]] constexpr Byte_map_t byte_map_of()
{
    constexpr unsigned byte_count{256};

    Byte_map_t map{};

    char32_t next{0x100};

    for (unsigned byte{0}; byte < byte_count; ++byte)
    {
        const auto value{static_cast<unsigned char>(byte)};

        if (is_printable(byte))
        {
            map[byte] = value;

            continue;
        }

        map[next] = value;

        ++next;
    }

    return map;
}

/**
 * @brief GPT-2's byte map inverted, by code point.
 */
constexpr Byte_map_t byte_map{byte_map_of()};

/**
 * @brief Returns the whole of a file.
 * @param path The file's path.
 * @return Its bytes.
 * @throws std::runtime_error If it cannot be opened.
 */
[[nodiscard]] std::string contents(const std::filesystem::path& path)
{
    std::ifstream stream{path, std::ios::binary};

    if (!stream)
    {
        throw std::runtime_error{std::format("cannot read {}", path.string())};
    }

    return {std::istreambuf_iterator<char>{stream}, std::istreambuf_iterator<char>{}};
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
 * @brief Returns the code point of the well-formed UTF-8 sequence at an index and its length, as encoder.py's reading
 *        of the file as UTF-8 text decodes it; a character outside the byte map is refused by its caller.
 * @param text The text.
 * @param at The index of the lead byte, within the text.
 * @return The code point and the number of bytes the sequence takes, std::nullopt when the bytes there are not UTF-8.
 */
[[nodiscard]] std::optional<std::pair<char32_t, std::size_t>> character_at(
        const std::string_view text, const std::size_t at) noexcept
{
    const auto length{well_formed_length(text, at)};

    if (length == 0)
    {
        return std::nullopt;
    }

    const auto lead{static_cast<unsigned char>(text[at])};

    char32_t character{static_cast<char32_t>(length == 1 ? lead : lead & (0xFFU >> (length + 1)))};

    for (std::size_t index{1}; index < length; ++index)
    {
        const auto continuation{static_cast<unsigned char>(text[at + index])};

        character = (character << 6U) | static_cast<char32_t>(continuation & 0x3FU);
    }

    return std::pair{character, length};
}

/**
 * @brief Returns the refusal of bytes that are not well-formed UTF-8.
 * @param where Where they stand: the file and the byte offset, or the line.
 * @return The refusal.
 */
[[nodiscard]] std::invalid_argument ill_formed(const std::string_view where)
{
    return std::invalid_argument{std::format("read_gpt2: {} holds bytes that are not UTF-8", where)};
}

/**
 * @brief Returns the byte a character of GPT-2's byte map stands for.
 * @param character The character.
 * @return The byte, std::nullopt when the map carries no such character.
 */
[[nodiscard]] std::optional<char> byte_of(const char32_t character) noexcept
{
    if (character >= map_end || !byte_map[character])
    {
        return std::nullopt;
    }

    return static_cast<char>(*byte_map[character]);
}

/**
 * @brief Returns the refusal of a character the byte map does not carry.
 * @param character The character.
 * @param where Where it stands: the file and the byte offset, or the line.
 * @return The refusal.
 */
[[nodiscard]] std::invalid_argument unmapped(const char32_t character, const std::string_view where)
{
    return std::invalid_argument{std::format(
            "read_gpt2: {} holds U+{:04X}, which GPT-2's byte map does not carry", where,
            static_cast<std::uint32_t>(character))};
}

Encoder_reader::Encoder_reader(const std::string_view text, const std::string_view name) noexcept
    : text_{text}, name_{name}
{}

std::vector<std::string> Encoder_reader::read()
{
    expect('{', "opening brace");

    auto entries{accept('}') ? Entries_t{} : members()};

    skip_space();

    if (at_ != text_.size())
    {
        fail("end of the object");
    }

    return by_id(std::move(entries));
}

void Encoder_reader::expect(const char symbol, const std::string_view expected)
{
    skip_space();

    if (at_ == text_.size() || text_[at_] != symbol)
    {
        fail(expected);
    }

    ++at_;
}

void Encoder_reader::skip_space() noexcept
{
    while (at_ < text_.size() && json_space.contains(text_[at_]))
    {
        ++at_;
    }
}

void Encoder_reader::fail(const std::string_view expected) const
{
    throw std::invalid_argument{std::format("read_gpt2: {} has no {} at byte {}", name_, expected, at_)};
}

bool Encoder_reader::accept(const char symbol) noexcept
{
    skip_space();

    const auto found{at_ < text_.size() && text_[at_] == symbol};

    at_ += found ? 1 : 0;

    return found;
}

Entries_t Encoder_reader::members()
{
    Entries_t entries{};

    do
    {
        auto bytes{spelling()};

        expect(':', "colon");

        const auto token{id()};

        entries.emplace_back(std::move(bytes), token);
    } while (accept(','));

    expect('}', "closing brace");

    return entries;
}

std::string Encoder_reader::spelling()
{
    expect('"', "quoted spelling");

    // The token is named by the offset of its opening quote.
    const auto start{at_ - 1};

    std::string bytes{};

    while (at_ < text_.size() && text_[at_] != '"')
    {
        const auto character_start{at_};

        const auto code_point{character()};

        const auto byte{byte_of(code_point)};

        if (!byte)
        {
            throw unmapped(code_point, std::format("{} at byte {}", name_, character_start));
        }

        bytes += *byte;
    }

    expect('"', "closing quote");

    if (bytes.empty())
    {
        throw std::invalid_argument{std::format("read_gpt2: {} holds an empty token at byte {}", name_, start)};
    }

    return bytes;
}

char32_t Encoder_reader::character()
{
    if (text_[at_] == '\\')
    {
        ++at_;

        return escaped();
    }

    const auto decoded{character_at(text_, at_)};

    if (!decoded)
    {
        throw ill_formed(std::format("{} at byte {}", name_, at_));
    }

    const auto [code_point, length]{*decoded};

    at_ += length;

    return code_point;
}

char32_t Encoder_reader::escaped()
{
    constexpr std::string_view simple{R"("\/bfnrt)"};
    constexpr std::string_view meant{"\"\\/\b\f\n\r\t"};

    const auto escape{at_ < text_.size() ? text_[at_] : '\0'};

    const auto found{simple.find(escape)};

    if (found == std::string_view::npos)
    {
        return hex_escape();
    }

    ++at_;

    return static_cast<unsigned char>(meant[found]);
}

char32_t Encoder_reader::hex_escape()
{
    constexpr std::size_t hex_digits{4};

    const auto spelled{at_ < text_.size() && text_[at_] == 'u' && at_ + 1 + hex_digits <= text_.size()};

    const auto digits{spelled ? text_.substr(at_ + 1, hex_digits) : ""};

    std::uint32_t value{};

    const auto digits_end{digits.data() + digits.size()};

    const auto [end, error]{std::from_chars(digits.data(), digits_end, value, 16)};

    if (digits.empty() || error != std::errc{} || end != digits_end)
    {
        fail("JSON escape");
    }

    at_ += 1 + hex_digits;

    return value;
}

Token_id_t Encoder_reader::id()
{
    skip_space();

    // Python's json reads -0 as the integer zero, so a minus sign is read and then allowed before zero alone.
    const auto negative{at_ < text_.size() && text_[at_] == '-'};

    const auto digits{at_ + (negative ? 1 : 0)};

    // A zero is the whole number.
    const auto zero{digits < text_.size() && text_[digits] == '0'};

    const auto last{zero ? digits + 1 : text_.size()};

    std::uint64_t value{};

    const auto [end, error]{std::from_chars(text_.data() + digits, text_.data() + last, value)};

    if (error != std::errc{} || value > std::numeric_limits<Token_id_t>::max() || (negative && value != 0))
    {
        fail("id");
    }

    at_ = static_cast<std::size_t>(end - text_.data());

    return static_cast<Token_id_t>(value);
}

std::vector<std::string> Encoder_reader::by_id(Entries_t entries) const
{
    std::vector<std::string> spellings(entries.size());

    std::vector<bool> placed(entries.size());

    for (auto& [bytes, token] : entries)
    {
        if (token >= entries.size() || placed[token])
        {
            throw std::invalid_argument{std::format(
                    "read_gpt2: the ids of {} are not dense from zero: {} tokens, and the id {} is beyond them or "
                    "repeats",
                    name_, entries.size(), token)};
        }

        placed[token] = true;

        spellings[token] = std::move(bytes);
    }

    return spellings;
}

/**
 * @brief Requires the tokens of encoder.json to be spelled apart, since the dictionary json.load() makes of the object
 *        keeps only the last id of a spelling it reads twice, and the other id is then no token's.
 * @param spellings The bytes of every token, by id.
 * @param name The file's path, for the refusal.
 * @throws std::invalid_argument If two tokens have one spelling; the message names both ids.
 */
void require_distinct_spellings(const std::span<const std::string> spellings, const std::string_view name)
{
    std::map<std::string_view, std::size_t> ids{};

    for (std::size_t id{0}; id < spellings.size(); ++id)
    {
        const auto [listed, inserted]{ids.try_emplace(spellings[id], id)};

        if (!inserted)
        {
            const auto& [spelling, listed_id]{*listed};

            throw std::invalid_argument{std::format(
                    "read_gpt2: the token at id {} of {} repeats the spelling of the token at id {}", id, name,
                    listed_id)};
        }
    }
}

/**
 * @brief Returns the bytes a part of a merge line stands for, each of its characters' byte map undone.
 * @param part The part.
 * @param where The line and the file, for the refusal.
 * @return The bytes.
 * @throws std::invalid_argument If the part is not UTF-8 or holds a character the byte map does not carry.
 */
[[nodiscard]] std::string part_bytes(const std::string_view part, const std::string_view where)
{
    std::string bytes{};

    for (std::size_t index{0}; index < part.size();)
    {
        const auto decoded{character_at(part, index)};

        if (!decoded)
        {
            throw ill_formed(where);
        }

        const auto [character, length]{*decoded};

        const auto byte{byte_of(character)};

        if (!byte)
        {
            throw unmapped(character, where);
        }

        bytes += *byte;

        index += length;
    }

    return bytes;
}

/**
 * @brief Returns the length of the separator at an index of a merge line, zero when none stands there.
 * @param line The line.
 * @param at The index, within the line.
 * @return The number of bytes the separator takes, or zero.
 */
[[nodiscard]] std::size_t separator_length(const std::string_view line, const std::size_t at) noexcept
{
    const auto decoded{character_at(line, at)};

    if (!decoded)
    {
        return 0;
    }

    const auto [character, length]{*decoded};

    if (!std::ranges::contains(separators, character))
    {
        return 0;
    }

    return length;
}

/**
 * @brief Returns the index of the first character at or after an index of a merge line that is not a separator.
 * @param line The line.
 * @param at The index, at most the line's size.
 * @return The index, the line's size when only separators follow.
 */
[[nodiscard]] std::size_t past_separators(const std::string_view line, std::size_t at) noexcept
{
    while (at < line.size())
    {
        const auto length{separator_length(line, at)};

        if (length == 0)
        {
            break;
        }

        at += length;
    }

    return at;
}

/**
 * @brief Returns the index of the first separator at or after an index of a merge line, bytes that are not UTF-8
 *        passed one at a time and left to the refusal of the part that holds them.
 * @param line The line.
 * @param at The index, at most the line's size.
 * @return The index, the line's size when no separator follows.
 */
[[nodiscard]] std::size_t next_separator(const std::string_view line, std::size_t at) noexcept
{
    while (at < line.size() && separator_length(line, at) == 0)
    {
        at += std::max(well_formed_length(line, at), 1UZ);
    }

    return at;
}

/**
 * @brief Returns the merge a line of vocab.bpe spells, its two parts separated by white space, as str.split() splits
 *        it: at every run of separators, none read before the first part or after the last, so that no part is empty.
 * @param line The line, without its line feed.
 * @param where The line and the file, for the refusals.
 * @return The merge, each part's byte map undone.
 * @throws std::invalid_argument If the line is not two parts, or a part is not UTF-8 or holds a character the byte map
 *         does not carry.
 */
[[nodiscard]] munch::verifier::Merge merge_of(const std::string_view line, const std::string_view where)
{
    std::vector<std::string> parts{};

    for (std::size_t at{past_separators(line, 0)}; at < line.size();)
    {
        const auto stop{next_separator(line, at)};

        const auto part{line.substr(at, stop - at)};

        parts.push_back(part_bytes(part, where));

        at = past_separators(line, stop);
    }

    if (parts.size() != 2)
    {
        throw std::invalid_argument{
                std::format("read_gpt2: {} is not a merge, two parts separated by white space", where)};
    }

    return {.left = std::move(parts.front()), .right = std::move(parts.back())};
}

/**
 * @brief Returns a file's text with its line ends read as Python's text mode reads them, universal newlines: every
 *        `\r\n` and every `\r` alone becomes `\n`.
 * @param bytes The file's bytes.
 * @return The text, each of its lines ended by `\n`.
 */
[[nodiscard]] std::string universal_newlines(const std::string_view bytes)
{
    std::string text{};

    text.reserve(bytes.size());

    char previous{};

    for (const auto byte : bytes)
    {
        if (byte != '\n' || previous != '\r')
        {
            text += byte == '\r' ? '\n' : byte;
        }

        previous = byte;
    }

    return text;
}

/**
 * @brief Returns the merge table of vocab.bpe, as encoder.py reads it: the whole file decoded as UTF-8 and its line
 *        ends read as Python's text mode reads them, `\r\n` and `\r` as `\n`, then the lines between the first newline
 *        and the last, each two parts separated by white space, each part's byte map undone.
 * @param bytes The file's bytes.
 * @param name The file's path, for the refusals.
 * @return The merges in rank order.
 * @throws std::invalid_argument If the file is not UTF-8 throughout, the message naming the byte offset, a line is not
 *         two parts, or a part holds a character the byte map does not carry.
 */
[[nodiscard]] std::vector<munch::verifier::Merge> merges_of(const std::string_view bytes, const std::string_view name)
{
    // Python's text mode decodes the whole file before encoder.py splits it, so bytes that are not UTF-8 refuse it
    // wherever they stand, in the version line and after the last newline as well.
    for (std::size_t at{0}; at < bytes.size();)
    {
        const auto length{well_formed_length(bytes, at)};

        if (length == 0)
        {
            throw ill_formed(std::format("{} at byte {}", name, at));
        }

        at += length;
    }

    const auto translated{universal_newlines(bytes)};

    const std::string_view text{translated};

    std::vector<munch::verifier::Merge> merges{};

    auto start{text.find('\n')};

    for (auto number{first_merge_line}; start != std::string_view::npos; ++number)
    {
        const auto end{text.find('\n', start + 1)};

        if (end == std::string_view::npos)
        {
            break;
        }

        const auto line{text.substr(start + 1, end - start - 1)};

        start = end;

        const auto where{std::format("line {} of {}", number, name)};

        merges.push_back(merge_of(line, where));
    }

    return merges;
}

/**
 * @brief Returns a part of a merge as a refusal quotes it: a printable ASCII byte as itself, the quote and the
 *        backslash escaped, and every other byte as `\xHH`, so that a part outside ASCII reads the same in every
 *        terminal.
 * @param part The part's bytes.
 * @return The part, quoted.
 */
[[nodiscard]] std::string quoted_part(const std::string_view part)
{
    constexpr unsigned char first_printable{0x20};
    constexpr unsigned char last_printable{0x7E};

    std::string out{'"'};

    for (const auto byte : part)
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
 * @brief Requires a merge table on which the pair rule of Merge_rule::pairs, one join at a time, is encoder.py's loop:
 *        no pair listed twice, and no part of a merge formed by a merge of a later rank.
 *
 * encoder.py joins every occurrence of the least-ranked pair in one pass. Where every part is formed before the merges
 * that join it, a join makes no pair of lower rank than its own, so each pass is a run of single joins and the two
 * rules give the same tokens on every piece; where a part is formed later they can differ, (ab, a) then (a, b) giving
 * ab ab on abab under the pass and aba b one join at a time.
 * @param merges The merges in rank order, the first on line 2 of the file.
 * @param name The file's path, for the refusals.
 * @throws std::invalid_argument If a pair is listed twice, or a part of a merge is formed by a merge of a later rank;
 *         the message names the merge, its rank and its line, and the other merge's rank.
 */
void require_parts_formed_first(const std::span<const munch::verifier::Merge> merges, const std::string_view name)
{
    // The pairs listed so far by rank, and the latest rank at which each product is formed.
    std::map<std::pair<std::string_view, std::string_view>, std::size_t> ranks{};

    std::map<std::string, std::size_t, std::less<>> formed{};

    for (std::size_t rank{0}; rank < merges.size(); ++rank)
    {
        const auto& [left, right]{merges[rank]};

        const auto [listed, inserted]{ranks.try_emplace({left, right}, rank)};

        if (!inserted)
        {
            const auto& [listed_pair, listed_rank]{*listed};

            const auto line{rank + first_merge_line};

            throw std::invalid_argument{std::format(
                    "read_gpt2: the merge ({}, {}) at rank {}, line {} of {}, repeats the merge at rank {}",
                    quoted_part(left), quoted_part(right), rank, line, name, listed_rank)};
        }

        auto product{left + right};

        formed.insert_or_assign(std::move(product), rank);
    }

    for (std::size_t rank{0}; rank < merges.size(); ++rank)
    {
        const auto& [left, right]{merges[rank]};

        for (const auto part : {std::string_view{left}, std::string_view{right}})
        {
            const auto forming{formed.find(part)};

            if (forming == formed.end())
            {
                continue;
            }

            const auto& [product, forming_rank]{*forming};

            if (forming_rank < rank)
            {
                continue;
            }

            const auto line{rank + first_merge_line};

            throw std::invalid_argument{std::format(
                    "read_gpt2: the merge ({}, {}) at rank {}, line {} of {}, has the part {}, which the merge at "
                    "rank {} forms",
                    quoted_part(left), quoted_part(right), rank, line, name, quoted_part(part), forming_rank)};
        }
    }
}

/**
 * @brief Requires every byte that well-formed UTF-8 holds to be a token of encoder.json alone, since encoder.py's bpe()
 *        leaves a byte no merge joins as a part of its own and encode() looks every part of a text's UTF-8 up, which
 *        fails on a byte encoder.json does not hold.
 * @param spellings The bytes of every token, by id.
 * @param name The file's path, for the refusal.
 * @throws std::invalid_argument If such a byte is no token; the message names the byte.
 */
void require_utf8_bytes(const std::span<const std::string> spellings, const std::string_view name)
{
    constexpr unsigned byte_count{256};

    std::array<bool, byte_count> held{};

    for (const auto& spelling : spellings)
    {
        if (spelling.size() == 1)
        {
            held[static_cast<unsigned char>(spelling.front())] = true;
        }
    }

    // Well-formed UTF-8 holds every byte but C0, C1 and F5 to FF.
    const auto in_utf8{[](const unsigned byte) { return byte < 0xC0U || (byte >= 0xC2U && byte <= 0xF4U); }};

    for (unsigned byte{0}; byte < byte_count; ++byte)
    {
        if (held[byte] || !in_utf8(byte))
        {
            continue;
        }

        throw std::invalid_argument{std::format(
                R"(read_gpt2: the byte \x{:02X} is no token of {}, which encoder.py's encode() would look up)", byte,
                name)};
    }
}

} // namespace

Definition read_gpt2(const std::filesystem::path& encoder, const std::filesystem::path& vocab)
{
    const auto encoder_text{contents(encoder)};

    const auto vocab_text{contents(vocab)};

    const auto encoder_name{encoder.string()};

    Encoder_reader reader{encoder_text, encoder_name};

    auto spellings{reader.read()};

    require_distinct_spellings(spellings, encoder_name);

    const auto vocab_name{vocab.string()};

    auto merges{merges_of(vocab_text, vocab_name)};

    require_parts_formed_first(merges, vocab_name);

    require_utf8_bytes(spellings, encoder_name);

    return {.merge_rule = Merge_rule::pairs,
            .whole_piece_lookup = false,
            .spellings = std::move(spellings),
            .merges = std::move(merges),
            .specials = {}};
}

} // namespace matisse::load
