#ifndef MATISSE_LIBS_PRETOK_INCLUDE_MATISSE_PRETOK_CLASSES_HPP
#define MATISSE_LIBS_PRETOK_INCLUDE_MATISSE_PRETOK_CLASSES_HPP

#include <array>
#include <cstddef>
#include <cstdint>
#include <string>
#include <string_view>
#include <vector>

#include "matisse/pretok/pattern.hpp"

/**
 * @file
 * @brief The classes of a text under a pattern's class alphabet: the table of every code point's class, Class_table,
 *        and classes_of().
 *
 * Two code points in the same class agree on membership in every set a pattern names and on every literal it spells, so
 * the pattern segments a text exactly as it segments the text with every code point replaced by another member of its
 * class. Each class is written as one ASCII symbol, so a class string is a text over bytes. In GPT-2's and cl100k's
 * alphabets every symbol is also a member of its class, which makes a class string a text of the pattern again; that is
 * a property of those alphabets, not of the type, and a class without an ASCII member has a symbol outside it. The
 * Unicode sets are read from the tables of the tokenizer library that describes the pattern, generated into its tree by
 * tools/unicode/generate_classes.py and pinned to the version its alphabet names.
 */
namespace matisse::pretok
{
/**
 * @brief A class of an alphabet, numbered from zero in the order of the class symbols.
 */
using Class_t = unsigned char;

/**
 * @brief The class symbol of every code point under an alphabet: a table of the ASCII bytes, read in one load, and for
 *        every other code point the index of its block of 256 among the distinct blocks, each kept once, and its cell
 *        in that block, read in two.
 *
 * A code point's symbol is the symbol of the first set of the alphabet holding it, or the alphabet's other symbol.
 * GPT-2's and cl100k's alphabets have 133 and 134 distinct blocks, so an index is a byte and the table is 39 KB; it is
 * built in about a millisecond, so a caller that classes many texts holds one.
 */
class Class_table
{
public:
    /**
     * @brief One code point of a text as it is classed: its class symbol and the bytes it takes.
     */
    struct Classed
    {
        /**
         * @brief The symbol of the code point's class.
         */
        char symbol{};

        /**
         * @brief The bytes of the code point's UTF-8 sequence, one to four.
         */
        std::size_t length{};
    };

    /**
     * @brief Builds the table of an alphabet.
     * @param alphabet The alphabet.
     * @throws std::invalid_argument If the alphabet has more distinct blocks than a byte indexes; the message names the
     *         count.
     */
    explicit Class_table(const Alphabet& alphabet);

    /**
     * @brief Returns the class string of a text: the symbol of every code point's class, the text decoded as UTF-8.
     * @param text The text, well-formed UTF-8.
     * @return The class string, one symbol per code point.
     * @throws std::invalid_argument If the text is not well-formed UTF-8, the message naming the byte offset of the
     *         first ill-formed sequence.
     */
    [[nodiscard]] std::string symbols(std::string_view text) const;

    /**
     * @brief Returns the class of every code point of a text, the text decoded as UTF-8.
     * @param text The text, well-formed UTF-8.
     * @return The classes, one per code point.
     * @throws std::invalid_argument If the text is not well-formed UTF-8, as symbols() refuses it.
     */
    [[nodiscard]] std::vector<Class_t> classes(std::string_view text) const;

    /**
     * @brief Returns the class symbol of the code point that begins at an offset of a text and the bytes it takes, the
     *        code point decoded as symbols() decodes it.
     *
     * It serves the Piece_scanner and is not part of matisse's stable surface.
     * @param text The text.
     * @param at The offset, within the text, where a code point begins.
     * @return The symbol and the bytes.
     * @throws std::invalid_argument If no well-formed UTF-8 sequence stands at the offset, as symbols() refuses it, the
     *         message naming the offset.
     */
    [[nodiscard]] Classed classed(std::string_view text, std::size_t at) const;

private:
    /**
     * @brief Returns whether a byte continues a UTF-8 sequence rather than beginning one.
     * @param byte The byte.
     * @return True for a continuation byte, `10xxxxxx`.
     */
    [[nodiscard]] static constexpr bool is_continuation(unsigned char byte) noexcept;

    /**
     * @brief Returns the length of the well-formed UTF-8 sequence that begins at an offset, or zero if none does.
     * @param text The text.
     * @param at The offset, within the text.
     * @return The sequence's length, one to four, or zero.
     */
    [[nodiscard]] static constexpr std::size_t well_formed_length(std::string_view text, std::size_t at) noexcept;

    /**
     * @brief Returns the code point of a well-formed UTF-8 sequence.
     * @param sequence The sequence, as well_formed_length() validates it.
     * @return The code point.
     */
    [[nodiscard]] static constexpr char32_t decoded(std::string_view sequence) noexcept;

    /**
     * @brief Throws the error of an ill-formed sequence, kept out of line so that classed() stays small.
     * @param at The offset of the sequence.
     * @throws std::invalid_argument Always, the message naming the offset.
     */
    [[noreturn]] static void refuse(std::size_t at);

    /**
     * @brief The code points of a block, the low byte of a code point naming its place in its block.
     */
    static constexpr std::size_t block_points{256};

    /**
     * @brief Returns the symbol of a code point's class.
     * @param point The code point, a scalar value.
     * @return The symbol.
     */
    [[nodiscard]] char symbol(char32_t point) const noexcept;

    /**
     * @brief The symbol of every ASCII byte.
     */
    std::array<char, 128> ascii_;

    /**
     * @brief The index among the distinct blocks of every block of code points, in the order of the code points.
     */
    std::vector<std::uint8_t> block_of_;

    /**
     * @brief The symbols of the distinct blocks, each block once, block_points symbols each.
     */
    std::vector<char> blocks_;

    /**
     * @brief The class of every class symbol, by the symbol's byte.
     */
    std::array<Class_t, 256> class_of_symbol_{};
};

constexpr bool Class_table::is_continuation(const unsigned char byte) noexcept
{
    return (byte & 0xC0U) == 0x80U;
}

constexpr std::size_t Class_table::well_formed_length(const std::string_view text, const std::size_t at) noexcept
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

constexpr char32_t Class_table::decoded(const std::string_view sequence) noexcept
{
    const auto lead{static_cast<unsigned char>(sequence.front())};

    if (sequence.size() == 1)
    {
        return lead;
    }

    // The length marker is the sequence's length in high one bits and a zero below them.
    const auto marker_bits{sequence.size() + 1};

    char32_t point{lead & (0xFFU >> marker_bits)};

    for (const char byte : sequence.substr(1))
    {
        point = (point << 6U) | (static_cast<unsigned char>(byte) & 0x3FU);
    }

    return point;
}

inline char Class_table::symbol(const char32_t point) const noexcept
{
    const auto block{block_of_[point / block_points]};

    const auto cell{point % block_points};

    const auto at{block * block_points + cell};

    return blocks_[at];
}

inline Class_table::Classed Class_table::classed(const std::string_view text, const std::size_t at) const
{
    const auto lead{static_cast<unsigned char>(text[at])};

    if (lead < ascii_.size())
    {
        return {.symbol = ascii_[lead], .length = 1};
    }

    const auto length{well_formed_length(text, at)};

    if (length == 0)
    {
        refuse(at);
    }

    const auto point{decoded(text.substr(at, length))};

    return {.symbol = symbol(point), .length = length};
}

/**
 * @brief Returns the class of every code point of a text, the text decoded as UTF-8, by the alphabet's Class_table
 *        built for the one text.
 * @param alphabet The class alphabet.
 * @param text The text, well-formed UTF-8.
 * @return The classes, one per code point.
 * @throws std::invalid_argument If the text is not well-formed UTF-8, the message naming the byte offset of the first
 *         ill-formed sequence.
 */
[[nodiscard]] std::vector<Class_t> classes_of(const Alphabet& alphabet, std::string_view text);

} // namespace matisse::pretok

#endif // MATISSE_LIBS_PRETOK_INCLUDE_MATISSE_PRETOK_CLASSES_HPP
