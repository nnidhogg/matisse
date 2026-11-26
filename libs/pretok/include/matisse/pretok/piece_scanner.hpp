#ifndef MATISSE_LIBS_PRETOK_INCLUDE_MATISSE_PRETOK_PIECE_SCANNER_HPP
#define MATISSE_LIBS_PRETOK_INCLUDE_MATISSE_PRETOK_PIECE_SCANNER_HPP

#include <array>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <string_view>
#include <vector>

#include <munch/dfa/simulator.hpp>

#include "matisse/pretok/classes.hpp"

/**
 * @file
 * @brief The automaton of a pattern's segmentation compiled to read a text's bytes, Piece_scanner, which finds one
 *        piece of a text at a time.
 *
 * The Segmenter's boundaries() writes the class string of a whole text and then runs munch's longest-match scan of the
 * segmentation's automaton from every boundary, counting each piece in code points and walking the text again for its
 * bytes. The scanner is that scan read off the text itself: it holds every move of the same automaton, copied state by
 * state and symbol by symbol through the automaton's step(), and whether each state accepts, by its is_accepting(), and
 * walks them over the class symbol of each code point as it decodes it, an ASCII byte's row of the moves read from a
 * table of the 128 bytes and any other code point's symbol from the class table. From a boundary it follows the moves
 * until a symbol has none or the text and the sentinel after it are read, and remembers where the symbol of the last
 * accept began, which is where the piece ends, since the accept takes one symbol past the piece, the symbol its gate
 * passes on. Those are the steps of munch's Simulator::run() over the class string and the sentinel: the same states,
 * the same moves, the same symbols in the same order and the last accept kept, so the piece is the one boundaries()
 * commits there, in bytes with no second walk. The scanner writes no class string and no vector of ends, and reads the
 * text only as far as the piece's decision reads, which is as far as the scan of the class string reads. Piece_scanner
 * is the Segmenter's own and is not part of matisse's stable surface. The header is installed only because every header
 * of the library lives under include, as munch keeps none under src, and it may change in minor releases.
 */
namespace matisse::pretok
{
/**
 * @brief The moves of a segmentation's automaton in a flat table, walked over the bytes of a text.
 */
class Piece_scanner
{
public:
    /**
     * @brief Copies the moves and the accepting states of a segmentation's automaton into the scanner's tables.
     * @param automaton The automaton of the whole segmentation, over the class symbols and the sentinel.
     * @param classes The class table of the pattern's alphabet.
     * @param sentinel The symbol the automaton reads after the last symbol of a class string.
     */
    Piece_scanner(const munch::dfa::Simulator& automaton, Class_table classes, char sentinel);

    /**
     * @brief Returns the class table of the pattern's alphabet.
     * @return The class table.
     */
    [[nodiscard]] const Class_table& classes() const noexcept;

    /**
     * @brief Returns where the piece that begins at a boundary of a text ends, the text read as a complete input.
     * @param text The text.
     * @param start The boundary, before the text's end.
     * @return The byte offset after the piece, the boundary itself where no alternative accepts a piece of a symbol or
     *         more, which a total pattern rules out.
     * @throws std::invalid_argument If the scan reads a sequence that is not well-formed UTF-8, as
     *         Class_table::classed() refuses it.
     */
    [[nodiscard]] std::size_t piece_end(std::string_view text, std::size_t start) const;

private:
    /**
     * @brief An entry of the moves: the state moved to, or no_move.
     */
    using Move_t = std::uint32_t;

    /**
     * @brief The entry of a state and a symbol the automaton has no move on, all ones, which no state is.
     */
    static constexpr Move_t no_move{std::numeric_limits<Move_t>::max()};

    /**
     * @brief The symbols a row of the moves is kept for, every byte value.
     */
    static constexpr std::size_t symbol_count{munch::dfa::Simulator::symbol_count};

    /**
     * @brief Returns every move of an automaton, a row of its states for each symbol.
     * @param automaton The automaton.
     * @return The moves, the entry of a state and a symbol at the symbol's row plus the state.
     */
    [[nodiscard]] static std::vector<Move_t> moves_of(const munch::dfa::Simulator& automaton);

    /**
     * @brief Returns whether each state of an automaton accepts.
     * @param automaton The automaton.
     * @return One for a state that accepts and zero for any other, by state.
     */
    [[nodiscard]] static std::vector<std::uint8_t> accepting_of(const munch::dfa::Simulator& automaton);

    /**
     * @brief Returns the row of the moves of every ASCII byte's class symbol.
     * @param classes The class table.
     * @param states The number of the automaton's states, the length of a row.
     * @return The rows' offsets in the moves, by byte.
     */
    [[nodiscard]] static std::array<std::size_t, 128> ascii_rows_of(const Class_table& classes, std::size_t states);

    /**
     * @brief The class table of the pattern's alphabet, which classes the code points outside ASCII.
     */
    Class_table classes_;

    /**
     * @brief The number of the automaton's states, the length of a row of the moves.
     */
    std::size_t states_;

    /**
     * @brief The state a scan starts in at every boundary.
     */
    std::size_t init_;

    /**
     * @brief The offset in the moves of the sentinel's row.
     */
    std::size_t sentinel_row_;

    /**
     * @brief The moves, a row of the states for each symbol.
     */
    std::vector<Move_t> moves_;

    /**
     * @brief Whether each state accepts, one or zero.
     */
    std::vector<std::uint8_t> accepting_;

    /**
     * @brief The offset in the moves of the row of every ASCII byte's class symbol.
     */
    std::array<std::size_t, 128> ascii_rows_;
};

} // namespace matisse::pretok

#endif // MATISSE_LIBS_PRETOK_INCLUDE_MATISSE_PRETOK_PIECE_SCANNER_HPP
