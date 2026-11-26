#ifndef MATISSE_LIBS_ENCODE_INCLUDE_MATISSE_ENCODE_SHORT_PIECES_HPP
#define MATISSE_LIBS_ENCODE_INCLUDE_MATISSE_ENCODE_SHORT_PIECES_HPP

#include <array>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <optional>
#include <span>
#include <string_view>
#include <vector>

#include "matisse/load/definition.hpp"

/**
 * @file
 * @brief The ids of short pieces, Short_pieces: a flat table whose slot holds a piece of at most 15 bytes and its at
 *        most four ids, so that a lookup compares the piece in the slot it probes.
 *
 * On gutenberg and enwik8 under GPT-2's and cl100k's patterns 99.1 to 99.8 percent of the pieces are 15 bytes or
 * shorter with four ids or fewer, so nearly every lookup is of a piece a slot holds whole. A slot is 32 bytes, two to a
 * cache line: the piece's bytes padded with zeros to 15, its length and four ids, the id after the last all ones. A
 * piece is hashed as the two words of its padded bytes and length by Boost's hash_combine and compared as those two
 * words, with no pointer followed and no byte compared elsewhere; the words are read as a little-endian processor reads
 * them, where bytes that overlap in a read agree, and a processor of another order is refused when the library is
 * built. The table is open addressing with linear probing from the hash modulo a power of two of slots; no slot is ever
 * emptied and growth places every piece again, so a lookup meets the piece before a free slot and stops at a free slot
 * for any other piece; the slots start at 64 on the first store and double whenever the pieces fill half of them, so a
 * table that stores nothing takes no memory. A Piece_cache holds its short pieces in one, and a Spelling_table the
 * spellings of at most 15 bytes, each with its one id. Short_pieces is theirs and is not part of matisse's stable
 * surface. The header is installed only because every header of the library lives under include, as munch keeps none
 * under src, and it may change in minor releases.
 */
namespace matisse::encode
{
/**
 * @brief A map from the bytes of a short piece to its ids, each piece and its ids in one slot of a flat table.
 */
class Short_pieces
{
public:
    /**
     * @brief The longest piece a slot holds, in bytes.
     */
    static constexpr std::size_t longest_piece{15};

    /**
     * @brief The most ids a slot holds.
     */
    static constexpr std::size_t most_ids{4};

    /**
     * @brief Returns whether a slot holds a piece with its ids: the piece is not empty and at most longest_piece bytes,
     *        and its ids number at most most_ids.
     * @param piece The piece's bytes.
     * @param ids The piece's ids.
     * @return True when a slot holds them.
     */
    [[nodiscard]] static bool takes(std::string_view piece, std::span<const load::Token_id_t> ids) noexcept;

    /**
     * @brief Returns the number of pieces stored.
     * @return The number.
     */
    [[nodiscard]] std::size_t size() const noexcept;

    /**
     * @brief Returns the ids stored for a piece.
     * @param piece The piece's bytes, compared whole.
     * @return The ids, valid until the next call of store(); std::nullopt when the piece is not stored, as when it is
     *         empty or longer than longest_piece.
     */
    [[nodiscard]] std::optional<std::span<const load::Token_id_t>> find(std::string_view piece) const noexcept;

    /**
     * @brief Stores the ids of a piece, unless it is stored already.
     *
     * The slots are grown before the piece is placed, so a store that throws, as the growth's allocation can, stores
     * nothing and leaves every find answering as before.
     * @param piece The piece's bytes, which with the ids a slot takes.
     * @param ids The piece's ids, none of them all ones.
     */
    void store(std::string_view piece, std::span<const load::Token_id_t> ids);

private:
    /**
     * @brief A piece as a slot holds it: its bytes padded with zeros to 15, as two words, and its length.
     */
    struct Key
    {
        /**
         * @brief Equal when the two are the same piece.
         */
        bool operator==(const Key&) const = default;

        /**
         * @brief The piece's first eight bytes as one word, the first byte the lowest and zero above the last.
         */
        std::uint64_t head{};

        /**
         * @brief The up to seven bytes after the first eight as one word likewise, below the piece's length in the
         *        highest byte; zero in a slot that holds no piece.
         */
        std::uint64_t tail{};
    };

    /**
     * @brief One slot of the table: a piece and its ids, or nothing.
     */
    struct Slot
    {
        /**
         * @brief The piece.
         */
        Key key{};

        /**
         * @brief Its ids, no_id after the last of fewer than most_ids.
         */
        std::array<load::Token_id_t, most_ids> ids{};
    };

    /**
     * @brief The id after the last of a slot's ids, all ones, which no ordinary token's id is, the spellings being
     *        fewer than 2^32.
     */
    static constexpr load::Token_id_t no_id{std::numeric_limits<load::Token_id_t>::max()};

    /**
     * @brief The bit of a key's tail its length begins at, above the seven bytes after the first eight.
     */
    static constexpr unsigned length_shift{56};

    /**
     * @brief The number of slots of the table the first stored piece makes, doubled whenever the pieces fill half of
     *        them.
     */
    static constexpr std::size_t first_slot_count{64};

    /**
     * @brief Returns a piece as a slot holds it, its bytes read into the two words with no loop and no byte past the
     *        last.
     * @param piece The piece's bytes, one to longest_piece of them.
     * @return The key.
     */
    [[nodiscard]] static Key key_of(std::string_view piece) noexcept;

    /**
     * @brief Returns the slot a key's walk ends at: the slot holding the key, or the first free slot from its home.
     * @param key The key.
     * @return The slot, of a table with at least one free slot.
     */
    [[nodiscard]] std::size_t slot_of(const Key& key) const noexcept;

    /**
     * @brief Doubles the slots, placing every stored piece again at the first free slot from its home.
     */
    void grow();

    /**
     * @brief The number of pieces stored.
     */
    std::size_t size_{0};

    /**
     * @brief The slots, a power of two in number and at least twice the pieces stored, none before the first piece is
     *        stored.
     */
    std::vector<Slot> slots_;
};

} // namespace matisse::encode

#endif // MATISSE_LIBS_ENCODE_INCLUDE_MATISSE_ENCODE_SHORT_PIECES_HPP
