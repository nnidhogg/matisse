#ifndef MATISSE_LIBS_ENCODE_INCLUDE_MATISSE_ENCODE_PREFIX_KEEPER_HPP
#define MATISSE_LIBS_ENCODE_INCLUDE_MATISSE_ENCODE_PREFIX_KEEPER_HPP

#include <cstddef>
#include <optional>
#include <span>
#include <string_view>
#include <utility>

#include "matisse/encode/encoder.hpp"
#include "matisse/load/definition.hpp"

/**
 * @file
 * @brief The prefix keeper, Prefix_keeper with kept_prefix(): the ids a changed text keeps, which Kept_prefix holds.
 *
 * kept_prefix() walks back from a change to a cut before its hold that the window table certifies, which
 * Window_index::last_anchor() finds, or to the end of a token cut out that no completion of the bytes before the change
 * can move. The keeper claims that every text that agrees with a text before a byte encodes as the ids kept_prefix()
 * keeps of it followed by encode() of its bytes from the cut on, which is the kept prefix theorem of docs/design.md, on
 * the proposition of the report on pre-tokenizer certification that a certified cut is a pre-token boundary and the
 * report's lemma that a shared boundary fixes the pieces before it. The keeper decides once, when it is built, that the
 * encoder's definition meets the theorem's hypotheses, and reads the merger, the tokens cut out, the window table and
 * the class table that the encoder's accessors give.
 */
namespace matisse::encode
{
/**
 * @brief The ids a text keeps when it changes from a byte on: how many of its leading ids every text that agrees with
 *        it before that byte begins with, and the byte they spell up to.
 */
struct Kept_prefix
{
    /**
     * @brief The number of leading ids kept.
     */
    std::size_t ids{};

    /**
     * @brief The byte the kept ids spell up to: a cut the window table certifies, the end of a token cut out or the
     *        text's start, at or before the byte the change begins at.
     */
    std::size_t bytes{};
};

/**
 * @brief The prefix keeper of an encoder's definition: the ids of a text that every text agreeing with it before a
 *        byte begins with.
 *
 * No call changes a keeper, so one keeper serves any number of threads at once with no lock, as the encoder it reads
 * does.
 */
class Prefix_keeper
{
public:
    /**
     * @brief Builds the keeper of an encoder, which the keeper borrows: the encoder must outlive it and must not be
     *        moved while the keeper reads it; the special tokens allowed and the added tokens are the encoder's.
     *
     * The definition is checked once, here, for the hypotheses the kept prefix theorem needs, so that a call refuses
     * only what its own text and ids hold.
     * @param encoder The encoder.
     * @throws std::invalid_argument If the definition has a normalizer, a token cut out is marked `lstrip` or `rstrip`,
     *         or a byte that well-formed UTF-8 holds is no token, under each of which the ids do not spell the text, or
     *         two tokens cut out share an id and the one's spelling ends the other's, so that the text does not tell
     *         which the id stands for, the message naming which.
     */
    explicit Prefix_keeper(const Encoder& encoder);

    /**
     * @brief A keeper is not built over a temporary encoder, which would not outlive it.
     */
    explicit Prefix_keeper(const Encoder&& encoder) = delete;

    /**
     * @brief Returns the ids of a text that every text agreeing with it before a byte begins with, read from the cuts
     *        the inventory's window table certifies, the text not encoded and no id compared.
     *
     * Every well-formed text that agrees with this one before the change encodes as the kept ids followed by encode()
     * of its bytes from Kept_prefix::bytes on, which is at most the change, so that every such text begins with the
     * bytes the kept ids spell. The hold is the earliest byte from which the bytes before the change can still begin a
     * token cut out, held in each of the two passes, the second's in the stretch the first leaves, so that every text
     * read the same up to the change cuts out the same tokens before it. The kept ids end at a cut the window table
     * certifies in the bytes from the last token cut out before the hold to the hold, the last that the walk back from
     * the hold finds, or, where none stands or that token ends at or after the hold, at the token's end, which no
     * completion of the bytes before the change can move, the text's start where no token cut out begins before the
     * hold. The claim is the kept prefix theorem of docs/design.md, on the proposition that a certified cut is a
     * pre-token boundary, the lemma that a shared boundary fixes the pieces before it and the suffix half of the
     * context the report on pre-tokenizer certification defines, under the hypotheses the constructor's refusals give,
     * among them that of two tokens cut out that share an id neither spelling ends the other, as neither of
     * o200k_harmony's does, so that the text tells which an id stands for, and the one that every token cut out is
     * matched by its bytes alone, which read_tokenizer_json() gives by refusing a token marked `single_word`. It needs
     * no right context: the window's occurrence holds the code point at the cut, every certified origin being less than
     * the window's width. The kept ids are at most the ids a Stream_encoder returns after reading the text up to the
     * change, which but for the stream's exceptions are the most any rule can keep of every such text, and fall short
     * of them by the ids between the cut and the change, on text usually those of the piece the change lies in and of
     * the piece whose window certifies the cut, more after a long run of letters, or of white space alone, in which no
     * window certifies a cut. The call reads the spellings of the tokens cut out over the last bytes before the change,
     * the ids back from the text's end to the cut, and on to the last token cut out before it where the encoder cuts
     * any out, and the bytes back from the change to the cut, a block at a time, and it segments and merges nothing.
     * @param text The text, well-formed UTF-8.
     * @param ids The ids encode() returns of the text; they are not checked against it, which would cost the encoding
     *        the call saves.
     * @param changed The first byte at which a new text may differ from the text, at most its size, which is an
     *        append; a byte inside a code point is read as the start of the code point, which a new text may complete
     *        otherwise.
     * @return The ids kept and the byte they spell up to.
     * @throws std::invalid_argument If an id the call reads is neither an ordinary token nor a token cut out whose
     *         spelling the text holds there, the message naming the id; or if the bytes the call classes are not
     *         well-formed UTF-8, as classes_of() refuses them.
     */
    [[nodiscard]] Kept_prefix kept_prefix(
            std::string_view text, std::span<const load::Token_id_t> ids, std::size_t changed) const;

private:
    /**
     * @brief Requires the ids of every text to spell it, and the text to tell which token cut out an id stands for, so
     *        that the kept prefix can place its cut among them: no normalizer, no token cut out marked `lstrip` or
     *        `rstrip`, no two tokens cut out that share an id where the one's spelling ends the other's, and every byte
     *        that well-formed UTF-8 holds a token.
     * @throws std::invalid_argument If the definition has a normalizer, under which the ids spell the text normalized,
     *         a token cut out is marked `lstrip` or `rstrip`, whose occurrence takes white space its id does not spell,
     *         two tokens cut out share an id and the one's spelling ends the other's, so that the text does not tell
     *         which the id stands for, or a byte that well-formed UTF-8 holds is no token, which the merge drops from
     *         its piece; the message names the token, the two tokens or the byte.
     */
    void require_spelled() const;

    /**
     * @brief Returns where the kept prefix of a text looks for its cut: the end of the last token cut out that begins
     *        before the hold, and the hold, the first pass's or, where a token is marked `normalized`, the second
     *        pass's in the stretch the first leaves.
     *
     * The ids are walked back from the text's end to the last occurrence of the first pass that begins before the first
     * pass's hold, those of the second pass that begin before it on the way kept, and none is walked where the encoder
     * cuts out no token.
     * @param text The text.
     * @param ids The ids encode() returns of the text.
     * @param first_hold The first pass's hold: the earliest byte from which the bytes before the change are a proper
     *        prefix of the spelling of a token without the mark, or the change.
     * @return The end of the last token cut out that begins before the hold, 0 when none does, and the hold.
     * @throws std::invalid_argument If an id walked is neither an ordinary token nor a token cut out whose spelling the
     *         text holds where it ends, as begin_of() refuses it.
     */
    [[nodiscard]] std::pair<std::size_t, std::size_t> settled_of(
            std::string_view text, std::span<const load::Token_id_t> ids, std::size_t first_hold) const;

    /**
     * @brief Returns where the id before an index of a text's ids begins when it ends at a byte, and the token cut out
     *        it stands for there, the id's length being the spelling of that token or the ordinary token's bytes.
     * @param text The text.
     * @param ids The ids encode() returns of the text.
     * @param index The index, after the id.
     * @param end The byte the id ends at.
     * @return The byte the id begins at, and the token's index among the tokens cut out, std::nullopt for an ordinary
     *         token.
     * @throws std::invalid_argument If the id is neither an ordinary token nor a token cut out whose spelling the text
     *         holds where the id ends, the message naming the id and its index.
     */
    [[nodiscard]] std::pair<std::size_t, std::optional<std::size_t>> begin_of(
            std::string_view text, std::span<const load::Token_id_t> ids, std::size_t index, std::size_t end) const;

    /**
     * @brief Returns the number of a text's leading ids that spell its bytes up to a byte, an id boundary, walked back
     *        from the text's end.
     * @param text The text.
     * @param ids The ids encode() returns of the text.
     * @param cut The byte.
     * @return The number of ids.
     * @throws std::invalid_argument If an id walked is neither an ordinary token nor a token cut out whose spelling the
     *         text holds where it ends, as begin_of() refuses it.
     */
    [[nodiscard]] std::size_t ids_up_to(
            std::string_view text, std::span<const load::Token_id_t> ids, std::size_t cut) const;

    /**
     * @brief The encoder, whose definition, merger, tokens cut out, window table and class table the keeper reads.
     */
    const Encoder& encoder_;
};

} // namespace matisse::encode

#endif // MATISSE_LIBS_ENCODE_INCLUDE_MATISSE_ENCODE_PREFIX_KEEPER_HPP
