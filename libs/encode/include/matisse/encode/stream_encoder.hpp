#ifndef MATISSE_LIBS_ENCODE_INCLUDE_MATISSE_ENCODE_STREAM_ENCODER_HPP
#define MATISSE_LIBS_ENCODE_INCLUDE_MATISSE_ENCODE_STREAM_ENCODER_HPP

#include <cstddef>
#include <span>
#include <string>
#include <string_view>
#include <vector>

#include "matisse/encode/encoder.hpp"
#include "matisse/encode/live_runs.hpp"
#include "matisse/encode/piece_cache.hpp"
#include "matisse/load/definition.hpp"

/**
 * @file
 * @brief The streaming encoder, Stream_encoder: the ids of a text read in pushes of bytes, each id returned as soon as
 *        no continuation of the text can change it.
 *
 * Every id a stream has returned after a push is a prefix of encode() of the whole text, whatever the rest of the text
 * turns out to be, and finish() returns the rest, so that the ids returned between two finish() calls, concatenated,
 * are encode() of the bytes pushed between them. What a push returns is the longest such prefix, the greatest stable
 * prefix of Dalirrooyfard and Ye's online tokenization, with five exceptions: while the bytes read end in a proper
 * prefix of the spelling of a token cut out, an allowed special token or an added one, that begins after the tokens
 * already cut out, or, while a token cut out is marked `lstrip`, in a run of white space it can take, those bytes are
 * held and not classed, and so is an occurrence of a token marked `normalized` inside which such a prefix of an
 * unmarked spelling begins, since that spelling, completed, is cut out first, and a push then returns the longest
 * prefix final for the bytes before them, and the ids can lag by more than the held bytes: with `<|endoftext|>`
 * allowed, a word followed by `<` stays an open piece whose ids are held until the bytes after it show whether the `<`
 * begins the special token; while they end inside a UTF-8 sequence, its bytes are held and not classed until a later
 * push completes it (finish() refuses a sequence still incomplete), so that a push returns the longest prefix final for
 * the code points before it, even where an id of those bytes is final under every completion, as a byte's own id is
 * when no token of two or more bytes begins with it; inside a piece the continuations a stable id is held against are
 * all byte strings, where the pattern allows fewer; and a piece holding a byte that is no token, which the merge drops,
 * returns its ids once every run closes it, and none after it before then; and under a normalizer the code points from
 * the last that begins a boundary of NFC on are held unnormalized, since what follows can compose with them, and a push
 * returns the longest prefix final for the normalized text before them.
 *
 * The encoding has three layers, each exact at its level. The occurrence of a token cut out is committed once no proper
 * prefix of such a token's spelling begins at or before it in the bytes read after the tokens already cut out, and that
 * of a token marked `normalized` once no such prefix of an unmarked spelling begins inside it either, so the stretches
 * between the tokens are encode()'s. In a stretch the live runs of the pattern's split verifier M, Live_runs in
 * live_runs.hpp, are the restrictions of every continuation's segmentation, and a piece whose end every run keeps is
 * closed and its ids returned. Inside each run's open piece the ids returned are the ones every byte continuation of
 * the piece keeps, which by projection need only the continuations that a token can straddle the piece's end with, the
 * rest of every token that begins with a suffix of the piece: from the right, the first boundary of the open piece's
 * merge that the merge of the piece followed by each of them keeps is stable, and the ids before it are returned. A
 * boundary across which no token can begin inside the token before it is stable with no merge at all, which is tested
 * first. The ids returned are the common prefix over the runs of each run's closed pieces followed by its open piece's
 * stable ids. The construction is the zero-delay streamer of the report on the left ripple of byte-pair encoding, run
 * on M for the pre-tokenizer and on the merge inside each run's open piece, as docs/design.md describes it.
 */
namespace matisse::encode
{
/**
 * @brief The streaming encoder of an encoder's definition: the ids of a text pushed in parts, each returned as soon as
 *        no continuation of the text can change it.
 *
 * A stream reads one text at a time and is used by one thread at a time; any number of streams may read over one
 * encoder at once, each on its own thread, since the encoder is not changed by them and every stream keeps its runs,
 * its held bytes and its piece cache to itself, with no lock.
 */
class Stream_encoder
{
public:
    /**
     * @brief Starts a stream over an encoder, which the stream borrows: the encoder must outlive it and must not be
     *        moved while the stream reads it; the special tokens allowed and the added tokens are the encoder's.
     * @param encoder The encoder.
     */
    explicit Stream_encoder(const Encoder& encoder);

    /**
     * @brief A stream is not started over a temporary encoder, which would not outlive it.
     */
    explicit Stream_encoder(const Encoder&& encoder) = delete;

    /**
     * @brief Reads the next bytes of the text and returns the ids that have become final: every id returned since the
     *        last finish() is a prefix of encode() of the whole text, whatever the rest of it, and what is returned is
     *        the longest such prefix but for five exceptions: while the bytes read end in a proper prefix of the
     *        spelling of a token cut out that begins after the tokens already cut out, or in white space a token marked
     *        `lstrip` can take, it is the longest prefix final for the bytes before them, or before an occurrence of a
     *        token marked `normalized` inside which that prefix begins, when it is an unmarked spelling's; while they
     *        end inside a UTF-8 sequence, it is the longest prefix final for the code points before the sequence,
     *        though an id of its bytes may be final under every completion; inside a piece an id is held against every
     *        byte continuation of the piece, where the pattern allows fewer; a piece holding a byte that is no token
     *        returns its ids once it closes; and under a normalizer it is the longest prefix final for the normalized
     *        text before the last code point that begins a boundary of NFC.
     *
     * A push may end inside a UTF-8 sequence or inside the spelling of a token cut out that begins after the tokens
     * already cut out; those bytes are held until a later push completes or breaks them, or finish() ends the text.
     * @param bytes The next bytes of the text, well-formed UTF-8 once the sequence a push ends inside is completed.
     * @return The ids newly final, in order.
     * @throws std::invalid_argument If the bytes read are not well-formed UTF-8, as classes_of() refuses them, the byte
     *         offset counted from the first byte the stream had not classed; a stream that has refused is not pushed to
     *         or finished again, and a new Stream_encoder over the same encoder reads the next text.
     * @throws std::length_error If 2^32 bytes or more are merged at once, as Merger::merged() refuses them: the stream
     *         merges only a piece's bytes after the ids returned, when the piece closes and at the end of every push
     *         before then, the test of a boundary merging them followed by the rest of a token, so a piece whose ids
     *         are returned as it is read can reach 2^32 bytes without a refusal, where encode() refuses it.
     */
    [[nodiscard]] std::vector<load::Token_id_t> push(std::string_view bytes);

    /**
     * @brief Ends the text and returns the rest of its ids, so that everything returned since the last finish() is
     *        encode() of the bytes pushed since then; the stream then reads a new text.
     * @return The remaining ids.
     * @throws std::invalid_argument If the text ends inside a UTF-8 sequence or what the stream held is not well-formed
     *         UTF-8.
     * @throws std::length_error If 2^32 bytes or more are merged at once, a piece's bytes after the ids returned, as
     *         push() states.
     */
    [[nodiscard]] std::vector<load::Token_id_t> finish();

private:
    /**
     * @brief Reads bytes under a normalizer as far as it can: every occurrence of a token without the mark that no held
     *        spelling of one can still begin before is cut out with its id, the stretch before it normalized whole and
     *        read, and of the code points after the last such occurrence those before the last that begins a boundary
     *        of NFC, or before the bytes held, normalized and read.
     * @param text The bytes, the held ones first.
     * @param ended Whether the text ends after them, so that no spelling is held and no sequence can be completed.
     * @param ids The ids closed so far, appended to.
     * @return The number of bytes read, the rest held.
     * @throws std::invalid_argument If the bytes normalized are not well-formed UTF-8, as normalize::nfc() refuses
     *         them.
     */
    [[nodiscard]] std::size_t read_raw(std::string_view text, bool ended, std::vector<load::Token_id_t>& ids);

    /**
     * @brief Reads bytes as far as it can at the layer of the tokens cut out: every occurrence that no held spelling of
     *        a pass's token can still begin at or before, nor an unmarked one inside it when the token is marked
     *        `normalized`, is cut out with its id, and the bytes before it, or before the bytes held, are consumed.
     * @tparam Consume The type of what consumes a stretch.
     * @param text The bytes, the held ones first.
     * @param found The occurrences of the passes' tokens in the bytes.
     * @param passes The passes whose spellings are held.
     * @param ended Whether the text ends after them, so that no spelling is held and no sequence can be completed.
     * @param stripping Whether the held bytes begin with a token marked `rstrip` and the white space after it, read and
     *        set.
     * @param ids The ids closed so far, appended to.
     * @param consume What consumes the bytes of a stretch from a byte before a limit, given the byte, the stretch's
     *        end, the limit and whether the stretch ends there, and returns the number of bytes it took.
     * @return The number of bytes read, the rest held.
     */
    template <typename Consume>
    [[nodiscard]] std::size_t read_cuts(
            std::string_view text, std::span<const Cut_finder::Occurrence> found, Cut_finder::Passes passes, bool ended,
            bool& stripping, std::vector<load::Token_id_t>& ids, const Consume& consume);

    /**
     * @brief Normalizes bytes of a stretch before a limit whose NFC is final, all of them where the stretch ends and
     *        otherwise those before the last code point up to the one at the limit that begins a boundary, and reads
     *        them as normalized text.
     * @param bytes The bytes, between tokens without the mark.
     * @param limit The byte before which they may be normalized, where a proper prefix of a spelling or white space a
     *        token can take is held, or their size.
     * @param ended Whether the stretch ends at the limit.
     * @param ids The ids closed so far, appended to.
     * @return The number of bytes normalized, the rest held.
     * @throws std::invalid_argument If the bytes normalized are not well-formed UTF-8.
     */
    [[nodiscard]] std::size_t pass_on(
            std::string_view bytes, std::size_t limit, bool ended, std::vector<load::Token_id_t>& ids);

    /**
     * @brief Reads bytes as far as it can: every occurrence of a token cut out that no held spelling can still begin at
     *        or before, nor an unmarked one inside it when the token is marked `normalized`, is cut out with its id,
     *        and the code points before it, or before the bytes held, are fed to the live runs; under a normalizer the
     *        bytes are normalized text, read_raw() has cut the tokens without the mark out, and the tokens with it are
     *        cut out as one pass.
     * @param text The bytes, the held ones first.
     * @param ended Whether the text ends after them, so that no spelling is held and no sequence can be completed.
     * @param ids The ids closed so far, appended to.
     * @return The number of bytes read, the rest held.
     */
    [[nodiscard]] std::size_t read(std::string_view text, bool ended, std::vector<load::Token_id_t>& ids);

    /**
     * @brief Feeds the code points of bytes to the live runs and closes every piece that becomes stable, compacting the
     *        stretch after each code point.
     * @param bytes The bytes, between tokens cut out.
     * @param ended Whether no later byte can complete a sequence they end inside.
     * @param ids The ids closed so far, appended to.
     * @return The number of bytes fed, all but an incomplete sequence at their end when one can still be completed.
     * @throws std::invalid_argument If the bytes fed are not well-formed UTF-8.
     */
    [[nodiscard]] std::size_t feed(std::string_view bytes, bool ended, std::vector<load::Token_id_t>& ids);

    /**
     * @brief Erases the bytes of the stretch before the cursor in bulk once they are half of the stretch's bytes held
     *        and at least 64, run after each code point fed and after each push's emit(), where the cursor moves, so
     *        that between calls fewer bytes stand before the cursor than the larger of the bytes after it and 64.
     */
    void compact();

    /**
     * @brief Closes the piece that ends at a byte of the stretch: appends its ids past the cursor and moves the cursor
     *        to its end where the cursor stands before it.
     * @param end The byte after the piece, counted from the stretch's start.
     * @param ids The ids closed so far, appended to.
     */
    void close_piece(std::size_t end, std::vector<load::Token_id_t>& ids);

    /**
     * @brief Appends the ids of a piece past the cursor: none where the cursor stands at or after its end, the merge of
     *        its bytes from the cursor where the cursor stands inside it, and its ids as encode() gives them where the
     *        cursor stands at or before its start.
     *
     * Every continuation keeps the boundary the ids returned end at, so the merge of the bytes after it is the rest of
     * the piece's merge, with no whole-piece lookup, and the bytes before it are not merged again.
     * @param start The byte the piece begins at, counted from the stretch's start.
     * @param end The byte after the piece.
     * @param ids The ids, appended to.
     */
    void append_closed(std::size_t start, std::size_t end, std::vector<load::Token_id_t>& ids);

    /**
     * @brief Appends the ids of a piece as encode() gives them: looked up whole where the definition says so, else
     *        found in the cache or merged and stored.
     * @param piece The piece's bytes.
     * @param ids The ids, appended to.
     */
    void append_ids(std::string_view piece, std::vector<load::Token_id_t>& ids);

    /**
     * @brief Ends the stretch: closes the pieces of the run that accepts and starts the empty stretch.
     * @param ids The ids closed so far, appended to.
     */
    void flush(std::vector<load::Token_id_t>& ids);

    /**
     * @brief Appends the ids every live run's futures begin with past those already returned, the common prefix of each
     *        run's closed pieces followed by its open piece's stable ids, and moves the cursor past them.
     * @param ids The ids returned by the push, appended to.
     */
    void emit(std::vector<load::Token_id_t>& ids);

    /**
     * @brief Returns the ids a run's futures all begin with past those already returned: from the stretch's last
     *        closed piece, the ids of the pieces it closes, then the stable ids of its open piece, or all of them when
     *        the run stands in a dead end, a piece the cursor stands inside merged from the cursor, and none from a
     *        piece whose merge drops a byte on, whose ids spell fewer bytes than it holds, until it is closed.
     * @param marking The run's marking.
     * @return The ids.
     */
    [[nodiscard]] std::vector<load::Token_id_t> run_ids(const Live_runs::Marking& marking);

    /**
     * @brief The encoder, whose definition, merger and tables the stream reads.
     */
    const Encoder& encoder_;

    /**
     * @brief The live runs of the pattern's split verifier over the stretch read.
     */
    Live_runs runs_;

    /**
     * @brief The merged pieces, kept across the stream's texts.
     */
    Piece_cache cache_;

    /**
     * @brief The bytes read and not yet classed: a proper prefix of the spelling of a token cut out, with an occurrence
     *        of a token marked `normalized` inside which that prefix begins when it is an unmarked spelling's, white
     *        space a token marked `lstrip` can take, a token marked `rstrip` with the white space after it, or a UTF-8
     *        sequence not yet complete; under a normalizer bytes of the normalized text, of the tokens with the mark.
     */
    std::string held_;

    /**
     * @brief The stretch's bytes from the first one not yet erased: those before the cursor, erased together once they
     *        are half of the bytes held and at least 64, then those the ids returned do not yet spell.
     */
    std::string stretch_;

    /**
     * @brief The number of bytes erased from the front of the stretch's bytes, so that a byte's index among those held
     *        is its offset from the stretch's start less this.
     */
    std::size_t erased_bytes_;

    /**
     * @brief Where the stretch's last closed piece ends, counted from the stretch's start, where every live run's
     *        pieces after the closed ones begin.
     */
    std::size_t closed_end_;

    /**
     * @brief The cursor: where the ids returned since the stretch began end, counted from the stretch's start.
     *
     * Every offset the stream keeps is ordered by it: the bytes erased and the stretch's last closed piece end at or
     * before it, and it ends at or before the stretch's end. The ids returned spell the bytes before it and are a
     * prefix of encode() of every continuation, so every continuation keeps the boundary at it and nothing before it is
     * read again: the bytes before it are erased in bulk, a run's piece ends are read back only to the last one at or
     * before it, and a piece it stands inside, closed or open, is merged only from it.
     */
    std::size_t covered_;

    /**
     * @brief The bytes read under a normalizer and not yet normalized: the code points from the last that begins a
     *        boundary of NFC on, a proper prefix of the spelling of a token without the mark, white space such a token
     *        marked `lstrip` can take, such a token marked `rstrip` with the white space after it, or a UTF-8 sequence
     *        not yet complete.
     */
    std::string raw_;

    /**
     * @brief Whether the held bytes begin with the spelling of a token cut out whose id is returned and which takes the
     *        white space after it, held with it, which the bytes still to come can go on with or cut short.
     */
    bool stripping_;

    /**
     * @brief Whether the raw bytes held begin with such a token without the mark, under a normalizer.
     */
    bool raw_stripping_;
};

} // namespace matisse::encode

#endif // MATISSE_LIBS_ENCODE_INCLUDE_MATISSE_ENCODE_STREAM_ENCODER_HPP
