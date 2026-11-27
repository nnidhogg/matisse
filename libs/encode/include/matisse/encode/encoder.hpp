#ifndef MATISSE_LIBS_ENCODE_INCLUDE_MATISSE_ENCODE_ENCODER_HPP
#define MATISSE_LIBS_ENCODE_INCLUDE_MATISSE_ENCODE_ENCODER_HPP

#include <cstddef>
#include <optional>
#include <span>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#include "matisse/encode/cut_finder.hpp"
#include "matisse/encode/merger.hpp"
#include "matisse/encode/piece_cache.hpp"
#include "matisse/encode/verifier_table.hpp"
#include "matisse/encode/window_index.hpp"
#include "matisse/load/definition.hpp"
#include "matisse/pretok/classes.hpp"
#include "matisse/pretok/segmenter.hpp"
#include "matisse/validate/report.hpp"

/**
 * @file
 * @brief The encoder, Encoder with encode() and decode(): the token ids of a text under a definition, and the bytes of
 *        a run of ids; the parallel encoding, chunk_boundaries() and encode_parallel(), which cuts the text only where
 *        the inventory's window table certifies a cut; and the ids a changed text keeps, kept_prefix(), which
 *        Kept_prefix holds.
 *
 * encode() splits the text at every allowed special token and every added token, which Cut_finder, in cut_finder.hpp,
 * finds in Hugging Face's two passes, under a definition's normalizer the second in the stretches the first leaves
 * normalized, by normalize::nfc() for each NFC step, segments each stretch between them as a complete input, and merges
 * every piece alone by the definition's merge rule, the pair rule or tiktoken's rank merge, a piece that is a token
 * taking its id whole where the definition's whole-piece lookup says so; Merger, in merger.hpp, holds the lookup and
 * the merge, and a Piece_cache, in piece_cache.hpp, keeps the merged pieces of one call or of one caller's calls.
 * chunk_boundaries() walks forward from each equal byte target to the first cut, an anchor of the window table, which
 * Window_index, in window_index.hpp, finds, or an edge of a token cut out, and encode_parallel() gives each chunk to a
 * worker that segments it with the table's right context and keeps the pieces ending at its cut. kept_prefix() walks
 * back from a change to a cut before its hold that the window table certifies, which Window_index::last_anchor() finds,
 * or to the end of a token cut out that no completion of the bytes before the change can move. The encoder claims two
 * things. For every text the definition accepts, encode_parallel() returns the ids encode() returns, at every chunk
 * count, which is the splice theorem of the report on pre-tokenizer certification with the proposition that a certified
 * cut is a pre-token boundary and the decided right context. And every text that agrees with a text before a byte
 * encodes as the ids kept_prefix() keeps of it followed by encode() of its bytes from the cut on, which is the kept
 * prefix theorem of docs/design.md, on the same proposition and the report's lemma that a shared boundary fixes the
 * pieces before it. The encoder also builds what the streaming encoder of stream_encoder.hpp reads, once for every
 * stream over it: the class table of the pattern's alphabet, the pattern's split verifier as a Verifier_table, in
 * verifier_table.hpp, the tokens cut out, the ordinary tokens in the order of their spellings and the tokens the merge
 * does not form, which its accessors give.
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
 * @brief The encoder of a definition under its pattern: the ids of a text, with the special tokens it allows and the
 *        added tokens cut out.
 *
 * No call changes an encoder, so one encoder serves any number of threads at once with no lock, each thread holding its
 * own piece caches and streams. An encoder is copied and moved, but not assigned to, since nothing changes it after
 * construction.
 */
class Encoder
{
public:
    /**
     * @brief Builds the encoder of a definition under the pattern a report was decided of, which the report holds,
     *        keeping the inventory's window table and the special tokens allowed.
     * @param definition The definition.
     * @param report The report validate() decided of the pattern.
     * @param inventory The inventory whose window table and right context the encoder keeps.
     * @param allowed The spellings of the special tokens cut out of a text; every other special token is ordinary text,
     *        and every added token is cut out whatever is allowed. Two special tokens may share an id, as
     *        o200k_harmony's `<|endofprompt|>` and `<|reserved_200018|>` do in tiktoken's table: each spelling allowed
     *        encodes to the id, and decode() spells it as the first listed.
     * @throws std::invalid_argument If two of the definition's special tokens share a spelling or one is spelled by
     *         bytes that are not UTF-8, allowed or not, an allowed spelling is not one of the definition's special
     *         tokens, is empty or is a special token whose id is that of an ordinary token spelled otherwise, an added
     *         token is empty, is spelled by bytes that are not UTF-8, shares its spelling with another special or added
     *         token or has the id of an ordinary token spelled otherwise, or the definition cannot be merged, as Merger
     *         refuses it; the message names the spellings, the token's ids, the byte or the merge.
     */
    Encoder(load::Definition definition, const validate::Report& report, validate::Inventory inventory,
            std::span<const std::string> allowed);

    /**
     * @brief Copies an encoder: the copy encodes as the original does and is an encoder of its own, so it refuses a
     *        piece cache made for the original.
     * @param other The encoder to copy.
     */
    Encoder(const Encoder& other) = default;

    /**
     * @brief Takes another encoder over, which no piece cache or stream may be reading then.
     * @param other The encoder to move from.
     */
    Encoder(Encoder&& other) = default;

    /**
     * @brief An encoder is not assigned to: it never changes after construction, and a piece cache or a stream knows
     *        the encoder it borrows by its address alone.
     */
    Encoder& operator=(const Encoder& other) = delete;

    /**
     * @brief An encoder is not assigned to, as for the copy assignment.
     */
    Encoder& operator=(Encoder&& other) = delete;

    /**
     * @brief Returns the ids of a text, as the definition's tokenizer encodes it with the allowed special tokens.
     *
     * The text is cut at every occurrence of an allowed special token and of an added token, the earliest first and the
     * longest among those that begin at one byte, each emitting its id, the tokens a definition marks `normalized` cut
     * out of the stretches the others leave, as Hugging Face cuts its added tokens, and one marked `lstrip` or `rstrip`
     * with the white space before or after it; each stretch between them is segmented by the pattern as a complete
     * input. Under a normalizer each stretch the tokens without the mark leave is normalized first, apart, so that a
     * token and a mark after it never compose, and the tokens with the mark are matched by their spellings normalized,
     * as Hugging Face normalizes a token's content when it is added, so decode() of the ids is the text normalized but
     * for such a token, which it spells as the definition gives it, as Hugging Face decodes it. A piece that is a token
     * is that one token where the definition's whole-piece lookup says so, and every other piece is merged alone by the
     * definition's merge rule. On the vendors' rank files and GPT-2's encoder.json and vocab.bpe, whose special tokens
     * are unmarked, that is tiktoken's encode() with these special tokens allowed and none disallowed, where no allowed
     * spelling begins another, as on the pinned vendor definitions, and encoder.py's encode() when none is allowed.
     * @param text The text, well-formed UTF-8.
     * @return The ids.
     * @throws std::invalid_argument If the text is not well-formed UTF-8, as the Segmenter refuses it, or under a
     *         normalizer as normalize::nfc() refuses it, the byte offset counted from the start of the stretch that
     *         holds the ill-formed sequence.
     * @throws std::length_error If a piece is 2^32 bytes or longer, as Merger::merged() refuses it.
     */
    [[nodiscard]] std::vector<load::Token_id_t> encode(std::string_view text) const;

    /**
     * @brief Returns the ids of a text as encode() does, the merged pieces kept in a cache the caller owns across its
     *        calls.
     *
     * The cache holds the ids of a piece as this encoder's definition merges them, so it is made for this encoder and a
     * cache made for another is refused; the encoder is not changed by a call and the cache is the only state a call
     * shares with its caller, so it serves one thread at a time with no lock, each thread of a pool holding its own.
     * @param text The text, well-formed UTF-8.
     * @param cache The cache, made for this encoder.
     * @return The ids.
     * @throws std::invalid_argument If the cache was made for another encoder, or the text is not well-formed UTF-8, as
     *         encode() refuses it.
     * @throws std::length_error If a piece is 2^32 bytes or longer, as encode() refuses it.
     */
    [[nodiscard]] std::vector<load::Token_id_t> encode(std::string_view text, Piece_cache& cache) const;

    /**
     * @brief Returns a text as the encoder reads it: under the definition's normalizer each stretch the tokens without
     *        the mark `normalized` leave normalized, every occurrence of such a token as it stands, and under the
     *        identity the text itself.
     *
     * Hugging Face normalizes each stretch its first pass of added tokens leaves, apart, and cuts the tokens marked
     * `normalized` out of the normalized stretches (tokenizer/added_vocabulary.rs, extract_and_normalize()); the
     * parallel encoding normalizes a text once, on the calling thread, and chunk_boundaries() counts its offsets in
     * this text.
     * @param text The text, well-formed UTF-8.
     * @return The text as read.
     * @throws std::invalid_argument If a stretch the normalizer reads is not well-formed UTF-8, as normalize::nfc()
     *         refuses it.
     */
    [[nodiscard]] std::string normalized(std::string_view text) const;

    /**
     * @brief Returns where encode_parallel() cuts a text into chunks: each interior boundary the first cut at or after
     *        the later of its equal-division target and one past the previous boundary.
     *
     * A cut is an anchor of the inventory's window table, the origin of an occurrence of a certified window inside one
     * stretch between tokens cut out, at least the width less one code points after the previous boundary, so that the
     * occurrence begins in the chunk the cut ends, and as far after the stretch's start; or it is where a token cut out
     * begins or ends, a cut of its own. Every cut is a pre-token boundary of the text, at a code point and outside
     * every token cut out. The spacing leaves out an anchor that stands closer to the previous boundary, and a target
     * with no cut after it ends the walk, the last chunk then running to the text's end. Under a normalizer the text is
     * read as normalized() gives it, and the offsets are offsets of that text, which the window table certifies cuts
     * of, as it certifies cuts of a text under the identity.
     * @param text The text, well-formed UTF-8.
     * @param chunks The number of chunks aimed for; fewer result when cuts are scarce, and zero behaves as one, the
     *        whole text as a single chunk.
     * @return Offsets from 0 to the size of the text as read inclusive; adjacent pairs delimit the chunks.
     * @throws std::invalid_argument If the text the walk classes is not well-formed UTF-8, as classes_of() refuses it,
     *         or the normalizer refuses it.
     */
    [[nodiscard]] std::vector<std::size_t> chunk_boundaries(std::string_view text, std::size_t chunks) const;

    /**
     * @brief Returns the ids of a text encoded as concurrent chunks cut by chunk_boundaries(), which are the ids
     *        encode() returns.
     *
     * Each chunk is encoded on its own thread, the last on the calling thread, with a piece cache of its own: its
     * stretches are segmented as encode() segments them, but the last one with the right context of the inventory's
     * window table, that many further code points of the text, read as a complete input there unless a token cut out or
     * the text's end comes first, and only the pieces ending at or before the chunk's end are kept. The ids of the
     * chunks, concatenated, are the result. Under a normalizer the text is normalized once, on the calling thread,
     * before the chunks are cut, so that the normalization's share of the time is not divided among them. An exception
     * a worker throws is kept and rethrown on the calling thread once every worker has joined, the first one when
     * several throw.
     * @param text The text, well-formed UTF-8.
     * @param chunks As for chunk_boundaries().
     * @return The ids.
     * @throws std::invalid_argument If the text is not well-formed UTF-8, as encode() refuses it, the byte offset
     *         counted from the start of what the walk or the worker classes.
     * @throws std::length_error If a piece is 2^32 bytes or longer, as encode() refuses it.
     */
    [[nodiscard]] std::vector<load::Token_id_t> encode_parallel(std::string_view text, std::size_t chunks) const;

    /**
     * @brief Returns the bytes a run of ids spells: each ordinary token's bytes and each special or added token's
     *        spelling.
     *
     * An id below the ordinary ids that is a hole, which no ordinary token holds, is read as the special or added token
     * at it. The bytes are raw, not checked to be UTF-8: a token can begin or end inside a code point's sequence, so a
     * run of ids other than those of a whole text, a prefix of them among others, can spell bytes that are not
     * well-formed UTF-8. A special token's id is spelled as the first special token of the definition with that id, and
     * an added token's as its spelling, so decode() of the ids encode() returns is the text, except that where two
     * special tokens share an id the second's spelling decodes as the first's.
     * @param ids The ids.
     * @return The bytes.
     * @throws std::out_of_range If an id is neither an ordinary, a special nor an added token of the definition; the
     *         message names the id and its index.
     */
    [[nodiscard]] std::string decode(std::span<const load::Token_id_t> ids) const;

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
     * context the report on pre-tokenizer certification defines, under the hypotheses the refusals below give, among
     * them that of two tokens cut out that share an id neither spelling ends the other, as neither of o200k_harmony's
     * does, so that the text tells which an id stands for, and the one that every token cut out is matched by its bytes
     * alone, which read_tokenizer_json() gives by refusing a token marked `single_word`. It needs no right context: the
     * window's own last code point is the one after the cut. The kept ids are at most the ids a Stream_encoder returns
     * after reading the text up to the change, which but for the stream's exceptions are the most any rule can keep of
     * every such text, and fall short of them by the ids between the cut and the change, on text usually those of the
     * piece the change lies in and of the piece whose window certifies the cut, more after a long run of letters, or of
     * white space alone, in which no window certifies a cut. The call reads the spellings of the tokens cut out over
     * the last bytes before the change, the ids back from the text's end to the cut, and on to the last token cut out
     * before it where the encoder cuts any out, and the bytes back from the change to the cut, a block at a time, and
     * it segments and merges nothing.
     * @param text The text, well-formed UTF-8.
     * @param ids The ids encode() returns of the text; they are not checked against it, which would cost the encoding
     *        the call saves.
     * @param changed The first byte at which a new text may differ from the text, at most its size, which is an
     *        append; a byte inside a code point is read as the start of the code point, which a new text may complete
     *        otherwise.
     * @return The ids kept and the byte they spell up to.
     * @throws std::invalid_argument If the definition has a normalizer, a token cut out is marked `lstrip` or `rstrip`,
     *         or a byte that well-formed UTF-8 holds is no token, under each of which the ids do not spell the text, or
     *         two tokens cut out share an id and the one's spelling ends the other's, so that the text does not tell
     *         which the id stands for, the message naming which; if an id the call reads is neither an ordinary token
     *         nor a token cut out whose spelling the text holds there, the message naming the id; or if the bytes the
     *         call classes are not well-formed UTF-8, as classes_of() refuses them.
     */
    [[nodiscard]] Kept_prefix kept_prefix(
            std::string_view text, std::span<const load::Token_id_t> ids, std::size_t changed) const;

    /**
     * @brief Returns the definition, whose spellings and whole-piece lookup a stream reads.
     * @return The definition.
     */
    [[nodiscard]] const load::Definition& definition() const noexcept;

    /**
     * @brief Returns the definition's whole-piece lookup and merge, which a stream merges its pieces by.
     *
     * It serves the streaming encoder and is not part of matisse's stable surface.
     * @return The merger.
     */
    [[nodiscard]] const Merger& merger() const noexcept;

    /**
     * @brief Returns the special tokens allowed, cut out of a text, in the order their spellings were allowed.
     * @return The allowed special tokens.
     */
    [[nodiscard]] std::span<const load::Special_token> allowed() const noexcept;

    /**
     * @brief Returns the tokens cut out of a text, the allowed special tokens and the added ones, in their two passes,
     *        which a stream cuts by.
     *
     * It serves the streaming encoder and is not part of matisse's stable surface.
     * @return The tokens' finder.
     */
    [[nodiscard]] const Cut_finder& cuts() const noexcept;

    /**
     * @brief Returns the class table of the pattern's alphabet, which a stream classes its code points by.
     *
     * It serves the streaming encoder and is not part of matisse's stable surface.
     * @return The class table.
     */
    [[nodiscard]] const pretok::Class_table& class_table() const noexcept;

    /**
     * @brief Returns the pattern's split verifier M in a flat table, which a stream steps its live runs by.
     *
     * It serves the streaming encoder and is not part of matisse's stable surface.
     * @return The verifier's table.
     */
    [[nodiscard]] const Verifier_table& verifier() const noexcept;

    /**
     * @brief Returns the ids of the ordinary tokens in the order of their spellings, bytewise ascending, which a stream
     *        finds the tokens that begin with a string in.
     *
     * It serves the streaming encoder and is not part of matisse's stable surface.
     * @return The ids.
     */
    [[nodiscard]] std::span<const load::Token_id_t> spellings_sorted() const noexcept;

    /**
     * @brief Returns the ids of the ordinary tokens of two or more bytes that the merge does not form from their own
     *        bytes, which only the whole-piece lookup gives, in the order of their spellings; none when the definition
     *        does not look pieces up whole.
     *
     * It serves the streaming encoder and is not part of matisse's stable surface.
     * @return The ids.
     */
    [[nodiscard]] std::span<const load::Token_id_t> unformed_sorted() const noexcept;

private:
    /**
     * @brief A text as a normalizing encoder reads it, with the occurrences of the tokens cut out of it.
     */
    struct Read_text
    {
        /**
         * @brief The text: the stretches the first pass leaves normalized and its occurrences as they stand.
         */
        std::string text{};

        /**
         * @brief The occurrences of the tokens cut out, of both passes, as offsets of the text.
         */
        std::vector<Cut_finder::Occurrence> found{};
    };

    /**
     * @brief Returns the special tokens of a definition that are allowed, in the order the spellings are given.
     * @param definition The definition.
     * @param allowed The spellings allowed.
     * @return The allowed special tokens.
     * @throws std::invalid_argument If two of the special tokens share a spelling, allowed or not, which encode() would
     *         cut out as the first of them, the message naming the spelling and both ids, if one is spelled by bytes
     *         that are not UTF-8, allowed or not, which no vendor's special token is and which a stream would hold back
     *         from inside a code point's sequence, the message naming the spelling, or if an allowed spelling is not
     *         one of the special tokens, the message naming it, is empty, the message naming the special token's id, or
     *         is a special token whose id is that of an ordinary token spelled otherwise, which decode() would read as
     *         that token, the message naming the spelling and the id; a token's own entry, as GPT-2's tokenizer.json
     *         holds `<|endoftext|>`, decodes alike either way.
     */
    [[nodiscard]] static std::vector<load::Special_token> allowed_of(
            const load::Definition& definition, std::span<const std::string> allowed);

    /**
     * @brief Returns the tokens cut out of a text: the allowed special tokens, then the definition's added tokens, each
     *        marked `normalized` spelled as the normalizer normalizes it, as Hugging Face matches it.
     * @param definition The definition.
     * @param allowed The allowed special tokens.
     * @return The tokens.
     * @throws std::invalid_argument If an added token is empty, the message naming its id, is spelled by bytes that are
     *         not UTF-8, the message naming the spelling, shares its spelling with a special token or another added
     *         token, the message naming the spelling and both ids, or has the id of an ordinary token spelled
     *         otherwise, which decode() would read as that token, the message naming the spelling and the id, or two
     *         tokens marked `normalized` share a spelling once normalized, the message naming both.
     */
    [[nodiscard]] static std::vector<load::Special_token> cut_tokens_of(
            const load::Definition& definition, std::span<const load::Special_token> allowed);

    /**
     * @brief Returns the ids of a definition's ordinary tokens in the order of their spellings, bytewise ascending.
     * @param spellings The bytes of every ordinary token, by id.
     * @return The ids.
     */
    [[nodiscard]] static std::vector<load::Token_id_t> sorted_of(std::span<const std::string> spellings);

    /**
     * @brief Returns the ids of the ordinary tokens of two or more bytes that a merger does not form from their own
     *        bytes, in the order of their spellings, when the definition looks pieces up whole.
     * @param definition The definition.
     * @param merger The definition's merger.
     * @param sorted The ids of the ordinary tokens in the order of their spellings.
     * @return The ids, none when the definition does not look pieces up whole.
     */
    [[nodiscard]] static std::vector<load::Token_id_t> unformed_of(
            const load::Definition& definition, const Merger& merger, std::span<const load::Token_id_t> sorted);

    /**
     * @brief Returns the ids of a chunk of a text, its stretches segmented as complete inputs but the last one with the
     *        right context, only its pieces ending at or before the chunk's end kept.
     * @param text The text.
     * @param found The occurrences of the tokens cut out of the text, as Cut_finder finds them.
     * @param begin The chunk's first byte, the text's start or a cut.
     * @param end The byte after the chunk, a cut or the text's end.
     * @param cache The cache of merged pieces the chunk's pieces are looked up in and stored to.
     * @return The ids.
     * @throws std::invalid_argument If what the chunk segments is not well-formed UTF-8, as the Segmenter refuses it.
     * @throws std::length_error If a piece is 2^32 bytes or longer, as Merger::merged() refuses it.
     */
    [[nodiscard]] std::vector<load::Token_id_t> encode_chunk(
            std::string_view text, std::span<const Cut_finder::Occurrence> found, std::size_t begin, std::size_t end,
            Piece_cache& cache) const;

    /**
     * @brief Returns a text as a normalizing encoder reads it: the first pass's occurrences in the text, each stretch
     *        they leave normalized, and the second pass's occurrences in the normalized stretches.
     * @param text The text.
     * @return The text as read and the occurrences.
     * @throws std::invalid_argument If a stretch is not well-formed UTF-8, as normalize::nfc() refuses it.
     */
    [[nodiscard]] Read_text read_normalized(std::string_view text) const;

    /**
     * @brief Returns the boundaries chunk_boundaries() returns, the occurrences of the tokens cut out found.
     * @param text The text.
     * @param found The occurrences of the tokens cut out of the text, as Cut_finder finds them.
     * @param chunks The number of chunks aimed for.
     * @return The boundaries.
     * @throws std::invalid_argument If the text the walk classes is not well-formed UTF-8, as classes_of() refuses it.
     */
    [[nodiscard]] std::vector<std::size_t> boundaries_of(
            std::string_view text, std::span<const Cut_finder::Occurrence> found, std::size_t chunks) const;

    /**
     * @brief Returns the first cut of a text at or after a byte: an anchor spaced from the previous boundary and from
     *        its stretch's start, or an edge of a token cut out.
     * @param text The text.
     * @param found The occurrences of the tokens cut out of the text, as Cut_finder finds them.
     * @param previous The previous boundary.
     * @param floor The byte, after the previous boundary.
     * @return The cut, std::nullopt when none stands at or after the byte before the text's end.
     * @throws std::invalid_argument If the text the walk classes is not well-formed UTF-8, as classes_of() refuses it.
     */
    [[nodiscard]] std::optional<std::size_t> next_cut(
            std::string_view text, std::span<const Cut_finder::Occurrence> found, std::size_t previous,
            std::size_t floor) const;

    /**
     * @brief Returns the ids encode_parallel() returns of a text read, the occurrences of the tokens cut out found.
     * @param text The text as read.
     * @param found The occurrences of the tokens cut out of it.
     * @param chunks The number of chunks aimed for.
     * @return The ids.
     * @throws std::invalid_argument If what a worker classes is not well-formed UTF-8.
     * @throws std::length_error If a piece is 2^32 bytes or longer, as Merger::merged() refuses it.
     */
    [[nodiscard]] std::vector<load::Token_id_t> encode_chunks(
            std::string_view text, std::span<const Cut_finder::Occurrence> found, std::size_t chunks) const;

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
     * @brief The definition, whose spellings and special tokens decode() reads.
     */
    load::Definition definition_;

    /**
     * @brief The definition's whole-piece lookup and merge.
     */
    Merger merger_;

    /**
     * @brief The pattern's segmenter.
     */
    pretok::Segmenter segmenter_;

    /**
     * @brief The special tokens allowed.
     */
    std::vector<load::Special_token> allowed_;

    /**
     * @brief The tokens cut out of a text, the allowed special tokens and the added ones.
     */
    Cut_finder cuts_;

    /**
     * @brief The inventory's certified windows by their class strings, which the parallel encoding cuts by.
     */
    Window_index windows_;

    /**
     * @brief The right context of the inventory, the code points a worker reads past its chunk's end.
     */
    std::size_t right_context_;

    /**
     * @brief The class table of the pattern's alphabet, which the window index classes a stretch by and a stream its
     *        code points.
     */
    pretok::Class_table class_table_;

    /**
     * @brief The pattern's split verifier in a flat table.
     */
    Verifier_table verifier_;

    /**
     * @brief The ids of the ordinary tokens in the order of their spellings.
     */
    std::vector<load::Token_id_t> spellings_sorted_;

    /**
     * @brief The ids of the ordinary tokens the merge does not form, in the order of their spellings.
     */
    std::vector<load::Token_id_t> unformed_sorted_;
};

} // namespace matisse::encode

#endif // MATISSE_LIBS_ENCODE_INCLUDE_MATISSE_ENCODE_ENCODER_HPP
