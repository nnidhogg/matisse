#ifndef MATISSE_LIBS_LOAD_INCLUDE_MATISSE_LOAD_DEFINITION_HPP
#define MATISSE_LIBS_LOAD_INCLUDE_MATISSE_LOAD_DEFINITION_HPP

#include <cstdint>
#include <filesystem>
#include <span>
#include <string>
#include <string_view>
#include <vector>

#include <munch/verifier/merge_tower.hpp>

/**
 * @file
 * @brief The loaders, read_gpt2(), read_tiktoken() and read_tokenizer_json(), each reading a real tokenizer's files
 *        into one Definition: its merge rule and whether it looks a whole piece up, the bytes of every ordinary token
 *        by id, the merge table in rank order, the special tokens, the added tokens and the normalizer; and
 *        tokenizer_json_spelling(), which names the pattern a tokenizer.json is read under.
 *
 * A definition is held in raw bytes throughout, with GPT-2's byte-to-character map undone by the loader. Content a
 * loader cannot take exactly is refused with std::invalid_argument naming the item and where it is, ids that are not
 * dense from zero, an empty token and a spelling a file lists twice among them, a tokenizer.json's holes, the ids no
 * ordinary token holds, its empty key's among them, kept as empty spellings, and a file that cannot be read throws
 * std::runtime_error. A tiktoken rank file names neither its pattern nor its special tokens, so the caller gives the
 * vendor's special tokens, which the tokenizer library of the pattern supplies; the pattern itself is the tokenizer
 * library's description, which the stages take beside the definition. A tokenizer.json names both, and its reader takes
 * the published spelling of the pattern, which the tokenizer library also gives, and recognizes the file's
 * pre-tokenizer by it.
 */
namespace matisse::load
{
/**
 * @brief A token id, what a model reads; 32 bits, which every vocabulary in scope fits.
 */
using Token_id_t = std::uint32_t;

/**
 * @brief How the bytes of a piece are merged into tokens.
 */
enum class Merge_rule : std::uint8_t
{
    /**
     * @brief The merge table's pairs, one join at a time: the adjacent pair of least rank, at its leftmost occurrence,
     *        as Hugging Face's BPE model merges.
     *
     * encoder.py's loop joins every occurrence of the least pair in one pass instead. The two give the same tokens on
     * every piece of a table in which no part of a pair is formed by a pair of a later rank, each pass then being a run
     * of single joins, and can differ on a table that is not: under (ab, a) then (a, b) the pass gives ab ab on abab
     * and the single joins aba b. read_gpt2() refuses such a table, so on every file it reads the rule is encoder.py's.
     */
    pairs,

    /**
     * @brief tiktoken's rank merge, which joins the adjacent pair whose concatenation has the least rank first and so
     *        needs the ranks only.
     */
    ranks
};

/**
 * @brief A step of a tokenizer.json's normalizer, which an encoding applies to each stretch the tokens without the mark
 *        `normalized` leave, before the tokens with it are cut out.
 */
enum class Normalization : std::uint8_t
{
    /**
     * @brief Unicode's canonical composition at Unicode 9.0.0, as Hugging Face's NFC normalizer composes a text,
     *        normalize::nfc().
     */
    nfc
};

/**
 * @brief A special token or an added token: the text that stands for it and its id.
 */
struct Special_token
{
    /**
     * @brief The text the token stands for, UTF-8 as every vendor's special token is, which the Encoder requires.
     */
    std::string spelling{};

    /**
     * @brief The token's id.
     */
    Token_id_t id{};

    /**
     * @brief Whether the token is cut out of a text after the special tokens without the mark, in the stretches they
     *        leave, as Hugging Face matches an added token marked `normalized`; false for every special token of a rank
     *        file, which are all cut out in one pass.
     */
    bool normalized{};

    /**
     * @brief Whether an occurrence cut out takes the white space before it, back to the end of the previous one of its
     *        pass or the start of its stretch, as Hugging Face extends an added token marked `lstrip`; false for every
     *        special token of a rank file.
     */
    bool lstrip{};

    /**
     * @brief Whether an occurrence cut out takes the white space after it, to the end of its stretch, as Hugging Face
     *        extends an added token marked `rstrip`; false for every special token of a rank file.
     */
    bool rstrip{};
};

/**
 * @brief A real tokenizer's definition, held in raw bytes.
 */
struct Definition
{
    /**
     * @brief How the bytes of a piece are merged.
     */
    Merge_rule merge_rule{};

    /**
     * @brief Whether a piece that is itself an ordinary token is that one token, looked up before any merge.
     *
     * tiktoken looks every piece up and Hugging Face's BPE model does when its `ignore_merges` is true; encoder.py
     * never does. A piece spelling a token that the merge rule would not form from the piece's bytes alone is one id
     * with the lookup and several without it.
     */
    bool whole_piece_lookup{};

    /**
     * @brief The bytes of every ordinary token, by id, dense from zero but for holes, the empty string: an id of a
     *        tokenizer.json's vocabulary that no ordinary token holds, an added token's whose entry no piece spells,
     *        one no entry holds or the empty key's, which no table built from the spellings holds and no piece reaches.
     */
    std::vector<std::string> spellings{};

    /**
     * @brief The merge table in rank order under Merge_rule::pairs, empty under Merge_rule::ranks.
     */
    std::vector<munch::verifier::Merge> merges{};

    /**
     * @brief The special tokens, each with its id.
     */
    std::vector<Special_token> specials{};

    /**
     * @brief The added tokens that are not special, each with its id, by id ascending, which every encoding cuts out of
     *        a text whatever special tokens it allows, as Hugging Face cuts every added token; none for a rank file and
     *        GPT-2's files.
     */
    std::vector<Special_token> added{};

    /**
     * @brief The normalizer's steps in order, each applied to each stretch the tokens without the mark `normalized`
     *        leave, as Hugging Face's normalizer runs on each stretch its first pass of added tokens leaves; none for
     *        the identity, a rank file's and GPT-2's files.
     */
    std::vector<Normalization> normalizer{};
};

/**
 * @brief Reads GPT-2's encoder.json and vocab.bpe as openai/gpt-2's src/encoder.py reads them.
 *
 * encoder.json is read as the one flat object it is, each token's spelling under GPT-2's byte-to-character map, with
 * JSON's escapes, and its id a JSON number that Python's json reads as a non-negative integer, `-?(0|[1-9][0-9]*)` with
 * no fraction and no exponent, so that `-0` is zero as Python reads it; vocab.bpe, UTF-8 throughout as encoder.py's
 * text-mode read requires, as a version line and then one merge per line, its two parts separated by the white space
 * Python's str.split() splits at, the ASCII white space, U+001C to U+001F and the rest of Unicode's White_Space, the
 * text after the last newline dropped as encoder.py drops it. The byte map is undone, so "Ġthe" is read as " the". The
 * definition has the pair rule, no whole-piece lookup, and no special tokens, since encoder.py reads `<|endoftext|>` as
 * text. Every byte that well-formed UTF-8 holds must be a token, since encoder.py looks up a byte no merge joins, and
 * the merge table is checked once: no pair is listed twice, and no part of a merge is formed by a merge of a later
 * rank, so that the pair rule is encoder.py's loop on it.
 * @param encoder The path of encoder.json.
 * @param vocab The path of vocab.bpe.
 * @return The definition.
 * @throws std::runtime_error If a file cannot be read.
 * @throws std::invalid_argument If encoder.json is not a flat object of spellings and ids, a spelling is empty, is not
 *         UTF-8 or holds a character the byte map does not carry, the ids are not dense from zero, two tokens have one
 *         spelling, a byte is no token, vocab.bpe is not UTF-8 throughout, a merge line is not two parts of such
 *         characters, a pair is listed twice, or a part of a merge is formed by a merge of a later rank; the message
 *         names the file and the byte offset, the token, both ids or the line, or the merge, its rank and its line.
 */
[[nodiscard]] Definition read_gpt2(const std::filesystem::path& encoder, const std::filesystem::path& vocab);

/**
 * @brief Reads a tiktoken rank file, one base64 token and its rank per line, as tiktoken's load_tiktoken_bpe() reads
 *        it, with the special tokens the caller gives.
 *
 * The rank of a token is its id, and empty lines are skipped, as tiktoken skips them, where a line of white space alone
 * is refused, as tiktoken refuses it. The file names neither its pattern nor its special tokens, so the special tokens
 * are the vendor's for the encoding, which the tokenizer library supplies, quoted from tiktoken's openai_public.py. The
 * definition has the rank rule with the whole-piece lookup, which tiktoken makes of every piece before it merges, and
 * no merge table.
 * @param path The path of the rank file.
 * @param specials The vendor's special tokens, by id ascending.
 * @return The definition.
 * @throws std::runtime_error If the file cannot be read.
 * @throws std::invalid_argument If a line is not a base64 token and a decimal rank written as digits alone, the ranks
 *         are not dense from zero, or two tokens have one spelling; the message names the file and the line or the
 *         ranks.
 */
[[nodiscard]] Definition read_tiktoken(const std::filesystem::path& path, std::span<const Special_token> specials);

/**
 * @brief Reads a Hugging Face tokenizer.json with a BPE model, as Hugging Face's tokenizers encodes with it, its
 *        pre-tokenizer recognized only by a spelling of the pattern the file is read under, as its tokenizer library
 *        gives it.
 *
 * Six pre-tokenizers are recognized, each with `add_prefix_space` false: a ByteLevel with its regex, which is GPT-2's
 * pattern as encoder.py spells it, when that is the published spelling; a Sequence of a Split on the published spelling
 * followed by a ByteLevel without its regex, the Split isolated and not inverted, or removed and inverted, which keeps
 * the same pieces of a total pattern, as every pattern matisse describes is; a Sequence of a Digits with
 * `individual_digits` followed by a ByteLevel with its regex, which runs GPT-2's pattern on each part the Digits
 * leaves, every number a part of its own, when the published spelling is the two as one pattern, as
 * starcoder::spelling() spells it; a Sequence of DeepSeek-V3's three Splits, or of DeepSeek Coder's four Splits and a
 * Digits with `individual_digits`, followed by a ByteLevel without its regex, each Split isolated and not inverted on
 * its vendor's regex verbatim, when the published spelling is those steps as deepseek_v3::spelling() and
 * deepseek_coder::spelling() spell them; and for an empty spelling a ByteLevel without its regex alone, which splits
 * nothing, for a merge table read without a pattern. A null pre-tokenizer is none of them, since Hugging Face's BPE
 * then merges the text's characters and not its bytes. A Split on a spelling that holds an interval followed by a plus
 * is refused, since Oniguruma, Hugging Face's engine, reads `{1,3}+` as the interval repeated and not as possessive, so
 * cl100k's published pattern is read otherwise than it is published; the cl100k conversions on the Hugging Face Hub,
 * Xenova/gpt-4 among them, carry its spelling from before the possessive rewrite, which is Llama 3's pattern.
 *
 * The vocabulary's spellings and the merges' parts are read with GPT-2's byte map undone, as the ByteLevel
 * pre-tokenizer maps the bytes. The `added_tokens` marked special are the special tokens and the others the added
 * tokens, each by id ascending with its `normalized`, `lstrip` and `rstrip`, each false when absent: Hugging Face cuts
 * every added token, special or not, out of a text before its pre-tokenizer reads it, those without the mark first and
 * those with it out of the stretches left once the normalizer has normalized each, so the mark decides which of two
 * overlapping spellings is cut, and a token marked `lstrip` or `rstrip` takes the white space before or after it with
 * it (tokenizer/added_vocabulary.rs, find_matches()). Hugging Face's scan goes on after a match and not after the white
 * space an `rstrip` takes, so that a token of the pass that begins with white space can be found inside it and the
 * white space cut out twice, and a token marked `rstrip` beside one of its pass that begins with white space is
 * refused, naming both. A special token that is not allowed is text the encoder's search does not hold, where Hugging
 * Face with `encode_special_tokens` set finds it and skips it once its scan has passed the occurrence, so an added
 * token that is not special and overlaps a special token of its pass, one holding the other or a proper suffix of one
 * being a proper prefix of the other, is refused. The vocabulary is read whole, as Hugging Face's BPE model reads it:
 * each entry whose key the byte map carries is the ordinary token at its id, an added token's entry among them when its
 * bytes are the token's spelling, so that a piece that spells it and a merge that forms it give its id as Hugging
 * Face's do, and an entry whose key the byte map does not carry is spelled by no piece, so at an added token's id it is
 * a hole the token takes alone; the ids up to the greatest of an entry that is no added token's are each an entry's or
 * an added token's, an id above it that no entry holds is a hole as well, and so is an empty key, as Whisper's files
 * hold at 50256, since no piece and no merge's product is empty. Hugging Face reads no added token's own id but gives
 * it one, special or not: its id in the vocabulary when its spelling is there, and otherwise the vocabulary's size and
 * the number of such tokens before it in the file's order, so a token whose id is another is refused. The definition
 * has the pair rule, which is Hugging Face's own, with the merges in the file's order, each a string of two parts
 * separated by a space or an array of two strings, and not every part of a merge need be formed before it, as
 * read_gpt2() requires of its files; the whole-piece lookup is the model's `ignore_merges`, false when it is absent,
 * which looks a piece up among the ordinary tokens, the vocabulary whole as Hugging Face looks it up. Its ids are those
 * Hugging Face's encode() gives with `add_special_tokens` false: the tokens a post-processor adds under
 * `add_special_tokens` are the caller's to add, a RobertaProcessing, which then leaves the ids as they are, is taken as
 * a ByteLevel is, and a TemplateProcessing is taken only when its template of a single text holds the text once, since
 * Hugging Face writes a text's ids once for every sequence of the template. The normalizer is read as its steps in
 * order: null and a Sequence of none are the identity, an NFC normalizer is Normalization::nfc, which Hugging Face's
 * runs at Unicode 9.0.0, and a Sequence's steps are read in its order, a Sequence among them read as its own steps; a
 * token marked `normalized` is matched in the normalized stretches by its spelling normalized, as Hugging Face
 * normalizes its content when the token is added, and the overlap refused above is of those spellings. A byte that is
 * no token is dropped from a piece by the merge, as Hugging Face's model drops a character its vocabulary does not hold
 * when the model names no `unk_token`; where it names one Hugging Face gives that token instead, so such a model is
 * refused when a byte that well-formed UTF-8 holds is no token, and is read otherwise, since no text then holds an
 * unknown character.
 * @param path The path of tokenizer.json.
 * @param published A spelling of the pattern the file is read under, the one the pattern's tokenizer library gives with
 *        spelling() or, for qwen2, one spellings() lists, or empty for a pre-tokenizer that splits nothing.
 * @return The definition.
 * @throws std::runtime_error If the file cannot be read.
 * @throws std::invalid_argument If the file is not JSON, its model is not BPE or has dropout, a continuing-subword
 *         prefix, an end-of-word suffix or byte fallback, its normalizer is not null, NFC or a Sequence of them, its
 *         truncation or padding is not null, its pre-tokenizer is not one of the six under the published spelling or
 *         its pattern holds an interval followed by a plus or is empty, its post-processor is not null, ByteLevel,
 *         RobertaProcessing, TemplateProcessing or a Sequence of them, or a TemplateProcessing's template of a single
 *         text does not hold the text once, an added token matches single words, has a `normalized`, `lstrip` or
 *         `rstrip` that is no boolean or has another id than the one Hugging Face gives it, one marked `rstrip` stands
 *         in a pass with one that begins with white space, one that is not special overlaps a special token of its
 *         pass, a vocabulary entry at an added token's id spells other bytes than the token, the ordinary ids are not
 *         dense from zero but for holes, a key, at an id that is no added token's, holds a character the byte map does
 *         not carry, two tokens have one spelling, the model's `unk_token` is neither null nor a string or names a
 *         token while a byte that well-formed UTF-8 holds is no token, a merge is not two parts, or a pair is listed
 *         twice; the message names the member of the file and what it holds, or the ids or the tokens.
 */
[[nodiscard]] Definition read_tokenizer_json(const std::filesystem::path& path, std::string_view published);

/**
 * @brief Returns the published spelling of the pattern a tokenizer.json's pre-tokenizer runs, as read_tokenizer_json()
 *        recognizes it, for a caller that finds the tokenizer library of a file by the file itself: GPT-2's for a
 *        ByteLevel with its regex, the Split's for a Split followed by a ByteLevel without its regex, StarCoder's one
 *        pattern for a Digits followed by a ByteLevel with its regex, DeepSeek-V3's or DeepSeek Coder's steps as their
 *        libraries spell them for their Splits followed by a ByteLevel without its regex, and empty for a ByteLevel
 *        without its regex alone.
 * @param path The path of tokenizer.json.
 * @return The spelling.
 * @throws std::runtime_error If the file cannot be read.
 * @throws std::invalid_argument If the file is not JSON, or its pre-tokenizer is none of the six or its pattern holds
 *         an interval followed by a plus; the message names the member of the file and what it holds.
 */
[[nodiscard]] std::string tokenizer_json_spelling(const std::filesystem::path& path);

} // namespace matisse::load

#endif // MATISSE_LIBS_LOAD_INCLUDE_MATISSE_LOAD_DEFINITION_HPP
