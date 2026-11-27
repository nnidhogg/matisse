#ifndef MATISSE_LIBS_DEEPSEEK_V3_INCLUDE_MATISSE_DEEPSEEK_V3_TOKENIZER_HPP
#define MATISSE_LIBS_DEEPSEEK_V3_INCLUDE_MATISSE_DEEPSEEK_V3_TOKENIZER_HPP

#include <string_view>
#include <vector>

#include "matisse/load/definition.hpp"
#include "matisse/pretok/pattern.hpp"

/**
 * @file
 * @brief DeepSeek-V3's tokenizer as matisse describes it: its pre-tokenizer, three Splits followed by a ByteLevel
 *        without its regex, as one pattern, pattern(), the three Splits' regexes as the vendor publishes them,
 *        spelling(), and the vendor's special tokens of a rank file, specials(), of which there are none.
 *
 * A tokenizer.json is read by load::read_tokenizer_json() with spelling(), DeepSeek-V3's and DeepSeek-R1's on the
 * Hugging Face Hub among them; the stages take pattern() beside the definition.
 */
namespace matisse::deepseek_v3
{
/**
 * @brief Returns DeepSeek-V3's pre-tokenizer, the Splits on `\p{N}{1,3}`, on a run of its bracket of kana and
 *        ideographs, U+4E00 to U+9FA5, U+3040 to U+309F and U+30A0 to U+30FF, and on
 *        `[!"#$%&'()*+,\-./:;<=>?@\[\\\]^_`{|}~][A-Za-z]+|[^\r\n\p{L}\p{P}\p{S}]?[\p{L}\p{M}]+|`
 *        ` ?[\p{P}\p{S}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+` in sequence, as one pattern of eleven alternatives described
 *        over its 12 classes.
 *
 * Hugging Face's Sequence runs each Split on every piece of the step before it as a whole input, and an isolated Split
 * makes every match a piece and every stretch between matches a piece as well (pre_tokenizers/split.rs and
 * sequence.rs). The first Split cuts every run of numbers into pieces of up to three, which no later step cuts, and the
 * second makes every run of its bracket of kana and ideographs a piece, so the third regex runs on each such run and on
 * each stretch between them as a whole input. The one pattern is the third regex's alternatives over the classes
 * outside the bracket and inside it, after `\p{N}{1,3}`: `(?!\S)` passes also before a number and before the bracket,
 * where a piece ends, the optional first code point of `[^\r\n\p{L}\p{P}\p{S}]?[\p{L}\p{M}]+` is no number, and two
 * alternatives more take a stretch no alternative matches, the longest run of code points that are neither letter nor
 * mark before no letter or mark of its side of the bracket. That the pattern segments every text as the three Splits do
 * is decided on the automata of both over the classes, for every class string. The classes are the line breaks, the
 * space, the other white space, the 32 ASCII punctuation and symbols of the third regex's first bracket, the ASCII
 * letters, the other letters and marks, the other punctuation and symbols, the numbers, everything else, and the
 * letters and marks, the punctuation and symbols and the unassigned code points of the bracket, read from tables pinned
 * to Unicode 16.0.0, the version of Oniguruma's tables in Hugging Face's tokenizers. The ASCII punctuation is a class
 * of its own, so everything else and the five classes with no ASCII member are written by stand-ins, as docs/design.md
 * says, and the symbols are `\t\n !#$%&'(0A`.
 * @return The pattern, its languages built with munch's combinators.
 */
[[nodiscard]] pretok::Pattern pattern();

/**
 * @brief Returns DeepSeek-V3's pre-tokenizer as its vendor publishes it, the regexes of its three Splits in order, each
 *        as the tokenizer.json of deepseek-ai/DeepSeek-V3 holds it, raw carriage return and line feed included, and a
 *        line feed between two of them, the spelling by which load::read_tokenizer_json() recognizes the three Splits
 *        followed by a ByteLevel without its regex.
 *
 * No vendor spells the three as one regex, and the one pattern pattern() describes needs set differences against the
 * bracket, so the spelling is the vendor's chain, which a user can hold against the file; the one pattern is given in
 * docs/design.md and held by the tests.
 * @return The spelling.
 */
[[nodiscard]] std::string_view spelling();

/**
 * @brief Returns the vendor's special tokens of a rank file read under DeepSeek-V3's pattern: none, since no rank file
 *        is published under it, and a tokenizer.json names its own.
 * @return The special tokens, none.
 */
[[nodiscard]] std::vector<load::Special_token> specials();

} // namespace matisse::deepseek_v3

#endif // MATISSE_LIBS_DEEPSEEK_V3_INCLUDE_MATISSE_DEEPSEEK_V3_TOKENIZER_HPP
