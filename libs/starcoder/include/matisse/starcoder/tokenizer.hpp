#ifndef MATISSE_LIBS_STARCODER_INCLUDE_MATISSE_STARCODER_TOKENIZER_HPP
#define MATISSE_LIBS_STARCODER_INCLUDE_MATISSE_STARCODER_TOKENIZER_HPP

#include <string_view>
#include <vector>

#include "matisse/load/definition.hpp"
#include "matisse/pretok/pattern.hpp"

/**
 * @file
 * @brief StarCoder's tokenizer as matisse describes it: its pre-tokenizer, a Digits followed by GPT-2's ByteLevel, as
 *        one pattern, pattern(), that pattern's spelling, spelling(), and the vendor's special tokens of a rank file,
 *        specials(), of which there are none.
 *
 * A tokenizer.json is read by load::read_tokenizer_json() with spelling(), StarCoder2's, Granite 3.0's, SmolLM's and
 * SmolLM2's on the Hugging Face Hub among them; the stages take pattern() beside the definition.
 */
namespace matisse::starcoder
{
/**
 * @brief Returns StarCoder's pre-tokenizer, a Digits with `individual_digits` followed by a ByteLevel with its regex,
 *        as the one pattern `'s|'t|'re|'ve|'m|'ll|'d| ?\p{L}+|\p{N}| ?[^\s\p{L}\p{N}]+|\s+(?![^\s\p{N}])|\s+`,
 *        described over its 15 classes.
 *
 * Hugging Face's Digits makes every code point that `char::is_numeric` holds a part of its own, and the ByteLevel runs
 * GPT-2's pattern on each part alone (pre_tokenizers/digits.rs and byte_level.rs). Such a code point is then a piece by
 * itself, so ` ?\p{N}+` becomes `\p{N}`, which stands here for every code point `char::is_numeric` holds, and a run of
 * white space before one ends at its part's end, where `(?!\S)` passes, so those code points join the gate of
 * `\s+(?!\S)`; no other alternative holds one, so none reaches past a part's end. The classes are GPT-2's, read from
 * tables pinned to Unicode 16.0.0, the version of Oniguruma's tables in Hugging Face's tokenizers, and one more, so
 * that the symbols are `\t !#'0Adelmrstv`: `char::is_numeric` reads the general categories Nd, Nl and No of the tables
 * in the standard library of the compiler that built the wheel, Unicode 17.0.0 for rustc 1.98.0 and 1.99.0, which built
 * the manylinux wheels of tokenizers 0.23.2 and 0.23.3, and 17.0.0 adds 13 numbers to 16.0.0's, all unassigned in
 * 16.0.0, which GPT-2's pattern reads as other and the Digits isolates, the class `#`, read from a table of 17.0.0, as
 * docs/limits.md says.
 * @return The pattern, its languages built with munch's combinators.
 */
[[nodiscard]] pretok::Pattern pattern();

/**
 * @brief Returns StarCoder's pre-tokenizer spelled as one pattern, which no vendor publishes, the spelling by which
 *        load::read_tokenizer_json() recognizes a Digits with `individual_digits` followed by a ByteLevel with its
 *        regex.
 * @return The spelling.
 */
[[nodiscard]] std::string_view spelling();

/**
 * @brief Returns the vendor's special tokens of a rank file read under StarCoder's pattern: none, since no rank file is
 *        published under it, and a tokenizer.json names its own.
 * @return The special tokens, none.
 */
[[nodiscard]] std::vector<load::Special_token> specials();

} // namespace matisse::starcoder

#endif // MATISSE_LIBS_STARCODER_INCLUDE_MATISSE_STARCODER_TOKENIZER_HPP
