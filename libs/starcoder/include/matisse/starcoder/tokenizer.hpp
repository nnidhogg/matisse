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
 *        described over its 14 classes.
 *
 * Hugging Face's Digits makes every code point that `char::is_numeric` holds a part of its own, and the ByteLevel runs
 * GPT-2's pattern on each part alone (pre_tokenizers/digits.rs and byte_level.rs). A number is then a piece by itself,
 * so ` ?\p{N}+` becomes `\p{N}`, and a run of white space before a number ends at its part's end, where `(?!\S)`
 * passes, so the numbers join the gate of `\s+(?!\S)`; no other alternative holds a number, so none reaches past a
 * part's end. The classes are GPT-2's, the symbols `\t !'0Adelmrstv`, read from tables pinned to Unicode 16.0.0, the
 * version of Oniguruma's tables in Hugging Face's tokenizers, and `char::is_numeric` is read as their numbers, the
 * general categories Nd, Nl and No at 16.0.0, where Rust reads the tables of the standard library of the compiler that
 * built the wheel, as docs/limits.md says.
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
