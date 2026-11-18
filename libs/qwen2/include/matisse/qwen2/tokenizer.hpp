#ifndef MATISSE_LIBS_QWEN2_INCLUDE_MATISSE_QWEN2_TOKENIZER_HPP
#define MATISSE_LIBS_QWEN2_INCLUDE_MATISSE_QWEN2_TOKENIZER_HPP

#include <string_view>
#include <vector>

#include "matisse/load/definition.hpp"
#include "matisse/pretok/pattern.hpp"

/**
 * @file
 * @brief Qwen2's tokenizer as matisse describes it: its pre-tokenizer pattern, pattern(), the pattern's published
 *        spelling, spelling(), and the vendor's special tokens of a rank file, specials(), of which there are none.
 *
 * A tokenizer.json is read by load::read_tokenizer_json() with spelling(), Qwen2.5's, Qwen3's and the files of the
 * models built on their tokenizer on the Hugging Face Hub; the stages take pattern() beside the definition.
 */
namespace matisse::qwen2
{
/**
 * @brief Returns Qwen2's pattern, `(?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\r\n\p{L}\p{N}]?\p{L}+|\p{N}|`
 *        ` ?[^\s\p{L}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+`, as the tokenizer.json of Qwen/Qwen2.5-0.5B publishes it,
 *        described over its 16 classes.
 *
 * The pattern is Llama 3's with a single number for a run of up to three, so its classes are Llama 3's and cl100k's,
 * the symbols `\t\n\r !'0Adelmrstv`, read from tables pinned to Unicode 16.0.0, the version of Oniguruma's tables in
 * Hugging Face's tokenizers, the pattern's only vendor, and of the Python reference the fixtures are written by; it has
 * no alternative anchored at the end of the input, so white space after a line break at the end of a text is a piece of
 * its own.
 * @return The pattern, its languages built with munch's combinators.
 */
[[nodiscard]] pretok::Pattern pattern();

/**
 * @brief Returns Qwen2's pattern as the tokenizer.json of Qwen/Qwen2.5-0.5B publishes it, the spelling
 *        load::read_tokenizer_json() recognizes a tokenizer.json's pre-tokenizer by.
 * @return The spelling.
 */
[[nodiscard]] std::string_view spelling();

/**
 * @brief Returns the vendor's special tokens of a rank file read under Qwen2's pattern: none, since no rank file is
 *        published under it, and a tokenizer.json names its own.
 * @return The special tokens, none.
 */
[[nodiscard]] std::vector<load::Special_token> specials();

} // namespace matisse::qwen2

#endif // MATISSE_LIBS_QWEN2_INCLUDE_MATISSE_QWEN2_TOKENIZER_HPP
