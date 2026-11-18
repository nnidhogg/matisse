#ifndef MATISSE_LIBS_TEKKEN_INCLUDE_MATISSE_TEKKEN_TOKENIZER_HPP
#define MATISSE_LIBS_TEKKEN_INCLUDE_MATISSE_TEKKEN_TOKENIZER_HPP

#include <string_view>
#include <vector>

#include "matisse/load/definition.hpp"
#include "matisse/pretok/pattern.hpp"

/**
 * @file
 * @brief Tekken's tokenizer as matisse describes it: its pre-tokenizer pattern, pattern(), the pattern's published
 *        spelling, spelling(), and the vendor's special tokens of a rank file, specials(), of which there are none.
 *
 * A tokenizer.json is read by load::read_tokenizer_json() with spelling(), Mistral NeMo's and the files of the models
 * built on its tokenizer on the Hugging Face Hub; the stages take pattern() beside the definition.
 */
namespace matisse::tekken
{
/**
 * @brief Returns Tekken's pattern, the seven alternatives
 *        `[^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]*[\p{Ll}\p{Lm}\p{Lo}\p{M}]+`,
 *        `[^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]+[\p{Ll}\p{Lm}\p{Lo}\p{M}]*`, `\p{N}`,
 *        ` ?[^\s\p{L}\p{N}]+[\r\n/]*`, `\s*[\r\n]+`, `\s+(?!\S)` and `\s+` joined by `|`, as the tokenizer.json of
 *        mistralai/Mistral-Nemo-Instruct-2407 publishes it, described over its 13 classes.
 *
 * The pattern is o200k's without the contraction suffixes and with a single number for a run of up to three, so its
 * classes are o200k's without the apostrophe and the contraction letters: the carriage return, the line feed, the space
 * and the slash as literals, the general categories Lu, Ll, Lt, Lm and Lo of the letters apart, the marks, M, the
 * numbers and the white space. A class with an ASCII member is written by one, and the four with none, the other, title
 * case and modifier letters and the marks, by `#`, `$`, `%` and `&`, bytes of the class of everything else, `!`; the
 * symbols are `\t\n\r !#$%&/0Aa`, read from tables pinned to Unicode 16.0.0, the version of Oniguruma's tables in
 * Hugging Face's tokenizers, the pattern's only vendor, and of the Python reference the fixtures are written by.
 * @return The pattern, its languages built with munch's combinators.
 */
[[nodiscard]] pretok::Pattern pattern();

/**
 * @brief Returns Tekken's pattern as the tokenizer.json of mistralai/Mistral-Nemo-Instruct-2407 publishes it, the
 *        spelling load::read_tokenizer_json() recognizes a tokenizer.json's pre-tokenizer by.
 * @return The spelling.
 */
[[nodiscard]] std::string_view spelling();

/**
 * @brief Returns the vendor's special tokens of a rank file read under Tekken's pattern: none, since no rank file is
 *        published under it, and a tokenizer.json names its own.
 * @return The special tokens, none.
 */
[[nodiscard]] std::vector<load::Special_token> specials();

} // namespace matisse::tekken

#endif // MATISSE_LIBS_TEKKEN_INCLUDE_MATISSE_TEKKEN_TOKENIZER_HPP
