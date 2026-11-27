#ifndef MATISSE_LIBS_DEEPSEEK_CODER_INCLUDE_MATISSE_DEEPSEEK_CODER_TOKENIZER_HPP
#define MATISSE_LIBS_DEEPSEEK_CODER_INCLUDE_MATISSE_DEEPSEEK_CODER_TOKENIZER_HPP

#include <string_view>
#include <vector>

#include "matisse/load/definition.hpp"
#include "matisse/pretok/pattern.hpp"

/**
 * @file
 * @brief DeepSeek Coder's tokenizer as matisse describes it: its pre-tokenizer, four Splits and a Digits followed by a
 *        ByteLevel without its regex, as one pattern, pattern(), the four Splits' regexes and the Digits as the vendor
 *        publishes them, spelling(), and the vendor's special tokens of a rank file, specials(), of which there are
 *        none.
 *
 * A tokenizer.json is read by load::read_tokenizer_json() with spelling(), DeepSeek Coder's on the Hugging Face Hub
 * among them; the stages take pattern() beside the definition.
 */
namespace matisse::deepseek_coder
{
/**
 * @brief Returns DeepSeek Coder's pre-tokenizer, the Splits on `[\r\n]`, on `\s?\p{L}+`, on `\s?\p{P}+` and on a run of
 *        its bracket, U+4E00 to U+9FA5, U+0800 to U+4E00 and U+AC00 to U+D7FF, and a Digits with `individual_digits` in
 *        sequence, as one pattern of fourteen alternatives described over its 10 classes.
 *
 * Hugging Face's Sequence runs each step on every piece of the step before it as a whole input, an isolated Split makes
 * every match a piece and every stretch between matches a piece as well, and the Digits makes every code point that
 * `char::is_numeric` holds a piece of its own (pre_tokenizers/split.rs, digits.rs and sequence.rs). After the first
 * three Splits every line break is a piece, and every match of `\s?\p{L}+` and of `\s?\p{P}+` and every stretch between
 * them; the bracket's Split and the Digits cut those pieces where the bracket begins or ends and on both sides of every
 * number. So every line break and every number is a piece, a white space before a letter or punctuation of its side of
 * the bracket begins their match, and a stretch of white space and everything else on one side is one piece unless a
 * letter or punctuation follows its last white space, which is then a piece of its own or begins the match after it.
 * The one pattern says so with one symbol of lookahead, six alternatives for each side of the bracket after the line
 * break and the number: `\s?\p{L}+`, `\s?\p{P}+`, a whole run that ends in no white space, a whole run whose last white
 * space no letter or punctuation takes, the run less that white space, and the white space alone. That the pattern
 * segments every text as the five steps do is decided on the automata of both over the classes, for every class string.
 * The classes are the line breaks, the code points `char::is_numeric` holds, and the white space, the letters, the
 * punctuation and everything else, each outside the bracket and inside it. L and P are read from tables pinned to
 * Unicode 16.0.0, the version of Oniguruma's tables in Hugging Face's tokenizers, and the numbers from a table of
 * Unicode 17.0.0, the version of `char::is_numeric` in rustc 1.98.0 and 1.99.0, which built the manylinux wheels of
 * tokenizers 0.23.2 and 0.23.3, as for StarCoder; no number of 17.0.0 is a letter, punctuation or white space of
 * 16.0.0. The punctuation is a class of its own, so everything else and the four classes with no ASCII member are
 * written by stand-ins, as docs/design.md says, and the symbols are `\t\n!#$%&'0A`.
 * @return The pattern, its languages built with munch's combinators.
 */
[[nodiscard]] pretok::Pattern pattern();

/**
 * @brief Returns DeepSeek Coder's pre-tokenizer as its vendor publishes it, the regexes of its four Splits in order,
 *        each as the tokenizer.json of deepseek-ai/deepseek-coder-1.3b-base holds it, raw carriage return and line feed
 *        included, and then its Digits as `a Digits of single digits`, a line feed between two of them, the spelling by
 *        which load::read_tokenizer_json() recognizes the four Splits and the Digits followed by a ByteLevel without
 *        its regex.
 *
 * No vendor spells the five as one regex, and the one pattern pattern() describes needs set differences against the
 * bracket, so the spelling is the vendor's chain, which a user can hold against the file; the one pattern is given in
 * docs/design.md and held by the tests.
 * @return The spelling.
 */
[[nodiscard]] std::string_view spelling();

/**
 * @brief Returns the vendor's special tokens of a rank file read under DeepSeek Coder's pattern: none, since no rank
 *        file is published under it, and a tokenizer.json names its own.
 * @return The special tokens, none.
 */
[[nodiscard]] std::vector<load::Special_token> specials();

} // namespace matisse::deepseek_coder

#endif // MATISSE_LIBS_DEEPSEEK_CODER_INCLUDE_MATISSE_DEEPSEEK_CODER_TOKENIZER_HPP
