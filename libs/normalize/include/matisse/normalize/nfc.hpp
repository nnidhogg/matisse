#ifndef MATISSE_LIBS_NORMALIZE_INCLUDE_MATISSE_NORMALIZE_NFC_HPP
#define MATISSE_LIBS_NORMALIZE_INCLUDE_MATISSE_NORMALIZE_NFC_HPP

#include <cstddef>
#include <string>
#include <string_view>

/**
 * @file
 * @brief Unicode's canonical composition, NFC, at Unicode 9.0.0, as Hugging Face's tokenizers normalizes a text under a
 *        tokenizer.json's NFC normalizer: nfc(), and last_boundary(), where the NFC of a text read in parts is final.
 *
 * Hugging Face's NFC normalizer replaces a text by the nfc() of unicode-normalization-alignments 0.1.12
 * (normalizers/unicode.rs, tokenizer/normalizer.rs), whose tables are of Unicode 9.0.0 (src/tables.rs). nfc() is a
 * transcription of that crate's algorithm over tables generated from the 9.0.0 database by
 * tools/unicode/generate_normalization.py: each code point decomposed fully by its canonical mapping, a Hangul syllable
 * by arithmetic; each run of code points of nonzero combining class sorted by class, stably (decompose.rs); and each
 * code point composed with the last starter before it when no code point between them is of a class at least its own,
 * or of class zero, which blocks it, by the primary composites and by Hangul's arithmetic, a syllable of a leading
 * consonant and a vowel composing with a trailing consonant from U+11A8 on (recompose.rs, normalize.rs). A code point
 * assigned after 9.0.0 has no mapping and class zero there and is left as it is, which is what Hugging Face computes,
 * beside the classes its pre-tokenizer reads from tables of 16.0.0. The tables move only in a major release, as the
 * class tables do.
 */
namespace matisse::normalize
{
/**
 * @brief Returns the NFC of a text at Unicode 9.0.0, as unicode-normalization-alignments 0.1.12 gives it.
 *
 * A text whose every code point begins a boundary, as last_boundary() reads one, is its own NFC and is returned as it
 * is after one scan.
 * @param text The text, UTF-8.
 * @return The text's NFC, UTF-8.
 * @throws std::invalid_argument If the text is not well-formed UTF-8; the message names the byte offset.
 */
[[nodiscard]] std::string nfc(std::string_view text);

/**
 * @brief Returns where the last code point of a text that begins a boundary of NFC begins: a code point of combining
 *        class zero that NFC leaves as it is alone and that composes with no code point before it, whose
 *        NFC_Quick_Check is Yes, so that the NFC of the text before it is the start of the NFC of the text followed by
 *        anything.
 *
 * The starters without a boundary before them are every code point excluded from composition, every second part of a
 * primary composite and the Hangul vowels and trailing consonants, 1,187 at 9.0.0.
 * @param text The text, well-formed UTF-8.
 * @return The byte at which that code point begins, zero when none does.
 */
[[nodiscard]] std::size_t last_boundary(std::string_view text) noexcept;

} // namespace matisse::normalize

#endif // MATISSE_LIBS_NORMALIZE_INCLUDE_MATISSE_NORMALIZE_NFC_HPP
