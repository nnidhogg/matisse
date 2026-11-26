#ifndef MATISSE_LIBS_ENCODE_INCLUDE_MATISSE_ENCODE_CUT_FINDER_HPP
#define MATISSE_LIBS_ENCODE_INCLUDE_MATISSE_ENCODE_CUT_FINDER_HPP

#include <cstddef>
#include <cstdint>
#include <optional>
#include <span>
#include <string_view>
#include <vector>

#include "matisse/encode/spelling_finder.hpp"
#include "matisse/load/definition.hpp"

/**
 * @file
 * @brief The occurrences of the tokens an encoder cuts out of a text, Cut_finder: the special tokens it allows and the
 *        definition's added tokens, found in Hugging Face's two passes, each a leftmost-longest Spelling_finder.
 *
 * The first pass cuts the tokens without the mark `normalized` out of the whole text, and the second those with it out
 * of each stretch the first leaves, as Hugging Face's added vocabulary extracts its tokens before the pre-tokenizer
 * reads the text, its tokens without the mark from the raw text and those with it from each piece left; in each pass
 * the occurrence that begins earliest after the last one cut, the longest of those that begin there, is cut next. An
 * occurrence of a token marked `lstrip` takes the white space before it, back to the end of the previous one of its
 * pass or the start of its stretch, and one of a token marked `rstrip` the white space after it, to the end of its
 * stretch, white space being Unicode's White_Space, which the regex crate's `\s` reads. Hugging Face's scan goes on
 * after the match and this one after the white space it takes; the two find the same occurrences unless a token of the
 * pass begins with white space beside one marked `rstrip`, which read_tokenizer_json() refuses. The encoder cuts by it
 * and so does a stream, which also asks where the bytes it has read end in a proper prefix of a token's spelling or in
 * white space a token marked `lstrip` can take; under a definition's normalizer the second pass reads the stretches the
 * first leaves normalized, so either pass is also run alone. The kept prefix asks which token cut out an id among a
 * text's ids stands for, so that it can walk the ids back to the last token cut out before a change. Cut_finder is the
 * encoder's own and is not part of matisse's stable surface. The header is installed only because every header of the
 * library lives under include, as munch keeps none under src, and it may change in minor releases.
 */
namespace matisse::encode
{
/**
 * @brief The occurrences of the tokens cut out of a text, in Hugging Face's two passes.
 */
class Cut_finder
{
public:
    /**
     * @brief An occurrence of a token cut out of a text: the bytes it takes, which token it is and where its spelling
     *        begins.
     */
    struct Occurrence
    {
        /**
         * @brief The byte at which the occurrence begins, the white space it takes on its left first.
         */
        std::size_t begin{};

        /**
         * @brief The byte after the occurrence, the white space it takes on its right last.
         */
        std::size_t end{};

        /**
         * @brief The token's index among the tokens cut out.
         */
        std::size_t token{};

        /**
         * @brief The byte at which the token's spelling begins.
         */
        std::size_t at{};
    };

    /**
     * @brief The passes a question counts the tokens of: both, the first's alone, of the tokens without the mark, or
     *        the second's alone.
     */
    enum class Passes : std::uint8_t
    {
        /**
         * @brief The tokens of both passes.
         */
        both,

        /**
         * @brief The tokens without the mark.
         */
        unmarked,

        /**
         * @brief The tokens with the mark.
         */
        marked
    };

    /**
     * @brief Builds the two passes' automata over the tokens cut out of a text.
     * @param tokens The tokens, each spelled nonempty and no spelling listed twice among the tokens of one pass.
     */
    explicit Cut_finder(std::vector<load::Special_token> tokens);

    /**
     * @brief Returns the occurrences of the tokens in a text: the first pass's in the whole text, and the second's in
     *        each stretch the first leaves.
     * @param text The text.
     * @return The occurrences, ascending, none overlapping another.
     */
    [[nodiscard]] std::vector<Occurrence> occurrences(std::string_view text) const;

    /**
     * @brief Returns the occurrences of one pass's tokens in a text read as one stretch.
     * @param text The text.
     * @param marked Whether the pass is the second, of the tokens with the mark.
     * @return The occurrences, ascending, none overlapping another.
     */
    [[nodiscard]] std::vector<Occurrence> pass_occurrences(std::string_view text, bool marked) const;

    /**
     * @brief Returns the occurrences of the tokens in a text given the first pass's: those and the second pass's in
     *        each stretch they leave.
     * @param text The text.
     * @param first_pass The first pass's occurrences, ascending.
     * @return The occurrences, ascending, none overlapping another.
     */
    [[nodiscard]] std::vector<Occurrence> with_second_pass(
            std::string_view text, std::span<const Occurrence> first_pass) const;

    /**
     * @brief Returns the earliest byte at or after another from which the rest of a text is a nonempty proper prefix of
     *        a token's spelling, of the tokens a question counts.
     * @param text The text.
     * @param from The byte the search begins at, at most the text's size.
     * @param passes The passes whose tokens are counted.
     * @return The byte, std::nullopt when no such prefix ends the text.
     */
    [[nodiscard]] std::optional<std::size_t> held_from(std::string_view text, std::size_t from, Passes passes) const;

    /**
     * @brief Returns the earliest byte at or after another at which a later occurrence can begin in a text that goes
     *        on: where held_from() places a proper prefix, or, where a counted token is marked `lstrip`, the start of
     *        the white space before it, or before the text's end when no prefix ends the text, a UTF-8 sequence the
     *        text ends inside counted with it.
     * @param text The text.
     * @param from The byte the search begins at, at most the text's size.
     * @param passes The passes whose tokens are counted.
     * @return The byte, std::nullopt when no later occurrence can begin in the text.
     */
    [[nodiscard]] std::optional<std::size_t> span_held_from(
            std::string_view text, std::size_t from, Passes passes) const;

    /**
     * @brief Returns the token cut out that an id stands for where an occurrence ends a text: the token with the id
     *        whose spelling the text ends in, the first given when two that share the id do, which only happens where
     *        one spelling ends the other, as o200k_harmony's `<|endofprompt|>` and `<|reserved_200018|>`, which share
     *        one, do not.
     * @param id The id.
     * @param before The text up to the byte the occurrence ends at.
     * @return The token's index among the tokens cut out, std::nullopt when no token cut out with the id ends the text.
     */
    [[nodiscard]] std::optional<std::size_t> token_of(load::Token_id_t id, std::string_view before) const;

    /**
     * @brief Returns the tokens cut out, in the order they were given.
     * @return The tokens.
     */
    [[nodiscard]] std::span<const load::Special_token> tokens() const noexcept;

private:
    /**
     * @brief One pass: the automaton of its tokens' spellings, each token's index among the tokens cut out, the length
     *        of its longest spelling and whether one of its tokens is marked `lstrip`.
     */
    struct Pass
    {
        /**
         * @brief The automaton of the pass's spellings.
         */
        Spelling_finder finder;

        /**
         * @brief The index among the tokens cut out of each of the automaton's spellings.
         */
        std::vector<std::size_t> tokens{};

        /**
         * @brief The length of the pass's longest spelling, zero when it has none.
         */
        std::size_t longest{};

        /**
         * @brief Whether one of the pass's tokens takes the white space before it.
         */
        bool lstrip{};
    };

    /**
     * @brief Returns the pass of the tokens with or without the mark.
     * @param tokens The tokens cut out.
     * @param normalized Whether the pass cuts the tokens with the mark.
     * @return The pass.
     */
    [[nodiscard]] static Pass pass_of(std::span<const load::Special_token> tokens, bool normalized);

    /**
     * @brief Returns the indices of the tokens cut out in the order of their ids, the order given among those that
     *        share one.
     * @param tokens The tokens cut out.
     * @return The indices.
     */
    [[nodiscard]] static std::vector<std::size_t> by_id_of(std::span<const load::Special_token> tokens);

    /**
     * @brief Appends a pass's occurrences in a stretch of a text: from the stretch's start, the earliest next one, the
     *        longest among those that begin at one byte, with the white space it takes on either side, the search
     *        going on after it.
     * @param text The text.
     * @param begin The stretch's first byte.
     * @param end The byte after the stretch.
     * @param pass The pass.
     * @param found The occurrences, appended to.
     */
    void find(
            std::string_view text, std::size_t begin, std::size_t end, const Pass& pass,
            std::vector<Occurrence>& found) const;

    /**
     * @brief Returns the earliest byte at or after another from which the rest of a text is a nonempty proper prefix of
     *        one of a pass's spellings.
     * @param text The text.
     * @param from The byte the search begins at.
     * @param pass The pass.
     * @return The byte, std::nullopt when no such prefix ends the text.
     */
    [[nodiscard]] static std::optional<std::size_t> open_from(
            std::string_view text, std::size_t from, const Pass& pass);

    /**
     * @brief The tokens cut out.
     */
    std::vector<load::Special_token> tokens_;

    /**
     * @brief The first pass, of the tokens without the mark.
     */
    Pass unmarked_;

    /**
     * @brief The second pass, of the tokens with the mark.
     */
    Pass marked_;

    /**
     * @brief The indices of the tokens cut out in the order of their ids, which token_of() looks an id up in.
     */
    std::vector<std::size_t> by_id_;
};

} // namespace matisse::encode

#endif // MATISSE_LIBS_ENCODE_INCLUDE_MATISSE_ENCODE_CUT_FINDER_HPP
