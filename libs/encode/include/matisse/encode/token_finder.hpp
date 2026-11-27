#ifndef MATISSE_LIBS_ENCODE_INCLUDE_MATISSE_ENCODE_TOKEN_FINDER_HPP
#define MATISSE_LIBS_ENCODE_INCLUDE_MATISSE_ENCODE_TOKEN_FINDER_HPP

#include <span>
#include <string>
#include <string_view>
#include <vector>

#include "matisse/encode/merger.hpp"
#include "matisse/encode/verifier_table.hpp"
#include "matisse/load/definition.hpp"
#include "matisse/pretok/pattern.hpp"

/**
 * @file
 * @brief The ordinary tokens a stream finds by their spellings, Token_finder: the ids of the ordinary tokens in the
 *        order of their spellings and of those the merge does not form, which a stream finds the tokens that begin
 *        with a string in, and the pattern's split verifier M in a flat table, which a stream steps its live runs by.
 *
 * The encoder builds them once for every stream over it. The spellings are handed in with each question, as
 * Window_index takes its class table, so an encoder's finder reads the one definition the encoder holds. Token_finder
 * is the encoder's own and is not part of matisse's stable surface. The header is installed only because every header
 * of the library lives under include, as munch keeps none under src, and it may change in minor releases.
 */
namespace matisse::encode
{
/**
 * @brief The ordinary tokens of a definition in the order of their spellings, and the split verifier of its pattern.
 */
class Token_finder
{
public:
    /**
     * @brief Builds the pattern's split verifier in a flat table, the ids of the definition's ordinary tokens in the
     *        order of their spellings and those of the tokens the merger does not form.
     * @param definition The definition.
     * @param merger The definition's merger.
     * @param pattern The pattern.
     */
    Token_finder(const load::Definition& definition, const Merger& merger, const pretok::Pattern& pattern);

    /**
     * @brief Returns the pattern's split verifier M in a flat table, which a stream steps its live runs by.
     * @return The verifier's table.
     */
    [[nodiscard]] const Verifier_table& verifier() const noexcept;

    /**
     * @brief Returns whether some ordinary token the merge does not form begins with a string.
     * @param spellings The bytes of every ordinary token, by id.
     * @param text The string.
     * @return True when the spelling of such a token has the string as a prefix, itself included.
     */
    [[nodiscard]] bool begins_unformed(std::span<const std::string> spellings, std::string_view text) const;

    /**
     * @brief Returns the ids of the ordinary tokens in the order of their spellings, bytewise ascending, which a stream
     *        finds the tokens that begin with a string in.
     * @return The ids.
     */
    [[nodiscard]] std::span<const load::Token_id_t> spellings_sorted() const noexcept;

    /**
     * @brief Returns whether a string is an ordinary token of the definition.
     * @param spellings The bytes of every ordinary token, by id.
     * @param text The string.
     * @return True when some token spells it.
     */
    [[nodiscard]] bool is_token(std::span<const std::string> spellings, std::string_view text) const;

    /**
     * @brief Returns the first of a run of ordinary tokens, in the order of their spellings, whose spelling is not
     *        before a string.
     * @param spellings The bytes of every ordinary token, by id.
     * @param sorted The ids searched, in the order of their spellings.
     * @param key The string.
     * @return Where the token stands among the sorted ids, their end when every spelling is before the string.
     */
    [[nodiscard]] static std::span<const load::Token_id_t>::iterator first_not_before(
            std::span<const std::string> spellings, std::span<const load::Token_id_t> sorted, std::string_view key);

private:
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
     * @brief The pattern's split verifier in a flat table.
     */
    Verifier_table verifier_;

    /**
     * @brief The ids of the ordinary tokens in the order of their spellings.
     */
    std::vector<load::Token_id_t> spellings_sorted_;

    /**
     * @brief The ids of the ordinary tokens of two or more bytes that the merge does not form from their own bytes,
     *        which only the whole-piece lookup gives, in the order of their spellings; none when the definition does
     *        not look pieces up whole.
     */
    std::vector<load::Token_id_t> unformed_sorted_;
};

} // namespace matisse::encode

#endif // MATISSE_LIBS_ENCODE_INCLUDE_MATISSE_ENCODE_TOKEN_FINDER_HPP
