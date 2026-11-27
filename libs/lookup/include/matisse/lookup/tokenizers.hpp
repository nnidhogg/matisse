#ifndef MATISSE_LIBS_LOOKUP_INCLUDE_MATISSE_LOOKUP_TOKENIZERS_HPP
#define MATISSE_LIBS_LOOKUP_INCLUDE_MATISSE_LOOKUP_TOKENIZERS_HPP

#include <optional>
#include <string_view>
#include <vector>

#include "matisse/load/definition.hpp"
#include "matisse/pretok/pattern.hpp"

/**
 * @file
 * @brief The lookup by name over matisse's tokenizer libraries, tokenizers() and tokenizer(), for the command line and
 *        any caller choosing a tokenizer at run time.
 *
 * The list names every tokenizer library explicitly, so the lookup links them all; a caller that needs one tokenizer
 * links that library alone and calls it directly.
 */
namespace matisse::lookup
{
/**
 * @brief A tokenizer as a tokenizer library describes it: its name, its pre-tokenizer pattern, the vendor's special
 *        tokens of a rank file read under it, the pattern's spelling, and every spelling of the pattern a
 *        tokenizer.json is read under.
 */
struct Tokenizer
{
    /**
     * @brief The name, as the command line spells it.
     */
    std::string_view name{};

    /**
     * @brief The pre-tokenizer pattern.
     */
    pretok::Pattern pattern{};

    /**
     * @brief The vendor's special tokens, by id ascending.
     */
    std::vector<load::Special_token> specials{};

    /**
     * @brief The pattern's spelling, the vendor's where one publishes it, which load::read_tokenizer_json() recognizes
     *        a pre-tokenizer by.
     */
    std::string_view spelling{};

    /**
     * @brief Every spelling of the pattern load::read_tokenizer_json() reads a pre-tokenizer under, the library's
     *        spelling() first, and, for qwen2, StableLM 2's and Ling's after it.
     */
    std::vector<std::string_view> spellings{};
};

/**
 * @brief Returns every tokenizer matisse describes, gpt2, cl100k, o200k, llama3, tekken, qwen2, starcoder,
 *        deepseek_v3 and deepseek_coder.
 * @return The tokenizers, in that order.
 */
[[nodiscard]] std::vector<Tokenizer> tokenizers();

/**
 * @brief Returns the tokenizer of a name.
 * @param name The name.
 * @return The tokenizer, std::nullopt when no tokenizer has the name.
 */
[[nodiscard]] std::optional<Tokenizer> tokenizer(std::string_view name);

} // namespace matisse::lookup

#endif // MATISSE_LIBS_LOOKUP_INCLUDE_MATISSE_LOOKUP_TOKENIZERS_HPP
