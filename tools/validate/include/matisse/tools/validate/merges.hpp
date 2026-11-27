#ifndef MATISSE_TOOLS_VALIDATE_INCLUDE_MATISSE_TOOLS_VALIDATE_MERGES_HPP
#define MATISSE_TOOLS_VALIDATE_INCLUDE_MATISSE_TOOLS_VALIDATE_MERGES_HPP

#include <optional>
#include <ostream>
#include <string>

#include "matisse/load/definition.hpp"
#include "matisse/tools/validate/command_line.hpp"

/**
 * @file
 * @brief The run of matisse-validate on a merge table without a pre-tokenizer, run_merges(): the candidate windows
 *        drawn from the input, decided, and written as text or as the JSON document.
 */
namespace matisse::tools::validate
{
/**
 * @brief Decides the windows of a merge table without a pre-tokenizer on the candidates drawn from the input, and
 *        writes them, or the refusal of the table in their place.
 * @param options The command line.
 * @param definition The definition read.
 * @param input The input's text, none when none was given.
 * @param out The stream.
 * @return Whether the table was decided, false when it was refused.
 * @throws std::invalid_argument If no input was given, which the candidates are drawn from.
 */
[[nodiscard]] bool run_merges(
        const Options& options, const matisse::load::Definition& definition, const std::optional<std::string>& input,
        std::ostream& out);

} // namespace matisse::tools::validate

#endif // MATISSE_TOOLS_VALIDATE_INCLUDE_MATISSE_TOOLS_VALIDATE_MERGES_HPP
