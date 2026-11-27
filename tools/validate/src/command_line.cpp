#include "matisse/tools/validate/command_line.hpp"

#include <algorithm>
#include <charconv>
#include <cstddef>
#include <format>
#include <iterator>
#include <ranges>
#include <span>
#include <stdexcept>
#include <string>
#include <string_view>
#include <system_error>

#include "matisse/lookup/tokenizers.hpp"

namespace matisse::tools::validate
{
namespace
{
/**
 * @brief The narrowest window `--windows` takes; one symbol is no window.
 */
constexpr std::size_t narrowest_width{2};

/**
 * @brief The widest window `--windows` takes.
 */
constexpr std::size_t widest_width{5};

/**
 * @brief Returns the pattern name `--tiktoken` gives.
 * @param text The option's value.
 * @return The name.
 * @throws std::invalid_argument If no tokenizer of the lookup has the name.
 */
[[nodiscard]] std::string parse_tiktoken(const std::string_view text)
{
    if (matisse::lookup::tokenizer(text))
    {
        return std::string{text};
    }

    const auto described{matisse::lookup::tokenizers()};

    const auto names{
            described | std::views::transform(&matisse::lookup::Tokenizer::name) |
            std::views::join_with(std::string_view{", "})};

    std::string named{};

    std::ranges::copy(names, std::back_inserter(named));

    throw std::invalid_argument{std::format("--tiktoken takes one of {}, not '{}'", named, text)};
}

/**
 * @brief Returns the widest window `--windows` gives.
 * @param text The option's value, a decimal.
 * @return The width.
 * @throws std::invalid_argument If the text is no decimal from narrowest_width to widest_width.
 */
[[nodiscard]] std::size_t parse_width(const std::string_view text)
{
    std::size_t width{};

    const auto text_end{text.data() + text.size()};

    const auto [end, error]{std::from_chars(text.data(), text_end, width)};

    if (error != std::errc{} || end != text_end || width < narrowest_width || width > widest_width)
    {
        const auto message{std::format("--windows takes {} to {}, not '{}'", narrowest_width, widest_width, text)};

        throw std::invalid_argument{message};
    }

    return width;
}

/**
 * @brief Returns the count `--candidates` gives.
 * @param text The option's value, a decimal.
 * @return The count.
 * @throws std::invalid_argument If the text is no decimal of at least one.
 */
[[nodiscard]] std::size_t parse_candidates(const std::string_view text)
{
    std::size_t count{};

    const auto text_end{text.data() + text.size()};

    const auto [end, error]{std::from_chars(text.data(), text_end, count)};

    if (error != std::errc{} || end != text_end || count == 0)
    {
        throw std::invalid_argument{std::format("--candidates takes a count of at least 1, not '{}'", text)};
    }

    return count;
}

} // namespace

Options parse_options(const std::span<const std::string_view> arguments)
{
    Options options{};

    for (std::size_t at{0}; at < arguments.size(); ++at)
    {
        const auto argument{arguments[at]};

        const auto value{[&]() -> std::string_view {
            if (at + 1 >= arguments.size())
            {
                throw std::invalid_argument{std::format("{} needs a value", argument)};
            }

            return arguments[++at];
        }};

        if (argument == "--tiktoken")
        {
            const auto text{value()};

            options.tiktoken = parse_tiktoken(text);
        }
        else if (argument == "--windows")
        {
            const auto text{value()};

            options.width = parse_width(text);
        }
        else if (argument == "--input")
        {
            options.input = value();
        }
        else if (argument == "--candidates")
        {
            const auto text{value()};

            options.candidates = parse_candidates(text);
        }
        else if (argument == "--json")
        {
            options.json = true;
        }
        else if (argument.starts_with("--"))
        {
            throw std::invalid_argument{std::format("unknown option {}", argument)};
        }
        else if (!options.file.empty())
        {
            throw std::invalid_argument{std::format("one file only, and {} is a second", argument)};
        }
        else
        {
            options.file = argument;
        }
    }

    if (options.file.empty())
    {
        throw std::invalid_argument{"no file named"};
    }

    return options;
}

} // namespace matisse::tools::validate
