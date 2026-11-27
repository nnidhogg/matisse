#include "matisse/lookup/tokenizers.hpp"

#include <algorithm>
#include <optional>
#include <string_view>
#include <utility>
#include <vector>

#include "matisse/cl100k/tokenizer.hpp"
#include "matisse/deepseek_coder/tokenizer.hpp"
#include "matisse/deepseek_v3/tokenizer.hpp"
#include "matisse/gpt2/tokenizer.hpp"
#include "matisse/llama3/tokenizer.hpp"
#include "matisse/o200k/tokenizer.hpp"
#include "matisse/qwen2/tokenizer.hpp"
#include "matisse/starcoder/tokenizer.hpp"
#include "matisse/tekken/tokenizer.hpp"

namespace matisse::lookup
{
std::vector<Tokenizer> tokenizers()
{
    return {{.name = "gpt2",
             .pattern = gpt2::pattern(),
             .specials = gpt2::specials(),
             .spelling = gpt2::spelling(),
             .spellings = {gpt2::spelling()}},
            {.name = "cl100k",
             .pattern = cl100k::pattern(),
             .specials = cl100k::specials(),
             .spelling = cl100k::spelling(),
             .spellings = {cl100k::spelling()}},
            {.name = "o200k",
             .pattern = o200k::pattern(),
             .specials = o200k::specials(),
             .spelling = o200k::spelling(),
             .spellings = {o200k::spelling()}},
            {.name = "llama3",
             .pattern = llama3::pattern(),
             .specials = llama3::specials(),
             .spelling = llama3::spelling(),
             .spellings = {llama3::spelling()}},
            {.name = "tekken",
             .pattern = tekken::pattern(),
             .specials = tekken::specials(),
             .spelling = tekken::spelling(),
             .spellings = {tekken::spelling()}},
            {.name = "qwen2",
             .pattern = qwen2::pattern(),
             .specials = qwen2::specials(),
             .spelling = qwen2::spelling(),
             .spellings = qwen2::spellings()},
            {.name = "starcoder",
             .pattern = starcoder::pattern(),
             .specials = starcoder::specials(),
             .spelling = starcoder::spelling(),
             .spellings = {starcoder::spelling()}},
            {.name = "deepseek_v3",
             .pattern = deepseek_v3::pattern(),
             .specials = deepseek_v3::specials(),
             .spelling = deepseek_v3::spelling(),
             .spellings = {deepseek_v3::spelling()}},
            {.name = "deepseek_coder",
             .pattern = deepseek_coder::pattern(),
             .specials = deepseek_coder::specials(),
             .spelling = deepseek_coder::spelling(),
             .spellings = {deepseek_coder::spelling()}}};
}

std::optional<Tokenizer> tokenizer(const std::string_view name)
{
    auto described{tokenizers()};

    const auto found{std::ranges::find(described, name, &Tokenizer::name)};

    if (found == described.end())
    {
        return std::nullopt;
    }

    return std::move(*found);
}

} // namespace matisse::lookup
