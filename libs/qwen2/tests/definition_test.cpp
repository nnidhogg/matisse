#include "matisse/load/definition.hpp"

#include <filesystem>
#include <format>
#include <fstream>
#include <gtest/gtest.h>
#include <string>
#include <string_view>
#include <unistd.h>
#include <vector>

#include "matisse/qwen2/tokenizer.hpp"

using namespace matisse::load;

namespace
{
/**
 * @brief Returns the directory a test writes its files into, one per test and process.
 * @return The directory, created.
 */
std::filesystem::path scratch()
{
    const std::string_view test{testing::UnitTest::GetInstance()->current_test_info()->name()};

    const auto name{std::format("matisse-qwen2-{}-{}", test, ::getpid())};

    const auto dir{std::filesystem::temp_directory_path() / name};

    std::filesystem::create_directories(dir);

    return dir;
}

/**
 * @brief Writes a file into the test's directory.
 * @param name The file's name.
 * @param text The file's bytes.
 * @return The file's path.
 */
std::filesystem::path written(const std::string_view name, const std::string_view text)
{
    const auto path{scratch() / name};

    std::ofstream{path, std::ios::binary} << text;

    return path;
}

/**
 * @brief Returns a spelling as a JSON string's characters spell it, each backslash doubled and a raw carriage return
 *        and line feed escaped.
 * @param spelling The spelling.
 * @return The JSON characters.
 */
std::string json_escaped(const std::string_view spelling)
{
    std::string out{};

    for (const auto character : spelling)
    {
        switch (character)
        {
        case '\\':
            out += R"(\\)";
            break;
        case '\r':
            out += R"(\r)";
            break;
        case '\n':
            out += R"(\n)";
            break;
        default:
            out += character;
        }
    }

    return out;
}

/**
 * @brief Returns a tokenizer.json in miniature as Qwen2's files on the Hugging Face Hub are written: a Split on a
 *        spelling of Qwen2's pattern, isolated and not inverted, followed by a ByteLevel without its regex, and a
 *        special token and an added token that is not special after the vocabulary.
 * @param spelling The spelling.
 * @return The text.
 */
std::string qwen2_file(const std::string_view spelling)
{
    return std::format(
            R"({{"version": "1.0", "truncation": null, "padding": null,
                 "added_tokens": [{{"id": 3, "content": "<|endoftext|>", "special": true}},
                                  {{"id": 4, "content": "<tool_call>", "special": false}}],
                 "normalizer": null,
                 "pre_tokenizer": {{"type": "Sequence", "pretokenizers": [
                     {{"type": "Split", "pattern": {{"Regex": "{}"}}, "behavior": "Isolated", "invert": false}},
                     {{"type": "ByteLevel", "add_prefix_space": false, "trim_offsets": true, "use_regex": false}}]}},
                 "post_processor": null, "decoder": {{"type": "ByteLevel"}},
                 "model": {{"type": "BPE", "dropout": null, "unk_token": null, "ignore_merges": false,
                            "byte_fallback": false, "vocab": {{"a": 0, "b": 1, "ab": 2}},
                            "merges": [["a", "b"]]}}}})",
            json_escaped(spelling));
}

} // namespace

TEST(Definition_test, Qwen2_publishes_no_rank_file_so_its_special_tokens_of_one_are_none)
{
    EXPECT_TRUE(matisse::qwen2::specials().empty());
}

TEST(Definition_test, A_tokenizer_json_written_as_qwen2_s_reads_under_its_spelling_with_its_added_tokens)
{
    const auto text{qwen2_file(matisse::qwen2::spelling())};

    const auto path{written("tokenizer.json", text)};

    EXPECT_EQ(tokenizer_json_spelling(path), matisse::qwen2::spelling());

    const auto [merge_rule, whole_piece_lookup, spellings, merges, specials, added, normalizer]{
            read_tokenizer_json(path, matisse::qwen2::spelling())};

    EXPECT_EQ(merge_rule, Merge_rule::pairs);
    EXPECT_FALSE(whole_piece_lookup);
    EXPECT_EQ(spellings, (std::vector<std::string>{"a", "b", "ab"}));
    ASSERT_EQ(specials.size(), 1U);
    EXPECT_EQ(specials[0].spelling, "<|endoftext|>");
    ASSERT_EQ(added.size(), 1U);
    EXPECT_EQ(added[0].id, 4U);
}

TEST(Definition_test, Every_spelling_qwen2_lists_reads_a_tokenizer_json_written_under_it_the_published_one_first)
{
    const auto listed{matisse::qwen2::spellings()};

    ASSERT_EQ(listed.size(), 3U);
    EXPECT_EQ(listed[0], matisse::qwen2::spelling());
    EXPECT_TRUE(listed[1].contains('\r') && listed[1].contains('\n'));
    EXPECT_TRUE(listed[2].contains("]++"));

    for (const auto spelling : listed)
    {
        const auto path{written("tokenizer.json", qwen2_file(spelling))};

        EXPECT_EQ(tokenizer_json_spelling(path), spelling);

        const auto [merge_rule, whole_piece_lookup, spellings, merges, specials, added, normalizer]{
                read_tokenizer_json(path, spelling)};

        EXPECT_EQ(spellings, (std::vector<std::string>{"a", "b", "ab"}));
        EXPECT_EQ(added.size(), 1U);
    }
}
