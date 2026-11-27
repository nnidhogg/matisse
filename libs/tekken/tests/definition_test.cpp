#include "matisse/load/definition.hpp"

#include <filesystem>
#include <format>
#include <fstream>
#include <gtest/gtest.h>
#include <string>
#include <string_view>
#include <unistd.h>
#include <vector>

#include "matisse/tekken/tokenizer.hpp"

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

    const auto name{std::format("matisse-tekken-{}-{}", test, ::getpid())};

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
 * @brief Returns a spelling as a JSON string's characters spell it, each backslash doubled.
 * @param spelling The spelling.
 * @return The JSON characters.
 */
std::string json_escaped(const std::string_view spelling)
{
    std::string out{};

    for (const auto character : spelling)
    {
        out += character == '\\' ? std::string{R"(\\)"} : std::string{character};
    }

    return out;
}

/**
 * @brief Returns a tokenizer.json in miniature as Tekken's files on the Hugging Face Hub are written: a Split on
 *        Tekken's spelling, isolated and not inverted, followed by a ByteLevel without its regex, the whole-piece
 *        lookup, and control tokens at the first ids, each with its entry in the vocabulary, which reads as the
 *        ordinary token at its id.
 * @return The text.
 */
std::string tekken_file()
{
    const auto spelling{json_escaped(matisse::tekken::spelling())};

    return std::format(
            R"({{"version": "1.0", "truncation": null, "padding": null,
                 "added_tokens": [{{"id": 0, "content": "<unk>", "special": true}},
                                  {{"id": 1, "content": "<s>", "special": true}},
                                  {{"id": 2, "content": "</s>", "special": true}}],
                 "normalizer": null,
                 "pre_tokenizer": {{"type": "Sequence", "pretokenizers": [
                     {{"type": "Split", "pattern": {{"Regex": "{}"}}, "behavior": "Isolated", "invert": false}},
                     {{"type": "ByteLevel", "add_prefix_space": false, "trim_offsets": true, "use_regex": false}}]}},
                 "post_processor": null, "decoder": {{"type": "ByteLevel"}},
                 "model": {{"type": "BPE", "dropout": null, "unk_token": null, "ignore_merges": true,
                            "byte_fallback": false, "vocab": {{"<unk>": 0, "<s>": 1, "</s>": 2, "a": 3, "b": 4,
                                                               "ab": 5}},
                            "merges": [["a", "b"]]}}}})",
            spelling);
}

} // namespace

TEST(Definition_test, Tekken_publishes_no_rank_file_so_its_special_tokens_of_one_are_none)
{
    EXPECT_TRUE(matisse::tekken::specials().empty());
}

TEST(Definition_test, A_tokenizer_json_written_as_tekken_s_reads_under_its_spelling_with_its_control_tokens)
{
    const auto path{written("tokenizer.json", tekken_file())};

    EXPECT_EQ(tokenizer_json_spelling(path), matisse::tekken::spelling());

    const auto [merge_rule, whole_piece_lookup, spellings, merges, specials, added, normalizer]{
            read_tokenizer_json(path, matisse::tekken::spelling())};

    EXPECT_EQ(merge_rule, Merge_rule::pairs);
    EXPECT_TRUE(whole_piece_lookup);
    EXPECT_EQ(spellings, (std::vector<std::string>{"<unk>", "<s>", "</s>", "a", "b", "ab"}));
    ASSERT_EQ(specials.size(), 3U);
    EXPECT_EQ(specials[1].spelling, "<s>");
    EXPECT_EQ(specials[1].id, 1U);
    EXPECT_TRUE(added.empty());
}
