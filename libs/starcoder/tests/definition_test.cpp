#include "matisse/load/definition.hpp"

#include <filesystem>
#include <format>
#include <fstream>
#include <gtest/gtest.h>
#include <string>
#include <string_view>
#include <unistd.h>
#include <vector>

#include "matisse/starcoder/tokenizer.hpp"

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

    const auto name{std::format("matisse-starcoder-{}-{}", test, ::getpid())};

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
 * @brief Returns a tokenizer.json in miniature as StarCoder2's on the Hugging Face Hub is written: a Digits with
 *        `individual_digits` followed by a ByteLevel with its regex, and two special tokens after the vocabulary.
 * @return The text.
 */
std::string starcoder_file()
{
    return R"({"version": "1.0", "truncation": null, "padding": null,
                 "added_tokens": [{"id": 3, "content": "<|endoftext|>", "special": true},
                                  {"id": 4, "content": "<fim_prefix>", "special": true}],
                 "normalizer": null,
                 "pre_tokenizer": {"type": "Sequence", "pretokenizers": [
                     {"type": "Digits", "individual_digits": true},
                     {"type": "ByteLevel", "add_prefix_space": false, "trim_offsets": true, "use_regex": true}]},
                 "post_processor": null, "decoder": {"type": "ByteLevel"},
                 "model": {"type": "BPE", "dropout": null, "unk_token": null, "ignore_merges": false,
                            "byte_fallback": false, "vocab": {"a": 0, "b": 1, "ab": 2},
                            "merges": [["a", "b"]]}})";
}

} // namespace

TEST(Definition_test, Starcoder_publishes_no_rank_file_so_its_special_tokens_of_one_are_none)
{
    EXPECT_TRUE(matisse::starcoder::specials().empty());
}

TEST(Definition_test, A_tokenizer_json_written_as_starcoder2_s_reads_under_starcoder_s_spelling_with_its_special_tokens)
{
    const auto path{written("tokenizer.json", starcoder_file())};

    EXPECT_EQ(tokenizer_json_spelling(path), matisse::starcoder::spelling());

    const auto [merge_rule, whole_piece_lookup, spellings, merges, specials, added, normalizer]{
            read_tokenizer_json(path, matisse::starcoder::spelling())};

    EXPECT_EQ(merge_rule, Merge_rule::pairs);
    EXPECT_FALSE(whole_piece_lookup);
    EXPECT_EQ(spellings, (std::vector<std::string>{"a", "b", "ab"}));
    ASSERT_EQ(specials.size(), 2U);
    EXPECT_EQ(specials[1].spelling, "<fim_prefix>");
    EXPECT_TRUE(added.empty());
}
