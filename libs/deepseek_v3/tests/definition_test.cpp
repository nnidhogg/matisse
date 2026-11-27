#include "matisse/load/definition.hpp"

#include <filesystem>
#include <format>
#include <fstream>
#include <gtest/gtest.h>
#include <string>
#include <string_view>
#include <unistd.h>
#include <vector>

#include "matisse/deepseek_v3/tokenizer.hpp"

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

    const auto name{std::format("matisse-deepseek_v3-{}-{}", test, ::getpid())};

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
 * @brief Returns a tokenizer.json in miniature as DeepSeek-V3's on the Hugging Face Hub is written: three Splits
 *        followed by a ByteLevel without its regex, the third Split's carriage return and line feed escaped as the file
 *        escapes them, and two special tokens after the vocabulary.
 * @return The text.
 */
std::string deepseek_v3_file()
{
    return R"({"version": "1.0", "truncation": null, "padding": null,
                 "added_tokens": [{"id": 3, "content": "<\uff5cbegin\u2581of\u2581sentence\uff5c>", "special": true},
                                  {"id": 4, "content": "<\uff5cfim\u2581hole\uff5c>", "special": true}],
                 "normalizer": {"type": "Sequence", "normalizers": []},
                 "pre_tokenizer": {"type": "Sequence", "pretokenizers": [
                     {"type": "Split", "pattern": {"Regex": "\\p{N}{1,3}"}, "behavior": "Isolated", "invert": false},
                     {"type": "Split", "pattern": {"Regex": "[\u4e00-\u9fa5\u3040-\u309f\u30a0-\u30ff]+"},
                      "behavior": "Isolated", "invert": false},
                     {"type": "Split", "pattern": {"Regex":
                      "[!\"#$%&'()*+,\\-./:;<=>?@\\[\\\\\\]^_`{|}~][A-Za-z]+|[^\r\n\\p{L}\\p{P}\\p{S}]?[\\p{L}\\p{M}]+| ?[\\p{P}\\p{S}]+[\r\n]*|\\s*[\r\n]+|\\s+(?!\\S)|\\s+"},
                      "behavior": "Isolated", "invert": false},
                     {"type": "ByteLevel", "add_prefix_space": false, "trim_offsets": true, "use_regex": false}]},
                 "post_processor": null, "decoder": {"type": "ByteLevel"},
                 "model": {"type": "BPE", "dropout": null, "unk_token": null, "ignore_merges": false,
                            "byte_fallback": false, "vocab": {"a": 0, "b": 1, "ab": 2},
                            "merges": [["a", "b"]]}})";
}

} // namespace

TEST(Definition_test, Deepseek_v3_publishes_no_rank_file_so_its_special_tokens_of_one_are_none)
{
    EXPECT_TRUE(matisse::deepseek_v3::specials().empty());
}

TEST(Definition_test,
     A_tokenizer_json_written_as_deepseek_v3_s_reads_under_deepseek_v3_s_spelling_with_its_special_tokens)
{
    const auto path{written("tokenizer.json", deepseek_v3_file())};

    EXPECT_EQ(tokenizer_json_spelling(path), matisse::deepseek_v3::spelling());

    const auto [merge_rule, whole_piece_lookup, spellings, merges, specials, added, normalizer]{
            read_tokenizer_json(path, matisse::deepseek_v3::spelling())};

    EXPECT_EQ(merge_rule, Merge_rule::pairs);
    EXPECT_FALSE(whole_piece_lookup);
    EXPECT_EQ(spellings, (std::vector<std::string>{"a", "b", "ab"}));
    ASSERT_EQ(specials.size(), 2U);
    EXPECT_EQ(specials[1].spelling, "<\uFF5Cfim\u2581hole\uFF5C>");
    EXPECT_TRUE(added.empty());
}
