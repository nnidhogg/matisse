#include "matisse/load/definition.hpp"

#include <array>
#include <cstdint>
#include <filesystem>
#include <format>
#include <fstream>
#include <gtest/gtest.h>
#include <stdexcept>
#include <string>
#include <string_view>
#include <tuple>
#include <unistd.h>
#include <utility>
#include <vector>

using namespace matisse::load;

namespace
{
/**
 * @brief GPT-2's pattern as encoder.py spells it, which a ByteLevel pre-tokenizer applies with its regex.
 */
constexpr std::string_view gpt2_spelling{
        R"('s|'t|'re|'ve|'m|'ll|'d| ?\p{L}+| ?\p{N}+| ?[^\s\p{L}\p{N}]+|\s+(?!\S)|\s+)"};

/**
 * @brief StarCoder's pre-tokenizer as one pattern, as starcoder::spelling() spells it, which a Digits with
 *        `individual_digits` followed by a ByteLevel with its regex applies.
 */
constexpr std::string_view starcoder_spelling{
        R"('s|'t|'re|'ve|'m|'ll|'d| ?\p{L}+|\p{N}| ?[^\s\p{L}\p{N}]+|\s+(?![^\s\p{N}])|\s+)"};

/**
 * @brief StarCoder's pre-tokenizer as its tokenizer.json files write it, a Digits with `individual_digits` followed by
 *        a ByteLevel with its regex.
 */
constexpr std::string_view digits_byte_level{R"({"type": "Sequence", "pretokenizers": [
        {"type": "Digits", "individual_digits": true},
        {"type": "ByteLevel", "add_prefix_space": false, "trim_offsets": true, "use_regex": true}]})"};

/**
 * @brief DeepSeek-V3's three Splits as deepseek_v3::spelling() spells them, each regex as its file holds it, a line
 *        feed between two of them.
 */
constexpr std::string_view deepseek_v3_spelling{
        "\\p{N}{1,3}\n"
        "[\u4E00-\u9FA5\u3040-\u309F\u30A0-\u30FF]+\n"
        R"([!"#$%&'()*+,\-./:;<=>?@\[\\\]^_`{|}~][A-Za-z]+|)"
        "[^\r\n\\p{L}\\p{P}\\p{S}]?[\\p{L}\\p{M}]+| ?[\\p{P}\\p{S}]+[\r\n]*|\\s*[\r\n]+|\\s+(?!\\S)|\\s+"};

/**
 * @brief DeepSeek-V3's pre-tokenizer as its tokenizer.json files write it, three Splits followed by a ByteLevel without
 *        its regex.
 */
constexpr std::string_view deepseek_v3_splits{R"({"type": "Sequence", "pretokenizers": [
        {"type": "Split", "pattern": {"Regex": "\\p{N}{1,3}"}, "behavior": "Isolated", "invert": false},
        {"type": "Split", "pattern": {"Regex": "[\u4e00-\u9fa5\u3040-\u309f\u30a0-\u30ff]+"}, "behavior": "Isolated",
         "invert": false},
        {"type": "Split", "pattern": {"Regex":
         "[!\"#$%&'()*+,\\-./:;<=>?@\\[\\\\\\]^_`{|}~][A-Za-z]+|[^\r\n\\p{L}\\p{P}\\p{S}]?[\\p{L}\\p{M}]+| ?[\\p{P}\\p{S}]+[\r\n]*|\\s*[\r\n]+|\\s+(?!\\S)|\\s+"},
         "behavior": "Isolated", "invert": false},
        {"type": "ByteLevel", "add_prefix_space": false, "trim_offsets": true, "use_regex": false}]})"};

/**
 * @brief DeepSeek Coder's four Splits and its Digits as deepseek_coder::spelling() spells them, each regex as its file
 *        holds it and the Digits as a Digits of single digits, a line feed between two of them.
 */
constexpr std::string_view deepseek_coder_spelling{
        "[\r\n]\n"
        R"(\s?\p{L}+)"
        "\n"
        R"(\s?\p{P}+)"
        "\n"
        "[\u4E00-\u9FA5\u0800-\u4E00\uAC00-\uD7FF]+\n"
        "a Digits of single digits"};

/**
 * @brief DeepSeek Coder's pre-tokenizer as its tokenizer.json files write it, four Splits and a Digits with
 *        `individual_digits` followed by a ByteLevel without its regex.
 */
constexpr std::string_view deepseek_coder_splits{R"({"type": "Sequence", "pretokenizers": [
        {"type": "Split", "pattern": {"Regex": "[\r\n]"}, "behavior": "Isolated", "invert": false},
        {"type": "Split", "pattern": {"Regex": "\\s?\\p{L}+"}, "behavior": "Isolated", "invert": false},
        {"type": "Split", "pattern": {"Regex": "\\s?\\p{P}+"}, "behavior": "Isolated", "invert": false},
        {"type": "Split", "pattern": {"Regex": "[\u4e00-\u9fa5\u0800-\u4e00\uac00-\ud7ff]+"}, "behavior": "Isolated",
         "invert": false},
        {"type": "Digits", "individual_digits": true},
        {"type": "ByteLevel", "add_prefix_space": false, "trim_offsets": true, "use_regex": false}]})"};

/**
 * @brief A pattern's spelling for the Split pre-tokenizers of the tests.
 */
constexpr std::string_view split_spelling{R"(\p{L}+|\p{N}{1,3}|\s+(?!\S)|\s+|[^\s\p{L}\p{N}]+)"};

/**
 * @brief The members of a small tokenizer.json, each as JSON text, which a test replaces one at a time: a GPT-2 file in
 *        miniature, its vocabulary spelled under the byte map and its special token in the vocabulary as GPT-2's is.
 */
struct Tokenizer_json_parts
{
    /**
     * @brief The normalizer.
     */
    std::string normalizer{"null"};

    /**
     * @brief The pre-tokenizer.
     */
    std::string pre_tokenizer{R"({"type": "ByteLevel", "add_prefix_space": false, "trim_offsets": true})"};

    /**
     * @brief The post-processor.
     */
    std::string post_processor{R"({"type": "ByteLevel", "add_prefix_space": true, "trim_offsets": false})"};

    /**
     * @brief The added tokens.
     */
    std::string added_tokens{R"([{"id": 6, "content": "<|end|>", "special": true, "single_word": false,
                                  "lstrip": false, "rstrip": false, "normalized": true}])"};

    /**
     * @brief The model.
     */
    std::string model{R"({"dropout": null, "unk_token": null, "continuing_subword_prefix": "",
                          "end_of_word_suffix": "", "fuse_unk": false,
                          "vocab": {"a": 0, "b": 1, "Ġ": 2, "ab": 3, "Ġab": 4, "Ã©": 5, "<|end|>": 6},
                          "merges": ["a b", "Ġ ab"]})"};

    /**
     * @brief The truncation.
     */
    std::string truncation{"null"};
};

/**
 * @brief Returns the directory a test writes its files into, one per test and process.
 * @return The directory, created.
 */
std::filesystem::path scratch()
{
    const std::string_view test{testing::UnitTest::GetInstance()->current_test_info()->name()};

    const auto name{std::format("matisse-load-{}-{}", test, ::getpid())};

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
 * @brief Returns a text with every line feed replaced, for writing a file's line ends another way.
 * @param text The text, its lines ended by `\n`.
 * @param line_end What ends each line instead.
 * @return The text with its line ends replaced.
 */
std::string with_line_ends(const std::string_view text, const std::string_view line_end)
{
    std::string out{};

    for (const auto byte : text)
    {
        out += byte == '\n' ? std::string{line_end} : std::string{byte};
    }

    return out;
}

/**
 * @brief Returns the UTF-8 encoding of a code point.
 * @param point The code point, a Unicode scalar value.
 * @return Its one to four bytes.
 */
std::string utf8_of(const char32_t point)
{
    std::string bytes{};

    if (point < 0x80)
    {
        bytes += static_cast<char>(point);
    }
    else if (point < 0x800)
    {
        bytes += static_cast<char>(0xC0U | (point >> 6U));
        bytes += static_cast<char>(0x80U | (point & 0x3FU));
    }
    else if (point < 0x10000)
    {
        bytes += static_cast<char>(0xE0U | (point >> 12U));
        bytes += static_cast<char>(0x80U | ((point >> 6U) & 0x3FU));
        bytes += static_cast<char>(0x80U | (point & 0x3FU));
    }
    else
    {
        bytes += static_cast<char>(0xF0U | (point >> 18U));
        bytes += static_cast<char>(0x80U | ((point >> 12U) & 0x3FU));
        bytes += static_cast<char>(0x80U | ((point >> 6U) & 0x3FU));
        bytes += static_cast<char>(0x80U | (point & 0x3FU));
    }

    return bytes;
}

/**
 * @brief Returns the members of an encoder.json that spell every byte but those given, each under GPT-2's byte map at
 *        the next id from a first, so that a file whose other tokens spell those bytes holds every byte as a token, as
 *        read_gpt2() requires.
 * @param held The bytes the file's other tokens spell alone.
 * @param first The id of the first member.
 * @return The members, each led by a comma.
 */
std::string other_bytes(const std::string_view held, const std::size_t first)
{
    const auto printable{[](const unsigned byte) {
        return (byte >= 0x21U && byte <= 0x7EU) || (byte >= 0xA1U && byte <= 0xACU) || (byte >= 0xAEU && byte <= 0xFFU);
    }};

    std::string members{};

    auto id{first};

    char32_t next{0x100};

    for (unsigned byte{0}; byte < 256; ++byte)
    {
        const auto character{printable(byte) ? char32_t{byte} : next++};

        if (held.contains(static_cast<char>(byte)))
        {
            continue;
        }

        const auto spelled{
                byte == '"' || byte == '\\' ? std::string{'\\'} + static_cast<char>(byte) : utf8_of(character)};

        members += std::format(R"(, "{}": {})", spelled, id++);
    }

    return members;
}

/**
 * @brief Returns the merges of a definition as pairs of their parts, in rank order.
 * @param definition The definition.
 * @return Every merge's left and right part.
 */
std::vector<std::pair<std::string, std::string>> parts_of(const Definition& definition)
{
    std::vector<std::pair<std::string, std::string>> parts{};

    for (const auto& [left, right] : definition.merges)
    {
        parts.emplace_back(left, right);
    }

    return parts;
}

/**
 * @brief Returns the refusal read_gpt2() makes of an encoder.json and a vocab.bpe, empty when it makes none.
 * @param encoder The bytes of encoder.json.
 * @param vocab The bytes of vocab.bpe.
 * @return The refusal's message.
 */
std::string gpt2_refusal(const std::string_view encoder, const std::string_view vocab)
{
    try
    {
        std::ignore = read_gpt2(written("encoder.json", encoder), written("vocab.bpe", vocab));
    }
    catch (const std::invalid_argument& refusal)
    {
        return refusal.what();
    }

    return {};
}

/**
 * @brief Returns the refusal read_tiktoken() makes of a rank file, empty when it makes none.
 * @param text The bytes of the rank file.
 * @return The refusal's message.
 */
std::string tiktoken_refusal(const std::string_view text)
{
    try
    {
        std::ignore = read_tiktoken(written("ranks.tiktoken", text), {});
    }
    catch (const std::invalid_argument& refusal)
    {
        return refusal.what();
    }

    return {};
}

/**
 * @brief Returns the text of a tokenizer.json of its members.
 * @param parts The members.
 * @return The text.
 */
std::string text_of(const Tokenizer_json_parts& parts)
{
    return std::format(
            R"({{"version": "1.0", "truncation": {}, "padding": null, "added_tokens": {}, "normalizer": {},
                 "pre_tokenizer": {}, "post_processor": {}, "decoder": {{"type": "ByteLevel"}}, "model": {}}})",
            parts.truncation, parts.added_tokens, parts.normalizer, parts.pre_tokenizer, parts.post_processor,
            parts.model);
}

/**
 * @brief Returns the pre-tokenizer of a Split on a spelling followed by a ByteLevel without its regex, as JSON text.
 * @param spelling The Split's pattern, as JSON spells it.
 * @param behavior The Split's behavior.
 * @param invert The Split's invert.
 * @return The pre-tokenizer.
 */
std::string split_of(const std::string_view spelling, const std::string_view behavior, const std::string_view invert)
{
    return std::format(
            R"({{"type": "Sequence", "pretokenizers": [
                   {{"type": "Split", "pattern": {{"Regex": "{}"}}, "behavior": "{}", "invert": {}}},
                   {{"type": "ByteLevel", "add_prefix_space": false, "trim_offsets": true, "use_regex": false}}]}})",
            spelling, behavior, invert);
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
 * @brief Returns the refusal read_tokenizer_json() makes of a file, empty when it makes none.
 * @param text The file's bytes.
 * @param published The published spelling the file is read under.
 * @return The refusal's message.
 */
std::string tokenizer_json_refusal(const std::string_view text, const std::string_view published = gpt2_spelling)
{
    try
    {
        std::ignore = read_tokenizer_json(written("tokenizer.json", text), published);
    }
    catch (const std::invalid_argument& refusal)
    {
        return refusal.what();
    }

    return {};
}

} // namespace

TEST(Definition_test, Read_gpt2_undoes_the_byte_map_in_the_spellings_and_the_merges)
{
    const auto members{R"("a": 0, "Ġ": 1, "Ġa": 2, "\"": 3, "Ã©": 4)" + other_bytes("a \"", 5)};
    const auto encoder{written("encoder.json", "{" + members + "}")};
    const auto vocab{written("vocab.bpe", "#version: 0.2\nĠ a\nÃ ©\n")};

    const auto [merge_rule, whole_piece_lookup, spellings, merges, specials, added, normalizer]{
            read_gpt2(encoder, vocab)};

    EXPECT_EQ(merge_rule, Merge_rule::pairs);
    EXPECT_FALSE(whole_piece_lookup);
    ASSERT_EQ(spellings.size(), 258U);
    EXPECT_EQ(
            (std::vector<std::string>{spellings.begin(), spellings.begin() + 5}),
            (std::vector<std::string>{"a", " ", " a", R"(")", "\xC3\xA9"}));
    ASSERT_EQ(merges.size(), 2U);
    EXPECT_EQ(merges[0].left, " ");
    EXPECT_EQ(merges[0].right, "a");
    EXPECT_EQ(merges[1].left, "\xC3");
    EXPECT_EQ(merges[1].right, "\xA9");
    EXPECT_TRUE(specials.empty());
}

TEST(Definition_test, Read_gpt2_drops_the_text_after_the_last_newline_of_the_merges_as_encoder_py_does)
{
    const auto encoder{written("encoder.json", R"({"a": 0, "b": 1)" + other_bytes("ab", 2) + "}")};
    const auto vocab{written("vocab.bpe", "#version: 0.2\na b\nb a")};

    const auto definition{read_gpt2(encoder, vocab)};

    ASSERT_EQ(definition.merges.size(), 1U);
    EXPECT_EQ(definition.merges[0].left, "a");
}

TEST(Definition_test, Read_gpt2_reads_cr_and_crlf_line_ends_as_line_feeds_as_python_s_text_mode_does)
{
    // The text after the last line end is dropped in every form, as encoder.py drops it after the last newline.
    const auto encoder{"{\n \"a\": 0,\n \"b\": 1" + other_bytes("ab", 2) + "\n}\n"};
    constexpr std::string_view vocab{"#version: 0.2\nĠ a\nÃ ©\na b\nb a"};

    const auto lf{read_gpt2(written("encoder.json", encoder), written("vocab.bpe", vocab))};

    ASSERT_EQ(lf.merges.size(), 3U);

    for (const std::string_view line_end : {"\r", "\r\n"})
    {
        const auto encoder_path{written("encoder.json", with_line_ends(encoder, line_end))};
        const auto vocab_path{written("vocab.bpe", with_line_ends(vocab, line_end))};

        const auto read{read_gpt2(encoder_path, vocab_path)};

        EXPECT_EQ(read.spellings, lf.spellings) << line_end.size();
        EXPECT_EQ(parts_of(read), parts_of(lf)) << line_end.size();
    }
}

TEST(Definition_test, Read_gpt2_refuses_ids_that_are_not_dense_from_zero)
{
    const auto beyond{gpt2_refusal(R"({"a": 0, "b": 2})", "#version: 0.2\n")};
    const auto repeated{gpt2_refusal(R"({"a": 0, "b": 0})", "#version: 0.2\n")};

    EXPECT_TRUE(beyond.contains("are not dense from zero: 2 tokens, and the id 2")) << beyond;
    EXPECT_TRUE(repeated.contains("are not dense from zero: 2 tokens, and the id 0")) << repeated;
}

TEST(Definition_test, Read_gpt2_refuses_an_empty_token)
{
    const auto refusal{gpt2_refusal(R"({"a": 0, "": 1})", "#version: 0.2\n")};

    EXPECT_TRUE(refusal.contains("holds an empty token at byte 9")) << refusal;
}

TEST(Definition_test, Read_gpt2_refuses_a_character_the_byte_map_does_not_carry)
{
    const auto escaped{gpt2_refusal(R"({"ń": 0})", "#version: 0.2\n")};
    const auto raw{gpt2_refusal(R"({"a b": 0})", "#version: 0.2\n")};
    const auto merged{gpt2_refusal(R"({"a": 0})", "#version: 0.2\na \xC5\x84\n")};

    EXPECT_TRUE(escaped.contains("at byte 2 holds U+0144, which GPT-2's byte map does not carry")) << escaped;
    EXPECT_TRUE(raw.contains("at byte 3 holds U+0020")) << raw;
    EXPECT_TRUE(merged.contains("line 2 of")) << merged;
    EXPECT_TRUE(merged.contains("holds U+0144")) << merged;
}

TEST(Definition_test, Read_gpt2_refuses_bytes_that_are_not_utf_8_before_undoing_the_byte_map)
{
    const auto overlong{gpt2_refusal("{\"\xC1\xA1\":0}", "#version: 0.2\n")};
    const auto merged{gpt2_refusal(R"({"a": 0})", "#version: 0.2\na \xC5\n")};

    EXPECT_TRUE(overlong.contains("at byte 2 holds bytes that are not UTF-8")) << overlong;
    EXPECT_TRUE(merged.contains("at byte 16 holds bytes that are not UTF-8")) << merged;
}

TEST(Definition_test, Read_gpt2_refuses_a_merge_file_not_utf_8_in_its_version_line_or_tail_as_python_s_text_mode_does)
{
    const auto header{gpt2_refusal(R"({"a": 0, "b": 1})", "#version: 0.2 \xFF\na b\n")};
    const auto tail{gpt2_refusal(R"({"a": 0, "b": 1})", "#version: 0.2\na b\ntail \xC5")};

    EXPECT_TRUE(header.contains("at byte 14 holds bytes that are not UTF-8")) << header;
    EXPECT_TRUE(tail.contains("at byte 23 holds bytes that are not UTF-8")) << tail;
    EXPECT_TRUE(gpt2_refusal(R"({"a": 0, "b": 1)" + other_bytes("ab", 2) + "}", "#version: 0.2\na b\ntail").empty());
}

TEST(Definition_test, Read_gpt2_refuses_a_merge_line_that_is_not_two_parts)
{
    const auto refusal{gpt2_refusal(R"({"a": 0})", "#version: 0.2\na a\na\n")};

    EXPECT_TRUE(refusal.contains("line 3 of")) << refusal;
    EXPECT_TRUE(refusal.contains("is not a merge, two parts separated by white space")) << refusal;
}

TEST(Definition_test, Read_gpt2_splits_a_merge_line_at_the_white_space_python_s_str_split_splits_at)
{
    // The code points c from 0 to 0x10FFFF for which ("a" + chr(c) + "b").split() is ["a", "b"] under Python 3.12.3,
    // which are those for which chr(c).isspace() holds and those CPython 3.12's _PyUnicode_IsWhitespace() lists.
    constexpr std::array<char32_t, 29> white_space{0x0009, 0x000A, 0x000B, 0x000C, 0x000D, 0x001C, 0x001D, 0x001E,
                                                   0x001F, 0x0020, 0x0085, 0x00A0, 0x1680, 0x2000, 0x2001, 0x2002,
                                                   0x2003, 0x2004, 0x2005, 0x2006, 0x2007, 0x2008, 0x2009, 0x200A,
                                                   0x2028, 0x2029, 0x202F, 0x205F, 0x3000};

    const auto encoder{written("encoder.json", R"({"a": 0, "b": 1)" + other_bytes("ab", 2) + "}")};

    for (const auto point : white_space)
    {
        // A line feed or a carriage return ends the line first, as Python's text mode and encoder.py read it.
        if (point == U'\n' || point == U'\r')
        {
            continue;
        }

        const auto vocab{written("vocab.bpe", std::format("#version: 0.2\na{}b\n", utf8_of(point)))};

        const auto definition{read_gpt2(encoder, vocab)};

        EXPECT_EQ(parts_of(definition), (std::vector<std::pair<std::string, std::string>>{{"a", "b"}}))
                << static_cast<std::uint32_t>(point);
    }

    // A run of separators is one, and those before the first part and after the last are dropped.
    const auto runs{read_gpt2(encoder, written("vocab.bpe", "#version: 0.2\n\u3000a\u2028\x1C\tb\u0085\n"))};

    EXPECT_EQ(parts_of(runs), (std::vector<std::pair<std::string, std::string>>{{"a", "b"}}));
}

TEST(Definition_test, Read_gpt2_reads_a_character_python_s_str_split_does_not_split_at_into_the_part)
{
    // Code points beside the white space that str.split() keeps in the part: controls, U+180E, a space before Unicode
    // 6.3, the zero-width space and joiner, the bidirectional embeddings, the word joiner, the ideographic comma, the
    // byte order mark and the last code point. The byte map carries none of them, so the part holding one is refused.
    constexpr std::array<char32_t, 23> kept{0x0000, 0x0008, 0x000E, 0x001B, 0x0084, 0x0086, 0x009F,  0x167F,
                                            0x1681, 0x180E, 0x1FFF, 0x200B, 0x200D, 0x2027, 0x202A,  0x202E,
                                            0x2030, 0x205E, 0x2060, 0x2FFF, 0x3001, 0xFEFF, 0x10FFFF};

    for (const auto point : kept)
    {
        const auto vocab{std::format("#version: 0.2\na{}b\n", utf8_of(point))};

        const auto refusal{gpt2_refusal(R"({"a": 0, "b": 1})", vocab)};

        const auto expected{std::format(
                "line 2 of {} holds U+{:04X}, which GPT-2's byte map does not carry",
                (scratch() / "vocab.bpe").string(), static_cast<std::uint32_t>(point))};

        EXPECT_TRUE(refusal.contains(expected)) << static_cast<std::uint32_t>(point) << ": " << refusal;
    }

    // A character the byte map carries is read into the part, so the line is one part.
    for (const std::string_view line : {"a!b", "a\u00A1b", "a\u0100b", "a\u0120b"})
    {
        const auto refusal{gpt2_refusal(R"({"a": 0, "b": 1})", std::format("#version: 0.2\n{}\n", line))};

        EXPECT_TRUE(refusal.contains("is not a merge, two parts separated by white space")) << line << ": " << refusal;
    }
}

TEST(Definition_test, Read_gpt2_refuses_a_merge_line_of_white_space_alone_or_of_three_parts_split_outside_ascii)
{
    for (const std::string_view line : {"", "\u3000", "\u2028 \u0085", "a\u3000b\u2029a", "x\x1Cy\x1Fz"})
    {
        const auto refusal{gpt2_refusal(R"({"a": 0, "b": 1})", std::format("#version: 0.2\n{}\n", line))};

        EXPECT_TRUE(refusal.contains("line 2 of")) << line << ": " << refusal;
        EXPECT_TRUE(refusal.contains("is not a merge, two parts separated by white space")) << line << ": " << refusal;
    }
}

TEST(Definition_test, Read_gpt2_refuses_a_merge_whose_part_a_later_merge_forms_since_the_two_pair_rules_differ_there)
{
    // Under (ab, a) then (a, b), encoder.py's pass gives ab ab on abab and one join at a time aba b.
    const auto later{gpt2_refusal(R"({"a": 0, "b": 1})", "#version: 0.2\nab a\na b\n")};
    const auto earlier{gpt2_refusal(R"({"a": 0, "b": 1)" + other_bytes("ab", 2) + "}", "#version: 0.2\na b\nab a\n")};

    EXPECT_TRUE(later.contains(R"(the merge ("ab", "a") at rank 0, line 2 of)")) << later;
    EXPECT_TRUE(later.contains(R"(has the part "ab", which the merge at rank 1 forms)")) << later;
    EXPECT_TRUE(earlier.empty()) << earlier;
}

TEST(Definition_test, Read_gpt2_refuses_a_part_whose_latest_forming_merge_comes_after_its_use)
{
    // abc is formed twice, by (a, bc) at rank 2 and (ab, c) at rank 4, and (abc, d) at rank 3 joins it in between.
    const auto refusal{gpt2_refusal(R"({"a": 0, "b": 1})", "#version: 0.2\na b\nb c\na bc\nabc d\nab c\n")};

    EXPECT_TRUE(refusal.contains(R"(the merge ("abc", "d") at rank 3, line 5 of)")) << refusal;
    EXPECT_TRUE(refusal.contains(R"(has the part "abc", which the merge at rank 4 forms)")) << refusal;
}

TEST(Definition_test, Read_gpt2_refuses_a_pair_listed_twice)
{
    const auto refusal{gpt2_refusal(R"({"a": 0, "b": 1})", "#version: 0.2\na b\nb a\na b\n")};

    EXPECT_TRUE(refusal.contains(R"(the merge ("a", "b") at rank 2, line 4 of)")) << refusal;
    EXPECT_TRUE(refusal.contains("repeats the merge at rank 0")) << refusal;
}

TEST(Definition_test, Read_gpt2_refuses_a_spelling_listed_twice)
{
    const auto refusal{gpt2_refusal(R"({"a": 0, "b": 1, "a": 2})", "#version: 0.2\n")};

    EXPECT_TRUE(refusal.contains("the token at id 2 of")) << refusal;
    EXPECT_TRUE(refusal.contains("repeats the spelling of the token at id 0")) << refusal;
}

TEST(Definition_test, Read_gpt2_refuses_an_encoder_that_is_not_one_flat_object_of_spellings_and_ids)
{
    const auto colon{gpt2_refusal(R"({"a" 0})", "#version: 0.2\n")};
    const auto id{gpt2_refusal(R"({"a": "0"})", "#version: 0.2\n")};
    const auto escape{gpt2_refusal(R"({"\q": 0})", "#version: 0.2\n")};
    const auto trailing{gpt2_refusal(R"({"a": 0} {})", "#version: 0.2\n")};

    EXPECT_TRUE(colon.contains("has no colon at byte 5")) << colon;
    EXPECT_TRUE(id.contains("has no id at byte 6")) << id;
    EXPECT_TRUE(escape.contains("has no JSON escape at byte 3")) << escape;
    EXPECT_TRUE(trailing.contains("has no end of the object at byte 9")) << trailing;
}

TEST(Definition_test, Read_gpt2_refuses_a_leading_zero_and_white_space_outside_json_s_four_as_python_s_json_does)
{
    const auto zero{gpt2_refusal(R"({"a":00})", "#version: 0.2\n")};
    const auto vertical_tab{gpt2_refusal("{\v\"a\":0}", "#version: 0.2\n")};

    EXPECT_TRUE(zero.contains("has no closing brace at byte 6")) << zero;
    EXPECT_TRUE(vertical_tab.contains("has no quoted spelling at byte 1")) << vertical_tab;
}

TEST(Definition_test, Read_gpt2_reads_an_id_spelled_minus_zero_as_zero_as_python_s_json_does)
{
    const auto vocab{written("vocab.bpe", "#version: 0.2\n")};

    const auto first_encoder{written("encoder.json", R"({"a": -0, "b": 1)" + other_bytes("ab", 2) + "}")};
    const auto first{read_gpt2(first_encoder, vocab)};
    const auto last_encoder{written("encoder.json", R"({"a": 1, "b":-0)" + other_bytes("ab", 2) + "}")};
    const auto last{read_gpt2(last_encoder, vocab)};

    EXPECT_EQ(
            (std::vector<std::string>{first.spellings.begin(), first.spellings.begin() + 2}),
            (std::vector<std::string>{"a", "b"}));
    EXPECT_EQ(
            (std::vector<std::string>{last.spellings.begin(), last.spellings.begin() + 2}),
            (std::vector<std::string>{"b", "a"}));

    // -0 is the id 0, so beside a 0 it repeats it.
    const auto repeated{gpt2_refusal(R"({"a": 0, "b": -0})", "#version: 0.2\n")};

    EXPECT_TRUE(repeated.contains("are not dense from zero: 2 tokens, and the id 0")) << repeated;
}

TEST(Definition_test, Read_gpt2_refuses_an_id_python_s_json_reads_as_negative_or_as_no_integer)
{
    // Python's json reads -1 as a negative integer, 1.0, 1e0 and -0.0 as floats, and refuses +0, - 0, 01 and -01; the
    // number's syntax stops before a fraction, an exponent or a second digit after a zero.
    const std::vector<std::pair<std::string_view, std::string_view>> refusals{
            {"-1", "has no id at byte 6"},
            {"+0", "has no id at byte 6"},
            {"- 0", "has no id at byte 6"},
            {"-", "has no id at byte 6"},
            {"01", "has no closing brace at byte 7"},
            {"-01", "has no closing brace at byte 8"},
            {"1.0", "has no closing brace at byte 7"},
            {"1e0", "has no closing brace at byte 7"},
            {"-0.0", "has no closing brace at byte 8"},
            {"-0e0", "has no closing brace at byte 8"}};

    for (const auto& [number, expected] : refusals)
    {
        const auto refusal{gpt2_refusal(std::format(R"({{"a": {}}})", number), "#version: 0.2\n")};

        EXPECT_TRUE(refusal.contains(expected)) << number << ": " << refusal;
    }
}

TEST(Definition_test, Read_gpt2_refuses_an_encoder_json_in_which_a_byte_utf_8_holds_is_no_token_naming_the_byte)
{
    // An empty object and a version line alone read as no tokens, which encoder.py takes until it meets a byte.
    const auto empty{gpt2_refusal(" { } ", "#version: 0.2\n")};

    const auto lacking{gpt2_refusal("{" + other_bytes("\xF1", 0).substr(1) + "}", "#version: 0.2\n")};

    // encoder.py never looks up C0, C1 or F5 to FF, which no well-formed UTF-8 holds.
    const auto unused{gpt2_refusal("{" + other_bytes("\xC0\xC1\xF5\xFF", 0).substr(1) + "}", "#version: 0.2\n")};

    EXPECT_TRUE(empty.contains(R"(the byte \x00 is no token of)")) << empty;
    EXPECT_TRUE(lacking.contains(R"(the byte \xF1 is no token of)")) << lacking;
    EXPECT_TRUE(unused.empty()) << unused;
}

TEST(Definition_test, The_readers_refuse_a_file_they_cannot_read)
{
    const auto missing{scratch() / "missing"};

    EXPECT_THROW(std::ignore = read_gpt2(missing, missing), std::runtime_error);
    EXPECT_THROW(std::ignore = read_tiktoken(missing, {}), std::runtime_error);

    try
    {
        std::ignore = read_tiktoken(missing, {});
    }
    catch (const std::runtime_error& refusal)
    {
        EXPECT_EQ(std::string_view{refusal.what()}, std::format("cannot read {}", missing.string()));
    }
}

TEST(Definition_test, Read_tiktoken_reads_the_ranks_as_ids_and_attaches_the_special_tokens_it_is_given)
{
    const auto path{written("ranks.tiktoken", "Ig== 1\nIQ== 0\n\nIGE= 2\r\n")};

    const std::vector<Special_token> given{{.spelling = "<|endoftext|>", .id = 3}, {.spelling = "<|end|>", .id = 4}};

    const auto [merge_rule, whole_piece_lookup, spellings, merges, specials, added, normalizer]{
            read_tiktoken(path, given)};

    EXPECT_EQ(merge_rule, Merge_rule::ranks);
    EXPECT_TRUE(whole_piece_lookup);
    EXPECT_EQ(spellings, (std::vector<std::string>{"!", "\"", " a"}));
    EXPECT_TRUE(merges.empty());
    ASSERT_EQ(specials.size(), 2U);
    EXPECT_EQ(specials[0].spelling, "<|endoftext|>");
    EXPECT_EQ(specials[0].id, 3U);
    EXPECT_EQ(specials[1].spelling, "<|end|>");
    EXPECT_EQ(specials[1].id, 4U);
}

TEST(Definition_test, Read_tiktoken_splits_lines_at_cr_and_crlf_as_python_s_bytes_splitlines_does)
{
    constexpr std::string_view ranks{"Ig== 1\nIQ== 0\n\nIGE= 2\n"};

    const auto lf{read_tiktoken(written("ranks.tiktoken", ranks), {})};

    ASSERT_EQ(lf.spellings.size(), 3U);

    for (const std::string_view line_end : {"\r", "\r\n"})
    {
        const auto ended{with_line_ends(ranks, line_end)};

        const auto read{read_tiktoken(written("ranks.tiktoken", ended), {})};

        EXPECT_EQ(read.spellings, lf.spellings) << line_end.size();

        const auto refusal{tiktoken_refusal(with_line_ends("Ig== 0\nIQ== 1 2\n", line_end))};

        EXPECT_TRUE(refusal.contains("line 2 of")) << line_end.size() << ": " << refusal;
    }
}

TEST(Definition_test, Read_tiktoken_refuses_a_line_that_is_not_a_base64_token_and_a_decimal_rank)
{
    for (const std::string_view line :
         {"IQ=", "I*== 1", "IQ==", "IQ== -1", "IQ== 1x", "IQ== 1 2", "==== 1", " ", "\t\v\f"})
    {
        const auto refusal{tiktoken_refusal(std::format("Ig== 0\n{}\n", line))};

        EXPECT_TRUE(refusal.contains("line 2 of")) << line << ": " << refusal;
        EXPECT_TRUE(refusal.contains("is not a base64 token and a decimal rank")) << line << ": " << refusal;
    }
}

TEST(Definition_test, Read_tiktoken_refuses_ranks_that_are_not_dense_from_zero)
{
    const auto beyond{tiktoken_refusal("IQ== 0\nIg== 2\n")};
    const auto repeated{tiktoken_refusal("IQ== 0\nIg== 0\n")};

    EXPECT_TRUE(beyond.contains("are not dense from zero: 2 tokens, and the rank 2")) << beyond;
    EXPECT_TRUE(repeated.contains("are not dense from zero: 2 tokens, and the rank 0")) << repeated;
}

TEST(Definition_test, Read_tiktoken_refuses_a_spelling_listed_twice)
{
    const auto refusal{tiktoken_refusal("IQ== 0\nIg== 1\nIQ== 2\n")};

    EXPECT_TRUE(refusal.contains("the token at rank 2 of")) << refusal;
    EXPECT_TRUE(refusal.contains("repeats the spelling of the token at rank 0")) << refusal;
}

TEST(Definition_test, Read_tokenizer_json_reads_gpt2_s_byte_level_pre_tokenizer_under_gpt2_s_spelling)
{
    const auto path{written("tokenizer.json", text_of({}))};

    const auto [merge_rule, whole_piece_lookup, spellings, merges, specials, added, normalizer]{
            read_tokenizer_json(path, gpt2_spelling)};

    EXPECT_EQ(merge_rule, Merge_rule::pairs);
    EXPECT_FALSE(whole_piece_lookup);
    EXPECT_EQ(spellings, (std::vector<std::string>{"a", "b", " ", "ab", " ab", "\xC3\xA9", "<|end|>"}));
    EXPECT_EQ(
            parts_of({.merges = merges}), (std::vector<std::pair<std::string, std::string>>{{"a", "b"}, {" ", "ab"}}));
    ASSERT_EQ(specials.size(), 1U);
    EXPECT_EQ(specials[0].spelling, "<|end|>");
    EXPECT_EQ(specials[0].id, 6U);
    EXPECT_EQ(tokenizer_json_spelling(path), gpt2_spelling);
}

TEST(Definition_test, Read_tokenizer_json_reads_a_split_on_the_published_spelling_isolated_or_removed_and_inverted)
{
    for (const auto& [behavior, invert] : {std::pair{"Isolated", "false"}, std::pair{"Removed", "true"}})
    {
        Tokenizer_json_parts parts{};

        parts.pre_tokenizer = split_of(json_escaped(split_spelling), behavior, invert);
        parts.model = R"({"type": "BPE", "ignore_merges": true, "byte_fallback": false,
                          "vocab": {"a": 0, "b": 1, "ab": 2}, "merges": [["a", "b"]]})";
        parts.added_tokens = R"([{"id": 3, "content": "<|end|>", "special": true}])";

        const auto path{written("tokenizer.json", text_of(parts))};

        const auto definition{read_tokenizer_json(path, split_spelling)};

        EXPECT_TRUE(definition.whole_piece_lookup) << behavior;
        EXPECT_EQ(definition.spellings, (std::vector<std::string>{"a", "b", "ab"})) << behavior;
        EXPECT_EQ(parts_of(definition), (std::vector<std::pair<std::string, std::string>>{{"a", "b"}})) << behavior;
        ASSERT_EQ(definition.specials.size(), 1U) << behavior;
        EXPECT_EQ(definition.specials[0].id, 3U) << behavior;
        EXPECT_EQ(tokenizer_json_spelling(path), split_spelling) << behavior;
    }
}

TEST(Definition_test, Read_tokenizer_json_reads_a_digits_and_a_byte_level_with_its_regex_under_starcoder_s_spelling)
{
    Tokenizer_json_parts parts{};

    parts.pre_tokenizer = digits_byte_level;

    const auto path{written("tokenizer.json", text_of(parts))};

    const auto [merge_rule, whole_piece_lookup, spellings, merges, specials, added, normalizer]{
            read_tokenizer_json(path, starcoder_spelling)};

    EXPECT_EQ(spellings.size(), 7U);
    ASSERT_EQ(specials.size(), 1U);
    EXPECT_EQ(specials[0].spelling, "<|end|>");
    EXPECT_EQ(tokenizer_json_spelling(path), starcoder_spelling);
}

TEST(Definition_test, Read_tokenizer_json_reads_deepseek_v3_s_and_deepseek_coder_s_splits_under_their_spellings)
{
    for (const auto& [pre_tokenizer, spelling] :
         {std::pair{deepseek_v3_splits, deepseek_v3_spelling},
          std::pair{deepseek_coder_splits, deepseek_coder_spelling}})
    {
        Tokenizer_json_parts parts{};

        parts.pre_tokenizer = pre_tokenizer;

        const auto path{written("tokenizer.json", text_of(parts))};

        const auto [merge_rule, whole_piece_lookup, spellings, merges, specials, added, normalizer]{
                read_tokenizer_json(path, spelling)};

        EXPECT_EQ(spellings.size(), 7U) << spelling;
        ASSERT_EQ(specials.size(), 1U) << spelling;
        EXPECT_EQ(specials[0].spelling, "<|end|>") << spelling;
        EXPECT_EQ(tokenizer_json_spelling(path), spelling);
    }
}

TEST(Definition_test, Read_tokenizer_json_reads_a_byte_level_without_its_regex_alone_under_the_empty_spelling)
{
    Tokenizer_json_parts parts{};

    parts.pre_tokenizer = R"({"type": "ByteLevel", "add_prefix_space": false, "use_regex": false})";

    const auto path{written("tokenizer.json", text_of(parts))};

    const auto [merge_rule, whole_piece_lookup, spellings, merges, specials, added, normalizer]{
            read_tokenizer_json(path, "")};

    EXPECT_EQ(spellings.size(), 7U);
    EXPECT_EQ(tokenizer_json_spelling(path), "");
}

TEST(Definition_test, Read_tokenizer_json_orders_the_special_tokens_by_id_and_reads_their_entries_as_ordinary_tokens)
{
    Tokenizer_json_parts parts{};

    // Xenova's conversion lists a special token of the vocabulary after one of a greater id, and Llama 3's special
    // tokens stand outside its vocabulary, at the ids Hugging Face gives them past it.
    parts.model = R"({"type": "BPE", "vocab": {"a": 0, "b": 1, "ab": 2, "<|e|>": 3, "<|end|>": 4}, "merges": ["a b"]})";
    parts.added_tokens = R"([{"id": 4, "content": "<|end|>", "special": true},
                            {"id": 3, "content": "<|e|>", "special": true},
                            {"id": 5, "content": "<|a|>", "special": true},
                            {"id": 6, "content": "<|b|>", "special": true}])";

    const auto path{written("tokenizer.json", text_of(parts))};

    const auto [merge_rule, whole_piece_lookup, spellings, merges, specials, added, normalizer]{
            read_tokenizer_json(path, gpt2_spelling)};

    EXPECT_EQ(spellings, (std::vector<std::string>{"a", "b", "ab", "<|e|>", "<|end|>"}));
    ASSERT_EQ(specials.size(), 4U);
    EXPECT_EQ(specials[0].spelling, "<|e|>");
    EXPECT_EQ(specials[1].spelling, "<|end|>");
    EXPECT_EQ(specials[2].spelling, "<|a|>");
    EXPECT_EQ(specials[3].spelling, "<|b|>");
    EXPECT_EQ(specials[3].id, 6U);
}

TEST(Definition_test, Read_tokenizer_json_reads_each_special_token_s_normalized_false_when_absent)
{
    Tokenizer_json_parts parts{};

    // Hugging Face cuts the added tokens without the mark out of a text first and the marked ones out of the rest.
    parts.added_tokens = R"([{"id": 6, "content": "<|end|>", "special": true, "normalized": true},
                            {"id": 7, "content": "<|a|>", "special": true, "normalized": false},
                            {"id": 8, "content": "<|b|>", "special": true}])";

    const auto path{written("tokenizer.json", text_of(parts))};

    const auto [merge_rule, whole_piece_lookup, spellings, merges, specials, added, normalizer]{
            read_tokenizer_json(path, gpt2_spelling)};

    ASSERT_EQ(specials.size(), 3U);
    EXPECT_TRUE(specials[0].normalized);
    EXPECT_FALSE(specials[1].normalized);
    EXPECT_FALSE(specials[2].normalized);

    parts.added_tokens = R"([{"id": 6, "content": "<|end|>", "special": true, "normalized": 1}])";

    const auto refusal{tokenizer_json_refusal(text_of(parts))};

    EXPECT_TRUE(refusal.contains("added_tokens[0].normalized of")) << refusal;
    EXPECT_TRUE(refusal.contains("is 1, where the reader takes true or false")) << refusal;
}

TEST(Definition_test, Read_tokenizer_json_gives_a_token_outside_the_vocabulary_the_next_id_past_the_vocabulary_s_size)
{
    Tokenizer_json_parts parts{};

    // The vocabulary holds seven entries, its special token at an id past them, and Hugging Face counts on from seven.
    parts.model = R"({"vocab": {"a": 0, "b": 1, "Ġ": 2, "ab": 3, "Ġab": 4, "Ã©": 5, "<|end|>": 9},
                      "merges": ["a b", "Ġ ab"]})";
    parts.added_tokens = R"([{"id": 9, "content": "<|end|>", "special": true},
                            {"id": 7, "content": "<|a|>", "special": true},
                            {"id": 8, "content": "<|b|>", "special": true}])";

    const auto path{written("tokenizer.json", text_of(parts))};

    const auto [merge_rule, whole_piece_lookup, spellings, merges, specials, added, normalizer]{
            read_tokenizer_json(path, gpt2_spelling)};

    ASSERT_EQ(specials.size(), 3U);
    EXPECT_EQ(specials[0].spelling, "<|a|>");
    EXPECT_EQ(specials[1].spelling, "<|b|>");
    EXPECT_EQ(specials[2].spelling, "<|end|>");

    parts.added_tokens = R"([{"id": 9, "content": "<|end|>", "special": true},
                            {"id": 10, "content": "<|a|>", "special": true}])";

    const auto refusal{tokenizer_json_refusal(text_of(parts))};

    EXPECT_TRUE(refusal.contains("is 10, where the reader takes 7, the id Hugging Face gives the token")) << refusal;
}

TEST(Definition_test, Read_tokenizer_json_reads_an_added_token_s_entry_as_the_ordinary_token_at_its_id_looked_up_or_not)
{
    Tokenizer_json_parts parts{};

    // Hugging Face looks a piece up in the whole vocabulary, so the piece <|end|> read as text is the token at 6.
    for (const auto lookup : {"false", "true"})
    {
        for (const auto special : {"false", "true"})
        {
            parts.model = std::format(
                    R"({{"ignore_merges": {},
                                           "vocab": {{"a": 0, "b": 1, "Ġ": 2, "ab": 3, "Ġab": 4, "Ã©": 5, "<|end|>": 6}},
                                           "merges": ["a b", "Ġ ab"]}})",
                    lookup);
            parts.added_tokens = std::format(R"([{{"id": 6, "content": "<|end|>", "special": {}}}])", special);

            const auto path{written("tokenizer.json", text_of(parts))};

            const auto definition{read_tokenizer_json(path, gpt2_spelling)};

            EXPECT_EQ(definition.whole_piece_lookup, std::string_view{lookup} == "true");
            ASSERT_EQ(definition.spellings.size(), 7U);
            EXPECT_EQ(definition.spellings[6], "<|end|>");
            EXPECT_EQ(definition.specials.size() + definition.added.size(), 1U);
        }
    }
}

TEST(Definition_test, Read_tokenizer_json_holds_a_hole_where_no_piece_spells_an_added_token_s_entry_or_no_entry_stands)
{
    Tokenizer_json_parts parts{};

    // An entry outside the byte map, as DeepSeek's and OLMo's are, at an added token's id, and ids no entry holds above
    // the last ordinary entry, as Xenova's conversion of cl100k leaves 100256.
    parts.model = R"({"vocab": {"<s>": 0, "a": 1, "b": 2, "Ġ": 3, "ab": 4, "  ": 5, "<|end|>": 9}, "merges": ["a b"]})";
    parts.added_tokens = R"([{"id": 0, "content": "<s>", "special": true}, {"id": 5, "content": "  ", "special": false},
                            {"id": 9, "content": "<|end|>", "special": true}])";

    const auto path{written("tokenizer.json", text_of(parts))};

    const auto [merge_rule, whole_piece_lookup, spellings, merges, specials, added, normalizer]{
            read_tokenizer_json(path, gpt2_spelling)};

    EXPECT_EQ(spellings, (std::vector<std::string>{"<s>", "a", "b", " ", "ab", "", "", "", "", "<|end|>"}));
    ASSERT_EQ(added.size(), 1U);
    EXPECT_EQ(added[0].spelling, "  ");
    EXPECT_EQ(added[0].id, 5U);
}

TEST(Definition_test, Read_tokenizer_json_holds_a_hole_at_an_empty_key_since_no_piece_and_no_merge_s_product_is_empty)
{
    Tokenizer_json_parts parts{};

    // Whisper's files hold the empty key at 50256, below their added tokens.
    parts.model = R"({"vocab": {"a": 0, "b": 1, "Ġ": 2, "ab": 3, "": 4, "Ġab": 5}, "merges": ["a b", "Ġ ab"]})";

    const auto path{written("tokenizer.json", text_of(parts))};

    const auto [merge_rule, whole_piece_lookup, spellings, merges, specials, added, normalizer]{
            read_tokenizer_json(path, gpt2_spelling)};

    EXPECT_EQ(spellings, (std::vector<std::string>{"a", "b", " ", "ab", "", " ab"}));
    ASSERT_EQ(specials.size(), 1U);
    EXPECT_EQ(specials[0].id, 6U);
}

TEST(Definition_test, Read_tokenizer_json_refuses_an_added_token_s_entry_that_spells_other_bytes_naming_both)
{
    Tokenizer_json_parts parts{};

    // Falcon3 adds Ċ, whose entry Ċ is the line feed's byte under the map, so the id would decode two ways.
    parts.model = R"({"vocab": {"a": 0, "b": 1, "Ġ": 2, "Ċ": 3}, "merges": []})";
    parts.added_tokens = R"([{"id": 3, "content": "Ċ", "special": false}])";

    const auto refusal{tokenizer_json_refusal(text_of(parts))};

    EXPECT_TRUE(refusal.contains(R"(model.vocab["\xC4\x8A"] of)")) << refusal;
    EXPECT_TRUE(refusal.contains(R"(is 3, the id of the added token "\xC4\x8A", whose bytes the entry does not spell)"))
            << refusal;
}

TEST(Definition_test, Read_tokenizer_json_reads_the_added_tokens_that_are_not_special_beside_the_special_tokens)
{
    Tokenizer_json_parts parts{};

    // Hugging Face gives ids to every added token in the file's order, special or not, and cuts every one of them out.
    parts.added_tokens = R"([{"id": 7, "content": "  ", "special": false, "normalized": true},
                            {"id": 6, "content": "<|end|>", "special": true},
                            {"id": 8, "content": "<t>", "special": false},
                            {"id": 9, "content": "<|a|>", "special": true, "normalized": true}])";

    const auto path{written("tokenizer.json", text_of(parts))};

    const auto [merge_rule, whole_piece_lookup, spellings, merges, specials, added, normalizer]{
            read_tokenizer_json(path, gpt2_spelling)};

    EXPECT_EQ(spellings.size(), 7U);
    ASSERT_EQ(specials.size(), 2U);
    EXPECT_EQ(specials[0].spelling, "<|end|>");
    EXPECT_EQ(specials[1].spelling, "<|a|>");
    ASSERT_EQ(added.size(), 2U);
    EXPECT_EQ(added[0].spelling, "  ");
    EXPECT_EQ(added[0].id, 7U);
    EXPECT_TRUE(added[0].normalized);
    EXPECT_EQ(added[1].spelling, "<t>");
    EXPECT_EQ(added[1].id, 8U);
    EXPECT_FALSE(added[1].normalized);

    parts.added_tokens = R"([{"id": 8, "content": "<t>", "special": false}, {"id": 6, "content": "<|end|>",
                             "special": true}])";

    const auto refusal{tokenizer_json_refusal(text_of(parts))};

    EXPECT_TRUE(refusal.contains("added_tokens[0].id of")) << refusal;
    EXPECT_TRUE(refusal.contains("is 8, where the reader takes 7, the id Hugging Face gives the token")) << refusal;
}

TEST(Definition_test, Read_tokenizer_json_refuses_an_added_token_that_overlaps_a_special_token_of_its_pass_naming_both)
{
    const auto added_of{[](const std::string_view token, const bool token_marked, const std::string_view special,
                           const bool special_marked) {
        return std::format(
                R"([{{"id": 6, "content": "<|end|>", "special": true}},
                    {{"id": 7, "content": "{}", "special": false, "normalized": {}}},
                    {{"id": 8, "content": "{}", "special": true, "normalized": {}}}])",
                token, token_marked, special, special_marked);
    }};

    // One holding the other, and a proper suffix of one a proper prefix of the other, in either order.
    const std::vector<std::pair<std::string_view, std::string_view>> overlapping{
            {"<s>x", "<s>"},
            {"s", "<s>"},
            {"xy", "yz"},
            {"yz", "xy"},
            {"<x", "x>"}};

    for (const auto& [token, special] : overlapping)
    {
        for (const auto marked : {false, true})
        {
            Tokenizer_json_parts parts{};

            parts.added_tokens = added_of(token, marked, special, marked);

            const auto refusal{tokenizer_json_refusal(text_of(parts))};

            const auto named{std::format(
                    R"(the added token "{}", which is not special, and the special token "{}", both {} the mark)",
                    token, special, marked ? "with" : "without")};

            EXPECT_TRUE(refusal.contains(named)) << token << " " << special << ": " << refusal;

            parts.added_tokens = added_of(token, marked, special, !marked);

            EXPECT_TRUE(tokenizer_json_refusal(text_of(parts)).empty()) << token << " " << special;
        }
    }

    for (const auto& [token, special] : {std::pair{"xq", "cd"}, std::pair{"<t>", "<|x|>"}, std::pair{"xbc", "bd"}})
    {
        Tokenizer_json_parts parts{};

        parts.added_tokens = added_of(token, false, special, false);

        EXPECT_TRUE(tokenizer_json_refusal(text_of(parts)).empty()) << token << " " << special;
    }
}

TEST(Definition_test, Read_tokenizer_json_refuses_a_special_token_whose_id_is_not_the_one_hugging_face_gives_it)
{
    // Hugging Face reads no added token's own id: one in the vocabulary gets its id there and any other the next id
    // past the vocabulary and every token given one before it.
    const std::vector<std::pair<std::string_view, std::string_view>> refusals{
            {R"([{"id": 5, "content": "<|end|>", "special": true}])",
             "added_tokens[0].id of {} is 5, where the reader takes 6, the id Hugging Face gives the token"},
            {R"([{"id": 6, "content": "<|end|>", "special": true}, {"id": 8, "content": "<|a|>", "special": true}])",
             "added_tokens[1].id of {} is 8, where the reader takes 7, the id Hugging Face gives the token"},
            {R"([{"id": 7, "content": "<|a|>", "special": true}, {"id": 6, "content": "<|end|>", "special": true},
                 {"id": 7, "content": "<|b|>", "special": true}])",
             "added_tokens[2].id of {} is 7, where the reader takes 8, the id Hugging Face gives the token"}};

    for (const auto& [added_tokens, expected] : refusals)
    {
        Tokenizer_json_parts parts{};

        parts.added_tokens = added_tokens;

        const auto refusal{tokenizer_json_refusal(text_of(parts))};

        const auto path{(scratch() / "tokenizer.json").string()};

        const auto message{std::vformat(expected, std::make_format_args(path))};

        EXPECT_TRUE(refusal.contains(message)) << added_tokens << ": " << refusal;
    }
}

TEST(Definition_test, Read_tokenizer_json_refuses_a_pre_tokenizer_the_published_spelling_does_not_name)
{
    Tokenizer_json_parts split{};

    split.pre_tokenizer = split_of(json_escaped(split_spelling), "Isolated", "false");

    Tokenizer_json_parts digits{};

    digits.pre_tokenizer = digits_byte_level;

    const auto byte_level{tokenizer_json_refusal(text_of({}), split_spelling)};
    const auto other_split{tokenizer_json_refusal(text_of(split), R"(\p{L}+|\s+)")};
    const auto empty{tokenizer_json_refusal(text_of({}), "")};
    const auto digits_under_split{tokenizer_json_refusal(text_of(digits), split_spelling)};
    const auto split_under_digits{tokenizer_json_refusal(text_of(split), starcoder_spelling)};

    Tokenizer_json_parts deepseek_v3{};

    deepseek_v3.pre_tokenizer = deepseek_v3_splits;

    const auto splits_under_split{tokenizer_json_refusal(text_of(deepseek_v3), split_spelling)};
    const auto split_under_splits{tokenizer_json_refusal(text_of(split), deepseek_coder_spelling)};

    EXPECT_TRUE(byte_level.contains("pre_tokenizer of")) << byte_level;
    EXPECT_TRUE(
            byte_level.contains("is a ByteLevel with its regex, GPT-2's pattern, where the reader takes a Split on"))
            << byte_level;
    EXPECT_TRUE(other_split.contains("pre_tokenizer.pretokenizers[0].pattern.Regex of")) << other_split;
    EXPECT_TRUE(other_split.contains(R"(is "\\p{L}+|\\p{N}{1,3}|)")) << other_split;
    EXPECT_TRUE(other_split.contains(R"(where the reader takes a Split on "\\p{L}+|\\s+" followed by a ByteLevel)"))
            << other_split;
    EXPECT_TRUE(empty.contains("where the reader takes a ByteLevel without its regex, for the empty spelling"))
            << empty;
    EXPECT_TRUE(digits_under_split.contains(
            "is a Digits of single digits followed by a ByteLevel with its regex, GPT-2's pattern on each part, where "
            "the reader takes a Split on"))
            << digits_under_split;
    EXPECT_TRUE(split_under_digits.contains(
            "where the reader takes a Digits of single digits followed by a ByteLevel with its regex, or a Split on"))
            << split_under_digits;
    EXPECT_TRUE(
            splits_under_split.contains("is DeepSeek-V3's three Splits followed by a ByteLevel without its regex, "
                                        "where the reader takes a Split on"))
            << splits_under_split;
    EXPECT_TRUE(
            split_under_splits.contains("where the reader takes DeepSeek Coder's four Splits and a Digits of single "
                                        "digits followed by a ByteLevel without its regex, or a Split on"))
            << split_under_splits;
}

TEST(Definition_test, Read_tokenizer_json_refuses_every_other_pre_tokenizer_naming_the_member_and_what_it_holds)
{
    const std::vector<std::pair<std::string, std::string_view>> refusals{
            {"null", "pre_tokenizer of"},
            {R"({"type": "Whitespace"})", R"(is a "Whitespace" object)"},
            {R"({"type": "ByteLevel", "add_prefix_space": true})", "pre_tokenizer.add_prefix_space of"},
            {R"({"type": "ByteLevel"})", "add_prefix_space of"},
            {split_of(json_escaped(split_spelling), "MergedWithPrevious", "false"),
             R"(a Split with the behavior "MergedWithPrevious" and the invert false)"},
            {split_of(json_escaped(split_spelling), "Isolated", "true"), "the invert true, where the reader takes"},
            {split_of(json_escaped(split_spelling), "Removed", "false"), R"(the behavior "Removed" and the invert)"},
            {R"({"type": "Sequence", "pretokenizers": [{"type": "Split", "pattern": {"String": " "},
                 "behavior": "Isolated", "invert": false}, {"type": "ByteLevel", "add_prefix_space": false,
                 "use_regex": false}]})",
             "pre_tokenizer.pretokenizers[0].pattern.Regex of {} is absent"},
            {R"({"type": "Sequence", "pretokenizers": [{"type": "Split", "pattern": {"Regex": "a"},
                 "behavior": "Isolated", "invert": false}, {"type": "ByteLevel", "add_prefix_space": false}]})",
             "pre_tokenizer.pretokenizers[1].use_regex of"},
            {R"({"type": "Sequence", "pretokenizers": [{"type": "ByteLevel", "add_prefix_space": false}]})",
             "pre_tokenizer.pretokenizers of"},
            {R"({"type": "Sequence", "pretokenizers": [{"type": "Digits", "individual_digits": true}]})",
             "pre_tokenizer.pretokenizers of {} is an array of 1, where the reader takes an array of a Digits and a "
             "ByteLevel with its regex"},
            {R"({"type": "Sequence", "pretokenizers": [{"type": "Digits", "individual_digits": false},
                 {"type": "ByteLevel", "add_prefix_space": false}]})",
             "pre_tokenizer.pretokenizers[0].individual_digits of {} is false, where the reader takes true"},
            {R"({"type": "Sequence", "pretokenizers": [{"type": "Digits"}, {"type": "ByteLevel",
                 "add_prefix_space": false}]})",
             "pre_tokenizer.pretokenizers[0].individual_digits of {} is absent, where the reader takes true"},
            {R"({"type": "Sequence", "pretokenizers": [{"type": "Digits", "individual_digits": true},
                 {"type": "ByteLevel", "add_prefix_space": false, "use_regex": false}]})",
             "pre_tokenizer.pretokenizers[1].use_regex of {} is false, where the reader takes true"},
            {R"({"type": "Sequence", "pretokenizers": [{"type": "Digits", "individual_digits": true},
                 {"type": "Split", "pattern": {"Regex": "a"}, "behavior": "Isolated", "invert": false}]})",
             R"(pretokenizers[1] of {} is a "Split" object, where the reader takes a ByteLevel with its regex)"},
            {R"({"type": "Sequence", "pretokenizers": [{"type": "Split", "pattern": {"Regex": "a"},
                 "behavior": "Isolated", "invert": false}, {"type": "Split", "pattern": {"Regex": "b"},
                 "behavior": "Isolated", "invert": false}, {"type": "ByteLevel", "add_prefix_space": false,
                 "use_regex": false}]})",
             "pre_tokenizer.pretokenizers of {} is an array of 3, Splits followed by a ByteLevel without its "
             "regex whose steps no pattern matisse describes runs, where the reader takes DeepSeek-V3's three "
             "Splits, or DeepSeek Coder's four Splits and a Digits, followed by a ByteLevel without its regex"},
            {R"({"type": "Sequence", "pretokenizers": [{"type": "Split", "pattern": {"Regex": "a"},
                 "behavior": "Isolated", "invert": false}, {"type": "WhitespaceSplit"}, {"type": "ByteLevel",
                 "add_prefix_space": false, "use_regex": false}]})",
             R"(pretokenizers[1] of {} is a "WhitespaceSplit" object, where the reader takes a Split or a Digits)"},
            {R"({"type": "Sequence", "pretokenizers": [{"type": "Split", "pattern": {"Regex": "a"},
                 "behavior": "Removed", "invert": true}, {"type": "Digits", "individual_digits": true},
                 {"type": "ByteLevel", "add_prefix_space": false, "use_regex": false}]})",
             R"(pretokenizers[0] of {} is a Split with the behavior "Removed" and the invert true, where the reader )"
             "takes a Split isolated and not inverted"},
            {R"({"type": "Sequence", "pretokenizers": [{"type": "Split", "pattern": {"Regex": "a"},
                 "behavior": "Isolated", "invert": false}, {"type": "Digits", "individual_digits": false},
                 {"type": "ByteLevel", "add_prefix_space": false, "use_regex": false}]})",
             "pre_tokenizer.pretokenizers[1].individual_digits of {} is false, where the reader takes true"},
            {R"({"type": "Sequence", "pretokenizers": [{"type": "Split", "pattern": {"Regex": "a"},
                 "behavior": "Isolated", "invert": false}, {"type": "Split", "pattern": {"String": "b"},
                 "behavior": "Isolated", "invert": false}, {"type": "ByteLevel", "add_prefix_space": false,
                 "use_regex": false}]})",
             "pre_tokenizer.pretokenizers[1].pattern.Regex of {} is absent, where the reader takes a string"},
            {R"({"type": "Sequence", "pretokenizers": [{"type": "Split", "pattern": {"Regex": "a"},
                 "behavior": "Isolated", "invert": false}, {"type": "Split", "pattern": {"Regex": "b"},
                 "behavior": "Isolated", "invert": false}, {"type": "ByteLevel", "add_prefix_space": false}]})",
             "pre_tokenizer.pretokenizers[2].use_regex of {} is absent, where the reader takes false"},
            {R"({"type": "Sequence", "pretokenizers": [{"type": "Split", "pattern": {"Regex": "a"},
                 "behavior": "Isolated", "invert": false}, {"type": "Split", "pattern": {"Regex": "b"},
                 "behavior": "Isolated", "invert": false}, {"type": "Digits", "individual_digits": true}]})",
             R"(pretokenizers[2] of {} is a "Digits" object, where the reader takes a ByteLevel without its regex)"},
            {split_of("", "Isolated", "false"), R"(pattern.Regex of {} is "", where the reader takes a nonempty)"},
            {R"({"type": "Sequence", "pretokenizers": [{"type": "Split", "pattern": {"Regex": 5},
                 "behavior": "Isolated", "invert": false}, {"type": "ByteLevel", "add_prefix_space": false,
                 "use_regex": false}]})",
             "pre_tokenizer.pretokenizers[0].pattern.Regex of {} is 5, where the reader takes a string"}};

    for (const auto& [pre_tokenizer, expected] : refusals)
    {
        Tokenizer_json_parts parts{};

        parts.pre_tokenizer = pre_tokenizer;

        const auto refusal{tokenizer_json_refusal(text_of(parts), split_spelling)};

        const auto path{(scratch() / "tokenizer.json").string()};

        const auto message{std::vformat(expected, std::make_format_args(path))};

        EXPECT_TRUE(refusal.contains(message)) << pre_tokenizer << ": " << refusal;
        EXPECT_TRUE(refusal.starts_with("read_tokenizer_json: ")) << refusal;
    }
}

TEST(Definition_test, Read_tokenizer_json_refuses_an_interval_followed_by_a_plus_which_oniguruma_reads_as_repeated)
{
    Tokenizer_json_parts parts{};

    constexpr std::string_view repeated{R"(\p{L}++|\p{N}{1,3}+|\s+)"};

    parts.pre_tokenizer = split_of(json_escaped(repeated), "Isolated", "false");

    const auto refusal{tokenizer_json_refusal(text_of(parts), repeated)};

    EXPECT_TRUE(refusal.contains(R"(whose "{1,3}+" Oniguruma, Hugging Face's engine, reads as the interval repeated)"))
            << refusal;

    const auto path{written("tokenizer.json", text_of(parts))};

    EXPECT_THROW(std::ignore = tokenizer_json_spelling(path), std::invalid_argument);

    // A property's braces, an interval followed by no plus and an escaped brace are no such interval.
    for (const std::string_view spelling : {R"(\p{N}+|\s{2,}|a{3}?)", R"(\{1}+|x{,2})"})
    {
        parts.pre_tokenizer = split_of(json_escaped(spelling), "Isolated", "false");

        EXPECT_TRUE(tokenizer_json_refusal(text_of(parts), spelling).empty()) << spelling;
    }

    for (const std::string_view spelling : {"a{2}+", "a{2,}+", "a{,2}+"})
    {
        parts.pre_tokenizer = split_of(json_escaped(spelling), "Isolated", "false");

        EXPECT_TRUE(tokenizer_json_refusal(text_of(parts), spelling).contains("Oniguruma")) << spelling;
    }
}

TEST(Definition_test, Read_tokenizer_json_refuses_a_normalizer_truncation_or_post_processor_it_does_not_take)
{
    Tokenizer_json_parts normalized{};
    normalized.normalizer = R"({"type": "NFKC"})";

    Tokenizer_json_parts truncated{};
    truncated.truncation = R"({"max_length": 512})";

    Tokenizer_json_parts bert{};
    bert.post_processor = R"({"type": "BertProcessing"})";

    Tokenizer_json_parts sequence{};
    sequence.post_processor =
            R"({"type": "Sequence", "processors": [{"type": "ByteLevel"}, {"type": "BertProcessing"}]})";

    EXPECT_TRUE(tokenizer_json_refusal(text_of(normalized)).contains(R"(normalizer of)")) << text_of(normalized);
    EXPECT_TRUE(
            tokenizer_json_refusal(text_of(normalized))
                    .contains(R"(is a "NFKC" object, where the reader takes null, an NFC normalizer or a Sequence)"));
    EXPECT_TRUE(tokenizer_json_refusal(text_of(truncated)).contains("truncation of"));
    EXPECT_TRUE(tokenizer_json_refusal(text_of(bert)).contains(R"(post_processor of)"));
    EXPECT_TRUE(tokenizer_json_refusal(text_of(sequence)).contains(R"(post_processor.processors[1] of)"));
    EXPECT_TRUE(tokenizer_json_refusal(text_of(sequence)).contains("which add tokens only under add_special_tokens"));

    // Llama 3's post-processor adds its beginning of text only under add_special_tokens.
    Tokenizer_json_parts template_processing{};
    template_processing.post_processor = R"({"type": "Sequence", "processors": [{"type": "ByteLevel"},
        {"type": "TemplateProcessing", "single": [{"SpecialToken": {"id": "<|end|>", "type_id": 0}},
                                                  {"Sequence": {"id": "A", "type_id": 0}}]}]})";

    EXPECT_TRUE(tokenizer_json_refusal(text_of(template_processing)).empty());
}

TEST(Definition_test, Read_tokenizer_json_reads_an_nfc_normalizer_and_a_sequence_of_them_as_its_steps)
{
    const auto steps_of{[](const std::string_view normalizer) {
        Tokenizer_json_parts parts{};

        parts.normalizer = normalizer;

        const auto path{written("tokenizer.json", text_of(parts))};

        return read_tokenizer_json(path, gpt2_spelling).normalizer;
    }};

    using matisse::load::Normalization;

    EXPECT_TRUE(steps_of("null").empty());
    EXPECT_TRUE(steps_of(R"({"type": "Sequence", "normalizers": []})").empty());
    EXPECT_EQ(steps_of(R"({"type": "NFC"})"), std::vector{Normalization::nfc});
    EXPECT_EQ(
            steps_of(R"({"type": "Sequence", "normalizers": [{"type": "NFC"}, {"type": "Sequence",
                                                                "normalizers": [{"type": "NFC"}]}]})"),
            (std::vector{Normalization::nfc, Normalization::nfc}));

    Tokenizer_json_parts prepended{};

    prepended.normalizer = R"({"type": "Sequence", "normalizers": [{"type": "NFC"}, {"type": "Prepend"}]})";

    const auto refusal{tokenizer_json_refusal(text_of(prepended))};

    EXPECT_TRUE(refusal.contains(R"(normalizer.normalizers[1] of)")) << refusal;
    EXPECT_TRUE(refusal.contains(R"(is a "Prepend" object, where the reader takes null, an NFC normalizer)"))
            << refusal;
}

TEST(Definition_test, Read_tokenizer_json_refuses_an_overlap_of_a_marked_pair_once_its_spellings_are_normalized)
{
    // Under NFC the marked added token "e\u0301" is matched as "\u00E9", which the marked special token "\u00E9x"
    // holds.
    Tokenizer_json_parts parts{};

    parts.added_tokens = R"([{"id": 7, "content": "\u00E9x", "special": true, "normalized": true},
                             {"id": 8, "content": "e\u0301", "special": false, "normalized": true}])";

    const auto identity{tokenizer_json_refusal(text_of(parts))};

    parts.normalizer = R"({"type": "NFC"})";

    const auto normalized{tokenizer_json_refusal(text_of(parts))};

    EXPECT_TRUE(identity.empty()) << identity;
    EXPECT_TRUE(normalized.contains("both with the mark normalized, which overlap")) << normalized;
}

TEST(Definition_test, Read_tokenizer_json_refuses_a_template_that_does_not_hold_a_single_text_once)
{
    constexpr std::string_view special{R"({"SpecialToken": {"id": "<|end|>", "type_id": 0}})"};
    constexpr std::string_view sequence{R"({"Sequence": {"id": "A", "type_id": 0}})"};
    constexpr std::string_view second{R"({"Sequence": {"id": "B", "type_id": 1}})"};

    // Hugging Face writes a text's ids once for every sequence of the template, special tokens added or not.
    const std::vector<std::pair<std::string, std::string_view>> refusals{
            {std::format("[{}, {}]", sequence, sequence), "is a template that holds the sequence A 2 times"},
            {std::format("[{}]", special), "is a template that holds the sequence A 0 times"},
            {std::format("[{}, {}]", sequence, second), "single[1] of"},
            {R"("$A")", R"(is "$A", where the reader takes an array of pieces)"}};

    for (const auto& [single, expected] : refusals)
    {
        Tokenizer_json_parts parts{};

        parts.post_processor = std::format(R"({{"type": "TemplateProcessing", "single": {}}})", single);

        const auto refusal{tokenizer_json_refusal(text_of(parts))};

        EXPECT_TRUE(refusal.contains("post_processor.single")) << single << ": " << refusal;
        EXPECT_TRUE(refusal.contains(expected)) << single << ": " << refusal;
    }

    Tokenizer_json_parts in_sequence{};

    in_sequence.post_processor = std::format(
            R"({{"type": "Sequence", "processors": [{{"type": "TemplateProcessing", "single": [{}, {}]}}]}})", sequence,
            sequence);

    EXPECT_TRUE(tokenizer_json_refusal(text_of(in_sequence)).contains("post_processor.processors[0].single of"));

    Tokenizer_json_parts once{};

    once.post_processor = std::format(R"({{"type": "TemplateProcessing", "single": [{}, {}]}})", sequence, special);

    EXPECT_TRUE(tokenizer_json_refusal(text_of(once)).empty());
}

TEST(Definition_test, Read_tokenizer_json_refuses_a_model_that_is_not_bpe_as_the_reader_takes_it)
{
    const std::vector<std::pair<std::string_view, std::string_view>> refusals{
            {R"({"type": "WordPiece", "vocab": {}})", R"(model.type of)"},
            {R"({"type": "BPE", "dropout": 0.1, "vocab": {}, "merges": []})", "model.dropout of"},
            {R"({"type": "BPE", "continuing_subword_prefix": "##", "vocab": {}, "merges": []})",
             R"(model.continuing_subword_prefix of)"},
            {R"({"type": "BPE", "end_of_word_suffix": "</w>", "vocab": {}, "merges": []})",
             "model.end_of_word_suffix of"},
            {R"({"type": "BPE", "byte_fallback": true, "vocab": {}, "merges": []})", "model.byte_fallback of"},
            {R"({"type": "BPE", "ignore_merges": 1, "vocab": {}, "merges": []})", "model.ignore_merges of"},
            {R"({"type": "BPE", "vocab": [], "merges": []})", "model.vocab of"},
            {R"({"type": "BPE", "vocab": {}})", "model.merges of"},
            {R"([])", "model of"}};

    for (const auto& [model, expected] : refusals)
    {
        Tokenizer_json_parts parts{};

        parts.model = model;
        parts.added_tokens = "[]";

        const auto refusal{tokenizer_json_refusal(text_of(parts))};

        EXPECT_TRUE(refusal.contains(expected)) << model << ": " << refusal;
    }

    Tokenizer_json_parts word_piece{};

    word_piece.model = R"({"type": "WordPiece", "vocab": {}})";

    EXPECT_TRUE(
            tokenizer_json_refusal(text_of(word_piece)).contains(R"(is "WordPiece", where the reader takes "BPE")"));
}

TEST(Definition_test, Read_tokenizer_json_refuses_an_added_token_that_matches_words_or_whose_flags_are_no_booleans)
{
    const std::vector<std::pair<std::string_view, std::string_view>> refusals{
            {R"([{"id": 5, "content": "<|end|>", "special": true, "lstrip": 1}])", "added_tokens[0].lstrip of"},
            {R"([{"id": 5, "content": "<|end|>", "special": true, "rstrip": "yes"}])", "added_tokens[0].rstrip of"},
            {R"([{"id": 5, "content": "<|end|>", "special": true, "single_word": true}])",
             "added_tokens[0].single_word of"},
            {R"([{"id": 5, "content": "", "special": true}])", "added_tokens[0].content of"},
            {R"([{"id": -5, "content": "<|end|>", "special": true}])", "added_tokens[0].id of"},
            {R"([{"content": "<|end|>", "special": true}])", "added_tokens[0].id of"},
            {R"([{"id": 6, "special": true}])", "added_tokens[0].content of"},
            {R"({})", "added_tokens of"}};

    for (const auto& [added_tokens, expected] : refusals)
    {
        Tokenizer_json_parts parts{};

        parts.added_tokens = added_tokens;

        const auto refusal{tokenizer_json_refusal(text_of(parts))};

        EXPECT_TRUE(refusal.contains(expected)) << added_tokens << ": " << refusal;
    }
}

TEST(Definition_test, Read_tokenizer_json_reads_lstrip_and_rstrip_and_takes_a_roberta_processing)
{
    Tokenizer_json_parts parts{};

    // RoBERTa's mask strips on its left and its post-processor adds <s> and </s> only under add_special_tokens.
    parts.added_tokens = R"([{"id": 6, "content": "<|end|>", "special": true, "lstrip": true},
                            {"id": 7, "content": "<mask>", "special": true, "rstrip": true, "lstrip": false}])";
    parts.post_processor = R"({"type": "RobertaProcessing", "sep": ["</s>", 2], "cls": ["<s>", 0],
                               "trim_offsets": true, "add_prefix_space": false})";

    const auto path{written("tokenizer.json", text_of(parts))};

    const auto [merge_rule, whole_piece_lookup, spellings, merges, specials, added, normalizer]{
            read_tokenizer_json(path, gpt2_spelling)};

    ASSERT_EQ(specials.size(), 2U);
    EXPECT_TRUE(specials[0].lstrip);
    EXPECT_FALSE(specials[0].rstrip);
    EXPECT_FALSE(specials[1].lstrip);
    EXPECT_TRUE(specials[1].rstrip);
}

TEST(Definition_test, Read_tokenizer_json_refuses_a_token_marked_rstrip_beside_one_of_its_pass_that_begins_with_white)
{
    const auto added_of{[](const std::string_view other, const bool other_marked) {
        return std::format(
                R"([{{"id": 6, "content": "<|end|>", "special": true, "rstrip": true}},
                    {{"id": 7, "content": "{}", "special": false, "normalized": {}}}])",
                other, other_marked);
    }};

    // A space, a tab and U+3000 begin the other token, which Hugging Face's scan can find inside the white space.
    for (const auto other : {" x", R"(\tx)", "\u3000x"})
    {
        Tokenizer_json_parts parts{};

        parts.added_tokens = added_of(other, false);

        const auto refusal{tokenizer_json_refusal(text_of(parts))};

        EXPECT_TRUE(refusal.contains(R"(the token "<|end|>", marked rstrip, and the token)")) << refusal;
        EXPECT_TRUE(refusal.contains("which begins with white space, both without the mark normalized")) << refusal;

        parts.added_tokens = added_of(other, true);

        EXPECT_TRUE(tokenizer_json_refusal(text_of(parts)).empty()) << other;
    }

    Tokenizer_json_parts itself{};

    itself.added_tokens = R"([{"id": 7, "content": " x", "special": false, "rstrip": true}])";

    EXPECT_TRUE(
            tokenizer_json_refusal(text_of(itself)).contains(R"(the token " x", marked rstrip, and the token " x")"));

    Tokenizer_json_parts apart{};

    apart.added_tokens = added_of("x ", false);

    EXPECT_TRUE(tokenizer_json_refusal(text_of(apart)).empty());
}

TEST(Definition_test, Read_tokenizer_json_reads_a_byte_that_is_no_token_unless_the_model_s_unk_token_would_be_given)
{
    const auto model_of_unknown{[](const std::string_view unknown, const std::string_view lacking) {
        return std::format(
                R"({{"type": "BPE", "unk_token": {}, "vocab": {{"<unk>": 0{}}}, "merges": []}})", unknown,
                other_bytes(lacking, 1));
    }};

    Tokenizer_json_parts parts{};

    parts.added_tokens = "[]";

    // Every byte but C0, C1 and F5 to FF, which well-formed UTF-8 never holds, so that the unknown token is never
    // given.
    const std::string_view outside_utf8{"\xC0\xC1\xF5\xF6\xF7\xF8\xF9\xFA\xFB\xFC\xFD\xFE\xFF"};

    parts.model = model_of_unknown(R"("<unk>")", outside_utf8);

    const auto path{written("tokenizer.json", text_of(parts))};

    const auto read{read_tokenizer_json(path, gpt2_spelling)};

    EXPECT_EQ(read.spellings.size(), 244U);

    parts.model = model_of_unknown("null", "\xF1");

    const auto null_path{written("tokenizer.json", text_of(parts))};

    EXPECT_EQ(read_tokenizer_json(null_path, gpt2_spelling).spellings.size(), 256U);

    parts.model = model_of_unknown(R"("<unk>")", "\xF1");

    const auto lacking_f1{tokenizer_json_refusal(text_of(parts))};

    parts.model = model_of_unknown("0", outside_utf8);

    const auto number{tokenizer_json_refusal(text_of(parts))};

    EXPECT_TRUE(lacking_f1.contains(R"(model.unk_token of)")) << lacking_f1;
    EXPECT_TRUE(lacking_f1.contains(R"(null while the byte \xF1, which well-formed UTF-8 holds, is no token)"))
            << lacking_f1;
    EXPECT_TRUE(number.contains("model.unk_token of")) << number;
    EXPECT_TRUE(number.contains("is 0, where the reader takes null or a string")) << number;
}

TEST(Definition_test, Read_tokenizer_json_refuses_a_vocabulary_or_merges_it_cannot_read_exactly)
{
    const auto model_of{[](const std::string_view vocab, const std::string_view merges) {
        Tokenizer_json_parts parts{};

        parts.added_tokens = "[]";
        parts.model = std::format(R"({{"type": "BPE", "vocab": {}, "merges": {}}})", vocab, merges);

        return text_of(parts);
    }};

    const std::vector<std::pair<std::string, std::string_view>> refusals{
            {model_of(R"({"a": 0, "b": 2})", "[]"),
             "are not dense from zero: the id 1, below the entry at 2, is neither an entry's nor an added token's"},
            {model_of(R"({"a": 0, "b": 0})", "[]"), "are not dense from zero: the id 0 repeats"},
            {model_of(R"({"a": 0, "a": 1})", "[]"), "the token at id 1 of"},
            {model_of(R"({"a b": 0})", "[]"), R"(model.vocab["a b"] of)"},
            {model_of(R"({"a": 0, "ń": 1})", "[]"), "holds U+0144, which GPT-2's byte map does not carry"},
            {model_of(R"({"a": 1.0})", "[]"), R"(model.vocab["a"] of)"},
            {model_of(R"({"a": 4294967296})", "[]"), "where the reader takes an id from 0 to 4294967295"},
            {model_of(R"({"a": 0, "b": 1})", R"(["ab"])"), "model.merges[0] of"},
            {model_of(R"({"a": 0, "b": 1})", R"(["a "])"), "two nonempty parts separated by a space"},
            {model_of(R"({"a": 0, "b": 1})", R"([["a", "b", "c"]])"), "model.merges[0] of"},
            {model_of(R"({"a": 0, "b": 1})", R"(["a b", ["a", "b"]])"), R"(model.merges[1] of )"},
            {model_of(R"({"a": 0, "b": 1})", R"(["a b c"])"), "holds U+0020, which GPT-2's byte map does not carry"}};

    for (const auto& [text, expected] : refusals)
    {
        const auto refusal{tokenizer_json_refusal(text)};

        EXPECT_TRUE(refusal.contains(expected)) << text << ": " << refusal;
    }

    const auto repeated{tokenizer_json_refusal(model_of(R"({"a": 0, "b": 1})", R"(["a b", ["a", "b"]])"))};

    EXPECT_TRUE(repeated.contains(R"(the merge ("a", "b"), repeats the merge at rank 0)")) << repeated;
}

TEST(Definition_test, Read_tokenizer_json_reads_a_merge_whose_part_a_later_merge_forms_as_hugging_face_does)
{
    Tokenizer_json_parts parts{};

    parts.added_tokens = "[]";
    parts.model = R"({"type": "BPE", "vocab": {"a": 0, "b": 1, "ab": 2, "aba": 3}, "merges": ["ab a", "a b"]})";

    const auto path{written("tokenizer.json", text_of(parts))};

    const auto [merge_rule, whole_piece_lookup, spellings, merges, specials, added, normalizer]{
            read_tokenizer_json(path, gpt2_spelling)};

    EXPECT_EQ(merges.size(), 2U);
}

TEST(Definition_test, Read_tokenizer_json_refuses_a_file_that_is_not_one_json_object)
{
    const auto not_json{tokenizer_json_refusal(R"({"model": })")};
    const auto array{tokenizer_json_refusal("[]")};

    EXPECT_TRUE(not_json.contains("is not JSON: 1:")) << not_json;
    EXPECT_TRUE(array.contains("is an array of 0, where the reader takes an object")) << array;

    const auto missing{scratch() / "missing"};

    EXPECT_THROW(std::ignore = read_tokenizer_json(missing, gpt2_spelling), std::runtime_error);
    EXPECT_THROW(std::ignore = tokenizer_json_spelling(missing), std::runtime_error);
}
