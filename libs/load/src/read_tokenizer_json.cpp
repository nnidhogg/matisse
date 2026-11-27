#include <algorithm>
#include <array>
#include <charconv>
#include <cstddef>
#include <cstdint>
#include <expected>
#include <filesystem>
#include <format>
#include <fstream>
#include <functional>
#include <hopper/json/parser.hpp>
#include <hopper/json/value.hpp>
#include <hopper/parse/parse_error.hpp>
#include <iterator>
#include <limits>
#include <map>
#include <optional>
#include <ranges>
#include <span>
#include <stdexcept>
#include <string>
#include <string_view>
#include <system_error>
#include <utility>
#include <variant>
#include <vector>

#include "matisse/load/definition.hpp"
#include "matisse/normalize/nfc.hpp"

namespace matisse::load
{
namespace
{
/**
 * @brief The pattern a ByteLevel pre-tokenizer applies with its regex, GPT-2's as openai/gpt-2's src/encoder.py spells
 *        it, which Hugging Face's tokenizers spells alike.
 */
constexpr std::string_view byte_level_spelling{
        R"('s|'t|'re|'ve|'m|'ll|'d| ?\p{L}+| ?\p{N}+| ?[^\s\p{L}\p{N}]+|\s+(?!\S)|\s+)"};

/**
 * @brief The pattern a Digits with `individual_digits` followed by a ByteLevel with its regex applies, as
 *        starcoder::spelling() spells it: GPT-2's on each part the Digits leaves, every number a part of its own, which
 *        is GPT-2's with a single number and with the numbers in the gate of `\s+(?!\S)`.
 */
constexpr std::string_view digits_spelling{
        R"('s|'t|'re|'ve|'m|'ll|'d| ?\p{L}+|\p{N}| ?[^\s\p{L}\p{N}]+|\s+(?![^\s\p{N}])|\s+)"};

/**
 * @brief DeepSeek-V3's three Splits as deepseek_v3::spelling() spells them, each regex as its file holds it, raw
 *        carriage return and line feed included, and a line feed between two of them.
 */
constexpr std::string_view deepseek_v3_spelling{
        "\\p{N}{1,3}\n"
        "[\u4E00-\u9FA5\u3040-\u309F\u30A0-\u30FF]+\n"
        R"([!"#$%&'()*+,\-./:;<=>?@\[\\\]^_`{|}~][A-Za-z]+|)"
        "[^\r\n\\p{L}\\p{P}\\p{S}]?[\\p{L}\\p{M}]+| ?[\\p{P}\\p{S}]+[\r\n]*|\\s*[\r\n]+|\\s+(?!\\S)|\\s+"};

/**
 * @brief DeepSeek Coder's four Splits and its Digits as deepseek_coder::spelling() spells them, each regex as its file
 *        holds it, raw carriage return and line feed included, the Digits as a Digits of single digits, and a line feed
 *        between two of them.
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
 * @brief One past the last character of GPT-2's byte map: the 188 printable bytes stand for themselves and the other 68
 *        bytes, in order, for U+0100 to U+0143.
 */
constexpr char32_t map_end{0x144};

/**
 * @brief The byte each character of GPT-2's byte map stands for, by code point, std::nullopt where the map carries no
 *        character.
 */
using Byte_map_t = std::array<std::optional<unsigned char>, map_end>;

/**
 * @brief A member of a JSON object, std::nullopt when the object has none of its name.
 */
using Member_t = std::optional<std::reference_wrapper<const hopper::json::Value>>;

/**
 * @brief The vocabulary's ordinary tokens as read, each spelling's bytes with its id, in the file's order.
 */
using Entries_t = std::vector<std::pair<std::string, Token_id_t>>;

/**
 * @brief The added tokens of a tokenizer.json as read: those marked special and the others, each by id ascending.
 */
struct Added_tokens
{
    /**
     * @brief The added tokens marked special.
     */
    std::vector<Special_token> specials{};

    /**
     * @brief The added tokens that are not special.
     */
    std::vector<Special_token> added{};
};

/**
 * @brief The pre-tokenizer of a tokenizer.json as recognized: the published spelling of the pattern it runs, the member
 *        that spells it and what that member holds, as a refusal describes it.
 */
struct Recognized
{
    /**
     * @brief The published spelling, empty for a ByteLevel without its regex.
     */
    std::string spelling{};

    /**
     * @brief The member that spells the pattern.
     */
    std::string member{};

    /**
     * @brief What the member holds.
     */
    std::string found{};
};

/**
 * @brief A tokenizer.json parsed whole, read member by member into a definition.
 *
 * A refusal names the file, the member, as a path of names and indices from the root such as
 * `pre_tokenizer.pretokenizers[1].use_regex`, what it holds and what the reader takes there.
 */
class Tokenizer_json
{
public:
    /**
     * @brief Reads and parses a file.
     * @param path The file's path.
     * @throws std::runtime_error If the file cannot be read.
     * @throws std::invalid_argument If the file is not JSON or not an object.
     */
    explicit Tokenizer_json(const std::filesystem::path& path);

    /**
     * @brief Returns the pre-tokenizer as recognized.
     * @return The published spelling of its pattern, the member that spells it and what that member holds.
     * @throws std::invalid_argument If the pre-tokenizer is none of the six the reader recognizes, or its pattern
     *         holds an interval followed by a plus.
     */
    [[nodiscard]] Recognized recognized() const;

    /**
     * @brief Returns the definition the file holds, read under a published spelling.
     * @param published The published spelling of the pattern, empty for a pre-tokenizer that splits nothing.
     * @return The definition.
     * @throws std::invalid_argument If a member is not one the reader takes, or the vocabulary or the merges are not
     *         read exactly.
     */
    [[nodiscard]] Definition definition(std::string_view published) const;

private:
    /**
     * @brief Returns the root object.
     * @return The object.
     */
    [[nodiscard]] const hopper::json::Object& root() const noexcept;

    /**
     * @brief Returns whether a ByteLevel pre-tokenizer applies its regex, after requiring it to add no prefix space.
     * @param byte_level The ByteLevel's object.
     * @param member The ByteLevel's member, for the refusals.
     * @return Its `use_regex`, true when absent, as Hugging Face's default is.
     * @throws std::invalid_argument If `add_prefix_space` is not false or `use_regex` not a boolean.
     */
    [[nodiscard]] bool applies_regex(const hopper::json::Object& byte_level, std::string_view member) const;

    /**
     * @brief Refuses the file at a member.
     * @param member The member.
     * @param found What it holds.
     * @param taken What the reader takes there.
     * @throws std::invalid_argument Always.
     */
    [[noreturn]] void refuse(std::string_view member, std::string_view found, std::string_view taken) const;

    /**
     * @brief Returns the pattern of a Sequence of a Split and a ByteLevel without its regex, as recognized.
     * @param sequence The Sequence's object.
     * @return The Split's pattern, its member and what the member holds.
     * @throws std::invalid_argument If the Sequence is not a Split and such a ByteLevel, the Split's pattern is not a
     *         regex, it is not isolated and not inverted or removed and inverted, or the pattern holds an interval
     *         followed by a plus.
     */
    [[nodiscard]] Recognized split(const hopper::json::Object& sequence) const;

    /**
     * @brief Requires a step to be a ByteLevel that applies its regex or one that does not.
     * @param step The step.
     * @param member The step's member, for the refusals.
     * @param with_regex Whether the ByteLevel applies its regex.
     * @throws std::invalid_argument If the step is not a ByteLevel, adds a prefix space, or its `use_regex` is not the
     *         one required.
     */
    void require_byte_level(const hopper::json::Value& step, std::string_view member, bool with_regex) const;

    /**
     * @brief Returns the regex of a Split's pattern, as the file holds it.
     * @param split The Split's object.
     * @param member The Split's member, for the refusals.
     * @return The regex.
     * @throws std::invalid_argument If the pattern is not an object of a string under `Regex`.
     */
    [[nodiscard]] const std::string& regex_of(const hopper::json::Object& split, std::string_view member) const;

    /**
     * @brief Returns the pattern of a Sequence of a Digits with `individual_digits` and a ByteLevel with its regex, as
     *        recognized: GPT-2's pattern on each part the Digits leaves.
     * @param sequence The Sequence's object, whose `pretokenizers` is an array that begins with a Digits.
     * @return The spelling of the two as one pattern, the member and what it holds.
     * @throws std::invalid_argument If the Sequence is not a Digits and a ByteLevel, the Digits does not split numbers
     *         into single digits, or the ByteLevel does not apply its regex or adds a prefix space.
     */
    [[nodiscard]] Recognized digits(const hopper::json::Object& sequence) const;

    /**
     * @brief Requires a Digits to split numbers into single digits.
     * @param digits The Digits's object.
     * @param member The Digits's member, for the refusals.
     * @throws std::invalid_argument If its `individual_digits` is not true.
     */
    void require_single_digits(const hopper::json::Object& digits, std::string_view member) const;

    /**
     * @brief Returns the pattern of a Sequence of several Splits, a Digits among them, followed by a ByteLevel
     *        without its regex, as recognized: DeepSeek-V3's three Splits or DeepSeek Coder's four Splits and a Digits,
     *        each step compared with the vendor's as its file holds it.
     * @param sequence The Sequence's object, whose `pretokenizers` is an array of more than two.
     * @return The steps' spelling, the member and what it holds.
     * @throws std::invalid_argument If the last step is not a ByteLevel without its regex, a step before it is not a
     *         Split isolated and not inverted on a regex or a Digits with `individual_digits`, or the steps are neither
     *         DeepSeek-V3's nor DeepSeek Coder's.
     */
    [[nodiscard]] Recognized splits(const hopper::json::Object& sequence) const;

    /**
     * @brief Returns how one step of a chain of Splits is spelled: an isolated Split's regex as the file holds it, or a
     *        Digits of single digits as `a Digits of single digits`.
     * @param step The step.
     * @param member The step's member, for the refusals.
     * @return The spelling.
     * @throws std::invalid_argument If the step is neither a Split isolated and not inverted on a regex nor a Digits
     *         with `individual_digits`.
     */
    [[nodiscard]] std::string chain_step(const hopper::json::Value& step, std::string_view member) const;

    /**
     * @brief Requires the pre-tokenizer recognized to be the published spelling's.
     * @param recognized The pre-tokenizer as recognized.
     * @param published The published spelling.
     * @throws std::invalid_argument If the spellings differ; the message names what the file holds and what the
     *         spelling takes.
     */
    void require_published(const Recognized& recognized, std::string_view published) const;

    /**
     * @brief Returns the normalizer's steps in order: none for a normalizer that is null or absent.
     * @return The steps.
     * @throws std::invalid_argument If the normalizer is not null, NFC or a Sequence of them; the message names the
     *         member and what it holds.
     */
    [[nodiscard]] std::vector<Normalization> normalizer() const;

    /**
     * @brief Appends the steps of a normalizer to a list: Normalization::nfc for an NFC normalizer, and a Sequence's
     *        steps in its order.
     * @param normalizer The normalizer.
     * @param member The normalizer's member, for the refusals.
     * @param steps The steps, appended to.
     * @throws std::invalid_argument If the normalizer is not NFC or a Sequence of them.
     */
    void append_steps(
            const hopper::json::Value& normalizer, std::string_view member, std::vector<Normalization>& steps) const;

    /**
     * @brief Requires a member of the root to be null or absent.
     * @param member The member's name.
     * @throws std::invalid_argument If it holds anything else.
     */
    void require_null(std::string_view member) const;

    /**
     * @brief Requires the post-processor to add tokens only under `add_special_tokens`: null, ByteLevel, a
     *        RobertaProcessing, a TemplateProcessing whose template of a single text holds the text once, or a Sequence
     *        of them.
     * @throws std::invalid_argument If it is another.
     */
    void require_post_processor() const;

    /**
     * @brief Requires a processor to add tokens only under `add_special_tokens`: a ByteLevel, which moves offsets
     *        alone, a RobertaProcessing, which without them trims offsets and zeroes type ids and leaves the ids, as
     *        Hugging Face's processors/roberta.rs returns them, or a TemplateProcessing whose template of a single text
     *        holds the text once.
     * @param processor The processor.
     * @param member The processor's member, for the refusals.
     * @throws std::invalid_argument If it is another, or a TemplateProcessing whose `single` is not an array of pieces,
     *         each a special token or the sequence A, that holds the sequence once.
     */
    void require_adds_only_special(const hopper::json::Value& processor, std::string_view member) const;

    /**
     * @brief Returns the BPE model, after requiring it to be one the reader takes.
     * @return The model's object.
     * @throws std::invalid_argument If it is not a BPE model, or has dropout, a continuing-subword prefix, an
     *         end-of-word suffix or byte fallback.
     */
    [[nodiscard]] const hopper::json::Object& model() const;

    /**
     * @brief Returns whether the model looks a whole piece up before merging.
     * @param model The model's object.
     * @return Its `ignore_merges`, false when absent.
     * @throws std::invalid_argument If it is not a boolean.
     */
    [[nodiscard]] bool ignores_merges(const hopper::json::Object& model) const;

    /**
     * @brief Returns the vocabulary, an object of spellings and their ids.
     * @param model The model's object.
     * @return The vocabulary's object.
     * @throws std::invalid_argument If the model's `vocab` is not an object.
     */
    [[nodiscard]] const hopper::json::Object& vocabulary(const hopper::json::Object& model) const;

    /**
     * @brief Returns the `added_tokens`, those marked special and the others, each by id ascending with its
     *        `normalized`, `lstrip` and `rstrip`, each false when absent.
     * @param vocab The vocabulary's object.
     * @param normalizer The normalizer's steps, which the spellings of the tokens marked `normalized` are matched by.
     * @return The added tokens.
     * @throws std::invalid_argument If an added token matches single words, is empty, is not an object of a content and
     *         an id, has a `normalized`, `lstrip` or `rstrip` that is no boolean or has another id than Hugging Face
     *         gives it, one that is not special overlaps a special token of its pass, or one marked `rstrip` stands in
     *         a pass with one that begins with white space.
     */
    [[nodiscard]] Added_tokens added_tokens(
            const hopper::json::Object& vocab, std::span<const Normalization> normalizer) const;

    /**
     * @brief Refuses the file at a member that is not an id.
     * @param member The member.
     * @param value What it holds.
     * @throws std::invalid_argument Always.
     */
    [[noreturn]] void refuse_id(std::string_view member, const Member_t& value) const;

    /**
     * @brief Requires every added token to have the id Hugging Face gives it, which reads no added token's own id: a
     *        token whose spelling is in the vocabulary gets its id there, and any other the vocabulary's size and the
     *        number of such tokens before it, in the file's order, special or not.
     * @param listed The added tokens in the file's order.
     * @param vocab The vocabulary's object.
     * @throws std::invalid_argument If a token's id is another; the message names it and the id Hugging Face gives.
     */
    void require_assigned_ids(std::span<const Special_token> listed, const hopper::json::Object& vocab) const;

    /**
     * @brief Requires no added token that is not special to overlap a special token of its pass, one spelling holding
     *        the other or a proper suffix of one being a proper prefix of the other.
     *
     * Hugging Face finds a special token it reads as text and skips it only once its scan has passed the occurrence, so
     * that an added token overlapping it is not found there, where matisse reads such a special token as text that the
     * search does not hold. The two agree when no occurrence of one can share a byte with an occurrence of the other,
     * which is when no such pair overlaps. The tokens marked `normalized` are matched by their spellings normalized, so
     * those spellings are compared.
     * @param tokens The added tokens.
     * @param normalizer The normalizer's steps.
     * @throws std::invalid_argument If such a pair overlaps; the message names both.
     */
    void require_apart(const Added_tokens& tokens, std::span<const Normalization> normalizer) const;

    /**
     * @brief Requires no added token marked `rstrip` to stand in a pass with an added token, itself among them, whose
     *        spelling begins with white space.
     *
     * Hugging Face's scan goes on after a match and not after the white space the match takes on its right, so that
     * such a token can be found inside that white space and the white space cut out twice, which the encoder, whose
     * search goes on after the white space, does not do. With no such pair a match never begins inside it, and the two
     * find the same occurrences.
     * @param tokens The added tokens.
     * @throws std::invalid_argument If such a pair stands in a pass; the message names both.
     */
    void require_strips_apart(const Added_tokens& tokens) const;

    /**
     * @brief Returns the ordinary tokens, the vocabulary read whole as Hugging Face's BPE model reads it, each entry
     *        placed by id, an added token's entry among them.
     *
     * An entry whose key the byte map carries is the ordinary token at its id. One whose key it does not carry is
     * spelled by no piece, since the ByteLevel maps every byte into the map, so at an added token's id it is a hole,
     * the empty string, which the added token takes alone; so is an id below the greatest that no entry holds, and so
     * is an empty key, as Whisper's files hold at 50256, since no piece and no merge's product is empty.
     * @param vocab The vocabulary's object.
     * @param tokens The added tokens.
     * @return The bytes of every ordinary token by id, a hole empty.
     * @throws std::invalid_argument If a key, at an id that is no added token's, holds a character the byte map does
     *         not carry, an entry at an added token's id spells other bytes than the token, an id is no id or repeats,
     *         an id up to the greatest of an entry that is no added token's is neither an entry's nor an added token's,
     *         or two tokens have one spelling.
     */
    [[nodiscard]] std::vector<std::string> ordinary(
            const hopper::json::Object& vocab, const Added_tokens& tokens) const;

    /**
     * @brief Refuses the file at a member that holds what the reader cannot read.
     * @param member The member.
     * @param held What it holds.
     * @throws std::invalid_argument Always.
     */
    [[noreturn]] void refuse_holding(std::string_view member, std::string_view held) const;

    /**
     * @brief Requires the model's `unk_token`, when it names one, never to be given: every byte that well-formed UTF-8
     *        holds a token, since Hugging Face gives the unknown token for a byte the vocabulary does not hold where a
     *        model names one, and where it names none drops the byte, as the merge does.
     * @param model The model's object.
     * @param spellings The bytes of every ordinary token by id.
     * @throws std::invalid_argument If `unk_token` is neither null nor a string, or names a token while a byte that
     *         well-formed UTF-8 holds is no token; the message names the byte.
     */
    void require_unknown_unused(const hopper::json::Object& model, std::span<const std::string> spellings) const;

    /**
     * @brief Returns the merges in rank order, each part's byte map undone.
     * @param model The model's object.
     * @return The merges.
     * @throws std::invalid_argument If the merges are not an array of merges, each a string of two nonempty parts
     *         separated by a space or an array of two nonempty strings, a part holds a character the byte map does not
     *         carry, or a pair is listed twice.
     */
    [[nodiscard]] std::vector<munch::verifier::Merge> merges(const hopper::json::Object& model) const;

    /**
     * @brief The file's path, for the refusals.
     */
    std::string name_;

    /**
     * @brief The file's root value.
     */
    hopper::json::Value root_;
};

/**
 * @brief Returns whether a byte stands for itself in GPT-2's byte map: the printable bytes `!` to `~`, `¡` to `¬` and
 *        `®` to `ÿ`, as encoder.py's bytes_to_unicode() lists them.
 * @param byte The byte.
 * @return True when the byte's character is the byte itself.
 */
[[nodiscard]] constexpr bool is_printable(const unsigned byte) noexcept
{
    return (byte >= 0x21U && byte <= 0x7EU) || (byte >= 0xA1U && byte <= 0xACU) || (byte >= 0xAEU && byte <= 0xFFU);
}

/**
 * @brief Returns GPT-2's byte map inverted: encoder.py's bytes_to_unicode(), which gives every printable byte its own
 *        character and the others, in byte order, the characters from U+0100 on, read from character to byte.
 * @return The byte of every character the map carries.
 */
[[nodiscard]] constexpr Byte_map_t byte_map_of()
{
    Byte_map_t map{};

    char32_t next{0x100};

    constexpr unsigned byte_count{256};

    for (unsigned byte{0}; byte < byte_count; ++byte)
    {
        const auto value{static_cast<unsigned char>(byte)};

        if (is_printable(byte))
        {
            map[byte] = value;

            continue;
        }

        map[next] = value;

        ++next;
    }

    return map;
}

/**
 * @brief GPT-2's byte map inverted, by code point.
 */
constexpr Byte_map_t byte_map{byte_map_of()};

/**
 * @brief Returns the whole of a file.
 * @param path The file's path.
 * @return Its bytes.
 * @throws std::runtime_error If it cannot be opened.
 */
[[nodiscard]] std::string contents(const std::filesystem::path& path)
{
    std::ifstream stream{path, std::ios::binary};

    if (!stream)
    {
        throw std::runtime_error{std::format("cannot read {}", path.string())};
    }

    return {std::istreambuf_iterator<char>{stream}, std::istreambuf_iterator<char>{}};
}

/**
 * @brief Returns the value a JSON file holds, parsed by hopper's RFC 8259 parser.
 * @param path The file's path.
 * @param name The file's path as the refusal names it.
 * @return The value.
 * @throws std::runtime_error If the file cannot be read.
 * @throws std::invalid_argument If the file is not JSON; the message carries the parser's, with its line and column.
 */
[[nodiscard]] hopper::json::Value parsed(const std::filesystem::path& path, const std::string_view name)
{
    const auto text{contents(path)};

    try
    {
        hopper::json::Parser parser{text};

        return parser.parse();
    }
    catch (const hopper::parse::Parse_error& error)
    {
        throw std::invalid_argument{std::format("read_tokenizer_json: {} is not JSON: {}", name, error.what())};
    }
}

/**
 * @brief Returns the last member of an object carrying a name, as Hugging Face's reader keeps the last.
 * @param object The object.
 * @param name The member's name.
 * @return The member's value, std::nullopt when no member carries the name.
 */
[[nodiscard]] Member_t member_of(const hopper::json::Object& object, const std::string_view name)
{
    const auto index{object.find(name)};

    if (!index)
    {
        return std::nullopt;
    }

    return std::cref(object.members[*index].value);
}

/**
 * @brief Returns whether a member is absent or null.
 * @param member The member.
 * @return True when it is.
 */
[[nodiscard]] bool is_null(const Member_t& member) noexcept
{
    return !member || member->get().is_null();
}

/**
 * @brief Returns whether a value is an object.
 * @param value The value.
 * @return True when it is.
 */
[[nodiscard]] bool is_object(const hopper::json::Value& value) noexcept
{
    return std::holds_alternative<hopper::json::Object>(value.node());
}

/**
 * @brief Returns whether a value is an array.
 * @param value The value.
 * @return True when it is.
 */
[[nodiscard]] bool is_array(const hopper::json::Value& value) noexcept
{
    return std::holds_alternative<hopper::json::Array>(value.node());
}

/**
 * @brief Returns whether a value is a string.
 * @param value The value.
 * @return True when it is.
 */
[[nodiscard]] bool is_string(const hopper::json::Value& value) noexcept
{
    return std::holds_alternative<std::string>(value.node());
}

/**
 * @brief Returns whether a value is a boolean.
 * @param value The value.
 * @return True when it is.
 */
[[nodiscard]] bool is_bool(const hopper::json::Value& value) noexcept
{
    return std::holds_alternative<bool>(value.node());
}

/**
 * @brief Returns whether a member is the boolean false.
 * @param member The member.
 * @return True when it is present and false.
 */
[[nodiscard]] bool is_false(const Member_t& member) noexcept
{
    return member && is_bool(*member) && !member->get().as_bool();
}

/**
 * @brief Returns whether a member is absent or the boolean false, so that a flag that is absent is read as false.
 * @param member The member.
 * @return True when it is.
 */
[[nodiscard]] bool is_unset(const Member_t& member) noexcept
{
    return !member || is_false(member);
}

/**
 * @brief Returns the type an object names in its member `type`, as Hugging Face's components name theirs.
 * @param value The value.
 * @return The type, empty when the value is not an object or names none.
 */
[[nodiscard]] std::string_view type_of(const hopper::json::Value& value)
{
    if (!is_object(value))
    {
        return {};
    }

    const auto type{member_of(value.as_object(), "type")};

    if (!type || !is_string(*type))
    {
        return {};
    }

    return type->get().as_string();
}

/**
 * @brief Returns a text as a refusal quotes it: a printable ASCII byte as itself, the quote and the backslash escaped,
 *        and every other byte as `\xHH`, so that a text outside ASCII reads the same in every terminal.
 * @param text The text's bytes.
 * @return The text, quoted.
 */
[[nodiscard]] std::string quoted_text(const std::string_view text)
{
    constexpr unsigned char first_printable{0x20};
    constexpr unsigned char last_printable{0x7E};

    std::string out{'"'};

    for (const auto byte : text)
    {
        const auto value{static_cast<unsigned char>(byte)};

        const auto printable{value >= first_printable && value <= last_printable};

        if (byte == '"' || byte == '\\')
        {
            out += std::format(R"(\{})", byte);
        }
        else if (printable)
        {
            out += byte;
        }
        else
        {
            out += std::format(R"(\x{:02X})", value);
        }
    }

    out += '"';

    return out;
}

/**
 * @brief Returns what a member holds, as a refusal describes it: absent, null, a boolean or a number as spelled, a
 *        string quoted, an array, or an object by the type it names.
 * @param member The member.
 * @return The description.
 */
[[nodiscard]] std::string described(const Member_t& member)
{
    if (!member)
    {
        return "absent";
    }

    const auto& value{member->get()};

    if (value.is_null())
    {
        return "null";
    }

    if (is_bool(value))
    {
        return value.as_bool() ? "true" : "false";
    }

    if (std::holds_alternative<hopper::json::Number>(value.node()))
    {
        return value.as_number().text;
    }

    if (is_string(value))
    {
        return quoted_text(value.as_string());
    }

    if (is_array(value))
    {
        return std::format("an array of {}", value.as_array().elements.size());
    }

    const auto type{type_of(value)};

    if (type.empty())
    {
        return "an object";
    }

    return std::format("a {} object", quoted_text(type));
}

/**
 * @brief Returns the first interval of a pattern's spelling that is followed by a plus, `{n}+`, `{n,}+`, `{,m}+` or
 *        `{n,m}+` after a character that is not a backslash, which Oniguruma, Hugging Face's engine, reads under its
 *        Ruby syntax as the interval repeated, since that syntax has no possessive interval.
 * @param spelling The spelling.
 * @return The interval with its plus, empty when the spelling holds none.
 */
[[nodiscard]] std::string_view repeated_interval(const std::string_view spelling) noexcept
{
    for (std::size_t open{spelling.find('{')}; open != std::string_view::npos; open = spelling.find('{', open + 1))
    {
        if (open > 0 && spelling[open - 1] == '\\')
        {
            continue;
        }

        const auto close{spelling.find('}', open)};

        if (close == std::string_view::npos || close + 1 >= spelling.size() || spelling[close + 1] != '+')
        {
            continue;
        }

        const auto bounds{spelling.substr(open + 1, close - open - 1)};

        const auto is_bound{
                [](const char character) { return character == ',' || (character >= '0' && character <= '9'); }};

        const auto commas{std::ranges::count(bounds, ',')};

        const auto digits{static_cast<std::ptrdiff_t>(bounds.size()) - commas};

        if (!std::ranges::all_of(bounds, is_bound) || commas > 1 || digits == 0)
        {
            continue;
        }

        return spelling.substr(open, close - open + 2);
    }

    return {};
}

/**
 * @brief Returns the id a value spells.
 * @param value The value.
 * @return The id, std::nullopt when the value is not a JSON integer from zero to the largest 32-bit id.
 */
[[nodiscard]] std::optional<Token_id_t> id_of(const hopper::json::Value& value)
{
    if (!std::holds_alternative<hopper::json::Number>(value.node()))
    {
        return std::nullopt;
    }

    const std::string_view text{value.as_number().text};

    const auto text_end{text.data() + text.size()};

    std::uint64_t id{};

    const auto [end, error]{std::from_chars(text.data(), text_end, id)};

    if (error != std::errc{} || end != text_end || id > std::numeric_limits<Token_id_t>::max())
    {
        return std::nullopt;
    }

    return static_cast<Token_id_t>(id);
}

/**
 * @brief Returns whether a byte continues a UTF-8 sequence rather than beginning one.
 * @param byte The byte.
 * @return True for a continuation byte, `10xxxxxx`.
 */
[[nodiscard]] constexpr bool is_continuation(const unsigned char byte) noexcept
{
    return (byte & 0xC0U) == 0x80U;
}

/**
 * @brief Returns the length of the well-formed UTF-8 sequence at an index, zero when none stands there: an ASCII byte,
 *        or a lead byte of the shape 110xxxxx, 1110xxxx or 11110xxx followed by as many continuation bytes as its shape
 *        says, the overlong, surrogate and beyond-U+10FFFF encodings excluded as the standard excludes them, which the
 *        second byte's narrower range after a lead of E0, ED, F0 or F4 rules out.
 * @param text The text.
 * @param at The index, within the text.
 * @return One to four, or zero.
 */
[[nodiscard]] constexpr std::size_t well_formed_length(const std::string_view text, const std::size_t at) noexcept
{
    const auto lead{static_cast<unsigned char>(text[at])};

    const auto length{
            lead < 0x80U                  ? 1UZ :
            lead >= 0xC2U && lead < 0xE0U ? 2UZ :
            lead >= 0xE0U && lead < 0xF0U ? 3UZ :
            lead >= 0xF0U && lead < 0xF5U ? 4UZ :
                                            0UZ};

    if (length == 0 || at + length > text.size())
    {
        return 0;
    }

    for (std::size_t index{1}; index < length; ++index)
    {
        if (!is_continuation(static_cast<unsigned char>(text[at + index])))
        {
            return 0;
        }
    }

    const auto second{static_cast<unsigned char>(text[at + (length > 1 ? 1 : 0)])};

    const auto malformed{
            (lead == 0xE0U && second < 0xA0U) || (lead == 0xEDU && second >= 0xA0U) ||
            (lead == 0xF0U && second < 0x90U) || (lead == 0xF4U && second >= 0x90U)};

    return malformed ? 0 : length;
}

/**
 * @brief Returns the code point of the well-formed UTF-8 sequence at an index and its length.
 * @param text The text.
 * @param at The index of the lead byte, within the text.
 * @return The code point and the number of bytes the sequence takes, std::nullopt when the bytes there are not UTF-8.
 */
[[nodiscard]] std::optional<std::pair<char32_t, std::size_t>> character_at(
        const std::string_view text, const std::size_t at) noexcept
{
    const auto length{well_formed_length(text, at)};

    if (length == 0)
    {
        return std::nullopt;
    }

    const auto lead{static_cast<unsigned char>(text[at])};

    char32_t character{static_cast<char32_t>(length == 1 ? lead : lead & (0xFFU >> (length + 1)))};

    for (std::size_t index{1}; index < length; ++index)
    {
        const auto continuation{static_cast<unsigned char>(text[at + index])};

        character = (character << 6U) | static_cast<char32_t>(continuation & 0x3FU);
    }

    return std::pair{character, length};
}

/**
 * @brief Returns the bytes of a text's characters with GPT-2's byte map undone.
 * @param text The text, its characters those of the byte map.
 * @return The bytes, or what the text holds instead: bytes that are not UTF-8, or a character the map does not carry.
 */
[[nodiscard]] std::expected<std::string, std::string> unmapped(const std::string_view text)
{
    std::string bytes{};

    for (std::size_t at{0}; at < text.size();)
    {
        const auto decoded{character_at(text, at)};

        if (!decoded)
        {
            return std::unexpected{std::string{"bytes that are not UTF-8"}};
        }

        const auto [character, length]{*decoded};

        if (character >= map_end || !byte_map[character])
        {
            return std::unexpected{std::format(
                    "U+{:04X}, which GPT-2's byte map does not carry", static_cast<std::uint32_t>(character))};
        }

        bytes += static_cast<char>(*byte_map[character]);

        at += length;
    }

    return bytes;
}

/**
 * @brief Returns whether a text begins with a code point of Unicode's White_Space, which the regex crate's `\s` reads:
 *        the tab to the carriage return, the space, U+0085, U+00A0, U+1680, U+2000 to U+200A, U+2028, U+2029, U+202F,
 *        U+205F and U+3000.
 * @param text The text.
 * @return True when it does.
 */
[[nodiscard]] bool begins_with_white_space(const std::string_view text) noexcept
{
    if (text.empty())
    {
        return false;
    }

    const auto first{character_at(text, 0)};

    if (!first)
    {
        return false;
    }

    const auto [character, length]{*first};

    constexpr std::array<char32_t, 25> white_space{
            0x09,   0x0A,   0x0B,   0x0C,   0x0D,   0x20,   0x85,   0xA0,   0x1680, 0x2000, 0x2001, 0x2002, 0x2003,
            0x2004, 0x2005, 0x2006, 0x2007, 0x2008, 0x2009, 0x200A, 0x2028, 0x2029, 0x202F, 0x205F, 0x3000};

    return std::ranges::contains(white_space, character);
}

/**
 * @brief Returns whether two spellings overlap: one holds the other, or a nonempty proper suffix of one is a prefix of
 *        the other, so that an occurrence of each can share a byte.
 * @param first The one spelling.
 * @param second The other.
 * @return True when they overlap.
 */
[[nodiscard]] bool overlap(const std::string_view first, const std::string_view second) noexcept
{
    if (first.contains(second) || second.contains(first))
    {
        return true;
    }

    const auto shorter{std::min(first.size(), second.size())};

    for (std::size_t length{1}; length < shorter; ++length)
    {
        if (first.ends_with(second.substr(0, length)) || second.ends_with(first.substr(0, length)))
        {
            return true;
        }
    }

    return false;
}

Tokenizer_json::Tokenizer_json(const std::filesystem::path& path) : name_{path.string()}, root_{parsed(path, name_)}
{
    if (!is_object(root_))
    {
        const auto found{described(std::cref(root_))};

        throw std::invalid_argument{
                std::format("read_tokenizer_json: {} is {}, where the reader takes an object", name_, found)};
    }
}

Definition Tokenizer_json::definition(const std::string_view published) const
{
    require_published(recognized(), published);

    auto steps{normalizer()};

    require_null("truncation");

    require_null("padding");

    require_post_processor();

    const auto& bpe{model()};

    const auto lookup{ignores_merges(bpe)};

    const auto& vocab{vocabulary(bpe)};

    auto tokens{added_tokens(vocab, steps)};

    auto spellings{ordinary(vocab, tokens)};

    require_unknown_unused(bpe, spellings);

    auto table{merges(bpe)};

    return {.merge_rule = Merge_rule::pairs,
            .whole_piece_lookup = lookup,
            .spellings = std::move(spellings),
            .merges = std::move(table),
            .specials = std::move(tokens.specials),
            .added = std::move(tokens.added),
            .normalizer = std::move(steps)};
}

Recognized Tokenizer_json::recognized() const
{
    const auto pre_tokenizer{member_of(root(), "pre_tokenizer")};

    const auto type{is_null(pre_tokenizer) ? std::string_view{} : type_of(*pre_tokenizer)};

    if (type == "ByteLevel")
    {
        const auto regex{applies_regex(pre_tokenizer->get().as_object(), "pre_tokenizer")};

        if (regex)
        {
            return {.spelling = std::string{byte_level_spelling},
                    .member = "pre_tokenizer",
                    .found = "a ByteLevel with its regex, GPT-2's pattern"};
        }

        return {.spelling = {},
                .member = "pre_tokenizer",
                .found = "a ByteLevel without its regex, which splits nothing"};
    }

    if (type != "Sequence")
    {
        refuse("pre_tokenizer", described(pre_tokenizer),
               "a ByteLevel, or a Sequence of a Split and a ByteLevel without its regex, of a Digits and a ByteLevel "
               "with its regex, or of DeepSeek-V3's or DeepSeek Coder's Splits and a ByteLevel without its regex");
    }

    const auto& sequence{pre_tokenizer->get().as_object()};

    const auto steps{member_of(sequence, "pretokenizers")};

    // A Sequence that holds no array is refused as a Split's would be.
    if (!steps || !is_array(*steps))
    {
        return split(sequence);
    }

    const auto& elements{steps->get().as_array().elements};

    const auto digits_first{!elements.empty() && type_of(elements.front()) == "Digits"};

    if (digits_first)
    {
        return digits(sequence);
    }

    return elements.size() > 2 ? splits(sequence) : split(sequence);
}

const hopper::json::Object& Tokenizer_json::root() const noexcept
{
    return std::get<hopper::json::Object>(root_.node());
}

bool Tokenizer_json::applies_regex(const hopper::json::Object& byte_level, const std::string_view member) const
{
    const auto prefix{member_of(byte_level, "add_prefix_space")};

    if (!is_false(prefix))
    {
        refuse(std::format("{}.add_prefix_space", member), described(prefix), "false");
    }

    const auto regex{member_of(byte_level, "use_regex")};

    if (!regex)
    {
        return true;
    }

    if (!is_bool(*regex))
    {
        refuse(std::format("{}.use_regex", member), described(regex), "true or false");
    }

    return regex->get().as_bool();
}

void Tokenizer_json::refuse(
        const std::string_view member, const std::string_view found, const std::string_view taken) const
{
    throw std::invalid_argument{
            std::format("read_tokenizer_json: {} of {} is {}, where the reader takes {}", member, name_, found, taken)};
}

Recognized Tokenizer_json::split(const hopper::json::Object& sequence) const
{
    const auto steps{member_of(sequence, "pretokenizers")};

    constexpr std::string_view steps_taken{
            "an array of a Split and a ByteLevel without its regex, of a Digits and a ByteLevel with its regex, or of "
            "DeepSeek-V3's or DeepSeek Coder's Splits and a ByteLevel without its regex"};

    if (!steps || !is_array(*steps))
    {
        refuse("pre_tokenizer.pretokenizers", described(steps), steps_taken);
    }

    const auto& elements{steps->get().as_array().elements};

    if (elements.size() != 2)
    {
        refuse("pre_tokenizer.pretokenizers", described(steps), steps_taken);
    }

    const auto& [split_step, byte_level_step]{[&] {
        return std::pair<const hopper::json::Value&, const hopper::json::Value&>{elements.front(), elements.back()};
    }()};

    if (type_of(split_step) != "Split")
    {
        const auto found{described(std::cref(split_step))};

        refuse("pre_tokenizer.pretokenizers[0]", found, "a Split or a Digits");
    }

    require_byte_level(byte_level_step, "pre_tokenizer.pretokenizers[1]", false);

    const auto& split_object{split_step.as_object()};

    const auto& spelling{regex_of(split_object, "pre_tokenizer.pretokenizers[0]")};

    const auto behavior{member_of(split_object, "behavior")};

    const auto invert{member_of(split_object, "invert")};

    const auto behavior_name{behavior && is_string(*behavior) ? std::string_view{behavior->get().as_string()} : ""};

    const auto inverted{invert && is_bool(*invert) && invert->get().as_bool()};

    const auto isolated{behavior_name == "Isolated" && is_unset(invert)};

    const auto removed{behavior_name == "Removed" && inverted};

    if (!isolated && !removed)
    {
        const auto found{
                std::format("a Split with the behavior {} and the invert {}", described(behavior), described(invert))};

        refuse("pre_tokenizer.pretokenizers[0]", found, "a Split isolated and not inverted, or removed and inverted");
    }

    constexpr std::string_view member{"pre_tokenizer.pretokenizers[0].pattern.Regex"};

    // A Split on the empty pattern parts a text into its characters, which the empty spelling does not mean.
    if (spelling.empty())
    {
        refuse(member, R"("")", "a nonempty pattern");
    }

    const auto interval{repeated_interval(spelling)};

    if (!interval.empty())
    {
        const auto found{std::format(
                "{}, whose {} Oniguruma, Hugging Face's engine, reads as the interval repeated and not as possessive",
                quoted_text(spelling), quoted_text(interval))};

        refuse(member, found, "no pattern with an interval followed by a plus");
    }

    return {.spelling = spelling, .member = std::string{member}, .found = quoted_text(spelling)};
}

void Tokenizer_json::require_byte_level(
        const hopper::json::Value& step, const std::string_view member, const bool with_regex) const
{
    if (type_of(step) != "ByteLevel")
    {
        const auto found{described(std::cref(step))};

        refuse(member, found, with_regex ? "a ByteLevel with its regex" : "a ByteLevel without its regex");
    }

    const auto& byte_level_object{step.as_object()};

    if (applies_regex(byte_level_object, member) != with_regex)
    {
        const auto use_regex{member_of(byte_level_object, "use_regex")};

        refuse(std::format("{}.use_regex", member), described(use_regex), with_regex ? "true" : "false");
    }
}

const std::string& Tokenizer_json::regex_of(const hopper::json::Object& split, const std::string_view member) const
{
    const auto pattern{member_of(split, "pattern")};

    if (!pattern || !is_object(*pattern))
    {
        refuse(std::format("{}.pattern", member), described(pattern), R"(an object of a string under "Regex")");
    }

    const auto regex{member_of(pattern->get().as_object(), "Regex")};

    if (!regex || !is_string(*regex))
    {
        refuse(std::format("{}.pattern.Regex", member), described(regex), "a string");
    }

    return regex->get().as_string();
}

Recognized Tokenizer_json::digits(const hopper::json::Object& sequence) const
{
    const auto& steps{member_of(sequence, "pretokenizers")->get()};

    const auto& elements{steps.as_array().elements};

    if (elements.size() != 2)
    {
        const auto found{described(std::cref(steps))};

        refuse("pre_tokenizer.pretokenizers", found, "an array of a Digits and a ByteLevel with its regex");
    }

    const auto& [digits_step, byte_level_step]{[&] {
        return std::pair<const hopper::json::Value&, const hopper::json::Value&>{elements.front(), elements.back()};
    }()};

    require_single_digits(digits_step.as_object(), "pre_tokenizer.pretokenizers[0]");

    require_byte_level(byte_level_step, "pre_tokenizer.pretokenizers[1]", true);

    return {.spelling = std::string{digits_spelling},
            .member = "pre_tokenizer",
            .found = "a Digits of single digits followed by a ByteLevel with its regex, GPT-2's pattern on each part"};
}

void Tokenizer_json::require_single_digits(const hopper::json::Object& digits, const std::string_view member) const
{
    const auto individual{member_of(digits, "individual_digits")};

    if (!individual || !is_bool(*individual) || !individual->get().as_bool())
    {
        refuse(std::format("{}.individual_digits", member), described(individual), "true");
    }
}

Recognized Tokenizer_json::splits(const hopper::json::Object& sequence) const
{
    const auto& steps{member_of(sequence, "pretokenizers")->get()};

    const auto& elements{steps.as_array().elements};

    const auto last{elements.size() - 1};

    const auto byte_level_member{std::format("pre_tokenizer.pretokenizers[{}]", last)};

    require_byte_level(elements.back(), byte_level_member, false);

    std::string spelling{};

    for (std::size_t index{0}; index < last; ++index)
    {
        const auto member{std::format("pre_tokenizer.pretokenizers[{}]", index)};

        const auto step{chain_step(elements[index], member)};

        spelling += index == 0 ? step : std::format("\n{}", step);
    }

    if (spelling == deepseek_v3_spelling)
    {
        return {.spelling = spelling,
                .member = "pre_tokenizer",
                .found = "DeepSeek-V3's three Splits followed by a ByteLevel without its regex"};
    }

    constexpr std::string_view deepseek_coder_found{
            "DeepSeek Coder's four Splits and a Digits of single digits followed by a ByteLevel without its regex"};

    if (spelling == deepseek_coder_spelling)
    {
        return {.spelling = spelling, .member = "pre_tokenizer", .found = std::string{deepseek_coder_found}};
    }

    const auto found{std::format(
            "an array of {}, Splits followed by a ByteLevel without its regex whose steps no pattern matisse describes "
            "runs",
            elements.size())};

    refuse("pre_tokenizer.pretokenizers", found,
           "DeepSeek-V3's three Splits, or DeepSeek Coder's four Splits and a Digits, followed by a ByteLevel without "
           "its regex");
}

std::string Tokenizer_json::chain_step(const hopper::json::Value& step, const std::string_view member) const
{
    const auto type{type_of(step)};

    if (type == "Digits")
    {
        require_single_digits(step.as_object(), member);

        return "a Digits of single digits";
    }

    if (type != "Split")
    {
        refuse(member, described(std::cref(step)), "a Split or a Digits");
    }

    const auto& split_object{step.as_object()};

    const auto behavior{member_of(split_object, "behavior")};

    const auto invert{member_of(split_object, "invert")};

    const auto isolated{behavior && is_string(*behavior) && behavior->get().as_string() == "Isolated"};

    if (!isolated || !is_unset(invert))
    {
        const auto found{
                std::format("a Split with the behavior {} and the invert {}", described(behavior), described(invert))};

        refuse(member, found, "a Split isolated and not inverted");
    }

    return regex_of(split_object, member);
}

void Tokenizer_json::require_published(const Recognized& recognized, const std::string_view published) const
{
    if (recognized.spelling == published)
    {
        return;
    }

    const auto split_on{std::format("a Split on {} followed by a ByteLevel without its regex", quoted_text(published))};

    constexpr std::string_view digits_taken{"a Digits of single digits followed by a ByteLevel with its regex"};

    constexpr std::string_view deepseek_v3_taken{
            "DeepSeek-V3's three Splits followed by a ByteLevel without its regex"};

    constexpr std::string_view deepseek_coder_taken{
            "DeepSeek Coder's four Splits and a Digits of single digits followed by a ByteLevel without its regex"};

    const auto taken{
            published.empty()                 ? std::string{"a ByteLevel without its regex, for the empty spelling"} :
            published == byte_level_spelling  ? std::format("a ByteLevel with its regex, or {}", split_on) :
            published == digits_spelling      ? std::format("{}, or {}", digits_taken, split_on) :
            published == deepseek_v3_spelling ? std::format("{}, or {}", deepseek_v3_taken, split_on) :
            published == deepseek_coder_spelling ? std::format("{}, or {}", deepseek_coder_taken, split_on) :
                                                   split_on};

    refuse(recognized.member, recognized.found, taken);
}

std::vector<Normalization> Tokenizer_json::normalizer() const
{
    const auto found{member_of(root(), "normalizer")};

    std::vector<Normalization> steps{};

    if (!is_null(found))
    {
        append_steps(*found, "normalizer", steps);
    }

    return steps;
}

void Tokenizer_json::append_steps(
        const hopper::json::Value& normalizer, const std::string_view member, std::vector<Normalization>& steps) const
{
    const auto type{type_of(normalizer)};

    if (type == "NFC")
    {
        steps.push_back(Normalization::nfc);

        return;
    }

    constexpr std::string_view taken{"null, an NFC normalizer or a Sequence of them"};

    if (type != "Sequence")
    {
        const auto found{described(std::cref(normalizer))};

        refuse(member, found, taken);
    }

    const auto normalizers{member_of(normalizer.as_object(), "normalizers")};

    const auto normalizers_member{std::format("{}.normalizers", member)};

    if (!normalizers || !is_array(*normalizers))
    {
        refuse(normalizers_member, described(normalizers), "an array of NFC normalizers or Sequences of them");
    }

    for (const auto& [index, step] : std::views::enumerate(normalizers->get().as_array().elements))
    {
        append_steps(step, std::format("{}[{}]", normalizers_member, index), steps);
    }
}

void Tokenizer_json::require_null(const std::string_view member) const
{
    const auto value{member_of(root(), member)};

    if (!is_null(value))
    {
        refuse(member, described(value), "null");
    }
}

void Tokenizer_json::require_post_processor() const
{
    const auto post_processor{member_of(root(), "post_processor")};

    if (is_null(post_processor))
    {
        return;
    }

    if (type_of(*post_processor) != "Sequence")
    {
        require_adds_only_special(*post_processor, "post_processor");

        return;
    }

    const auto processors{member_of(post_processor->get().as_object(), "processors")};

    if (!processors || !is_array(*processors))
    {
        refuse("post_processor.processors", described(processors),
               "an array of a ByteLevel, a RobertaProcessing and a TemplateProcessing");
    }

    for (const auto& [index, processor] : std::views::enumerate(processors->get().as_array().elements))
    {
        require_adds_only_special(processor, std::format("post_processor.processors[{}]", index));
    }
}

void Tokenizer_json::require_adds_only_special(
        const hopper::json::Value& processor, const std::string_view member) const
{
    const auto type{type_of(processor)};

    if (type == "ByteLevel" || type == "RobertaProcessing")
    {
        return;
    }

    if (type != "TemplateProcessing")
    {
        const auto found{described(std::cref(processor))};

        refuse(member, found,
               "null, a ByteLevel, a RobertaProcessing, a TemplateProcessing or a Sequence of them, which add tokens "
               "only under add_special_tokens");
    }

    const auto single{member_of(processor.as_object(), "single")};

    const auto single_member{std::format("{}.single", member)};

    constexpr std::string_view taken{
            "an array of pieces, each a special token or the sequence A, that holds the sequence once, since "
            "Hugging Face writes a text's ids once for every sequence of the template"};

    if (!single || !is_array(*single))
    {
        refuse(single_member, described(single), taken);
    }

    // A piece is an object of one member, a SpecialToken or a Sequence with its id, A for a single text.
    const auto is_special{[](const hopper::json::Value& piece) {
        return is_object(piece) && member_of(piece.as_object(), "SpecialToken").has_value();
    }};

    const auto is_sequence{[](const hopper::json::Value& piece) {
        if (!is_object(piece))
        {
            return false;
        }

        const auto sequence{member_of(piece.as_object(), "Sequence")};

        if (!sequence || !is_object(*sequence))
        {
            return false;
        }

        const auto id{member_of(sequence->get().as_object(), "id")};

        return id && is_string(*id) && id->get().as_string() == "A";
    }};

    const auto& pieces{single->get().as_array().elements};

    for (const auto& [index, piece] : std::views::enumerate(pieces))
    {
        if (!is_special(piece) && !is_sequence(piece))
        {
            const auto found{described(std::cref(piece))};

            refuse(std::format("{}[{}]", single_member, index), found, "a special token or the sequence A");
        }
    }

    const auto sequences{std::ranges::count_if(pieces, is_sequence)};

    if (sequences != 1)
    {
        const auto found{std::format("a template that holds the sequence A {} times", sequences)};

        refuse(single_member, found, taken);
    }
}

const hopper::json::Object& Tokenizer_json::model() const
{
    const auto model{member_of(root(), "model")};

    if (!model || !is_object(*model))
    {
        refuse("model", described(model), "a BPE model");
    }

    const auto& bpe{model->get().as_object()};

    const auto type{member_of(bpe, "type")};

    if (type && type_of(*model) != "BPE")
    {
        refuse("model.type", described(type), R"("BPE")");
    }

    const auto dropout{member_of(bpe, "dropout")};

    if (!is_null(dropout))
    {
        refuse("model.dropout", described(dropout), "null");
    }

    constexpr std::array<std::string_view, 2> affixes{"continuing_subword_prefix", "end_of_word_suffix"};

    for (const auto affix : affixes)
    {
        const auto value{member_of(bpe, affix)};

        if (is_null(value))
        {
            continue;
        }

        const auto& held{value->get()};

        if (!is_string(held) || !held.as_string().empty())
        {
            refuse(std::format("model.{}", affix), described(value), R"(null or "")");
        }
    }

    const auto fallback{member_of(bpe, "byte_fallback")};

    if (!is_unset(fallback))
    {
        refuse("model.byte_fallback", described(fallback), "false");
    }

    return bpe;
}

bool Tokenizer_json::ignores_merges(const hopper::json::Object& model) const
{
    const auto ignore{member_of(model, "ignore_merges")};

    if (!ignore)
    {
        return false;
    }

    if (!is_bool(*ignore))
    {
        refuse("model.ignore_merges", described(ignore), "true or false");
    }

    return ignore->get().as_bool();
}

const hopper::json::Object& Tokenizer_json::vocabulary(const hopper::json::Object& model) const
{
    const auto vocab{member_of(model, "vocab")};

    if (!vocab || !is_object(*vocab))
    {
        refuse("model.vocab", described(vocab), "an object of spellings and their ids");
    }

    return vocab->get().as_object();
}

Added_tokens Tokenizer_json::added_tokens(
        const hopper::json::Object& vocab, const std::span<const Normalization> normalizer) const
{
    const auto listed_tokens{member_of(root(), "added_tokens")};

    if (is_null(listed_tokens))
    {
        return {};
    }

    if (!is_array(*listed_tokens))
    {
        refuse("added_tokens", described(listed_tokens), "an array of added tokens");
    }

    std::vector<Special_token> listed{};

    Added_tokens tokens{};

    for (const auto& [index, token] : std::views::enumerate(listed_tokens->get().as_array().elements))
    {
        const auto member{std::format("added_tokens[{}]", index)};

        if (!is_object(token))
        {
            const auto found{described(std::cref(token))};

            refuse(member, found, "an object of a content and an id");
        }

        const auto& fields{token.as_object()};

        const auto content{member_of(fields, "content")};

        if (!content || !is_string(*content))
        {
            refuse(std::format("{}.content", member), described(content), "a nonempty string");
        }

        const auto& spelling{content->get().as_string()};

        if (spelling.empty())
        {
            refuse(std::format("{}.content", member), described(content), "a nonempty string");
        }

        const auto special{member_of(fields, "special")};

        const auto single_word{member_of(fields, "single_word")};

        if (!is_unset(single_word))
        {
            refuse(std::format("{}.single_word", member), described(single_word), "false");
        }

        // A flag of the token, false when absent.
        const auto flag_of{[&](const std::string_view name) {
            const auto flag{member_of(fields, name)};

            if (flag && !is_bool(*flag))
            {
                refuse(std::format("{}.{}", member, name), described(flag), "true or false");
            }

            return flag && flag->get().as_bool();
        }};

        const auto marked{flag_of("normalized")};

        const auto lstrip{flag_of("lstrip")};

        const auto rstrip{flag_of("rstrip")};

        const auto id{member_of(fields, "id")};

        if (!id)
        {
            refuse_id(std::format("{}.id", member), id);
        }

        const auto token_id{id_of(*id)};

        if (!token_id)
        {
            refuse_id(std::format("{}.id", member), id);
        }

        const Special_token read{
                .spelling = spelling,
                .id = *token_id,
                .normalized = marked,
                .lstrip = lstrip,
                .rstrip = rstrip};

        listed.push_back(read);

        auto& kind{is_unset(special) ? tokens.added : tokens.specials};

        kind.push_back(read);
    }

    require_assigned_ids(listed, vocab);

    require_apart(tokens, normalizer);

    require_strips_apart(tokens);

    std::ranges::stable_sort(tokens.specials, {}, &Special_token::id);

    std::ranges::stable_sort(tokens.added, {}, &Special_token::id);

    return tokens;
}

void Tokenizer_json::refuse_id(const std::string_view member, const Member_t& value) const
{
    const auto taken{std::format("an id from 0 to {}", std::numeric_limits<Token_id_t>::max())};

    refuse(member, described(value), taken);
}

void Tokenizer_json::require_assigned_ids(
        const std::span<const Special_token> listed, const hopper::json::Object& vocab) const
{
    // The id the vocabulary gives each special token's spelling, the last of its members as Hugging Face's map keeps.
    std::map<std::string_view, std::optional<Token_id_t>> in_vocabulary{};

    for (const auto& [spelling, id, normalized, lstrip, rstrip] : listed)
    {
        in_vocabulary.try_emplace(spelling);
    }

    for (const auto& [characters, value] : vocab.members)
    {
        const auto found{in_vocabulary.find(characters)};

        if (found == in_vocabulary.end())
        {
            continue;
        }

        const auto id{id_of(value)};

        if (!id)
        {
            const auto member{std::format("model.vocab[{}]", quoted_text(characters))};

            refuse_id(member, std::cref(value));
        }

        auto& [spelling, given]{*found};

        given = *id;
    }

    // The id past the vocabulary that the next token outside it is given.
    auto next{vocab.members.size()};

    for (const auto& [index, token] : std::views::enumerate(listed))
    {
        const auto& [spelling, id, normalized, lstrip, rstrip]{token};

        const auto vocabulary_id{in_vocabulary.at(spelling)};

        const auto given{vocabulary_id ? std::size_t{*vocabulary_id} : next};

        if (id != given)
        {
            refuse(std::format("added_tokens[{}].id", index), std::format("{}", id),
                   std::format("{}, the id Hugging Face gives the token", given));
        }

        if (!vocabulary_id)
        {
            ++next;
        }
    }
}

void Tokenizer_json::require_apart(const Added_tokens& tokens, const std::span<const Normalization> normalizer) const
{
    const auto& [specials, added]{tokens};

    // The spelling a pass matches: a token's own, or one marked normalized normalized by every step.
    const auto matched{[normalizer](const Special_token& token) {
        auto spelling{token.spelling};

        if (!token.normalized)
        {
            return spelling;
        }

        for (const auto step : normalizer)
        {
            switch (step)
            {
            case Normalization::nfc:
                spelling = normalize::nfc(spelling);

                break;
            }
        }

        return spelling;
    }};

    for (const auto& token : added)
    {
        const auto& [spelling, id, normalized, lstrip, rstrip]{token};

        const auto overlapping{[&](const Special_token& special) {
            return special.normalized == normalized && overlap(matched(token), matched(special));
        }};

        const auto found{std::ranges::find_if(specials, overlapping)};

        if (found == specials.end())
        {
            continue;
        }

        const auto pass{normalized ? "with" : "without"};

        const auto found_pair{std::format(
                "the added token {}, which is not special, and the special token {}, both {} the mark normalized, "
                "which overlap",
                quoted_text(spelling), quoted_text(found->spelling), pass)};

        refuse("added_tokens", found_pair,
               "no such pair, since Hugging Face skips a special token it reads as text only once its scan has passed "
               "the occurrence");
    }
}

void Tokenizer_json::require_strips_apart(const Added_tokens& tokens) const
{
    const auto& [specials, added]{tokens};

    std::vector<Special_token> every{specials};

    every.insert(every.end(), added.begin(), added.end());

    for (const auto& stripping : every)
    {
        const auto beginning_white{[&](const Special_token& token) {
            return token.normalized == stripping.normalized && begins_with_white_space(token.spelling);
        }};

        const auto found{std::ranges::find_if(every, beginning_white)};

        if (!stripping.rstrip || found == every.end())
        {
            continue;
        }

        const auto pass{stripping.normalized ? "with" : "without"};

        const auto found_pair{std::format(
                "the token {}, marked rstrip, and the token {}, which begins with white space, both {} the mark "
                "normalized",
                quoted_text(stripping.spelling), quoted_text(found->spelling), pass)};

        refuse("added_tokens", found_pair,
               "no such pair, since Hugging Face's scan goes on after a match and not after the white space its rstrip "
               "takes, so that it cuts that white space out twice");
    }
}

std::vector<std::string> Tokenizer_json::ordinary(const hopper::json::Object& vocab, const Added_tokens& tokens) const
{
    const auto& [specials, added]{tokens};

    // The spelling of every added token, special or not, by its id.
    std::map<Token_id_t, std::string_view> added_spellings{};

    for (const auto& token : specials)
    {
        added_spellings.emplace(token.id, token.spelling);
    }

    for (const auto& token : added)
    {
        added_spellings.emplace(token.id, token.spelling);
    }

    Entries_t entries{};

    for (const auto& [characters, value] : vocab.members)
    {
        const auto member{[&] { return std::format("model.vocab[{}]", quoted_text(characters)); }};

        const auto id{id_of(value)};

        if (!id)
        {
            refuse_id(member(), std::cref(value));
        }

        const auto token{added_spellings.find(*id)};

        const auto shared{token != added_spellings.end()};

        auto bytes{unmapped(characters)};

        // No piece spells a key outside the byte map, so at an added token's id the entry is a hole the token takes.
        if (!bytes && shared)
        {
            entries.emplace_back(std::string{}, *id);

            continue;
        }

        if (!bytes)
        {
            refuse_holding(member(), bytes.error());
        }

        if (!shared)
        {
            entries.emplace_back(std::move(*bytes), *id);

            continue;
        }

        const auto& [token_id, spelling]{*token};

        if (*bytes != spelling)
        {
            const auto found{std::format(
                    "{}, the id of the added token {}, whose bytes the entry does not spell", *id,
                    quoted_text(spelling))};

            refuse(member(), found, "an entry that spells its added token, since the id would decode two ways");
        }

        entries.emplace_back(std::move(*bytes), *id);
    }

    const auto entry_ids{entries | std::views::elements<1>};

    const auto size{entries.empty() ? 0UZ : std::size_t{std::ranges::max(entry_ids)} + 1};

    std::vector<std::string> spellings(size);

    std::vector<bool> placed(size);

    for (auto& [bytes, token] : entries)
    {
        if (placed[token])
        {
            throw std::invalid_argument{std::format(
                    "read_tokenizer_json: the ordinary ids of {} are not dense from zero: the id {} repeats", name_,
                    token)};
        }

        placed[token] = true;

        spellings[token] = std::move(bytes);
    }

    const auto is_added{[&added_spellings](const Token_id_t id) { return added_spellings.contains(id); }};

    // One past the greatest id of an entry that is no added token's, below which every id is an entry's or an added
    // token's.
    std::size_t dense_end{0};

    for (const auto token : entry_ids)
    {
        if (!is_added(token))
        {
            dense_end = std::max(dense_end, std::size_t{token} + 1);
        }
    }

    for (std::size_t id{0}; id < dense_end; ++id)
    {
        const auto token_id{static_cast<Token_id_t>(id)};

        if (!placed[id] && !is_added(token_id))
        {
            throw std::invalid_argument{std::format(
                    "read_tokenizer_json: the ordinary ids of {} are not dense from zero: the id {}, below the entry "
                    "at {}, is neither an entry's nor an added token's",
                    name_, id, dense_end - 1)};
        }
    }

    // Each spelling is seen once with the id it is placed at, a hole holding none.
    std::map<std::string_view, std::size_t> ids{};

    for (const auto& [id, spelling] : std::views::enumerate(spellings))
    {
        if (spelling.empty())
        {
            continue;
        }

        const auto [listed, inserted]{ids.try_emplace(spelling, id)};

        if (!inserted)
        {
            const auto& [listed_spelling, listed_id]{*listed};

            throw std::invalid_argument{std::format(
                    "read_tokenizer_json: the token at id {} of {} repeats the spelling of the token at id {}", id,
                    name_, listed_id)};
        }
    }

    return spellings;
}

void Tokenizer_json::refuse_holding(const std::string_view member, const std::string_view held) const
{
    throw std::invalid_argument{std::format("read_tokenizer_json: {} of {} holds {}", member, name_, held)};
}

void Tokenizer_json::require_unknown_unused(
        const hopper::json::Object& model, const std::span<const std::string> spellings) const
{
    const auto unknown{member_of(model, "unk_token")};

    if (is_null(unknown))
    {
        return;
    }

    if (!is_string(*unknown))
    {
        refuse("model.unk_token", described(unknown), "null or a string");
    }

    constexpr unsigned byte_count{256};

    std::array<bool, byte_count> held{};

    for (const auto& spelling : spellings)
    {
        if (spelling.size() == 1)
        {
            held[static_cast<unsigned char>(spelling.front())] = true;
        }
    }

    // Well-formed UTF-8 holds every byte but C0, C1 and F5 to FF.
    const auto in_utf8{[](const unsigned byte) { return byte < 0xC0U || (byte >= 0xC2U && byte <= 0xF4U); }};

    for (unsigned byte{0}; byte < byte_count; ++byte)
    {
        if (held[byte] || !in_utf8(byte))
        {
            continue;
        }

        const auto taken{std::format(
                R"(null while the byte \x{:02X}, which well-formed UTF-8 holds, is no token, since Hugging Face would )"
                "give the unknown token for it where the merge drops it",
                byte)};

        refuse("model.unk_token", described(unknown), taken);
    }
}

std::vector<munch::verifier::Merge> Tokenizer_json::merges(const hopper::json::Object& model) const
{
    const auto listed{member_of(model, "merges")};

    if (!listed || !is_array(*listed))
    {
        refuse("model.merges", described(listed), "an array of merges");
    }

    std::vector<munch::verifier::Merge> table{};

    std::map<std::pair<std::string, std::string>, std::size_t> ranks{};

    // A merge is a string of two parts at its first space, or an array of the two.
    const auto parts_of{
            [](const hopper::json::Value& merge) -> std::optional<std::pair<std::string_view, std::string_view>> {
                if (is_string(merge))
                {
                    const std::string_view text{merge.as_string()};

                    const auto space{text.find(' ')};

                    if (space == std::string_view::npos)
                    {
                        return std::nullopt;
                    }

                    return std::pair{text.substr(0, space), text.substr(space + 1)};
                }

                const auto two_strings{
                        is_array(merge) && merge.as_array().elements.size() == 2 &&
                        std::ranges::all_of(merge.as_array().elements, is_string)};

                if (!two_strings)
                {
                    return std::nullopt;
                }

                const auto& elements{merge.as_array().elements};

                return std::pair{
                        std::string_view{elements.front().as_string()}, std::string_view{elements.back().as_string()}};
            }};

    for (const auto& [rank, merge] : std::views::enumerate(listed->get().as_array().elements))
    {
        const auto member{[rank] { return std::format("model.merges[{}]", rank); }};

        const auto parts{parts_of(merge)};

        constexpr std::string_view taken{
                "two nonempty parts separated by a space, or an array of two nonempty strings"};

        if (!parts)
        {
            const auto found{described(std::cref(merge))};

            refuse(member(), found, taken);
        }

        const auto [left_characters, right_characters]{*parts};

        if (left_characters.empty() || right_characters.empty())
        {
            const auto found{described(std::cref(merge))};

            refuse(member(), found, taken);
        }

        auto left{unmapped(left_characters)};

        auto right{unmapped(right_characters)};

        if (!left || !right)
        {
            refuse_holding(member(), left ? right.error() : left.error());
        }

        const auto [repeated, inserted]{ranks.try_emplace({*left, *right}, rank)};

        if (!inserted)
        {
            const auto& [pair, repeated_rank]{*repeated};

            throw std::invalid_argument{std::format(
                    "read_tokenizer_json: {} of {}, the merge ({}, {}), repeats the merge at rank {}", member(), name_,
                    quoted_text(*left), quoted_text(*right), repeated_rank)};
        }

        table.push_back({.left = std::move(*left), .right = std::move(*right)});
    }

    return table;
}

} // namespace

Definition read_tokenizer_json(const std::filesystem::path& path, const std::string_view published)
{
    const Tokenizer_json file{path};

    return file.definition(published);
}

std::string tokenizer_json_spelling(const std::filesystem::path& path)
{
    const Tokenizer_json file{path};

    auto [spelling, member, found]{file.recognized()};

    return std::move(spelling);
}

} // namespace matisse::load
