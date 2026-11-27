// The extension module of matisse-tokenizer, matisse_tokenizer._core: matisse's loaders, validator and encoder as
// Python sees them. Python's matisse_tokenizer package builds the tiktoken interface on top; this module only converts
// and calls, and every decision is matisse's. A text is read from a Python string as its UTF-8, which CPython keeps
// with the string, and every encoding runs with the interpreter lock released, so that threads encode at once.

#include <algorithm>
#include <atomic>
#include <cstddef>
#include <cstdint>
#include <exception>
#include <format>
#include <limits>
#include <memory>
#include <mutex>
#include <nanobind/nanobind.h>
#include <nanobind/ndarray.h>
#include <nanobind/stl/pair.h>
#include <nanobind/stl/string.h>
#include <nanobind/stl/string_view.h>
#include <nanobind/stl/vector.h>
#include <ranges>
#include <stdexcept>
#include <string>
#include <string_view>
#include <thread>
#include <tuple>
#include <utility>
#include <vector>

#include "matisse/encode/encoder.hpp"
#include "matisse/encode/piece_cache.hpp"
#include "matisse/encode/prefix_keeper.hpp"
#include "matisse/encode/stream_encoder.hpp"
#include "matisse/load/definition.hpp"
#include "matisse/lookup/tokenizers.hpp"
#include "matisse/validate/merges.hpp"
#include "matisse/validate/report.hpp"

namespace nb = nanobind;

namespace
{
/**
 * @brief The ids of a text.
 */
using Ids_t = std::vector<matisse::load::Token_id_t>;

/**
 * @brief The ids of a text as a NumPy array that owns them.
 */
using Id_array_t = nb::ndarray<nb::numpy, const matisse::load::Token_id_t, nb::ndim<1>>;

/**
 * @brief Returns a definition's special tokens, each its spelling and its id.
 * @param definition The definition.
 * @return The special tokens, in the definition's order.
 */
[[nodiscard]] std::vector<std::pair<std::string, matisse::load::Token_id_t>> specials_of(
        const matisse::load::Definition& definition)
{
    std::vector<std::pair<std::string, matisse::load::Token_id_t>> specials{};

    for (const auto& [spelling, id, normalized, lstrip, rstrip] : definition.specials)
    {
        specials.emplace_back(spelling, id);
    }

    return specials;
}

/**
 * @brief Returns a definition's added tokens that are not special, each its spelling and its id.
 * @param definition The definition.
 * @return The added tokens, in the definition's order.
 */
[[nodiscard]] std::vector<std::pair<std::string, matisse::load::Token_id_t>> added_of(
        const matisse::load::Definition& definition)
{
    std::vector<std::pair<std::string, matisse::load::Token_id_t>> added{};

    for (const auto& [spelling, id, normalized, lstrip, rstrip] : definition.added)
    {
        added.emplace_back(spelling, id);
    }

    return added;
}

/**
 * @brief Returns the spellings of a definition's special and added tokens that carry a mark: `normalized`, cut out of a
 *        text after the others, `lstrip` or `rstrip`, taking the white space before or after an occurrence.
 * @param definition The definition.
 * @param mark The mark.
 * @return The spellings, the special tokens' first, each in the definition's order.
 */
[[nodiscard]] std::vector<std::string> marked_of(
        const matisse::load::Definition& definition, bool matisse::load::Special_token::* const mark)
{
    std::vector<std::string> spellings{};

    const auto append_marked{[&spellings, mark](const std::vector<matisse::load::Special_token>& tokens) {
        for (const auto& token : tokens)
        {
            if (token.*mark)
            {
                spellings.push_back(token.spelling);
            }
        }
    }};

    append_marked(definition.specials);

    append_marked(definition.added);

    return spellings;
}

/**
 * @brief Returns the bytes of every ordinary token of a definition, by id.
 * @param definition The definition.
 * @return The bytes, a list of bytes objects.
 */
[[nodiscard]] nb::list spellings_of(const matisse::load::Definition& definition)
{
    nb::list spellings{};

    for (const auto& spelling : definition.spellings)
    {
        spellings.append(nb::bytes{spelling.data(), spelling.size()});
    }

    return spellings;
}

/**
 * @brief Constructs an encoder in place, with the interpreter lock released while it builds its tables.
 * @param encoder Where the encoder is constructed.
 * @param definition The definition, copied.
 * @param report The report of the definition's pattern.
 * @param allowed The spellings of the special tokens cut out of a text.
 * @throws std::invalid_argument If the encoder refuses the definition or an allowed spelling.
 */
void construct_encoder(
        matisse::encode::Encoder* encoder, const matisse::load::Definition& definition,
        const matisse::validate::Report& report, const std::vector<std::string>& allowed)
{
    const nb::gil_scoped_release release{};

    new (encoder) matisse::encode::Encoder{definition, report, matisse::validate::Inventory::factorization, allowed};
}

/**
 * @brief Returns the UTF-8 of a Python string, which CPython keeps with the string for as long as it lives.
 * @param text The string.
 * @return The bytes, valid while the string lives.
 * @throws nb::builtin_exception A TypeError if the object is not a string, with the message tiktoken's core gives.
 * @throws nb::python_error The UnicodeEncodeError CPython raises for a string holding a lone surrogate, which no UTF-8
 *         spells.
 */
[[nodiscard]] std::string_view utf8_of(const nb::handle text)
{
    if (!nb::isinstance<nb::str>(text))
    {
        const auto type_name{nb::type_name(text.type())};

        const auto described{text.is_none() ? std::string{"'None'"} : std::format("'{}' object", type_name.c_str())};

        const auto message{std::format("{} is not an instance of 'str'", described)};

        throw nb::builtin_exception{nb::exception_type::type_error, message.c_str()};
    }

    Py_ssize_t size{};

    const auto* const bytes{PyUnicode_AsUTF8AndSize(text.ptr(), &size)};

    if (bytes == nullptr)
    {
        throw nb::python_error{};
    }

    return {bytes, static_cast<std::size_t>(size)};
}

/**
 * @brief Runs work with the interpreter lock released, taken again before it returns or throws.
 * @tparam Work The type of the work.
 * @param work The work, which touches no Python object.
 * @return What the work returns.
 */
template <typename Work>
[[nodiscard]] auto released(const Work& work)
{
    const nb::gil_scoped_release release{};

    return work();
}

/**
 * @brief Returns the ids of a text, with a piece cache the calling thread keeps across its calls.
 * @param encoder The encoder.
 * @param text The text.
 * @param cache The cache, made for this encoder.
 * @return The ids.
 * @throws std::invalid_argument If the cache was made for another encoder.
 * @throws nb::builtin_exception A TypeError if the text is not a string.
 * @throws nb::python_error If the text holds a lone surrogate.
 */
[[nodiscard]] Ids_t encode_ids(
        const matisse::encode::Encoder& encoder, const nb::handle text, matisse::encode::Piece_cache& cache)
{
    const auto view{utf8_of(text)};

    return released([&] { return encoder.encode(view, cache); });
}

/**
 * @brief Returns ids as a read-only NumPy array that owns them, with no copy, an empty one included.
 * @param ids The ids.
 * @return The array.
 */
[[nodiscard]] Id_array_t array_of(Ids_t ids)
{
    auto owned{std::make_unique<Ids_t>(std::move(ids))};

    // NumPy makes a writable array of its own for a null buffer, which an empty vector may hold.
    owned->reserve(1);

    const auto data{owned->data()};

    const auto size{owned->size()};

    const nb::capsule owner{owned.release(), [](void* held) noexcept { delete static_cast<Ids_t*>(held); }};

    return Id_array_t{data, {size}, owner};
}

/**
 * @brief Returns the ids of a text as a NumPy array, with a piece cache the calling thread keeps across its calls.
 * @param encoder The encoder.
 * @param text The text.
 * @param cache The cache, made for this encoder.
 * @return The ids.
 * @throws std::invalid_argument If the cache was made for another encoder.
 * @throws nb::builtin_exception A TypeError if the text is not a string.
 * @throws nb::python_error If the text holds a lone surrogate.
 */
[[nodiscard]] Id_array_t encode_array(
        const matisse::encode::Encoder& encoder, const nb::handle text, matisse::encode::Piece_cache& cache)
{
    return array_of(encode_ids(encoder, text, cache));
}

/**
 * @brief Returns the ids of a text encoded in concurrent chunks cut at certified cuts, which are encode()'s.
 * @param encoder The encoder.
 * @param text The text.
 * @param chunks The number of chunks aimed for, one thread each.
 * @return The ids.
 * @throws nb::builtin_exception A TypeError if the text is not a string.
 * @throws nb::python_error If the text holds a lone surrogate.
 */
[[nodiscard]] Ids_t encode_parallel_ids(
        const matisse::encode::Encoder& encoder, const nb::handle text, const std::size_t chunks)
{
    const auto view{utf8_of(text)};

    return released([&] { return encoder.encode_parallel(view, chunks); });
}

/**
 * @brief Returns the ids of a text encoded in concurrent chunks as a NumPy array.
 * @param encoder The encoder.
 * @param text The text.
 * @param chunks The number of chunks aimed for, one thread each.
 * @return The ids.
 * @throws nb::builtin_exception A TypeError if the text is not a string.
 * @throws nb::python_error If the text holds a lone surrogate.
 */
[[nodiscard]] Id_array_t encode_parallel_array(
        const matisse::encode::Encoder& encoder, const nb::handle text, const std::size_t chunks)
{
    return array_of(encode_parallel_ids(encoder, text, chunks));
}

/**
 * @brief Returns the ids of every text of a batch, encode() called on each by a pool of threads that take the next text
 *        from a shared counter, the calling thread one of them, each thread keeping one piece cache across the texts it
 *        takes, as matisse's bench encodes a batch.
 * @param encoder The encoder.
 * @param texts The texts.
 * @param threads The threads of the pool, at least one.
 * @return The ids of each text, in the texts' order.
 * @throws nb::builtin_exception A TypeError if an item is not a string, with the message tiktoken's core gives.
 * @throws nb::python_error If an item holds a lone surrogate.
 * @throws std::invalid_argument If a text is refused, the first refusal rethrown once every thread has joined.
 */
[[nodiscard]] std::vector<Ids_t> encode_batch(
        const matisse::encode::Encoder& encoder, const nb::list& texts, const std::size_t threads)
{
    // The strings are held here, so that the bytes read survive a change to the list while the lock is released.
    std::vector<nb::object> held{};

    std::vector<std::string_view> views{};

    for (const auto item : texts)
    {
        views.push_back(utf8_of(item));

        held.push_back(nb::borrow(item));
    }

    // The lock stays released until the function returns or throws, and is taken again before the strings are let go.
    const nb::gil_scoped_release release{};

    std::vector<Ids_t> encoded(views.size());

    std::atomic<std::size_t> next{0};

    std::mutex failure_mutex{};

    std::exception_ptr failure{};

    const auto work{[&] {
        try
        {
            matisse::encode::Piece_cache cache{encoder, matisse::encode::piece_cache_capacity};

            for (auto index{next.fetch_add(1)}; index < views.size(); index = next.fetch_add(1))
            {
                encoded[index] = encoder.encode(views[index], cache);
            }
        }
        catch (...)
        {
            const std::scoped_lock lock{failure_mutex};

            if (!failure)
            {
                failure = std::current_exception();
            }
        }
    }};

    {
        std::vector<std::jthread> workers{};

        for (std::size_t worker{1}; worker < threads && worker < views.size(); ++worker)
        {
            workers.emplace_back(work);
        }

        work();
    }

    if (failure)
    {
        std::rethrow_exception(failure);
    }

    return encoded;
}

/**
 * @brief Returns the ids of every text of a batch as NumPy arrays, encoded as encode_batch() encodes them, so that no
 *        Python integer is made per id.
 * @param encoder The encoder.
 * @param texts The texts.
 * @param threads The threads of the pool, at least one.
 * @return An array of the ids of each text, in the texts' order.
 * @throws nb::builtin_exception A TypeError if an item is not a string, with the message tiktoken's core gives.
 * @throws nb::python_error If an item holds a lone surrogate.
 * @throws std::invalid_argument If a text is refused.
 */
[[nodiscard]] nb::list encode_batch_arrays(
        const matisse::encode::Encoder& encoder, const nb::list& texts, const std::size_t threads)
{
    auto encoded{encode_batch(encoder, texts, threads)};

    nb::list arrays{};

    for (auto& ids : encoded)
    {
        const auto array{array_of(std::move(ids))};

        arrays.append(array);
    }

    return arrays;
}

/**
 * @brief Returns the ids of a sequence of Python integers, each read through its `__index__`, as tiktoken reads them.
 * @param tokens The sequence.
 * @return The ids.
 * @throws nb::builtin_exception A TypeError if the object is a string or not a sequence, with tiktoken's messages.
 * @throws std::overflow_error If an integer is negative or does not fit 32 bits, as tiktoken's conversion refuses it.
 * @throws nb::python_error If an item is not an integer.
 */
[[nodiscard]] Ids_t ids_of(const nb::handle tokens)
{
    if (nb::isinstance<nb::str>(tokens))
    {
        throw nb::builtin_exception{nb::exception_type::type_error, "Can't extract `str` to `Vec`"};
    }

    if (PySequence_Check(tokens.ptr()) == 0)
    {
        const auto type_name{nb::type_name(tokens.type())};

        const auto message{std::format("'{}' object is not an instance of 'Sequence'", type_name.c_str())};

        throw nb::builtin_exception{nb::exception_type::type_error, message.c_str()};
    }

    Ids_t ids{};

    for (const auto item : tokens)
    {
        const auto index{nb::steal(PyNumber_Index(item.ptr()))};

        if (!index.is_valid())
        {
            throw nb::python_error{};
        }

        const auto value{PyLong_AsLongLong(index.ptr())};

        if (value == -1 && PyErr_Occurred() != nullptr)
        {
            PyErr_Clear();

            throw std::overflow_error{"a token id is not an unsigned 32-bit integer"};
        }

        if (value < 0 || value > std::numeric_limits<matisse::load::Token_id_t>::max())
        {
            throw std::overflow_error{std::format("the token id {} is not an unsigned 32-bit integer", value)};
        }

        ids.push_back(static_cast<matisse::load::Token_id_t>(value));
    }

    return ids;
}

/**
 * @brief Returns the bytes a run of ids spells, raw.
 * @param encoder The encoder.
 * @param tokens The ids, a sequence of integers.
 * @return The bytes.
 * @throws nb::builtin_exception A TypeError if the ids are a string or not a sequence, as tiktoken refuses them.
 * @throws nb::builtin_exception A KeyError if an id names no token, ordinary or special, as tiktoken raises it.
 * @throws std::overflow_error If an id is negative or does not fit 32 bits.
 */
[[nodiscard]] nb::bytes decode_bytes(const matisse::encode::Encoder& encoder, const nb::handle tokens)
{
    const auto ids{ids_of(tokens)};

    try
    {
        const auto bytes{released([&] { return encoder.decode(ids); })};

        return nb::bytes{bytes.data(), bytes.size()};
    }
    catch (const std::out_of_range& error)
    {
        throw nb::builtin_exception{nb::exception_type::key_error, error.what()};
    }
}

/**
 * @brief Returns the byte at which a code point of a UTF-8 text begins, counted as Python counts a string's characters,
 *        or the text's size for the code point after the last.
 * @param text The text, well-formed UTF-8.
 * @param point The code point's index, at most the number of code points.
 * @return The byte.
 */
[[nodiscard]] std::size_t byte_of_point(const std::string_view text, const std::size_t point) noexcept
{
    std::size_t points{0};

    for (const auto [at, byte] : std::views::enumerate(text))
    {
        // A code point begins at every byte that does not continue one.
        if ((static_cast<unsigned char>(byte) & 0xC0U) == 0x80U)
        {
            continue;
        }

        if (points == point)
        {
            return static_cast<std::size_t>(at);
        }

        ++points;
    }

    return text.size();
}

/**
 * @brief Builds a prefix keeper in place over an encoder, which the Python object keeps alive for as long as the
 *        keeper.
 * @param keeper Where the keeper is constructed.
 * @param encoder The encoder.
 * @throws std::invalid_argument If the keeper refuses the encoder's definition, as the Prefix_keeper constructor
 *         refuses it.
 */
void construct_keeper(matisse::encode::Prefix_keeper* keeper, const matisse::encode::Encoder& encoder)
{
    new (keeper) matisse::encode::Prefix_keeper{encoder};
}

/**
 * @brief Returns how many of a text's ids every text agreeing with it before a character begins with, and the character
 *        they spell up to, each offset counted in the text's code points, with the interpreter lock released.
 * @param keeper The prefix keeper.
 * @param text The text.
 * @param tokens The ids encode() returns of the text, a sequence of integers.
 * @param changed The first character at which a new text may differ, at most the text's length.
 * @return The number of ids kept and the character they spell up to.
 * @throws nb::builtin_exception A TypeError if the text is not a string or the ids are a string or not a sequence.
 * @throws nb::python_error If the text holds a lone surrogate.
 * @throws std::overflow_error If an id is negative or does not fit 32 bits.
 * @throws std::invalid_argument If the keeper refuses the text or the ids, as Prefix_keeper::kept_prefix() refuses
 *         them.
 */
[[nodiscard]] std::pair<std::size_t, std::size_t> kept_prefix(
        const matisse::encode::Prefix_keeper& keeper, const nb::handle text, const nb::handle tokens,
        const std::size_t changed)
{
    const auto view{utf8_of(text)};

    const auto ids{ids_of(tokens)};

    return released([&] {
        const auto changed_byte{byte_of_point(view, changed)};

        const auto [kept, bytes]{keeper.kept_prefix(view, ids, changed_byte)};

        const auto spelled{view.substr(0, bytes)};

        const auto points{std::ranges::count_if(
                spelled, [](const char byte) { return (static_cast<unsigned char>(byte) & 0xC0U) != 0x80U; })};

        return std::pair{kept, static_cast<std::size_t>(points)};
    });
}

/**
 * @brief Constructs a piece cache in place for an encoder, holding as many pieces as the encoder's own caches.
 * @param cache Where the cache is constructed.
 * @param encoder The encoder, which the Python object keeps alive for as long as the cache.
 */
void construct_cache(matisse::encode::Piece_cache* cache, const matisse::encode::Encoder& encoder)
{
    new (cache) matisse::encode::Piece_cache{encoder, matisse::encode::piece_cache_capacity};
}

/**
 * @brief Starts a stream in place over an encoder, which the Python object keeps alive for as long as the stream.
 * @param stream Where the stream is constructed.
 * @param encoder The encoder.
 */
void construct_stream(matisse::encode::Stream_encoder* stream, const matisse::encode::Encoder& encoder)
{
    new (stream) matisse::encode::Stream_encoder{encoder};
}

/**
 * @brief Reads the next part of a streamed text and returns the ids that have become final, with the interpreter lock
 *        released.
 * @param stream The stream.
 * @param part The part, a string read as its UTF-8, or bytes, which may end inside a code point's sequence.
 * @return The ids.
 * @throws nb::builtin_exception A TypeError if the part is neither a string nor bytes.
 * @throws nb::python_error If a string part holds a lone surrogate.
 * @throws std::invalid_argument If the bytes read are not well-formed UTF-8, as Stream_encoder::push() refuses them.
 */
[[nodiscard]] Ids_t stream_push(matisse::encode::Stream_encoder& stream, const nb::handle part)
{
    if (nb::isinstance<nb::bytes>(part))
    {
        const auto bytes{nb::borrow<nb::bytes>(part)};

        const std::string_view view{bytes.c_str(), bytes.size()};

        return released([&] { return stream.push(view); });
    }

    const auto view{utf8_of(part)};

    return released([&] { return stream.push(view); });
}

/**
 * @brief Ends a streamed text and returns the rest of its ids, with the interpreter lock released.
 * @param stream The stream.
 * @return The ids.
 * @throws std::invalid_argument If the text ends inside a UTF-8 sequence, as Stream_encoder::finish() refuses it.
 */
[[nodiscard]] Ids_t stream_finish(matisse::encode::Stream_encoder& stream)
{
    return released([&] { return stream.finish(); });
}

/**
 * @brief Refuses an object that is not a string or a string that holds a lone surrogate, as an encoding call would.
 * @param text The object.
 * @throws nb::builtin_exception A TypeError if the object is not a string.
 * @throws nb::python_error The UnicodeEncodeError CPython raises for a lone surrogate.
 */
void check_text(const nb::handle text)
{
    std::ignore = utf8_of(text);
}

/**
 * @brief Returns the tokenizer matisse describes under a name.
 * @param name The name, gpt2, cl100k, o200k, llama3, tekken, qwen2, starcoder, deepseek_v3 or deepseek_coder.
 * @return The tokenizer.
 * @throws std::invalid_argument If no tokenizer has the name.
 */
[[nodiscard]] matisse::lookup::Tokenizer tokenizer_of(const std::string_view name)
{
    auto tokenizer{matisse::lookup::tokenizer(name)};

    if (!tokenizer)
    {
        throw std::invalid_argument{std::format("matisse describes no tokenizer named '{}'", name)};
    }

    return std::move(*tokenizer);
}

/**
 * @brief Returns the vendor's special tokens of a rank file read under a tokenizer's pattern, as its library supplies
 *        them.
 * @param tokenizer The tokenizer's name.
 * @return The special tokens, each a spelling and an id, by id ascending.
 * @throws std::invalid_argument If no tokenizer has the name.
 */
[[nodiscard]] std::vector<std::pair<std::string, matisse::load::Token_id_t>> vendor_specials(
        const std::string_view tokenizer)
{
    const auto described{tokenizer_of(tokenizer)};

    std::vector<std::pair<std::string, matisse::load::Token_id_t>> specials{};

    for (const auto& [spelling, id, normalized, lstrip, rstrip] : described.specials)
    {
        specials.emplace_back(spelling, id);
    }

    return specials;
}

/**
 * @brief Reads a tiktoken rank file with special tokens given as spellings and ids.
 * @param path The rank file's path.
 * @param specials The special tokens, each a spelling and an id, by id ascending.
 * @return The definition.
 * @throws std::invalid_argument If the file is not a rank file read_tiktoken() takes.
 * @throws std::runtime_error If the file cannot be read.
 */
[[nodiscard]] matisse::load::Definition read_tiktoken(
        const std::string& path, const std::vector<std::pair<std::string, matisse::load::Token_id_t>>& specials)
{
    std::vector<matisse::load::Special_token> tokens{};

    for (const auto& [spelling, id] : specials)
    {
        tokens.push_back({.spelling = spelling, .id = id});
    }

    return released([&] { return matisse::load::read_tiktoken(path, tokens); });
}

/**
 * @brief Reads a Hugging Face tokenizer.json under the tokenizer whose pattern its pre-tokenizer runs, found by the
 *        spelling the file carries among the spellings the tokenizer lists, as matisse-validate finds it.
 * @param path The file's path.
 * @return The tokenizer's name, as lookup::tokenizer() knows it, and the definition.
 * @throws std::invalid_argument If read_tokenizer_json() refuses the file, or no tokenizer matisse describes lists the
 *         spelling of the pattern its pre-tokenizer runs.
 * @throws std::runtime_error If the file cannot be read.
 */
[[nodiscard]] std::pair<std::string, matisse::load::Definition> read_tokenizer_json(const std::string& path)
{
    return released([&] {
        const auto spelling{matisse::load::tokenizer_json_spelling(path)};

        auto described{matisse::lookup::tokenizers()};

        const auto reads{[&spelling](const matisse::lookup::Tokenizer& tokenizer) {
            return std::ranges::contains(tokenizer.spellings, spelling);
        }};

        const auto found{std::ranges::find_if(described, reads)};

        if (found == described.end())
        {
            throw std::invalid_argument{std::format(
                    R"(the pre-tokenizer of {} runs the pattern "{}", and no tokenizer matisse describes has that )"
                    "pattern",
                    path, spelling)};
        }

        auto definition{matisse::load::read_tokenizer_json(path, spelling)};

        return std::pair{std::string{found->name}, std::move(definition)};
    });
}

/**
 * @brief Decides the report of a tokenizer's pattern.
 * @param tokenizer The tokenizer's name.
 * @param width The widest window decided.
 * @return The report.
 * @throws std::invalid_argument If no tokenizer has the name, or validate() refuses the width.
 */
[[nodiscard]] matisse::validate::Report validate(const std::string_view tokenizer, const std::size_t width)
{
    const auto described{tokenizer_of(tokenizer)};

    return released([&] { return matisse::validate::validate(described.pattern, width); });
}

/**
 * @brief Reads back the report of a tokenizer's pattern from the text serialize() wrote of it.
 * @param tokenizer The tokenizer's name.
 * @param text The text.
 * @return The report.
 * @throws std::invalid_argument If no tokenizer has the name, or the text is not serialize()'s of a report of a pattern
 *         with the same class symbols.
 */
[[nodiscard]] matisse::validate::Report deserialize(const std::string_view tokenizer, const nb::bytes& text)
{
    const auto described{tokenizer_of(tokenizer)};

    const std::string_view view{text.c_str(), text.size()};

    return released([&] { return matisse::validate::deserialize(view, described.pattern); });
}

/**
 * @brief Returns the tokens of a refutation's segmentation, its bytes cut after every byte a boundary follows.
 * @param segmentation The segmentation.
 * @return The tokens, a list of bytes objects.
 */
[[nodiscard]] nb::list tokens_of(const munch::verifier::Marked_string& segmentation)
{
    const auto& [bytes, boundaries]{segmentation};

    nb::list tokens{};

    std::size_t start{0};

    for (std::size_t at{0}; at < bytes.size(); ++at)
    {
        // The string's end carries no boundary and ends the last token.
        if (!boundaries[at] && at + 1 < bytes.size())
        {
            continue;
        }

        tokens.append(nb::bytes{bytes.data() + start, at + 1 - start});

        start = at + 1;
    }

    return tokens;
}

/**
 * @brief Decides each candidate window of the merge table of a tokenizer.json whose pre-tokenizer splits nothing, read
 *        under the empty spelling, with the interpreter lock released while the file is read and the windows decided.
 * @param path The file's path.
 * @param candidates The candidate windows.
 * @return Each window decided, in the order given: its bytes, its origin, and None or its refutation's tokens and
 *         occurrence.
 * @throws std::invalid_argument If read_tokenizer_json() refuses the file under the empty spelling, a pre-tokenizer
 *         that splits a text among its refusals, or validate_merges() refuses the table or a candidate.
 * @throws std::runtime_error If the file cannot be read.
 */
[[nodiscard]] nb::list validate_merges(const std::string& path, const std::vector<nb::bytes>& candidates)
{
    std::vector<std::string> windows{};

    for (const auto& candidate : candidates)
    {
        windows.emplace_back(candidate.c_str(), candidate.size());
    }

    const auto decided{released([&] {
        const auto definition{matisse::load::read_tokenizer_json(path, "")};

        return matisse::validate::validate_merges(definition, windows);
    })};

    nb::list out{};

    for (const auto& [window, origin, refutation] : decided)
    {
        const nb::bytes bytes{window.data(), window.size()};

        if (!refutation)
        {
            const auto unrefuted{nb::none()};

            out.append(nb::make_tuple(bytes, origin, unrefuted));

            continue;
        }

        const auto& [segmentation, occurrence]{*refutation};

        const auto refuted{nb::make_tuple(tokens_of(segmentation), occurrence)};

        out.append(nb::make_tuple(bytes, origin, refuted));
    }

    return out;
}

} // namespace

NB_MODULE(_core, module)
{
    module.doc() = "matisse's loader, validator and encoder, as matisse_tokenizer calls them.";

    nb::class_<matisse::load::Definition>(module, "Definition", "A tokenizer's definition, as a loader read it.")
            .def_prop_ro(
                    "ordinary_count",
                    [](const matisse::load::Definition& definition) { return definition.spellings.size(); },
                    "One past the greatest ordinary id, a tokenizer.json's holes among the ids counted.")
            .def_prop_ro("specials", &specials_of, "The special tokens, each a spelling and an id.")
            .def_prop_ro("added", &added_of, "The added tokens that are not special, each a spelling and an id.")
            .def_prop_ro(
                    "normalized",
                    [](const matisse::load::Definition& definition) {
                        return marked_of(definition, &matisse::load::Special_token::normalized);
                    },
                    "The spellings of the special and added tokens cut out of a text after the others.")
            .def_prop_ro(
                    "lstrip",
                    [](const matisse::load::Definition& definition) {
                        return marked_of(definition, &matisse::load::Special_token::lstrip);
                    },
                    "The spellings of the special and added tokens that take the white space before them.")
            .def_prop_ro(
                    "rstrip",
                    [](const matisse::load::Definition& definition) {
                        return marked_of(definition, &matisse::load::Special_token::rstrip);
                    },
                    "The spellings of the special and added tokens that take the white space after them.")
            .def_prop_ro(
                    "normalizes",
                    [](const matisse::load::Definition& definition) { return !definition.normalizer.empty(); },
                    "Whether the definition has a normalizer, which the encoder applies to the stretches it reads.")
            .def("spellings", &spellings_of, "The bytes of every ordinary token, by id, a hole empty.");

    nb::class_<matisse::validate::Report>(module, "Report", "The windows of a pattern that certify a cut.")
            .def_prop_ro(
                    "width", [](const matisse::validate::Report& report) { return report.factorization.width; },
                    "The widest window decided.")
            .def("serialize", &matisse::validate::serialize, "The report as the text deserialize() reads back.");

    nb::class_<matisse::encode::Encoder>(module, "Encoder", "matisse's encoder under the factorization inventory.")
            .def("__init__", &construct_encoder, nb::arg("definition"), nb::arg("report"), nb::arg("allowed"))
            .def("encode", &encode_ids, nb::arg("text").none(), nb::arg("cache"), "The ids of a text.")
            .def("encode_to_numpy", &encode_array, nb::arg("text").none(), nb::arg("cache"), "The ids as an array.")
            .def("encode_parallel", &encode_parallel_ids, nb::arg("text").none(), nb::arg("chunks"),
                 "The ids of a text encoded in chunks at certified cuts.")
            .def("encode_parallel_to_numpy", &encode_parallel_array, nb::arg("text").none(), nb::arg("chunks"),
                 "The ids of a text encoded in chunks at certified cuts, as an array.")
            .def("encode_batch", &encode_batch, nb::arg("texts"), nb::arg("threads"),
                 "The ids of every text, encoded by a pool of threads.")
            .def("encode_batch_to_numpy", &encode_batch_arrays, nb::arg("texts"), nb::arg("threads"),
                 "The ids of every text, encoded by a pool of threads, as arrays.")
            .def("decode_bytes", &decode_bytes, nb::arg("tokens"), "The bytes a run of ids spells.");

    nb::class_<matisse::encode::Piece_cache>(module, "Piece_cache", "A piece cache one thread keeps across its calls.")
            .def("__init__", &construct_cache, nb::arg("encoder"), nb::keep_alive<1, 2>());

    nb::class_<matisse::encode::Stream_encoder>(
            module, "Stream_encoder", "matisse's streaming encoder over an encoder.")
            .def("__init__", &construct_stream, nb::arg("encoder"), nb::keep_alive<1, 2>())
            .def("push", &stream_push, nb::arg("part").none(), "The ids a part makes final.")
            .def("finish", &stream_finish, "The rest of the text's ids.");

    nb::class_<matisse::encode::Prefix_keeper>(module, "Prefix_keeper", "matisse's prefix keeper over an encoder.")
            .def("__init__", &construct_keeper, nb::arg("encoder"), nb::keep_alive<1, 2>())
            .def("kept_prefix", &kept_prefix, nb::arg("text").none(), nb::arg("tokens"), nb::arg("changed"),
                 "The ids every text agreeing before a character begins with, and the character they end at.");

    module.def("check_text", &check_text, nb::arg("text").none(), "Refuses a text no encoding call takes.");
    module.def(
            "vendor_specials", &vendor_specials, nb::arg("tokenizer"),
            "The vendor's special tokens of a rank file read under a tokenizer's pattern.");
    module.def(
            "read_tiktoken", &read_tiktoken, nb::arg("path"), nb::arg("specials"),
            "Reads a rank file with the special tokens given.");
    module.def(
            "read_tokenizer_json", &read_tokenizer_json, nb::arg("path"),
            "Reads a tokenizer.json under the tokenizer whose pattern its pre-tokenizer runs, with that tokenizer's "
            "name.");
    module.def(
            "validate", &validate, nb::arg("tokenizer"), nb::arg("width"),
            "Decides the report of a tokenizer's pattern.");
    module.def(
            "deserialize", &deserialize, nb::arg("tokenizer"), nb::arg("text"),
            "Reads back the report of a tokenizer's pattern from its serialized text.");
    module.def(
            "validate_merges", &validate_merges, nb::arg("path"), nb::arg("candidates"),
            "Decides each candidate window of the merge table of a tokenizer.json whose pre-tokenizer splits nothing.");
}
