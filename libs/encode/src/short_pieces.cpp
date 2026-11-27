#include "matisse/encode/short_pieces.hpp"

#include <algorithm>
#include <array>
#include <bit>
#include <boost/container_hash/hash.hpp>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <optional>
#include <span>
#include <string_view>
#include <utility>
#include <vector>

namespace matisse::encode
{
namespace
{
// A key's words are read as overlapping runs of bytes, which agree only where the first byte read is the lowest.
static_assert(std::endian::native == std::endian::little, "Short_pieces packs a piece as little-endian words");

/**
 * @brief Returns the hash of a key's two words, combined.
 * @param head The first word.
 * @param tail The second.
 * @return The hash.
 */
[[nodiscard]] std::size_t hash_of(const std::uint64_t head, const std::uint64_t tail) noexcept
{
    std::size_t seed{0};

    boost::hash_combine(seed, head);

    boost::hash_combine(seed, tail);

    return seed;
}

} // namespace

bool Short_pieces::takes(const std::string_view piece, const std::span<const load::Token_id_t> ids) noexcept
{
    return !piece.empty() && piece.size() <= longest_piece && ids.size() <= most_ids;
}

std::size_t Short_pieces::size() const noexcept
{
    return size_;
}

std::optional<std::span<const load::Token_id_t>> Short_pieces::find(const std::string_view piece) const noexcept
{
    if (slots_.empty() || piece.empty() || piece.size() > longest_piece)
    {
        return std::nullopt;
    }

    const auto key{key_of(piece)};

    const auto& [slot_key, ids]{slots_[slot_of(key)]};

    if (slot_key.tail == 0)
    {
        return std::nullopt;
    }

    const auto after_last{std::ranges::find(ids, no_id)};

    const auto count{static_cast<std::size_t>(after_last - ids.begin())};

    return std::span{ids}.first(count);
}

Short_pieces::Key Short_pieces::key_of(const std::string_view piece) noexcept
{
    const auto size{piece.size()};

    const auto length{static_cast<std::uint64_t>(size) << length_shift};

    constexpr std::size_t word_bytes{8};

    constexpr unsigned byte_bits{8};

    // Eight bytes or more are read as the first eight and the last eight, which overlap, the last shifted down to the
    // bytes after the first eight in two steps, since a piece of eight bytes shifts all 64 bits out.
    if (size >= word_bytes)
    {
        std::uint64_t first{};

        std::uint64_t last{};

        std::memcpy(&first, piece.data(), word_bytes);

        std::memcpy(&last, piece.data() + (size - word_bytes), word_bytes);

        const auto after_first{(last >> byte_bits) >> (byte_bits * (longest_piece - size))};

        return {.head = first, .tail = after_first | length};
    }

    constexpr std::size_t half_bytes{4};

    // Four to seven bytes are read as the first four and the last four, which overlap.
    if (size >= half_bytes)
    {
        std::uint32_t first{};

        std::uint32_t last{};

        std::memcpy(&first, piece.data(), half_bytes);

        std::memcpy(&last, piece.data() + (size - half_bytes), half_bytes);

        const auto bytes{first | (std::uint64_t{last} << (byte_bits * (size - half_bytes)))};

        return {.head = bytes, .tail = length};
    }

    // One to three bytes are the first, the middle and the last.
    const auto middle{size / 2};

    const std::uint64_t first{static_cast<unsigned char>(piece[0])};

    const std::uint64_t at_middle{static_cast<unsigned char>(piece[middle])};

    const std::uint64_t last{static_cast<unsigned char>(piece[size - 1])};

    const auto bytes{first | (at_middle << (byte_bits * middle)) | (last << (byte_bits * (size - 1)))};

    return {.head = bytes, .tail = length};
}

std::size_t Short_pieces::slot_of(const Key& key) const noexcept
{
    const auto mask{slots_.size() - 1};

    for (auto slot{hash_of(key.head, key.tail) & mask};; slot = (slot + 1) & mask)
    {
        const auto& slot_key{slots_[slot].key};

        if (slot_key.tail == 0 || slot_key == key)
        {
            return slot;
        }
    }
}

void Short_pieces::store(const std::string_view piece, const std::span<const load::Token_id_t> ids)
{
    if (2 * (size_ + 1) > slots_.size())
    {
        grow();
    }

    const auto key{key_of(piece)};

    auto& slot{slots_[slot_of(key)]};

    if (slot.key.tail != 0)
    {
        return;
    }

    Slot stored{.key = key, .ids = {no_id, no_id, no_id, no_id}};

    std::ranges::copy(ids, stored.ids.begin());

    slot = stored;

    ++size_;
}

void Short_pieces::grow()
{
    const auto slot_count{slots_.empty() ? first_slot_count : 2 * slots_.size()};

    const auto old{std::exchange(slots_, std::vector<Slot>(slot_count))};

    const auto mask{slot_count - 1};

    for (const auto& stored : old)
    {
        if (stored.key.tail == 0)
        {
            continue;
        }

        auto slot{hash_of(stored.key.head, stored.key.tail) & mask};

        while (slots_[slot].key.tail != 0)
        {
            slot = (slot + 1) & mask;
        }

        slots_[slot] = stored;
    }
}

} // namespace matisse::encode
