#ifndef MATISSE_LIBS_COMMON_INCLUDE_MATISSE_COMMON_SHA256_HPP
#define MATISSE_LIBS_COMMON_INCLUDE_MATISSE_COMMON_SHA256_HPP

#include <array>
#include <cstdint>
#include <string>
#include <string_view>

/**
 * @file
 * @brief SHA-256, the digest the tests hold the pinned vocabularies, the generated class tables and the corpora's ids
 *        to, and the probes the corpora and their ids, which sha256.cpp computes in its three steps, the padding, one
 *        block's message schedule and its compression: Sha256 takes it over a message given in parts, and sha256()
 *        over one byte string.
 *
 * The tests and the probes share it through matisse_common, a target in the build tree only, neither installed nor
 * exported, so that checking a digest needs no hashing library.
 */
namespace matisse::common
{
/**
 * @brief SHA-256 over a message given in parts: each whole 64-byte block is compressed as it arrives and only the bytes
 *        past the last one are held, so that a message too long to copy, such as a corpus's ids written as words, is
 *        hashed as it is produced.
 */
class Sha256
{
public:
    /**
     * @brief Starts the digest of an empty message.
     */
    Sha256();

    /**
     * @brief Hashes the next part of the message.
     * @param part The part's bytes.
     */
    void add(std::string_view part);

    /**
     * @brief Returns the SHA-256 of the parts added, as hexadecimal.
     * @return The 64 hexadecimal digits.
     */
    [[nodiscard]] std::string digest() const;

private:
    /**
     * @brief The hash state after the whole blocks added.
     */
    std::array<std::uint32_t, 8> state_;

    /**
     * @brief The bytes added past the last whole block, fewer than 64.
     */
    std::string held_;

    /**
     * @brief The bytes added.
     */
    std::uint64_t length_;
};

/**
 * @brief Returns the SHA-256 of a byte string, as hexadecimal, the digest each pinned file and table is named by.
 * @param text The bytes.
 * @return The 64 hexadecimal digits.
 */
[[nodiscard]] std::string sha256(std::string_view text);

} // namespace matisse::common

#endif // MATISSE_LIBS_COMMON_INCLUDE_MATISSE_COMMON_SHA256_HPP
