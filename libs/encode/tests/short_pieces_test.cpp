#include "matisse/encode/short_pieces.hpp"

#include <cstddef>
#include <gtest/gtest.h>
#include <limits>
#include <map>
#include <optional>
#include <random>
#include <string>
#include <string_view>
#include <vector>

using namespace matisse::encode;
using matisse::load::Token_id_t;

namespace
{
/**
 * @brief Returns the ids a table holds for a piece, as a vector.
 * @param pieces The table.
 * @param piece The piece.
 * @return The ids, std::nullopt when the piece is not stored.
 */
std::optional<std::vector<Token_id_t>> held(const Short_pieces& pieces, const std::string_view piece)
{
    const auto found{pieces.find(piece)};

    if (!found)
    {
        return std::nullopt;
    }

    return std::vector<Token_id_t>{found->begin(), found->end()};
}

/**
 * @brief Returns a random string over an alphabet, of a length drawn between two bounds.
 * @param random The generator.
 * @param alphabet The symbols.
 * @param shortest The shortest length drawn.
 * @param longest The longest length drawn.
 * @return The string.
 */
std::string random_string(
        std::mt19937& random, const std::string_view alphabet, const std::size_t shortest, const std::size_t longest)
{
    std::uniform_int_distribution<std::size_t> length{shortest, longest};

    std::uniform_int_distribution<std::size_t> symbol{0, alphabet.size() - 1};

    std::string out{};

    for (auto left{length(random)}; left > 0; --left)
    {
        out += alphabet[symbol(random)];
    }

    return out;
}

} // namespace

TEST(Short_pieces_test, A_slot_takes_a_piece_of_one_to_fifteen_bytes_with_at_most_four_ids)
{
    const std::vector<Token_id_t> four{1, 2, 3, 4};

    const std::vector<Token_id_t> five{1, 2, 3, 4, 5};

    EXPECT_TRUE(Short_pieces::takes("a", {}));
    EXPECT_TRUE(Short_pieces::takes(std::string(Short_pieces::longest_piece, 'a'), four));
    EXPECT_FALSE(Short_pieces::takes("", four));
    EXPECT_FALSE(Short_pieces::takes(std::string(Short_pieces::longest_piece + 1, 'a'), four));
    EXPECT_FALSE(Short_pieces::takes("a", five));
}

TEST(Short_pieces_test, A_stored_piece_is_found_with_its_ids_whatever_their_number_and_no_other_piece_is)
{
    Short_pieces pieces{};

    EXPECT_FALSE(held(pieces, "ab").has_value());

    pieces.store("none", {});
    pieces.store("a", std::vector<Token_id_t>{0});

    // The greatest id a piece can hold is one below all ones, the id after the last of a slot.
    constexpr Token_id_t greatest{std::numeric_limits<Token_id_t>::max() - 1};

    pieces.store("ab", std::vector<Token_id_t>{3, greatest});
    pieces.store("abc", std::vector<Token_id_t>{greatest, 0, 5});
    pieces.store("abcd", std::vector<Token_id_t>{7, 0, greatest, 0});

    EXPECT_EQ(held(pieces, "none"), std::vector<Token_id_t>{});
    EXPECT_EQ(held(pieces, "a"), std::vector<Token_id_t>{0});
    EXPECT_EQ(held(pieces, "ab"), (std::vector<Token_id_t>{3, greatest}));
    EXPECT_EQ(held(pieces, "abc"), (std::vector<Token_id_t>{greatest, 0, 5}));
    EXPECT_EQ(held(pieces, "abcd"), (std::vector<Token_id_t>{7, 0, greatest, 0}));
    EXPECT_FALSE(held(pieces, "b").has_value());
    EXPECT_EQ(pieces.size(), 5);
}

TEST(Short_pieces_test, A_piece_is_compared_whole_so_its_prefixes_and_extensions_are_not_found)
{
    using namespace std::string_view_literals;

    Short_pieces pieces{};

    pieces.store("abc", std::vector<Token_id_t>{7});

    // A zero byte is a byte of a piece like any other, though a slot pads a piece with zeros.
    pieces.store("a\0"sv, std::vector<Token_id_t>{8});

    EXPECT_FALSE(held(pieces, "ab").has_value());
    EXPECT_FALSE(held(pieces, "abcd").has_value());
    EXPECT_FALSE(held(pieces, "abd").has_value());
    EXPECT_FALSE(held(pieces, "a").has_value());
    EXPECT_FALSE(held(pieces, "a\0\0"sv).has_value());
    EXPECT_FALSE(held(pieces, "abc\0"sv).has_value());
    EXPECT_EQ(held(pieces, "abc"), std::vector<Token_id_t>{7});
    EXPECT_EQ(held(pieces, "a\0"sv), std::vector<Token_id_t>{8});
}

TEST(Short_pieces_test, A_piece_stored_already_keeps_its_first_ids)
{
    Short_pieces pieces{};

    pieces.store("ab", std::vector<Token_id_t>{1});
    pieces.store("ab", std::vector<Token_id_t>{2, 3});

    EXPECT_EQ(held(pieces, "ab"), std::vector<Token_id_t>{1});
    EXPECT_EQ(pieces.size(), 1);
}

TEST(Short_pieces_test, The_empty_piece_and_a_piece_longer_than_a_slot_holds_are_not_found)
{
    Short_pieces pieces{};

    const std::string longest(Short_pieces::longest_piece, 'a');

    const std::string longer(Short_pieces::longest_piece + 1, 'a');

    EXPECT_FALSE(held(pieces, "").has_value());
    EXPECT_FALSE(held(pieces, longer).has_value());

    pieces.store(longest, std::vector<Token_id_t>{1});

    EXPECT_EQ(held(pieces, longest), std::vector<Token_id_t>{1});
    EXPECT_FALSE(held(pieces, "").has_value());
    EXPECT_FALSE(held(pieces, longer).has_value());
}

TEST(Short_pieces_test, Every_piece_of_every_length_is_found_with_its_ids_as_the_table_grows_and_no_other_string_is)
{
    // 20,000 random pieces of one to fifteen symbols over four, a zero byte and a byte outside ASCII among them, so
    // that the short ones repeat, many share homes and the slots double eight times and more, held to a map that keeps
    // the first ids of each; then 20,000 further random strings of up to sixteen are looked up.
    using namespace std::string_view_literals;

    std::mt19937 random{5};

    std::uniform_int_distribution<std::size_t> id_count{0, Short_pieces::most_ids};

    std::uniform_int_distribution<Token_id_t> any_id{0, std::numeric_limits<Token_id_t>::max() - 1};

    Short_pieces pieces{};

    std::map<std::string, std::vector<Token_id_t>> first_ids{};

    constexpr auto alphabet{"ab\0\xFF"sv};

    for (std::size_t count{0}; count < 20000; ++count)
    {
        auto piece{random_string(random, alphabet, 1, Short_pieces::longest_piece)};

        std::vector<Token_id_t> ids(id_count(random));

        for (auto& id : ids)
        {
            id = any_id(random);
        }

        pieces.store(piece, ids);

        first_ids.try_emplace(std::move(piece), std::move(ids));
    }

    EXPECT_EQ(pieces.size(), first_ids.size());

    for (const auto& [piece, ids] : first_ids)
    {
        EXPECT_EQ(held(pieces, piece), ids) << piece;
    }

    for (std::size_t count{0}; count < 20000; ++count)
    {
        const auto text{random_string(random, alphabet, 0, Short_pieces::longest_piece + 1)};

        const auto found{first_ids.find(text)};

        const auto expected{[&]() -> std::optional<std::vector<Token_id_t>> {
            if (found == first_ids.end())
            {
                return std::nullopt;
            }

            const auto& [piece, ids]{*found};

            return ids;
        }()};

        EXPECT_EQ(held(pieces, text), expected) << text;
    }
}
