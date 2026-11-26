#include "matisse/encode/spelling_table.hpp"

#include <cstddef>
#include <gtest/gtest.h>
#include <optional>
#include <random>
#include <string>
#include <string_view>
#include <unordered_map>
#include <utility>
#include <vector>

using namespace matisse::encode;
using matisse::load::Token_id_t;

namespace
{
/**
 * @brief Returns a random string over an alphabet, of a length drawn up to a bound.
 * @param random The generator.
 * @param alphabet The symbols.
 * @param longest The longest length drawn.
 * @return The string.
 */
std::string random_string(std::mt19937& random, const std::string_view alphabet, const std::size_t longest)
{
    std::uniform_int_distribution<std::size_t> length{0, longest};

    std::uniform_int_distribution<std::size_t> symbol{0, alphabet.size() - 1};

    std::string out{};

    for (auto left{length(random)}; left > 0; --left)
    {
        out += alphabet[symbol(random)];
    }

    return out;
}

} // namespace

TEST(Spelling_table_test, A_table_finds_the_first_id_of_every_spelling_it_holds_and_no_other_string_nor_a_hole)
{
    // 20,000 random spellings of up to twenty symbols over three, so that the short ones repeat and many share homes,
    // those of up to fifteen held in the short pieces' slots and the longer in the table's own, held to a map that
    // keeps the first id of each but a hole's, the empty spelling; then 20,000 further random strings of up to
    // twenty-two are looked up.
    constexpr std::string_view alphabet{"ab\xFF"};

    std::mt19937 random{1};

    std::vector<std::string> spellings{};

    std::unordered_map<std::string, Token_id_t> first_ids{};

    for (std::size_t id{0}; id < 20000; ++id)
    {
        auto spelling{random_string(random, alphabet, 20)};

        if (!spelling.empty())
        {
            first_ids.emplace(spelling, static_cast<Token_id_t>(id));
        }

        spellings.push_back(std::move(spelling));
    }

    const Spelling_table table{spellings};

    for (std::size_t count{0}; count < 20000; ++count)
    {
        const auto text{random_string(random, alphabet, 22)};

        const auto found{first_ids.find(text)};

        const auto expected{[&]() -> std::optional<Token_id_t> {
            if (found == first_ids.end())
            {
                return std::nullopt;
            }

            const auto& [spelling, id]{*found};

            return id;
        }()};

        EXPECT_EQ(table.find(text), expected) << text;
    }

    for (const auto& [spelling, id] : first_ids)
    {
        EXPECT_EQ(table.find(spelling), id) << spelling;
    }
}

TEST(Spelling_table_test, A_spelling_is_compared_whole_so_its_prefixes_and_extensions_are_not_found)
{
    const std::vector<std::string> spellings{"abc", "x"};

    const Spelling_table table{spellings};

    EXPECT_EQ(table.find("abc"), Token_id_t{0});
    EXPECT_EQ(table.find("x"), Token_id_t{1});
    EXPECT_FALSE(table.find("ab").has_value());
    EXPECT_FALSE(table.find("abcd").has_value());
    EXPECT_FALSE(table.find("").has_value());
}

TEST(Spelling_table_test, A_spelling_longer_than_fifteen_bytes_is_found_whole_and_one_met_twice_keeps_its_first_id)
{
    const std::string sixteen(16, 'a');

    const std::string forty(40, 'a');

    const std::vector<std::string> spellings{sixteen, "aaa", forty, sixteen, "aaa"};

    const Spelling_table table{spellings};

    EXPECT_EQ(table.find(sixteen), Token_id_t{0});
    EXPECT_EQ(table.find("aaa"), Token_id_t{1});
    EXPECT_EQ(table.find(forty), Token_id_t{2});
    EXPECT_FALSE(table.find(std::string(15, 'a')).has_value());
    EXPECT_FALSE(table.find(std::string(17, 'a')).has_value());
    EXPECT_FALSE(table.find(std::string(39, 'a')).has_value());
}

TEST(Spelling_table_test, A_table_of_no_spellings_finds_nothing)
{
    const Spelling_table table{std::vector<std::string>{}};

    EXPECT_FALSE(table.find("").has_value());
    EXPECT_FALSE(table.find("a").has_value());
}
