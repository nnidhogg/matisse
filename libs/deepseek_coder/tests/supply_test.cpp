#include "matisse/validate/supply.hpp"

#include <gtest/gtest.h>

#include "matisse/deepseek_coder/tokenizer.hpp"
#include "matisse/validate/report.hpp"

using namespace matisse::validate;

namespace
{
/**
 * @brief Returns DeepSeek Coder's report at the default width, decided once for every test of this file.
 * @return The report.
 */
const Report& decided_report()
{
    static const Report report{validate(matisse::deepseek_coder::pattern())};

    return report;
}

} // namespace

TEST(Supply_test, Hello_world_is_cut_where_its_second_piece_begins)
{
    // DeepSeek Coder's pattern splits "Hello world" into "Hello" and " world", the space opening the second piece,
    // which a letter followed by a space certifies under both certificates: one anchor at byte 5, the one boundary,
    // 1024 / 11 = 93.1 per KiB and no gap. The longest piece is " world".
    const auto& report{decided_report()};

    for (const auto inventory : {Inventory::factorization, Inventory::policy})
    {
        const auto [bytes, anchors, boundary_share, longest_piece]{supply(report, inventory, "Hello world")};

        EXPECT_EQ(bytes, 11U);
        EXPECT_EQ(anchors.count, 1U);
        EXPECT_DOUBLE_EQ(anchors.per_kibibyte, 1024.0 / 11);
        EXPECT_FALSE(anchors.gaps.has_value());
        EXPECT_DOUBLE_EQ(boundary_share, 1.0);
        EXPECT_EQ(longest_piece, 6U);
    }
}

TEST(Supply_test, An_anchor_after_letters_beyond_ascii_stands_at_their_byte_offset)
{
    // "h\u00E9llo w\u00F6rld" is "h\u00E9llo" and " w\u00F6rld", six and seven bytes, eleven code points: the cut
    // certified at the sixth code point stands at byte 6, and the gap and the share are as for its ASCII twin.
    const auto& report{decided_report()};

    const auto [bytes, anchors, boundary_share, longest_piece]{
            supply(report, Inventory::policy, "h\u00E9llo w\u00F6rld")};

    EXPECT_EQ(bytes, 13U);
    EXPECT_EQ(anchors.count, 1U);
    EXPECT_DOUBLE_EQ(anchors.per_kibibyte, 1024.0 / 13);
    EXPECT_DOUBLE_EQ(boundary_share, 1.0);
    EXPECT_EQ(longest_piece, 7U);
}

TEST(Supply_test, A_cut_in_white_space_before_a_letter_is_an_anchor_of_the_policy_inventory_alone)
{
    // "ab \t\tc" is "ab", " \t" and "\tc", the run's last white space left to the letter after it: the policy
    // certificate certifies both cuts, and under the factorization certificate the run may be one piece, so only the
    // cut after the letters is certified.
    const auto& report{decided_report()};

    const auto [policy_bytes, policy_anchors, policy_share, policy_piece]{
            supply(report, Inventory::policy, "ab \t\tc")};

    EXPECT_EQ(policy_anchors.count, 2U);
    ASSERT_TRUE(policy_anchors.gaps.has_value());
    EXPECT_EQ(policy_anchors.gaps->longest, 2U);
    EXPECT_DOUBLE_EQ(policy_share, 1.0);

    const auto [factorization_bytes, factorization_anchors, factorization_share, factorization_piece]{
            supply(report, Inventory::factorization, "ab \t\tc")};

    EXPECT_EQ(factorization_anchors.count, 1U);
    EXPECT_DOUBLE_EQ(factorization_share, 0.5);
}
