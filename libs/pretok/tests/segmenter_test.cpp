#include "matisse/pretok/segmenter.hpp"

#include <gtest/gtest.h>
#include <stdexcept>
#include <string>
#include <string_view>
#include <tuple>
#include <vector>

#include <munch/regex/regex.hpp>

using namespace matisse::pretok;
using munch::regex::text;

namespace
{
/**
 * @brief The one alternative of a pattern over one class, every code point a piece, ungated.
 */
const std::vector<Alternative> one_piece_each{{.language = text("!"), .gate = "!"}};

/**
 * @brief An alphabet of one class, every code point's.
 */
const Alphabet one_symbol{.symbols = "!", .sets = {}, .other = '!'};

/**
 * @brief A pattern over one class, every code point's, which is all the decoding of a text needs.
 */
const Pattern one_class{.alphabet = one_symbol, .alternatives = one_piece_each};

/**
 * @brief Returns the refusal a Segmenter makes of a text, empty when it makes none.
 * @param text The text.
 * @return The refusal's message.
 */
std::string refusal_of(const std::string_view text)
{
    try
    {
        std::ignore = Segmenter{one_class}.boundaries(text);
    }
    catch (const std::invalid_argument& refusal)
    {
        return refusal.what();
    }

    return {};
}

} // namespace

TEST(Segmenter_test, Refuses_text_that_is_not_utf8)
{
    EXPECT_TRUE(refusal_of("ab\xFF").contains("the text is not UTF-8 at byte 2"));
    EXPECT_TRUE(refusal_of("ab").empty());
}

TEST(Segmenter_test, Piece_end_refuses_a_sequence_that_is_not_utf8_where_its_scan_reads_it)
{
    const Segmenter segmenter{one_class};

    // Every code point is a piece, and a piece's scan reads the code point after it and the one after that.
    EXPECT_EQ(segmenter.piece_end("abc\xFF", 0), 1);
    EXPECT_THROW(std::ignore = segmenter.piece_end("abc\xFF", 1), std::invalid_argument);
    EXPECT_EQ(segmenter.piece_end("ab", 0), 1);
    EXPECT_EQ(segmenter.piece_end("ab", 1), 2);

    try
    {
        std::ignore = segmenter.piece_end("ab\xFF", 0);

        ADD_FAILURE() << "the scan read past an ill-formed sequence";
    }
    catch (const std::invalid_argument& refusal)
    {
        EXPECT_TRUE(std::string_view{refusal.what()}.contains("the text is not UTF-8 at byte 2"));
    }
}
