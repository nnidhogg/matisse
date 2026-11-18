#ifndef MATISSE_LIBS_ENCODE_INCLUDE_MATISSE_ENCODE_SPELLING_FINDER_HPP
#define MATISSE_LIBS_ENCODE_INCLUDE_MATISSE_ENCODE_SPELLING_FINDER_HPP

#include <cstddef>
#include <cstdint>
#include <limits>
#include <optional>
#include <span>
#include <string>
#include <string_view>
#include <vector>

/**
 * @file
 * @brief The occurrences of a set of spellings in a text, Spelling_finder: an Aho-Corasick automaton over the trie of
 *        the spellings, which gives from any byte the occurrence that begins earliest, the longest of those that begin
 *        there, as Hugging Face's added vocabulary finds its tokens with daachorse's `MatchKind::LeftmostLongest`, and
 *        the longest end of a text that is a proper prefix of a spelling.
 *
 * Every node of the trie spells a prefix of a spelling, the root the empty one, and its failure link is the node of the
 * longest proper suffix of that prefix which is also a node, so that after a run of bytes the node reached spells the
 * longest end of them that begins a spelling, and its failure links spell, longest first, every shorter one. A node's
 * output is the deepest node along them that spells a whole spelling, the longest occurrence that ends at the byte
 * read. An occurrence that ends later begins at most the depth of the node reached before the next byte, so once the
 * earliest occurrence found begins before that, no later one begins at or before it and it is the leftmost, the longest
 * of those that begin there being the last found. Spelling_finder is the encoder's own and is not part of matisse's
 * stable surface. The header is installed only because every header of the library lives under include, as munch keeps
 * none under src, and it may change in minor releases.
 */
namespace matisse::encode
{
/**
 * @brief The leftmost-longest occurrences of a set of spellings, by an Aho-Corasick automaton.
 */
class Spelling_finder
{
public:
    /**
     * @brief An occurrence of a spelling in a text: where it begins and which spelling it is.
     */
    struct Match
    {
        /**
         * @brief The byte at which the occurrence begins.
         */
        std::size_t at{};

        /**
         * @brief The spelling's index among those the finder holds.
         */
        std::size_t spelling{};
    };

    /**
     * @brief Builds the automaton of a set of spellings.
     * @param spellings The spellings, each nonempty and none listed twice, fewer than 2^32 bytes in all.
     */
    explicit Spelling_finder(std::span<const std::string> spellings);

    /**
     * @brief Returns the occurrence of a spelling in a text that begins earliest at or after a byte, the longest of
     *        those that begin there.
     * @param text The text.
     * @param from The byte the search begins at, at most the text's size.
     * @return The occurrence, std::nullopt when no spelling occurs there.
     */
    [[nodiscard]] std::optional<Match> first(std::string_view text, std::size_t from) const noexcept;

    /**
     * @brief Returns the length of the longest end of a text that is a nonempty proper prefix of a spelling, so that a
     *        continuation of the text can complete a spelling that begins there.
     * @param text The text.
     * @return The length, zero when no end of the text is one.
     */
    [[nodiscard]] std::size_t open_end(std::string_view text) const noexcept;

private:
    /**
     * @brief One node of the trie: its failure link, its depth, its output, the spelling it spells and its edges.
     */
    struct Node
    {
        /**
         * @brief The node of the longest proper suffix of its prefix that is a node, the root for the root.
         */
        std::uint32_t failure{};

        /**
         * @brief The length of the prefix the node spells.
         */
        std::uint32_t depth{};

        /**
         * @brief The deepest node along its failure links, itself first, that spells a whole spelling, no_node when
         *        none does.
         */
        std::uint32_t output{};

        /**
         * @brief The index of the spelling the node spells, no_node when it spells none.
         */
        std::uint32_t spelling{};

        /**
         * @brief The index of its first edge among the edges.
         */
        std::uint32_t edges_begin{};

        /**
         * @brief The index after its last edge among the edges.
         */
        std::uint32_t edges_end{};
    };

    /**
     * @brief An edge of the trie: the byte it reads and the node it leads to.
     */
    struct Edge
    {
        /**
         * @brief The byte.
         */
        unsigned char byte{};

        /**
         * @brief The node it leads to.
         */
        std::uint32_t target{};
    };

    /**
     * @brief The index of no node and of no spelling.
     */
    static constexpr std::uint32_t no_node{std::numeric_limits<std::uint32_t>::max()};

    /**
     * @brief Returns the node a node's edge by a byte leads to.
     * @param node The node.
     * @param byte The byte.
     * @return The node led to, no_node when the node has no edge by the byte.
     */
    [[nodiscard]] std::uint32_t child(std::uint32_t node, unsigned char byte) const noexcept;

    /**
     * @brief Returns the node reached from a node by a byte: its edge by the byte, or that of the nearest node along
     *        its failure links that has one, or the root.
     * @param node The node.
     * @param byte The byte.
     * @return The node reached.
     */
    [[nodiscard]] std::uint32_t step(std::uint32_t node, unsigned char byte) const noexcept;

    /**
     * @brief The nodes, the root first.
     */
    std::vector<Node> nodes_;

    /**
     * @brief Every node's edges, by node and within one by byte ascending.
     */
    std::vector<Edge> edges_;
};

} // namespace matisse::encode

#endif // MATISSE_LIBS_ENCODE_INCLUDE_MATISSE_ENCODE_SPELLING_FINDER_HPP
