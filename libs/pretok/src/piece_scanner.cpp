#include "matisse/pretok/piece_scanner.hpp"

#include <array>
#include <cstddef>
#include <cstdint>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

namespace matisse::pretok
{
Piece_scanner::Piece_scanner(const munch::dfa::Simulator& automaton, Class_table classes, const char sentinel)
    : classes_{std::move(classes)}
    , states_{automaton.state_count()}
    , init_{automaton.init_state()}
    , sentinel_row_{static_cast<unsigned char>(sentinel) * states_}
    , moves_{moves_of(automaton)}
    , accepting_{accepting_of(automaton)}
    , ascii_rows_{ascii_rows_of(classes_, states_)}
{}

std::vector<Piece_scanner::Move_t> Piece_scanner::moves_of(const munch::dfa::Simulator& automaton)
{
    const auto states{automaton.state_count()};

    std::vector moves(symbol_count * states, no_move);

    for (std::size_t symbol{0}; symbol < symbol_count; ++symbol)
    {
        for (std::size_t state{0}; state < states; ++state)
        {
            const auto to{automaton.step(state, static_cast<unsigned char>(symbol))};

            if (!to)
            {
                continue;
            }

            moves[symbol * states + state] = static_cast<Move_t>(*to);
        }
    }

    return moves;
}

std::vector<std::uint8_t> Piece_scanner::accepting_of(const munch::dfa::Simulator& automaton)
{
    std::vector<std::uint8_t> accepting(automaton.state_count());

    for (std::size_t state{0}; state < accepting.size(); ++state)
    {
        accepting[state] = automaton.is_accepting(state) ? 1 : 0;
    }

    return accepting;
}

std::array<std::size_t, 128> Piece_scanner::ascii_rows_of(const Class_table& classes, const std::size_t states)
{
    std::string bytes{};

    for (std::size_t byte{0}; byte < 128; ++byte)
    {
        bytes += static_cast<char>(byte);
    }

    const auto symbols{classes.symbols(bytes)};

    std::array<std::size_t, 128> rows{};

    for (std::size_t byte{0}; byte < rows.size(); ++byte)
    {
        const auto symbol{static_cast<unsigned char>(symbols[byte])};

        rows[byte] = symbol * states;
    }

    return rows;
}

const Class_table& Piece_scanner::classes() const noexcept
{
    return classes_;
}

std::size_t Piece_scanner::piece_end(const std::string_view text, const std::size_t start) const
{
    auto state{init_};

    auto end{start};

    for (auto at{start}; at < text.size();)
    {
        const auto lead{static_cast<unsigned char>(text[at])};

        std::size_t row{};

        std::size_t length{1};

        if (lead < ascii_rows_.size())
        {
            row = ascii_rows_[lead];
        }
        else
        {
            const auto [symbol, bytes]{classes_.classed(text, at)};

            row = static_cast<unsigned char>(symbol) * states_;

            length = bytes;
        }

        const auto move{moves_[row + state]};

        if (move == no_move)
        {
            return end;
        }

        state = move;

        // The accept takes the symbol its gate passes on, which the piece does not, so the piece ends where that
        // symbol began.
        if (accepting_[state] != 0)
        {
            end = at;
        }

        at += length;
    }

    // The end of the text reads as the sentinel, a symbol every gate holds.
    const auto move{moves_[sentinel_row_ + state]};

    if (move != no_move && accepting_[move] != 0)
    {
        return text.size();
    }

    return end;
}

} // namespace matisse::pretok
