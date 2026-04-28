#include "../../include/gto/v4/state.h"

#include <array>
#include <cctype>
#include <stdexcept>

namespace gto::v4 {

namespace {

std::string ToUpperAscii(std::string value) {
    for (char& ch : value) {
        ch = static_cast<char>(std::toupper(static_cast<unsigned char>(ch)));
    }
    return value;
}

int PositionIndex(Position position) {
    return static_cast<int>(position);
}

}  // namespace

Position ParsePosition(const std::string& value) {
    const std::string upper = ToUpperAscii(value);
    if (upper == "UTG") return Position::UTG;
    if (upper == "HJ") return Position::HJ;
    if (upper == "CO") return Position::CO;
    if (upper == "BTN") return Position::BTN;
    if (upper == "SB") return Position::SB;
    if (upper == "BB") return Position::BB;
    throw std::invalid_argument("Invalid position: " + value);
}

std::string ToString(Position position) {
    switch (position) {
        case Position::UTG: return "UTG";
        case Position::HJ: return "HJ";
        case Position::CO: return "CO";
        case Position::BTN: return "BTN";
        case Position::SB: return "SB";
        case Position::BB: return "BB";
    }
    return "CO";
}

NodeState BuildInitialState(const V4Config& config) {
    NodeState state;
    state.hero_position = ParsePosition(config.hero_position);
    state.actor_index = 0;
    state.decision_layer = 0;
    state.betting_round = 1;
    state.raise_depth = 0;
    state.opened = false;
    state.terminal = false;
    state.folded.fill(false);
    state.pending_action.fill(false);
    state.invested_bb.fill(0.0);

    // SB/BB forced blinds.
    state.invested_bb[PositionIndex(Position::SB)] = 0.5;
    state.invested_bb[PositionIndex(Position::BB)] = 1.0;

    const int hero_idx = PositionIndex(state.hero_position);
    // V4 root models "hero open-or-fold" subtree, so earlier positions are treated as already folded.
    for (int idx = 0; idx < hero_idx; ++idx) {
        state.folded[static_cast<size_t>(idx)] = true;
    }
    state.acting_order.clear();
    state.acting_order.reserve(static_cast<size_t>(7 - hero_idx));
    for (int idx = hero_idx + 1; idx < 6; ++idx) {
        state.acting_order.push_back(static_cast<Position>(idx));
    }
    // Keep hero as the last actor so re-opened action rounds can return to hero.
    state.acting_order.push_back(state.hero_position);
    for (const Position pos : state.acting_order) {
        state.pending_action[static_cast<size_t>(PositionIndex(pos))] = true;
    }
    return state;
}

}  // namespace gto::v4

