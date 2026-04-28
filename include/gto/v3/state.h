#pragma once

#include "config.h"

#include <array>
#include <string>
#include <vector>

namespace gto::v3 {

enum class Position : int {
    UTG = 0,
    HJ = 1,
    CO = 2,
    BTN = 3,
    SB = 4,
    BB = 5,
};

enum class ActionType : int {
    Fold = 0,
    Call = 1,
    Raise = 2,
};

struct Action {
    ActionType type = ActionType::Fold;
    double size_bb = 0.0;
};

struct NodeState {
    Position hero_position = Position::CO;
    int actor_index = 0;
    int decision_layer = 0;
    int betting_round = 1;
    int raise_depth = 0;
    bool opened = false;
    bool terminal = false;
    std::array<bool, 6> folded{};
    std::array<bool, 6> pending_action{};
    std::array<double, 6> invested_bb{};
    std::vector<Position> acting_order;
    std::vector<Action> history;
};

Position ParsePosition(const std::string& value);
std::string ToString(Position position);
NodeState BuildInitialState(const V3Config& config);

}  // namespace gto::v3

