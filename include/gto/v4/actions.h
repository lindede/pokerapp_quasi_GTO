#pragma once

#include "state.h"

#include <vector>

namespace gto::v4 {

std::vector<Action> BuildLegalActions(const NodeState& state, const V4Config& config);
NodeState ApplyAction(const NodeState& state, const Action& action, const V4Config& config);
bool IsTerminalState(const NodeState& state, const V4Config& config);

}  // namespace gto::v4

