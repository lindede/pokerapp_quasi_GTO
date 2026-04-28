#pragma once

#include "state.h"

#include <vector>

namespace gto::v3 {

std::vector<Action> BuildLegalActions(const NodeState& state, const V3Config& config);
NodeState ApplyAction(const NodeState& state, const Action& action, const V3Config& config);
bool IsTerminalState(const NodeState& state, const V3Config& config);

}  // namespace gto::v3

