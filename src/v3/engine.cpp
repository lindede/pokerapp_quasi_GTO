#include "../../include/gto/v3/engine.h"

#include <algorithm>
#include <vector>

namespace gto::v3 {

ExecutionPlan BuildExecutionPlan(const V3Config& config) {
    ExecutionPlan plan;
    NodeState initial = BuildInitialState(config);
    std::vector<NodeState> frontier = {initial};

    while (!frontier.empty()) {
        NodeState node = frontier.back();
        frontier.pop_back();
        plan.expanded_nodes += 1;
        plan.max_depth_reached = std::max(plan.max_depth_reached, node.decision_layer);

        if (node.terminal || node.decision_layer >= config.max_decision_layers) {
            plan.terminal_nodes += 1;
            continue;
        }

        const std::vector<Action> legal = BuildLegalActions(node, config);
        if (legal.empty()) {
            plan.terminal_nodes += 1;
            continue;
        }

        for (const Action& action : legal) {
            frontier.push_back(ApplyAction(node, action, config));
        }
    }

    return plan;
}

}  // namespace gto::v3

