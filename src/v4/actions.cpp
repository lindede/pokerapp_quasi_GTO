#include "../../include/gto/v4/actions.h"

#include <algorithm>

namespace gto::v4 {

namespace {

int PositionIndex(Position position) {
    return static_cast<int>(position);
}

double CurrentPriceToCall(const NodeState& state, Position actor) {
    const double max_invested = *std::max_element(state.invested_bb.begin(), state.invested_bb.end());
    const double actor_invested = state.invested_bb[static_cast<size_t>(PositionIndex(actor))];
    return std::max(0.0, max_invested - actor_invested);
}

bool NeedsAction(const NodeState& state, Position actor) {
    return state.pending_action[static_cast<size_t>(PositionIndex(actor))] &&
           !state.folded[static_cast<size_t>(PositionIndex(actor))];
}

int FindNextActorIndex(const NodeState& state, int from_index) {
    const int n = static_cast<int>(state.acting_order.size());
    if (n <= 0) {
        return -1;
    }
    for (int step = 1; step <= n; ++step) {
        const int idx = (from_index + step) % n;
        const Position pos = state.acting_order[static_cast<size_t>(idx)];
        if (NeedsAction(state, pos)) {
            return idx;
        }
    }
    return -1;
}

}  // namespace

std::vector<Action> BuildLegalActions(const NodeState& state, const V4Config& config) {
    if (state.terminal || state.actor_index >= static_cast<int>(state.acting_order.size())) {
        return {};
    }

    const Position actor = state.acting_order[static_cast<size_t>(state.actor_index)];
    if (!NeedsAction(state, actor)) {
        return {};
    }
    const double to_call = CurrentPriceToCall(state, actor);
    std::vector<Action> actions;
    actions.push_back({ActionType::Fold, 0.0});
    actions.push_back({ActionType::Call, to_call});

    if (state.raise_depth < config.max_decision_layers - 1) {
        if (state.betting_round >= config.max_betting_rounds) {
            return actions;
        }
        const std::vector<double>& raises = state.opened ? config.three_bet_sizes : config.open_sizes;
        for (double size : raises) {
            actions.push_back({ActionType::Raise, size});
        }
    }
    return actions;
}

NodeState ApplyAction(const NodeState& state, const Action& action, const V4Config& config) {
    NodeState next = state;
    if (next.terminal || next.actor_index >= static_cast<int>(next.acting_order.size())) {
        next.terminal = true;
        return next;
    }

    const Position actor = next.acting_order[static_cast<size_t>(next.actor_index)];
    const int actor_idx = PositionIndex(actor);
    if (!NeedsAction(next, actor)) {
        next.terminal = true;
        return next;
    }
    const double to_call = CurrentPriceToCall(next, actor);

    bool is_raise_action = false;
    if (action.type == ActionType::Fold) {
        next.folded[static_cast<size_t>(actor_idx)] = true;
        next.pending_action[static_cast<size_t>(actor_idx)] = false;
        if (actor == next.hero_position) {
            // Standard preflop tree handling: once hero folds, hero utility is fixed and branch ends.
            next.terminal = true;
            next.history.push_back(action);
            return next;
        }
    } else if (action.type == ActionType::Call) {
        next.invested_bb[static_cast<size_t>(actor_idx)] += to_call;
        next.pending_action[static_cast<size_t>(actor_idx)] = false;
    } else {
        is_raise_action = true;
        next.opened = true;
        next.raise_depth += 1;
        next.betting_round = std::min(config.max_betting_rounds, next.betting_round + 1);
        next.invested_bb[static_cast<size_t>(actor_idx)] = std::max(next.invested_bb[static_cast<size_t>(actor_idx)], action.size_bb);
        next.pending_action.fill(false);
        for (const Position pos : next.acting_order) {
            const int idx = PositionIndex(pos);
            if (idx == actor_idx || next.folded[static_cast<size_t>(idx)]) {
                continue;
            }
            next.pending_action[static_cast<size_t>(idx)] = true;
        }
    }

    next.history.push_back(action);
    const int next_actor = FindNextActorIndex(next, next.actor_index);
    if (next_actor < 0) {
        next.terminal = true;
        return next;
    }
    next.actor_index = next_actor;
    if (config.decision_layer_on_raise_only) {
        if (is_raise_action) {
            next.decision_layer = std::min(config.max_decision_layers, next.decision_layer + 1);
        }
    } else {
        next.decision_layer = std::min(config.max_decision_layers, next.decision_layer + 1);
    }
    next.terminal = IsTerminalState(next, config);
    return next;
}

bool IsTerminalState(const NodeState& state, const V4Config& config) {
    (void) config;
    int alive = 0;
    for (int p = 0; p < 6; ++p) {
        if (!state.folded[static_cast<size_t>(p)]) {
            ++alive;
        }
    }
    if (alive <= 1) {
        return true;
    }
    for (const Position pos : state.acting_order) {
        if (NeedsAction(state, pos)) {
            return false;
        }
    }
    return true;
}

}  // namespace gto::v4

