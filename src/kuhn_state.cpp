#include "gto/kuhn_state.h"

#include <stdexcept>

namespace gto {

KuhnGameState::KuhnGameState(int player0_card, int player1_card)
    : player0_card_(player0_card), player1_card_(player1_card) {}

bool KuhnGameState::is_terminal() const {
    return history_ == "cc" || history_ == "bc" || history_ == "bf" || history_ == "cbc" || history_ == "cbf";
}

int KuhnGameState::current_player() const {
    return static_cast<int>(history_.size() % 2);
}

std::vector<Action> KuhnGameState::legal_actions() const {
    if (is_terminal()) {
        return {};
    }
    if (history_ == "" || history_ == "c") {
        return {Action::Check, Action::Bet};
    }
    if (history_ == "b" || history_ == "cb") {
        return {Action::Call, Action::Fold};
    }
    throw std::runtime_error("Invalid history in legal_actions: " + history_);
}

KuhnGameState KuhnGameState::next_state(Action action) const {
    KuhnGameState next(player0_card_, player1_card_);
    next.history_ = history_ + action_to_string(action);
    return next;
}

double KuhnGameState::payoff_for_player(int player) const {
    if (!is_terminal()) {
        throw std::runtime_error("payoff_for_player called on non-terminal state");
    }
    const int winner = (player0_card_ > player1_card_) ? 0 : 1;
    const int pot = (history_ == "cc" || history_ == "bf" || history_ == "cbf") ? 2 : 4;
    const double p0_utility = (history_ == "bf") ? 1.0
                             : (history_ == "cbf") ? -1.0
                             : (winner == 0) ? (pot / 2.0)
                                             : -(pot / 2.0);
    return (player == 0) ? p0_utility : -p0_utility;
}

std::string KuhnGameState::history() const {
    return history_;
}

int KuhnGameState::card_for_player(int player) const {
    return (player == 0) ? player0_card_ : player1_card_;
}

std::string action_to_string(Action action) {
    switch (action) {
        case Action::Check:
            return "c";
        case Action::Bet:
            return "b";
        case Action::Call:
            return "c";
        case Action::Fold:
            return "f";
    }
    throw std::runtime_error("Unknown action");
}

}  // namespace gto
