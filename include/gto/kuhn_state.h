#pragma once

#include <array>
#include <string>
#include <vector>

namespace gto {

enum class Action {
    Check = 0,
    Bet = 1,
    Call = 2,
    Fold = 3
};

class KuhnGameState {
public:
    KuhnGameState(int player0_card, int player1_card);

    bool is_terminal() const;
    int current_player() const;
    std::vector<Action> legal_actions() const;
    KuhnGameState next_state(Action action) const;
    double payoff_for_player(int player) const;
    std::string history() const;
    int card_for_player(int player) const;

private:
    int player0_card_;
    int player1_card_;
    std::string history_;
};

std::string action_to_string(Action action);

}  // namespace gto
