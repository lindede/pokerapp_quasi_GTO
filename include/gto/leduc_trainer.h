#pragma once

#include <string>
#include <unordered_map>
#include <vector>

namespace gto {

class LeducCFRPlusTrainer {
public:
    explicit LeducCFRPlusTrainer(int iterations);

    void train();
    void print_average_strategy() const;
    double compute_exploitability() const;

private:
    struct NodeStats {
        std::vector<double> regret_sum;
        std::vector<double> strategy_sum;
    };

    struct LeducState {
        int private_cards[2];
        int public_card;
        int round;
        int current_player;
        int actions_in_round;
        bool facing_bet;
        bool terminal;
        int folded_player;
        int contribution[2];
        std::string history;
    };

    int iterations_;
    std::unordered_map<std::string, NodeStats> info_sets_;

    LeducState initial_state(int card0, int card1) const;
    std::vector<int> legal_actions(const LeducState& state) const;
    LeducState next_state(const LeducState& state, int action) const;
    bool is_showdown(const LeducState& state) const;
    int showdown_winner(const LeducState& state) const;
    double terminal_utility_player0(const LeducState& state) const;
    std::string info_key(int player, const LeducState& state) const;
    std::vector<double> regret_matching(const NodeStats& node) const;
    std::vector<double> initial_strategy_prior(const LeducState& state, int player, int action_count) const;

    double cfr(const LeducState& state, int player, double reach0, double reach1);
    std::vector<double> average_strategy_for_key(const std::string& key, int action_count) const;
    double expected_value_vs_strategy(const LeducState& state,
                                      int evaluating_player,
                                      const std::unordered_map<std::string, std::vector<double>>& avg_strategy) const;
    double infoset_action_value(const LeducState& state,
                                int br_player,
                                int action,
                                const std::unordered_map<std::string, std::vector<double>>& avg_strategy) const;
    double best_response_value(const LeducState& state,
                               int br_player,
                               const std::unordered_map<std::string, std::vector<double>>& avg_strategy) const;
};

}  // namespace gto
