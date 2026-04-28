#include "../include/gto/leduc_trainer.h"

#include <algorithm>
#include <array>
#include <iomanip>
#include <iostream>
#include <numeric>

namespace gto {

namespace {

int rank_of(int card) {
    return card / 2;
}

char rank_char(int rank) {
    static constexpr char kRanks[3] = {'J', 'Q', 'K'};
    return kRanks[rank];
}

}  // namespace

LeducCFRPlusTrainer::LeducCFRPlusTrainer(int iterations) : iterations_(iterations) {}

LeducCFRPlusTrainer::LeducState LeducCFRPlusTrainer::initial_state(int card0, int card1) const {
    LeducState state{};
    state.private_cards[0] = card0;
    state.private_cards[1] = card1;
    state.public_card = -1;
    state.round = 0;
    state.current_player = 0;
    state.actions_in_round = 0;
    state.facing_bet = false;
    state.terminal = false;
    state.folded_player = -1;
    state.contribution[0] = 1;
    state.contribution[1] = 1;
    state.history = "";
    return state;
}

std::vector<int> LeducCFRPlusTrainer::legal_actions(const LeducState& state) const {
    if (state.terminal) {
        return {};
    }
    return {0, 1};
}

bool LeducCFRPlusTrainer::is_showdown(const LeducState& state) const {
    return state.terminal && state.folded_player == -1;
}

int LeducCFRPlusTrainer::showdown_winner(const LeducState& state) const {
    const int r0 = rank_of(state.private_cards[0]);
    const int r1 = rank_of(state.private_cards[1]);
    const int board_rank = rank_of(state.public_card);
    const bool p0_pair = (r0 == board_rank);
    const bool p1_pair = (r1 == board_rank);
    if (p0_pair != p1_pair) {
        return p0_pair ? 0 : 1;
    }
    if (r0 > r1) {
        return 0;
    }
    if (r1 > r0) {
        return 1;
    }
    return -1;
}

double LeducCFRPlusTrainer::terminal_utility_player0(const LeducState& state) const {
    const int pot = state.contribution[0] + state.contribution[1];
    if (state.folded_player != -1) {
        const int winner = 1 - state.folded_player;
        return (winner == 0) ? (pot - state.contribution[0]) : -static_cast<double>(state.contribution[0]);
    }

    const int winner = showdown_winner(state);
    if (winner == -1) {
        return 0.0;
    }
    return (winner == 0) ? (pot - state.contribution[0]) : -static_cast<double>(state.contribution[0]);
}

std::string LeducCFRPlusTrainer::info_key(int player, const LeducState& state) const {
    const int private_rank = rank_of(state.private_cards[player]);
    const char public_rank = (state.public_card == -1) ? 'X' : rank_char(rank_of(state.public_card));
    const char to_call = state.facing_bet ? '1' : '0';
    return std::to_string(player) + "|" + rank_char(private_rank) + "|" + public_rank + "|" +
           std::to_string(state.round) + "|" + to_call + "|" + state.history;
}

std::vector<double> LeducCFRPlusTrainer::regret_matching(const NodeStats& node) const {
    std::vector<double> strategy(node.regret_sum.size(), 0.0);
    double normalizer = 0.0;
    for (size_t i = 0; i < node.regret_sum.size(); ++i) {
        strategy[i] = std::max(0.0, node.regret_sum[i]);
        normalizer += strategy[i];
    }
    if (normalizer > 0.0) {
        for (double& p : strategy) {
            p /= normalizer;
        }
    } else {
        const double uniform = 1.0 / static_cast<double>(strategy.size());
        for (double& p : strategy) {
            p = uniform;
        }
    }
    return strategy;
}

std::vector<double> LeducCFRPlusTrainer::initial_strategy_prior(const LeducState& state, int player, int action_count) const {
    std::vector<double> prior(action_count, 1.0 / static_cast<double>(action_count));
    if (action_count != 2) {
        return prior;
    }

    const int my_rank = rank_of(state.private_cards[player]);
    double strength = 0.0;
    if (state.public_card != -1) {
        const int board_rank = rank_of(state.public_card);
        if (my_rank == board_rank) {
            strength = 1.0;
        } else if (my_rank == 2) {
            strength = 0.70;
        } else if (my_rank == 1) {
            strength = 0.50;
        } else {
            strength = 0.30;
        }
    } else {
        if (my_rank == 2) {
            strength = 0.70;
        } else if (my_rank == 1) {
            strength = 0.50;
        } else {
            strength = 0.30;
        }
    }

    if (state.facing_bet) {
        const double call_prob = std::clamp(0.10 + 0.85 * strength, 0.05, 0.95);
        prior[0] = call_prob;
        prior[1] = 1.0 - call_prob;
        return prior;
    }

    const double bet_prob = std::clamp(0.05 + 0.75 * strength, 0.05, 0.95);
    prior[0] = 1.0 - bet_prob;  // check
    prior[1] = bet_prob;        // bet
    return prior;
}

LeducCFRPlusTrainer::LeducState LeducCFRPlusTrainer::next_state(const LeducState& state, int action) const {
    LeducState next = state;
    const int actor = state.current_player;
    const int bet_size = (state.round == 0) ? 2 : 4;
    if (state.facing_bet) {
        if (action == 0) {
            next.contribution[actor] += bet_size;
            next.actions_in_round += 1;
            next.facing_bet = false;
            next.history += "c";
            if (state.round == 0) {
                next.round = 1;
                next.current_player = 0;
                next.actions_in_round = 0;
                next.history += "/";
            } else {
                next.terminal = true;
            }
        } else {
            next.actions_in_round += 1;
            next.history += "f";
            next.terminal = true;
            next.folded_player = actor;
        }
        return next;
    }

    if (action == 0) {
        next.actions_in_round += 1;
        next.history += "k";
        if (next.actions_in_round >= 2) {
            if (state.round == 0) {
                next.round = 1;
                next.current_player = 0;
                next.actions_in_round = 0;
                next.history += "/";
            } else {
                next.terminal = true;
            }
        } else {
            next.current_player = 1 - actor;
        }
        return next;
    }

    next.actions_in_round += 1;
    next.contribution[actor] += bet_size;
    next.facing_bet = true;
    next.current_player = 1 - actor;
    next.history += "b";
    return next;
}

double LeducCFRPlusTrainer::cfr(const LeducState& state, int player, double reach0, double reach1) {
    if (state.terminal) {
        const double util0 = terminal_utility_player0(state);
        return (player == 0) ? util0 : -util0;
    }

    if (state.round == 1 && state.public_card == -1) {
        std::array<int, 4> remaining{};
        int idx = 0;
        for (int card = 0; card < 6; ++card) {
            if (card != state.private_cards[0] && card != state.private_cards[1]) {
                remaining[idx++] = card;
            }
        }
        double value = 0.0;
        for (int board : remaining) {
            LeducState board_state = state;
            board_state.public_card = board;
            value += cfr(board_state, player, reach0, reach1);
        }
        return value / 4.0;
    }

    const int current = state.current_player;
    const auto actions = legal_actions(state);
    const std::string key = info_key(current, state);
    auto& node = info_sets_[key];
    if (node.regret_sum.empty()) {
        node.regret_sum.assign(actions.size(), 0.0);
        node.strategy_sum = initial_strategy_prior(state, current, static_cast<int>(actions.size()));
    }

    const std::vector<double> strategy = regret_matching(node);
    std::vector<double> action_utils(actions.size(), 0.0);
    double node_util = 0.0;
    for (size_t i = 0; i < actions.size(); ++i) {
        LeducState child = next_state(state, actions[i]);
        if (current == 0) {
            action_utils[i] = cfr(child, player, reach0 * strategy[i], reach1);
        } else {
            action_utils[i] = cfr(child, player, reach0, reach1 * strategy[i]);
        }
        node_util += strategy[i] * action_utils[i];
    }

    if (current == player) {
        const double opp_reach = (player == 0) ? reach1 : reach0;
        const double my_reach = (player == 0) ? reach0 : reach1;
        for (size_t i = 0; i < actions.size(); ++i) {
            const double regret = opp_reach * (action_utils[i] - node_util);
            node.regret_sum[i] = std::max(0.0, node.regret_sum[i] + regret);
            node.strategy_sum[i] += my_reach * strategy[i];
        }
    }

    return node_util;
}

void LeducCFRPlusTrainer::train() {
    for (int t = 1; t <= iterations_; ++t) {
        for (int card0 = 0; card0 < 6; ++card0) {
            for (int card1 = 0; card1 < 6; ++card1) {
                if (card0 == card1) {
                    continue;
                }
                LeducState root = initial_state(card0, card1);
                cfr(root, 0, 1.0, 1.0);
                cfr(root, 1, 1.0, 1.0);
            }
        }
        if (t % 500 == 0 || t == iterations_) {
            std::cout << "Iteration " << t << "/" << iterations_ << "\n";
        }
    }
}

std::vector<double> LeducCFRPlusTrainer::average_strategy_for_key(const std::string& key, int action_count) const {
    auto it = info_sets_.find(key);
    if (it == info_sets_.end() || it->second.strategy_sum.empty()) {
        return std::vector<double>(action_count, 1.0 / static_cast<double>(action_count));
    }
    const auto& sum = it->second.strategy_sum;
    const double total = std::accumulate(sum.begin(), sum.end(), 0.0);
    std::vector<double> avg(sum.size(), 0.0);
    if (total > 0.0) {
        for (size_t i = 0; i < sum.size(); ++i) {
            avg[i] = sum[i] / total;
        }
    } else {
        const double uniform = 1.0 / static_cast<double>(sum.size());
        for (double& p : avg) {
            p = uniform;
        }
    }
    return avg;
}

double LeducCFRPlusTrainer::expected_value_vs_strategy(
    const LeducState& state,
    int evaluating_player,
    const std::unordered_map<std::string, std::vector<double>>& avg_strategy) const {
    if (state.terminal) {
        const double util0 = terminal_utility_player0(state);
        return (evaluating_player == 0) ? util0 : -util0;
    }
    if (state.round == 1 && state.public_card == -1) {
        double value = 0.0;
        for (int card = 0; card < 6; ++card) {
            if (card == state.private_cards[0] || card == state.private_cards[1]) {
                continue;
            }
            LeducState board_state = state;
            board_state.public_card = card;
            value += expected_value_vs_strategy(board_state, evaluating_player, avg_strategy);
        }
        return value / 4.0;
    }
    const auto actions = legal_actions(state);
    const std::string key = info_key(state.current_player, state);
    auto it = avg_strategy.find(key);
    std::vector<double> strategy =
        (it != avg_strategy.end()) ? it->second : std::vector<double>(actions.size(), 1.0 / actions.size());

    double value = 0.0;
    for (size_t i = 0; i < actions.size(); ++i) {
        LeducState child = next_state(state, actions[i]);
        value += strategy[i] * expected_value_vs_strategy(child, evaluating_player, avg_strategy);
    }
    return value;
}

double LeducCFRPlusTrainer::infoset_action_value(
    const LeducState& state,
    int br_player,
    int action,
    const std::unordered_map<std::string, std::vector<double>>& avg_strategy) const {
    const int my_card = state.private_cards[br_player];
    const int opp = 1 - br_player;

    double value_sum = 0.0;
    int scenario_count = 0;
    for (int opp_card = 0; opp_card < 6; ++opp_card) {
        if (opp_card == my_card) {
            continue;
        }
        if (state.public_card != -1 && opp_card == state.public_card) {
            continue;
        }

        LeducState sampled = state;
        sampled.private_cards[br_player] = my_card;
        sampled.private_cards[opp] = opp_card;
        const LeducState child = next_state(sampled, action);
        value_sum += best_response_value(child, br_player, avg_strategy);
        ++scenario_count;
    }
    return (scenario_count > 0) ? (value_sum / static_cast<double>(scenario_count)) : 0.0;
}

double LeducCFRPlusTrainer::best_response_value(
    const LeducState& state,
    int br_player,
    const std::unordered_map<std::string, std::vector<double>>& avg_strategy) const {
    if (state.terminal) {
        const double util0 = terminal_utility_player0(state);
        return (br_player == 0) ? util0 : -util0;
    }
    if (state.round == 1 && state.public_card == -1) {
        double value = 0.0;
        for (int card = 0; card < 6; ++card) {
            if (card == state.private_cards[0] || card == state.private_cards[1]) {
                continue;
            }
            LeducState board_state = state;
            board_state.public_card = card;
            value += best_response_value(board_state, br_player, avg_strategy);
        }
        return value / 4.0;
    }

    const auto actions = legal_actions(state);
    if (state.current_player == br_player) {
        double best = -1e9;
        for (int action : actions) {
            best = std::max(best, infoset_action_value(state, br_player, action, avg_strategy));
        }
        return best;
    }

    const std::string key = info_key(state.current_player, state);
    auto it = avg_strategy.find(key);
    std::vector<double> strategy =
        (it != avg_strategy.end()) ? it->second : std::vector<double>(actions.size(), 1.0 / actions.size());
    double value = 0.0;
    for (size_t i = 0; i < actions.size(); ++i) {
        const LeducState child = next_state(state, actions[i]);
        value += strategy[i] * best_response_value(child, br_player, avg_strategy);
    }
    return value;
}

double LeducCFRPlusTrainer::compute_exploitability() const {
    std::unordered_map<std::string, std::vector<double>> avg_strategy;
    avg_strategy.reserve(info_sets_.size());
    for (const auto& [key, node] : info_sets_) {
        avg_strategy.emplace(key, average_strategy_for_key(key, static_cast<int>(node.strategy_sum.size())));
    }

    auto root_average = [&](int player, bool best_response) {
        double value = 0.0;
        int deals = 0;
        for (int card0 = 0; card0 < 6; ++card0) {
            for (int card1 = 0; card1 < 6; ++card1) {
                if (card0 == card1) {
                    continue;
                }
                LeducState root = initial_state(card0, card1);
                if (best_response) {
                    value += best_response_value(root, player, avg_strategy);
                } else {
                    value += expected_value_vs_strategy(root, player, avg_strategy);
                }
                ++deals;
            }
        }
        return value / static_cast<double>(deals);
    };

    const double br0 = root_average(0, true);
    const double br1 = root_average(1, true);
    const double eq0 = root_average(0, false);
    const double eq1 = root_average(1, false);
    const double gain0 = br0 - eq0;
    const double gain1 = br1 - eq1;
    return 0.5 * (gain0 + gain1);
}

void LeducCFRPlusTrainer::print_average_strategy() const {
    std::vector<std::string> keys;
    keys.reserve(info_sets_.size());
    for (const auto& [key, _] : info_sets_) {
        keys.push_back(key);
    }
    std::sort(keys.begin(), keys.end());

    std::cout << "\nLeduc average strategy by infoset:\n";
    for (const auto& key : keys) {
        const auto& node = info_sets_.at(key);
        const auto avg = average_strategy_for_key(key, static_cast<int>(node.strategy_sum.size()));
        std::cout << key << " -> ";
        for (size_t i = 0; i < avg.size(); ++i) {
            std::cout << std::fixed << std::setprecision(3) << avg[i];
            if (i + 1 < avg.size()) {
                std::cout << ", ";
            }
        }
        std::cout << "\n";
    }
}

}  // namespace gto
