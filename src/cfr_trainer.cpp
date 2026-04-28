#include "gto/cfr_trainer.h"

#include <algorithm>
#include <array>
#include <iomanip>
#include <iostream>
#include <numeric>

namespace gto {

CFRPlusTrainer::CFRPlusTrainer(int iterations) : iterations_(iterations) {}

void CFRPlusTrainer::train() {
    std::array<int, 3> cards = {1, 2, 3};
    std::array<std::array<int, 2>, 6> deals = {{
        {cards[0], cards[1]}, {cards[0], cards[2]}, {cards[1], cards[0]},
        {cards[1], cards[2]}, {cards[2], cards[0]}, {cards[2], cards[1]},
    }};

    for (int t = 1; t <= iterations_; ++t) {
        for (const auto& deal : deals) {
            cfr(0, deal[0], deal[1], "", 1.0, 1.0);
            cfr(1, deal[0], deal[1], "", 1.0, 1.0);
        }
        if (t % 1000 == 0 || t == iterations_) {
            std::cout << "Iteration " << t << "/" << iterations_ << "\n";
        }
    }
}

std::vector<double> CFRPlusTrainer::regret_matching(const NodeStats& node) const {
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

double CFRPlusTrainer::cfr(int player, int card0, int card1, const std::string& history, double reach0, double reach1) {
    if (is_terminal(history)) {
        double util0 = terminal_utility_player0(card0, card1, history);
        return (player == 0) ? util0 : -util0;
    }

    const int current = static_cast<int>(history.size() % 2);
    const int current_card = (current == 0) ? card0 : card1;
    const auto actions = legal_actions(history);
    const std::string key = info_key(current, current_card, history);

    auto& node = info_sets_[key];
    if (node.regret_sum.empty()) {
        node.regret_sum.assign(actions.size(), 0.0);
        node.strategy_sum.assign(actions.size(), 0.0);
    }

    const std::vector<double> strategy = regret_matching(node);
    std::vector<double> action_utils(actions.size(), 0.0);
    double node_util = 0.0;

    for (size_t i = 0; i < actions.size(); ++i) {
        const std::string next = next_history(history, actions[i]);
        if (current == 0) {
            action_utils[i] = cfr(player, card0, card1, next, reach0 * strategy[i], reach1);
        } else {
            action_utils[i] = cfr(player, card0, card1, next, reach0, reach1 * strategy[i]);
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

bool CFRPlusTrainer::is_terminal(const std::string& history) const {
    return history == "cc" || history == "bc" || history == "bf" || history == "cbc" || history == "cbf";
}

double CFRPlusTrainer::terminal_utility_player0(int card0, int card1, const std::string& history) const {
    if (history == "bf") {
        return 1.0;
    }
    if (history == "cbf") {
        return -1.0;
    }
    if (history == "cc") {
        return (card0 > card1) ? 1.0 : -1.0;
    }
    if (history == "bc" || history == "cbc") {
        return (card0 > card1) ? 2.0 : -2.0;
    }
    return 0.0;
}

std::vector<int> CFRPlusTrainer::legal_actions(const std::string& history) const {
    if (history.empty() || history == "c") {
        return {0, 1};  // check or bet
    }
    if (history == "b" || history == "cb") {
        return {0, 1};  // call or fold
    }
    return {};
}

std::string CFRPlusTrainer::next_history(const std::string& history, int action) const {
    if (history.empty()) {
        return (action == 0) ? "c" : "b";
    }
    if (history == "c") {
        return (action == 0) ? "cc" : "cb";
    }
    if (history == "b") {
        return (action == 0) ? "bc" : "bf";
    }
    if (history == "cb") {
        return (action == 0) ? "cbc" : "cbf";
    }
    return history;
}

std::string CFRPlusTrainer::info_key(int player, int card, const std::string& history) const {
    return std::to_string(player) + "|" + std::to_string(card) + "|" + history;
}

void CFRPlusTrainer::print_average_strategy() const {
    std::vector<std::string> keys;
    keys.reserve(info_sets_.size());
    for (const auto& [key, _] : info_sets_) {
        keys.push_back(key);
    }
    std::sort(keys.begin(), keys.end());

    std::cout << "\nAverage strategy by infoset:\n";
    for (const auto& key : keys) {
        const auto& node = info_sets_.at(key);
        const double sum = std::accumulate(node.strategy_sum.begin(), node.strategy_sum.end(), 0.0);
        std::vector<double> avg(node.strategy_sum.size(), 0.0);
        if (sum > 0.0) {
            for (size_t i = 0; i < node.strategy_sum.size(); ++i) {
                avg[i] = node.strategy_sum[i] / sum;
            }
        } else {
            const double uniform = 1.0 / static_cast<double>(avg.size());
            for (double& v : avg) {
                v = uniform;
            }
        }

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
