#pragma once

#include <array>
#include <string>
#include <unordered_map>
#include <vector>

namespace gto {

class CFRPlusTrainer {
public:
    explicit CFRPlusTrainer(int iterations);
    void train();
    void print_average_strategy() const;

private:
    struct NodeStats {
        std::vector<double> regret_sum;
        std::vector<double> strategy_sum;
    };

    int iterations_;
    std::unordered_map<std::string, NodeStats> info_sets_;

    double cfr(int player, int card0, int card1, const std::string& history, double reach0, double reach1);
    std::vector<int> legal_actions(const std::string& history) const;
    bool is_terminal(const std::string& history) const;
    double terminal_utility_player0(int card0, int card1, const std::string& history) const;
    std::string next_history(const std::string& history, int action) const;
    std::string info_key(int player, int card, const std::string& history) const;
    std::vector<double> regret_matching(const NodeStats& node) const;
};

}  // namespace gto
