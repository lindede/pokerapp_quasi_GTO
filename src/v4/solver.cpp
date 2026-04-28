#include "../../include/gto/v4/solver.h"

#include "../../include/gto/v4/engine.h"
#include "../../include/gto/preflop_equity.h"

#include <algorithm>
#include <array>
#include <chrono>
#include <fstream>
#include <iostream>
#include <mutex>
#include <random>
#include <stdexcept>
#include <string>
#include <thread>
#include <unordered_map>

namespace gto::v4 {

namespace {

constexpr int kBucketCount = 169;
constexpr int kRootActionCount = 2;  // fold/open
constexpr int kMaxPlayers = 6;
constexpr int kSummaryActionBins = 3;  // fold/call/raise
constexpr double kExplorationEpsilon = 0.06;

struct BucketMeta {
    int hi = 0;
    int lo = 0;
    bool pair = false;
    bool suited = false;
};

struct BucketLabel {
    std::string label;
};

struct Combo {
    uint8_t c1 = 0;
    uint8_t c2 = 0;
};

struct InfosetTable {
    std::vector<double> regret_sum;
    std::vector<double> strategy_sum;
};

using InfosetMap = std::unordered_map<std::string, InfosetTable>;

struct PositionMixSummary {
    double fold_sum = 0.0;
    double call_sum = 0.0;
    double raise_sum = 0.0;
    double sample_count = 0.0;
};

struct SolveDiagnostics {
    int infoset_count = 0;
    int visited_nodes_train = 0;
    int visited_nodes_eval = 0;
    int max_decision_layer_seen = 0;
    int max_betting_round_seen = 0;
    int exact_multiway_terminal_hits = 0;
    int exact_multiway_terminal_fallback_hits = 0;
    int exact_hits_4p = 0;      // hero + 3 opponents
    int exact_hits_3p = 0;      // hero + 2 opponents
    int fallback_4p = 0;
    int fallback_3p = 0;
    int fallback_other = 0;
    int fallback_other_hu = 0;
    int fallback_other_hero_folded = 0;
    int fallback_other_unsupported_topology = 0;
    uint64_t multiway_cache_hits = 0;
    uint64_t multiway_cache_misses = 0;
    std::array<PositionMixSummary, kMaxPlayers> position_mix{};
};

SolveDiagnostics g_last_diagnostics;

using PlayerUtilities = std::array<double, kMaxPlayers>;
using ReachProbabilities = std::array<double, kMaxPlayers>;

struct TraversalStats {
    int visited_nodes = 0;
    int max_decision_layer_seen = 0;
    int max_betting_round_seen = 0;
    int exact_multiway_terminal_hits = 0;
    int exact_multiway_terminal_fallback_hits = 0;
    int exact_hits_4p = 0;
    int exact_hits_3p = 0;
    int fallback_4p = 0;
    int fallback_3p = 0;
    int fallback_other = 0;
    int fallback_other_hu = 0;
    int fallback_other_hero_folded = 0;
    int fallback_other_unsupported_topology = 0;
};

struct InfosetDelta {
    std::vector<double> regret_delta;
    std::vector<double> strategy_delta;
};

using InfosetDeltaMap = std::unordered_map<std::string, InfosetDelta>;

double HeadsUpEvFromPot(double hero_equity, double hero_invest, double total_pot) {
    return hero_equity * total_pot - hero_invest;
}

double PairwiseShowdownEquity(int bucket_a, int bucket_b) {
    return PreflopEquityHero169(bucket_a, bucket_b);
}

std::vector<BucketLabel> BuildBucketLabels() {
    static constexpr std::array<char, 13> kRanks = {'A', 'K', 'Q', 'J', 'T', '9', '8', '7', '6', '5', '4', '3', '2'};
    std::vector<BucketLabel> buckets;
    buckets.reserve(kBucketCount);
    for (int i = 0; i < 13; ++i) {
        for (int j = 0; j < 13; ++j) {
            const bool pair = (i == j);
            const bool suited = (i < j);
            const int hi = std::min(i, j);
            const int lo = std::max(i, j);
            std::string label = std::string() + kRanks[hi] + kRanks[lo];
            if (!pair) {
                label += suited ? "s" : "o";
            }
            buckets.push_back({label});
        }
    }
    return buckets;
}

int CardRankIndex(uint8_t card) {
    return static_cast<int>(card / 4);  // 0..12 => A..2
}

int CardSuitIndex(uint8_t card) {
    return static_cast<int>(card % 4);
}

int BucketFromCombo(uint8_t c1, uint8_t c2) {
    const int r1 = CardRankIndex(c1);
    const int r2 = CardRankIndex(c2);
    if (r1 == r2) {
        return r1 * 13 + r2;
    }
    const int hi = std::min(r1, r2);
    const int lo = std::max(r1, r2);
    const bool suited = (CardSuitIndex(c1) == CardSuitIndex(c2));
    return suited ? (hi * 13 + lo) : (lo * 13 + hi);
}

std::vector<std::vector<Combo>> BuildBucketCombos() {
    std::vector<std::vector<Combo>> combos(static_cast<size_t>(kBucketCount));
    for (uint8_t c1 = 0; c1 < 52; ++c1) {
        for (uint8_t c2 = static_cast<uint8_t>(c1 + 1); c2 < 52; ++c2) {
            const int b = BucketFromCombo(c1, c2);
            combos[static_cast<size_t>(b)].push_back({c1, c2});
        }
    }
    return combos;
}

std::vector<double> RegretMatching(const std::vector<double>& regrets) {
    std::vector<double> strategy(regrets.size(), 0.0);
    double sum = 0.0;
    for (size_t i = 0; i < regrets.size(); ++i) {
        strategy[i] = std::max(0.0, regrets[i]);
        sum += strategy[i];
    }
    if (sum > 0.0) {
        for (double& v : strategy) {
            v /= sum;
        }
    } else {
        const double uniform = 1.0 / static_cast<double>(strategy.size());
        for (double& v : strategy) {
            v = uniform;
        }
    }
    // Add minimum exploration to avoid strategy collapse.
    const double n = static_cast<double>(strategy.size());
    const double u = 1.0 / n;
    for (double& v : strategy) {
        v = (1.0 - kExplorationEpsilon) * v + kExplorationEpsilon * u;
    }
    return strategy;
}

std::vector<double> AverageFromSum(const std::vector<double>& strategy_sum) {
    std::vector<double> strategy(strategy_sum.size(), 0.0);
    double sum = 0.0;
    for (double v : strategy_sum) {
        sum += v;
    }
    if (sum > 0.0) {
        for (size_t i = 0; i < strategy_sum.size(); ++i) {
            strategy[i] = strategy_sum[i] / sum;
        }
    } else {
        const double uniform = 1.0 / static_cast<double>(strategy.size());
        for (double& v : strategy) {
            v = uniform;
        }
    }
    return strategy;
}

double CurrentPriceToCallSolver(const NodeState& state, Position actor) {
    const double max_invested = *std::max_element(state.invested_bb.begin(), state.invested_bb.end());
    const double actor_invested = state.invested_bb[static_cast<size_t>(static_cast<int>(actor))];
    return std::max(0.0, max_invested - actor_invested);
}

int BuildAliveMask(const NodeState& state) {
    int mask = 0;
    for (int p = 0; p < kMaxPlayers; ++p) {
        if (!state.folded[static_cast<size_t>(p)]) {
            mask |= (1 << p);
        }
    }
    return mask;
}

int BuildPendingMask(const NodeState& state) {
    int mask = 0;
    for (int p = 0; p < kMaxPlayers; ++p) {
        if (state.pending_action[static_cast<size_t>(p)] && !state.folded[static_cast<size_t>(p)]) {
            mask |= (1 << p);
        }
    }
    return mask;
}

std::string BuildInfosetKey(const NodeState& state, Position actor, int bucket) {
    std::string key = "p=" + ToString(actor);
    key += "|b=" + std::to_string(bucket);
    key += "|l=" + std::to_string(state.decision_layer);
    key += "|br=" + std::to_string(state.betting_round);
    key += "|r=" + std::to_string(state.raise_depth);
    key += "|a=" + std::to_string(state.actor_index);
    key += "|o=" + std::to_string(state.opened ? 1 : 0);
    key += "|m=" + std::to_string(BuildAliveMask(state));
    key += "|pm=" + std::to_string(BuildPendingMask(state));
    const double to_call = CurrentPriceToCallSolver(state, actor);
    key += "|c=" + std::to_string(static_cast<int>(to_call * 100.0 + 0.5));
    const double max_invested = *std::max_element(state.invested_bb.begin(), state.invested_bb.end());
    key += "|mx=" + std::to_string(static_cast<int>(max_invested * 100.0 + 0.5));
    return key;
}

InfosetTable& GetOrCreateInfoset(InfosetMap& map, const std::string& key, int action_count) {
    auto it = map.find(key);
    if (it == map.end()) {
        InfosetTable init;
        init.regret_sum.assign(static_cast<size_t>(action_count), 0.0);
        init.strategy_sum.assign(static_cast<size_t>(action_count), 0.0);
        auto [inserted_it, _] = map.emplace(key, std::move(init));
        return inserted_it->second;
    }
    if (static_cast<int>(it->second.regret_sum.size()) != action_count) {
        it->second.regret_sum.assign(static_cast<size_t>(action_count), 0.0);
        it->second.strategy_sum.assign(static_cast<size_t>(action_count), 0.0);
    }
    return it->second;
}

const InfosetTable* FindInfosetForRead(const InfosetMap& map, const std::string& key, int action_count) {
    const auto it = map.find(key);
    if (it == map.end()) {
        return nullptr;
    }
    if (static_cast<int>(it->second.regret_sum.size()) != action_count ||
        static_cast<int>(it->second.strategy_sum.size()) != action_count) {
        return nullptr;
    }
    return &it->second;
}

std::vector<double> BuildRegretForRead(const InfosetMap& base_infosets,
                                       const InfosetDeltaMap& overlay_deltas,
                                       const std::string& key,
                                       int action_count) {
    std::vector<double> regrets(static_cast<size_t>(action_count), 0.0);
    if (const InfosetTable* base = FindInfosetForRead(base_infosets, key, action_count)) {
        regrets = base->regret_sum;
    }
    const auto it = overlay_deltas.find(key);
    if (it != overlay_deltas.end() && static_cast<int>(it->second.regret_delta.size()) == action_count) {
        for (int a = 0; a < action_count; ++a) {
            regrets[static_cast<size_t>(a)] += it->second.regret_delta[static_cast<size_t>(a)];
        }
    }
    return regrets;
}

InfosetDelta& GetOrCreateDelta(InfosetDeltaMap& map, const std::string& key, int action_count) {
    auto it = map.find(key);
    if (it == map.end()) {
        InfosetDelta init;
        init.regret_delta.assign(static_cast<size_t>(action_count), 0.0);
        init.strategy_delta.assign(static_cast<size_t>(action_count), 0.0);
        auto [inserted_it, _] = map.emplace(key, std::move(init));
        return inserted_it->second;
    }
    if (static_cast<int>(it->second.regret_delta.size()) != action_count) {
        it->second.regret_delta.assign(static_cast<size_t>(action_count), 0.0);
        it->second.strategy_delta.assign(static_cast<size_t>(action_count), 0.0);
    }
    return it->second;
}

PlayerUtilities EvaluateTerminalUtilities(const NodeState& state,
                                          const V4Config& config,
                                          const std::array<int, kMaxPlayers>& bucket_by_position,
                                          TraversalStats& stats) {
    PlayerUtilities utilities{};
    for (int p = 0; p < kMaxPlayers; ++p) {
        if (state.folded[static_cast<size_t>(p)]) {
            utilities[static_cast<size_t>(p)] = -state.invested_bb[static_cast<size_t>(p)];
        }
    }
    double total_pot = 0.0;
    for (double v : state.invested_bb) {
        total_pot += v;
    }

    std::vector<int> alive_positions;
    alive_positions.reserve(kMaxPlayers);
    for (int p = 0; p < kMaxPlayers; ++p) {
        if (!state.folded[static_cast<size_t>(p)]) {
            alive_positions.push_back(p);
        }
    }
    if (alive_positions.empty()) {
        return utilities;
    }

    if (alive_positions.size() == 1) {
        const int winner = alive_positions.front();
        utilities[static_cast<size_t>(winner)] = total_pot - state.invested_bb[static_cast<size_t>(winner)];
        return utilities;
    }

    auto mark_fallback_topology = [&](int players_alive, bool hero_alive) {
        if (!hero_alive) {
            stats.fallback_other += 1;
            stats.fallback_other_hero_folded += 1;
            return;
        }
        if (players_alive == 4) {
            stats.fallback_4p += 1;
        } else if (players_alive == 3) {
            stats.fallback_3p += 1;
        } else if (players_alive == 2) {
            stats.fallback_other += 1;
            stats.fallback_other_hu += 1;
        } else {
            stats.fallback_other += 1;
            stats.fallback_other_unsupported_topology += 1;
        }
    };

    if (config.exact_multiway_terminal) {
        const int hero_idx = static_cast<int>(state.hero_position);
        const bool hero_alive = !state.folded[static_cast<size_t>(hero_idx)];
        if (alive_positions.size() == 3 || alive_positions.size() == 4) {
            const std::vector<int> participants = alive_positions;
            if (participants.size() <= 4) {
                stats.exact_multiway_terminal_hits += 1;
                if (participants.size() == 4) {
                    stats.exact_hits_4p += 1;
                } else {
                    stats.exact_hits_3p += 1;
                }

                auto exact_equity_for_focus = [&](int focus_pos) -> double {
                    int slot_bucket_1 = 0;
                    int slot_bucket_2 = 0;
                    int slot_bucket_3 = 0;
                    int mask = 0;
                    int slot = 0;
                    for (int p : participants) {
                        if (p == focus_pos) {
                            continue;
                        }
                        const int b = bucket_by_position[static_cast<size_t>(p)];
                        if (slot == 0) {
                            slot_bucket_1 = b;
                            mask |= 1;
                        } else if (slot == 1) {
                            slot_bucket_2 = b;
                            mask |= 2;
                        } else if (slot == 2) {
                            slot_bucket_3 = b;
                            mask |= 4;
                        }
                        ++slot;
                    }
                    return MultiwayEquityHero169(bucket_by_position[static_cast<size_t>(focus_pos)],
                                                 slot_bucket_1,
                                                 slot_bucket_2,
                                                 slot_bucket_3,
                                                 mask);
                };
                for (int p : participants) {
                    const double eq = exact_equity_for_focus(p);
                    utilities[static_cast<size_t>(p)] =
                        eq * total_pot - state.invested_bb[static_cast<size_t>(p)];
                }
                return utilities;
            }
        }
        stats.exact_multiway_terminal_fallback_hits += 1;
        mark_fallback_topology(static_cast<int>(alive_positions.size()), hero_alive);
    }

    std::array<double, kMaxPlayers> share{};
    double share_sum = 0.0;
    for (int p : alive_positions) {
        double pairwise_sum = 0.0;
        for (int q : alive_positions) {
            if (p == q) continue;
            pairwise_sum += PairwiseShowdownEquity(bucket_by_position[static_cast<size_t>(p)],
                                                   bucket_by_position[static_cast<size_t>(q)]);
        }
        share[static_cast<size_t>(p)] = std::max(0.0, pairwise_sum);
        share_sum += share[static_cast<size_t>(p)];
    }

    const double uniform = 1.0 / static_cast<double>(alive_positions.size());
    for (int p : alive_positions) {
        const double normalized_share = (share_sum > 0.0) ? (share[static_cast<size_t>(p)] / share_sum) : uniform;
        utilities[static_cast<size_t>(p)] = normalized_share * total_pot - state.invested_bb[static_cast<size_t>(p)];
    }
    (void) config;
    return utilities;
}

bool ReachedDecisionLayerLimit(const NodeState& state, const V4Config& config) {
    // decision_layer mode is configured by V4Config::decision_layer_on_raise_only.
    return state.decision_layer >= config.max_decision_layers;
}

bool ReachedBettingRoundLimit(const NodeState& state, const V4Config& config) {
    return state.betting_round > config.max_betting_rounds;
}

double TraverseValueNoUpdate(const NodeState& state,
                             const V4Config& config,
                             Position hero_position,
                             int hero_bucket,
                             const std::array<int, kMaxPlayers>& bucket_by_position,
                             const InfosetMap& infosets,
                             TraversalStats& stats) {
    (void) hero_bucket;
    stats.visited_nodes += 1;
    stats.max_decision_layer_seen = std::max(stats.max_decision_layer_seen, state.decision_layer);
    stats.max_betting_round_seen = std::max(stats.max_betting_round_seen, state.betting_round);
    if (state.terminal || ReachedDecisionLayerLimit(state, config) || ReachedBettingRoundLimit(state, config)) {
        const PlayerUtilities u = EvaluateTerminalUtilities(state, config, bucket_by_position, stats);
        return u[static_cast<size_t>(static_cast<int>(hero_position))];
    }
    if (state.actor_index >= static_cast<int>(state.acting_order.size())) {
        const PlayerUtilities u = EvaluateTerminalUtilities(state, config, bucket_by_position, stats);
        return u[static_cast<size_t>(static_cast<int>(hero_position))];
    }

    const Position actor = state.acting_order[static_cast<size_t>(state.actor_index)];
    const int actor_idx = static_cast<int>(actor);
    const int actor_bucket = bucket_by_position[static_cast<size_t>(actor_idx)];
    const std::vector<Action> legal = BuildLegalActions(state, config);
    if (legal.empty()) {
        const PlayerUtilities u = EvaluateTerminalUtilities(state, config, bucket_by_position, stats);
        return u[static_cast<size_t>(static_cast<int>(hero_position))];
    }

    const std::string key = BuildInfosetKey(state, actor, actor_bucket);
    std::vector<double> strategy(legal.size(), 1.0 / static_cast<double>(legal.size()));
    const auto it = infosets.find(key);
    if (it != infosets.end() && static_cast<int>(it->second.strategy_sum.size()) == static_cast<int>(legal.size())) {
        strategy = AverageFromSum(it->second.strategy_sum);
    }

    double node_hero_utility = 0.0;
    for (size_t a = 0; a < legal.size(); ++a) {
        const NodeState next = ApplyAction(state, legal[a], config);
        const double u = TraverseValueNoUpdate(next,
                                               config,
                                               hero_position,
                                               hero_bucket,
                                               bucket_by_position,
                                               infosets,
                                               stats);
        node_hero_utility += strategy[a] * u;
    }
    return node_hero_utility;
}

double OpponentReachProduct(const ReachProbabilities& reach, int actor_idx) {
    double prod = 1.0;
    for (int p = 0; p < kMaxPlayers; ++p) {
        if (p == actor_idx) continue;
        prod *= reach[static_cast<size_t>(p)];
    }
    return prod;
}

PlayerUtilities TraverseAndUpdate(const NodeState& state,
                                  const V4Config& config,
                                  const std::array<int, kMaxPlayers>& bucket_by_position,
                                  const InfosetMap& infosets,
                                  const InfosetDeltaMap& merged_infoset_deltas,
                                  InfosetDeltaMap& infoset_deltas,
                                  std::array<PositionMixSummary, kMaxPlayers>& position_mix,
                                  const ReachProbabilities& reach,
                                  TraversalStats& stats) {
    stats.visited_nodes += 1;
    stats.max_decision_layer_seen = std::max(stats.max_decision_layer_seen, state.decision_layer);
    stats.max_betting_round_seen = std::max(stats.max_betting_round_seen, state.betting_round);
    if (state.terminal || ReachedDecisionLayerLimit(state, config) || ReachedBettingRoundLimit(state, config)) {
        return EvaluateTerminalUtilities(state, config, bucket_by_position, stats);
    }
    if (state.actor_index >= static_cast<int>(state.acting_order.size())) {
        return EvaluateTerminalUtilities(state, config, bucket_by_position, stats);
    }

    const Position actor = state.acting_order[static_cast<size_t>(state.actor_index)];
    const int actor_idx = static_cast<int>(actor);
    const int actor_bucket = bucket_by_position[static_cast<size_t>(actor_idx)];
    const std::vector<Action> legal = BuildLegalActions(state, config);
    if (legal.empty()) {
        return EvaluateTerminalUtilities(state, config, bucket_by_position, stats);
    }

    const std::string key = BuildInfosetKey(state, actor, actor_bucket);
    const std::vector<double> strategy =
        RegretMatching(BuildRegretForRead(infosets, merged_infoset_deltas, key, static_cast<int>(legal.size())));

    std::vector<PlayerUtilities> util_by_action(legal.size(), PlayerUtilities{});
    for (size_t a = 0; a < legal.size(); ++a) {
        const NodeState next = ApplyAction(state, legal[a], config);
        ReachProbabilities next_reach = reach;
        next_reach[static_cast<size_t>(actor_idx)] *= strategy[a];
        util_by_action[a] = TraverseAndUpdate(next,
                                              config,
                                              bucket_by_position,
                                              infosets,
                                              merged_infoset_deltas,
                                              infoset_deltas,
                                              position_mix,
                                              next_reach,
                                              stats);
    }

    PlayerUtilities node_utility{};
    double node_actor_utility = 0.0;
    for (size_t a = 0; a < legal.size(); ++a) {
        node_actor_utility += strategy[a] * util_by_action[a][static_cast<size_t>(actor_idx)];
        for (int p = 0; p < kMaxPlayers; ++p) {
            node_utility[static_cast<size_t>(p)] += strategy[a] * util_by_action[a][static_cast<size_t>(p)];
        }
    }

    const double opp_reach = OpponentReachProduct(reach, actor_idx);
    const double self_reach = reach[static_cast<size_t>(actor_idx)];
    InfosetDelta& delta = GetOrCreateDelta(infoset_deltas, key, static_cast<int>(legal.size()));
    for (size_t a = 0; a < legal.size(); ++a) {
        const double action_actor_utility = util_by_action[a][static_cast<size_t>(actor_idx)];
        delta.regret_delta[a] += opp_reach * (action_actor_utility - node_actor_utility);
        delta.strategy_delta[a] += self_reach * strategy[a];
    }

    PositionMixSummary& mix = position_mix[static_cast<size_t>(actor_idx)];
    mix.fold_sum += strategy.empty() ? 0.0 : strategy[0];
    mix.call_sum += (strategy.size() >= 2) ? strategy[1] : 0.0;
    double raise_prob = 0.0;
    for (size_t a = 2; a < strategy.size(); ++a) {
        raise_prob += strategy[a];
    }
    mix.raise_sum += raise_prob;
    mix.sample_count += 1.0;

    return node_utility;
}

PreflopSolveConfig ToSolveConfig(const V4Config& v3_config) {
    V4Config normalized = v3_config;
    NormalizeConfig(normalized);

    PreflopSolveConfig solve_config;
    solve_config.iterations = normalized.iterations;
    // V4 layer depth maps to preflop re-raise depth for now.
    solve_config.max_reraise_depth = std::max(1, normalized.max_decision_layers - 1);
    solve_config.v2_multiway_samples_train = normalized.multiway_samples_train;
    solve_config.v2_multiway_samples_eval = normalized.multiway_samples_eval;
    solve_config.open_sizes = normalized.open_sizes;
    solve_config.three_bet_sizes = normalized.three_bet_sizes;
    solve_config.four_bet_sizes = normalized.four_bet_sizes;
    return solve_config;
}

}  // namespace

std::vector<RfiBucketResult> SolvePreflopV4(const V4Config& config) {
    const auto solve_start = std::chrono::steady_clock::now();
    V4Config normalized = config;
    NormalizeConfig(normalized);
    const PreflopSolveConfig solve_config = ToSolveConfig(normalized);
    (void) solve_config;
    std::cout << "V4 start\n";
    std::cout << "  hero_position=" << normalized.hero_position << "\n";
    std::cout << "  parallel_threads=" << normalized.parallel_threads << "\n";
    std::cout << "  train_sync_batch_loops=" << normalized.train_sync_batch_loops << "\n";
    std::cout << "  iterations=" << normalized.iterations << "\n";
    std::cout << "  traversal_multiplier=" << normalized.traversal_multiplier << "\n";
    std::cout << "  eval_rollouts_per_bucket=" << normalized.eval_rollouts_per_bucket << "\n";
    std::cout << std::flush;

    std::cout << "phase=build_preflop_matrix\n" << std::flush;
    EnsurePreflopEquityMatrix(GTO_PREFLOP_EQUITY_SAMPLES_PER_PAIR, 20260422u);
    ResetMultiwayEquityCacheStats();
    SetMultiwayEquitySamples(normalized.multiway_samples_train);

    const std::vector<BucketLabel> labels = BuildBucketLabels();
    const std::vector<std::vector<Combo>> bucket_combos = BuildBucketCombos();
    std::unordered_map<std::string, int> bucket_by_label;
    bucket_by_label.reserve(labels.size());
    for (int i = 0; i < static_cast<int>(labels.size()); ++i) {
        bucket_by_label.emplace(labels[static_cast<size_t>(i)].label, i);
    }
    std::vector<int> hero_bucket_indices;
    if (!normalized.hero_test_hand_label.empty()) {
        const auto it = bucket_by_label.find(normalized.hero_test_hand_label);
        if (it == bucket_by_label.end()) {
            throw std::invalid_argument("Invalid hero_test_hand_label: " + normalized.hero_test_hand_label);
        }
        hero_bucket_indices.push_back(it->second);
    } else {
        hero_bucket_indices.reserve(kBucketCount);
        for (int b = 0; b < kBucketCount; ++b) {
            hero_bucket_indices.push_back(b);
        }
    }
    const Position hero_position = ParsePosition(normalized.hero_position);
    const int hero_idx = static_cast<int>(hero_position);
    const double open_size = normalized.open_sizes.empty() ? 2.5 : normalized.open_sizes.front();

    std::vector<std::array<double, kRootActionCount>> root_regret(static_cast<size_t>(kBucketCount), {0.0, 0.0});
    std::vector<std::array<double, kRootActionCount>> root_sum(static_cast<size_t>(kBucketCount), {0.0, 0.0});
    InfosetMap infosets;
    std::array<PositionMixSummary, kMaxPlayers> position_mix{};
    g_last_diagnostics.visited_nodes_train = 0;
    g_last_diagnostics.visited_nodes_eval = 0;
    g_last_diagnostics.max_decision_layer_seen = 0;
    g_last_diagnostics.max_betting_round_seen = 0;
    g_last_diagnostics.exact_multiway_terminal_hits = 0;
    g_last_diagnostics.exact_multiway_terminal_fallback_hits = 0;
    g_last_diagnostics.exact_hits_4p = 0;
    g_last_diagnostics.exact_hits_3p = 0;
    g_last_diagnostics.fallback_4p = 0;
    g_last_diagnostics.fallback_3p = 0;
    g_last_diagnostics.fallback_other = 0;
    g_last_diagnostics.fallback_other_hu = 0;
    g_last_diagnostics.fallback_other_hero_folded = 0;
    g_last_diagnostics.fallback_other_unsupported_topology = 0;
    g_last_diagnostics.multiway_cache_hits = 0;
    g_last_diagnostics.multiway_cache_misses = 0;

    const int outer_loops = std::max(1, normalized.iterations) * normalized.traversal_multiplier;
    const int train_threads = std::max(1, normalized.parallel_threads);
    const int combo_sync_chunk = std::max(1, normalized.train_sync_batch_loops);
    std::cout << "outer_loops=" << outer_loops << "\n";
    std::cout << "hero_bucket_indices=" << hero_bucket_indices.size() << "\n";
    std::cout << "train_threads=" << train_threads << "\n";
    std::cout << "combo_sync_chunk=" << combo_sync_chunk << "\n";
    std::cout << "phase=train_begin\n" << std::flush;
    for (int it = 0; it < outer_loops; ++it) {
        struct TrainThreadResult {
            std::vector<std::array<double, kRootActionCount>> root_regret_delta{
                static_cast<size_t>(kBucketCount), {0.0, 0.0}};
            std::vector<std::array<double, kRootActionCount>> root_sum_delta{
                static_cast<size_t>(kBucketCount), {0.0, 0.0}};
            InfosetDeltaMap infoset_deltas;
            std::array<PositionMixSummary, kMaxPlayers> position_mix{};
            TraversalStats stats{};
        };
        TrainThreadResult round_total;

        for (const int hero_bucket : hero_bucket_indices) {
            const auto& hero_bucket_combos = bucket_combos[static_cast<size_t>(hero_bucket)];
            for (int chunk_start = 0; chunk_start < static_cast<int>(hero_bucket_combos.size()); chunk_start += combo_sync_chunk) {
                const int chunk_end =
                    std::min(static_cast<int>(hero_bucket_combos.size()), chunk_start + combo_sync_chunk);
                std::vector<TrainThreadResult> thread_results(static_cast<size_t>(train_threads));
                std::vector<std::thread> train_workers;
                train_workers.reserve(static_cast<size_t>(train_threads));

                for (int t = 0; t < train_threads; ++t) {
                    train_workers.emplace_back([&, t]() {
                        std::mt19937 rng(20260430u + static_cast<uint32_t>(it * 131 + hero_bucket * 17 + t * 9973 + chunk_start));
                        TrainThreadResult& local = thread_results[static_cast<size_t>(t)];
                        for (int cidx = chunk_start + t; cidx < chunk_end; cidx += train_threads) {
                            const Combo& hero_combo = hero_bucket_combos[static_cast<size_t>(cidx)];
                            std::array<int, kMaxPlayers> buckets_by_pos{};
                            std::array<uint8_t, 52> deck{};
                            int deck_n = 0;
                            for (uint8_t c = 0; c < 52; ++c) {
                                if (c != hero_combo.c1 && c != hero_combo.c2) {
                                    deck[static_cast<size_t>(deck_n++)] = c;
                                }
                            }
                            for (int i = deck_n - 1; i > 0; --i) {
                                std::uniform_int_distribution<int> pick(0, i);
                                const int j = pick(rng);
                                std::swap(deck[static_cast<size_t>(i)], deck[static_cast<size_t>(j)]);
                            }
                            int cursor = 0;
                            for (int p = 0; p < kMaxPlayers; ++p) {
                                if (p == hero_idx) {
                                    buckets_by_pos[static_cast<size_t>(p)] = hero_bucket;
                                    continue;
                                }
                                const uint8_t c1 = deck[static_cast<size_t>(cursor++)];
                                const uint8_t c2 = deck[static_cast<size_t>(cursor++)];
                                buckets_by_pos[static_cast<size_t>(p)] = BucketFromCombo(c1, c2);
                            }

                            const std::vector<double> root_strategy =
                                RegretMatching(std::vector<double>{
                                    root_regret[static_cast<size_t>(hero_bucket)][0] +
                                        round_total.root_regret_delta[static_cast<size_t>(hero_bucket)][0],
                                    root_regret[static_cast<size_t>(hero_bucket)][1] +
                                        round_total.root_regret_delta[static_cast<size_t>(hero_bucket)][1]});
                            local.root_sum_delta[static_cast<size_t>(hero_bucket)][0] += root_strategy[0];
                            local.root_sum_delta[static_cast<size_t>(hero_bucket)][1] += root_strategy[1];

                            NodeState root_state = BuildInitialState(normalized);
                            const double u_fold = -root_state.invested_bb[static_cast<size_t>(hero_idx)];
                            NodeState open_state = BuildInitialState(normalized);
                            open_state.opened = true;
                            open_state.raise_depth = 1;
                            open_state.decision_layer = 0;
                            open_state.betting_round = 1;
                            open_state.pending_action[static_cast<size_t>(hero_idx)] = false;
                            open_state.invested_bb[static_cast<size_t>(hero_idx)] = open_size;
                            ReachProbabilities root_reach{};
                            root_reach.fill(1.0);
                            const PlayerUtilities u_open_by_player = TraverseAndUpdate(open_state,
                                                                                       normalized,
                                                                                       buckets_by_pos,
                                                                                       infosets,
                                                                                       round_total.infoset_deltas,
                                                                                       local.infoset_deltas,
                                                                                       local.position_mix,
                                                                                       root_reach,
                                                                                       local.stats);
                            const double u_open = u_open_by_player[static_cast<size_t>(hero_idx)];
                            const double node_u = root_strategy[0] * u_fold + root_strategy[1] * u_open;
                            local.root_regret_delta[static_cast<size_t>(hero_bucket)][0] += u_fold - node_u;
                            local.root_regret_delta[static_cast<size_t>(hero_bucket)][1] += u_open - node_u;
                        }
                    });
                }
                for (auto& w : train_workers) {
                    w.join();
                }

                for (const TrainThreadResult& local : thread_results) {
                    for (int b = 0; b < kBucketCount; ++b) {
                        round_total.root_regret_delta[static_cast<size_t>(b)][0] +=
                            local.root_regret_delta[static_cast<size_t>(b)][0];
                        round_total.root_regret_delta[static_cast<size_t>(b)][1] +=
                            local.root_regret_delta[static_cast<size_t>(b)][1];
                        round_total.root_sum_delta[static_cast<size_t>(b)][0] += local.root_sum_delta[static_cast<size_t>(b)][0];
                        round_total.root_sum_delta[static_cast<size_t>(b)][1] += local.root_sum_delta[static_cast<size_t>(b)][1];
                    }
                    for (const auto& [key, delta] : local.infoset_deltas) {
                        InfosetDelta& merged =
                            GetOrCreateDelta(round_total.infoset_deltas, key, static_cast<int>(delta.regret_delta.size()));
                        for (size_t a = 0; a < delta.regret_delta.size(); ++a) {
                            merged.regret_delta[a] += delta.regret_delta[a];
                            merged.strategy_delta[a] += delta.strategy_delta[a];
                        }
                    }
                    for (int p = 0; p < kMaxPlayers; ++p) {
                        round_total.position_mix[static_cast<size_t>(p)].fold_sum +=
                            local.position_mix[static_cast<size_t>(p)].fold_sum;
                        round_total.position_mix[static_cast<size_t>(p)].call_sum +=
                            local.position_mix[static_cast<size_t>(p)].call_sum;
                        round_total.position_mix[static_cast<size_t>(p)].raise_sum +=
                            local.position_mix[static_cast<size_t>(p)].raise_sum;
                        round_total.position_mix[static_cast<size_t>(p)].sample_count +=
                            local.position_mix[static_cast<size_t>(p)].sample_count;
                    }
                    round_total.stats.visited_nodes += local.stats.visited_nodes;
                    round_total.stats.max_decision_layer_seen =
                        std::max(round_total.stats.max_decision_layer_seen, local.stats.max_decision_layer_seen);
                    round_total.stats.max_betting_round_seen =
                        std::max(round_total.stats.max_betting_round_seen, local.stats.max_betting_round_seen);
                    round_total.stats.exact_multiway_terminal_hits += local.stats.exact_multiway_terminal_hits;
                    round_total.stats.exact_multiway_terminal_fallback_hits +=
                        local.stats.exact_multiway_terminal_fallback_hits;
                    round_total.stats.exact_hits_4p += local.stats.exact_hits_4p;
                    round_total.stats.exact_hits_3p += local.stats.exact_hits_3p;
                    round_total.stats.fallback_4p += local.stats.fallback_4p;
                    round_total.stats.fallback_3p += local.stats.fallback_3p;
                    round_total.stats.fallback_other += local.stats.fallback_other;
                    round_total.stats.fallback_other_hu += local.stats.fallback_other_hu;
                    round_total.stats.fallback_other_hero_folded += local.stats.fallback_other_hero_folded;
                    round_total.stats.fallback_other_unsupported_topology +=
                        local.stats.fallback_other_unsupported_topology;
                }
            }
        }

        for (int b = 0; b < kBucketCount; ++b) {
            root_regret[static_cast<size_t>(b)][0] += round_total.root_regret_delta[static_cast<size_t>(b)][0];
            root_regret[static_cast<size_t>(b)][1] += round_total.root_regret_delta[static_cast<size_t>(b)][1];
            root_sum[static_cast<size_t>(b)][0] += round_total.root_sum_delta[static_cast<size_t>(b)][0];
            root_sum[static_cast<size_t>(b)][1] += round_total.root_sum_delta[static_cast<size_t>(b)][1];
        }
        for (const auto& [key, delta] : round_total.infoset_deltas) {
            InfosetTable& table = GetOrCreateInfoset(infosets, key, static_cast<int>(delta.regret_delta.size()));
            for (size_t a = 0; a < delta.regret_delta.size(); ++a) {
                table.regret_sum[a] += delta.regret_delta[a];
                table.strategy_sum[a] += delta.strategy_delta[a];
            }
        }
        for (int p = 0; p < kMaxPlayers; ++p) {
            position_mix[static_cast<size_t>(p)].fold_sum += round_total.position_mix[static_cast<size_t>(p)].fold_sum;
            position_mix[static_cast<size_t>(p)].call_sum += round_total.position_mix[static_cast<size_t>(p)].call_sum;
            position_mix[static_cast<size_t>(p)].raise_sum += round_total.position_mix[static_cast<size_t>(p)].raise_sum;
            position_mix[static_cast<size_t>(p)].sample_count += round_total.position_mix[static_cast<size_t>(p)].sample_count;
        }
        g_last_diagnostics.visited_nodes_train += round_total.stats.visited_nodes;
        g_last_diagnostics.max_decision_layer_seen =
            std::max(g_last_diagnostics.max_decision_layer_seen, round_total.stats.max_decision_layer_seen);
        g_last_diagnostics.max_betting_round_seen =
            std::max(g_last_diagnostics.max_betting_round_seen, round_total.stats.max_betting_round_seen);
        g_last_diagnostics.exact_multiway_terminal_hits += round_total.stats.exact_multiway_terminal_hits;
        g_last_diagnostics.exact_multiway_terminal_fallback_hits +=
            round_total.stats.exact_multiway_terminal_fallback_hits;
        g_last_diagnostics.exact_hits_4p += round_total.stats.exact_hits_4p;
        g_last_diagnostics.exact_hits_3p += round_total.stats.exact_hits_3p;
        g_last_diagnostics.fallback_4p += round_total.stats.fallback_4p;
        g_last_diagnostics.fallback_3p += round_total.stats.fallback_3p;
        g_last_diagnostics.fallback_other += round_total.stats.fallback_other;
        g_last_diagnostics.fallback_other_hu += round_total.stats.fallback_other_hu;
        g_last_diagnostics.fallback_other_hero_folded += round_total.stats.fallback_other_hero_folded;
        g_last_diagnostics.fallback_other_unsupported_topology +=
            round_total.stats.fallback_other_unsupported_topology;

        if ((it + 1) == 1 || (it + 1) == outer_loops || ((it + 1) % 8) == 0) {
            const auto now = std::chrono::steady_clock::now();
            const auto train_elapsed_ms =
                std::chrono::duration_cast<std::chrono::milliseconds>(now - solve_start).count();
            std::cout << "train_progress it=" << (it + 1)
                      << "/" << outer_loops
                      << " elapsed_ms=" << train_elapsed_ms << "\n"
                      << std::flush;
        }
    }
    g_last_diagnostics.infoset_count = static_cast<int>(infosets.size());
    g_last_diagnostics.position_mix = position_mix;
    const auto train_end = std::chrono::steady_clock::now();

    std::vector<RfiBucketResult> out(static_cast<size_t>(kBucketCount));
    SetMultiwayEquitySamples(normalized.multiway_samples_eval);
    const int eval_threads = std::max(1, normalized.parallel_threads);
    std::cout << "phase=eval_begin threads=" << eval_threads << "\n" << std::flush;
    std::vector<std::thread> workers;
    workers.reserve(static_cast<size_t>(eval_threads));
    std::mutex stats_mu;
    for (int t = 0; t < eval_threads; ++t) {
        workers.emplace_back([&, t]() {
            std::mt19937 eval_rng(20260501u + static_cast<uint32_t>(t * 9973));
            std::uniform_int_distribution<int> eval_bucket_dist(0, kBucketCount - 1);
            TraversalStats stats{};
            for (int b = t; b < kBucketCount; b += eval_threads) {
                const double sum_fold = root_sum[static_cast<size_t>(b)][0];
                const double sum_open = root_sum[static_cast<size_t>(b)][1];
                const double z = sum_fold + sum_open;
                const double p_open = (z > 0.0) ? (sum_open / z) : 0.5;

                double ev_open = 0.0;
                for (int n = 0; n < normalized.eval_rollouts_per_bucket; ++n) {
                    std::array<int, kMaxPlayers> buckets_by_pos{};
                    for (int p = 0; p < kMaxPlayers; ++p) {
                        buckets_by_pos[static_cast<size_t>(p)] = eval_bucket_dist(eval_rng);
                    }
                    buckets_by_pos[static_cast<size_t>(hero_idx)] = b;
                    NodeState open_state = BuildInitialState(normalized);
                    open_state.opened = true;
                    open_state.raise_depth = 1;
                    open_state.decision_layer = 0;
                    open_state.betting_round = 1;
                    open_state.pending_action[static_cast<size_t>(hero_idx)] = false;
                    open_state.invested_bb[static_cast<size_t>(hero_idx)] = open_size;
                    ev_open += TraverseValueNoUpdate(open_state,
                                                     normalized,
                                                     hero_position,
                                                     b,
                                                     buckets_by_pos,
                                                     infosets,
                                                     stats);
                }
                ev_open /= static_cast<double>(normalized.eval_rollouts_per_bucket);
                const double ev = p_open * ev_open;
                out[static_cast<size_t>(b)] = {labels[static_cast<size_t>(b)].label, p_open, ev};
            }
            std::lock_guard<std::mutex> lock(stats_mu);
            g_last_diagnostics.visited_nodes_eval += stats.visited_nodes;
            g_last_diagnostics.max_decision_layer_seen =
                std::max(g_last_diagnostics.max_decision_layer_seen, stats.max_decision_layer_seen);
            g_last_diagnostics.max_betting_round_seen =
                std::max(g_last_diagnostics.max_betting_round_seen, stats.max_betting_round_seen);
            g_last_diagnostics.exact_multiway_terminal_hits += stats.exact_multiway_terminal_hits;
            g_last_diagnostics.exact_multiway_terminal_fallback_hits += stats.exact_multiway_terminal_fallback_hits;
            g_last_diagnostics.exact_hits_4p += stats.exact_hits_4p;
            g_last_diagnostics.exact_hits_3p += stats.exact_hits_3p;
            g_last_diagnostics.fallback_4p += stats.fallback_4p;
            g_last_diagnostics.fallback_3p += stats.fallback_3p;
            g_last_diagnostics.fallback_other += stats.fallback_other;
            g_last_diagnostics.fallback_other_hu += stats.fallback_other_hu;
            g_last_diagnostics.fallback_other_hero_folded += stats.fallback_other_hero_folded;
            g_last_diagnostics.fallback_other_unsupported_topology += stats.fallback_other_unsupported_topology;
        });
    }
    for (auto& w : workers) {
        w.join();
    }
    const auto eval_end = std::chrono::steady_clock::now();
    g_last_diagnostics.multiway_cache_hits = GetMultiwayEquityCacheHits();
    g_last_diagnostics.multiway_cache_misses = GetMultiwayEquityCacheMisses();
    const auto train_ms =
        std::chrono::duration_cast<std::chrono::milliseconds>(train_end - solve_start).count();
    const auto eval_ms =
        std::chrono::duration_cast<std::chrono::milliseconds>(eval_end - train_end).count();
    std::cout << "V4 timing\n";
    std::cout << "  train_ms=" << train_ms << "\n";
    std::cout << "  eval_ms=" << eval_ms << "\n";
    std::cout << "  total_ms=" << (train_ms + eval_ms) << "\n";
    return out;
}

void RunPreflopV4(const V4Config& config,
                  const std::string& html_path,
                  const std::string& csv_path,
                  bool write_csv) {
    V4Config normalized = config;
    NormalizeConfig(normalized);
    const PreflopSolveConfig solve_config = ToSolveConfig(normalized);
    const ExecutionPlan plan = BuildExecutionPlan(normalized);

    const std::vector<RfiBucketResult> solved = SolvePreflopV4(normalized);
    const std::string html = BuildPreflopRfiHeatmapHtml(solve_config, normalized.hero_position, solved);

    std::ofstream html_out(html_path, std::ios::trunc);
    if (!html_out.is_open()) {
        throw std::runtime_error("Failed to open html output: " + html_path);
    }
    html_out << html;
    html_out.close();

    if (write_csv) {
        std::ofstream csv(csv_path, std::ios::trunc);
        if (!csv.is_open()) {
            throw std::runtime_error("Failed to open csv output: " + csv_path);
        }
        csv << BuildPreflopCsvHeader() << "\n";
        csv << BuildPreflopCsvBootstrapRow(solve_config) << "\n";
        const std::vector<std::string> rows = GenerateRfiCsvRows(solve_config, normalized.hero_position, solved);
        for (const auto& row : rows) {
            csv << row << "\n";
        }
    }

    std::cout << "V4 config\n";
    std::cout << "  hero_position=" << normalized.hero_position << "\n";
    std::cout << "  hero_test_hand_label="
              << (normalized.hero_test_hand_label.empty() ? "ALL" : normalized.hero_test_hand_label) << "\n";
    std::cout << "  iterations=" << normalized.iterations << "\n";
    std::cout << "  max_decision_layers=" << normalized.max_decision_layers << "\n";
    std::cout << "  decision_layer_mode="
              << (normalized.decision_layer_on_raise_only ? "raise_only" : "per_action") << "\n";
    std::cout << "  max_betting_rounds=" << normalized.max_betting_rounds << "\n";
    std::cout << "  multiway_samples_train=" << normalized.multiway_samples_train << "\n";
    std::cout << "  multiway_samples_eval=" << normalized.multiway_samples_eval << "\n";
    std::cout << "  traversal_multiplier=" << normalized.traversal_multiplier << "\n";
    std::cout << "  eval_rollouts_per_bucket=" << normalized.eval_rollouts_per_bucket << "\n";
    std::cout << "  parallel_threads=" << normalized.parallel_threads << "\n";
    std::cout << "  train_sync_batch_loops=" << normalized.train_sync_batch_loops << "\n";
    std::cout << "  exact_multiway_terminal=" << (normalized.exact_multiway_terminal ? "true" : "false") << "\n";
    std::cout << "  open_sizes=" << normalized.open_sizes.size() << ", three_bet_sizes=" << normalized.three_bet_sizes.size()
              << ", four_bet_sizes=" << normalized.four_bet_sizes.size() << "\n";
    std::cout << "V4 plan\n";
    std::cout << "  expanded_nodes=" << plan.expanded_nodes << "\n";
    std::cout << "  terminal_nodes=" << plan.terminal_nodes << "\n";
    std::cout << "  max_depth_reached=" << plan.max_depth_reached << "\n";
    std::cout << "  visited_nodes_train=" << g_last_diagnostics.visited_nodes_train << "\n";
    std::cout << "  visited_nodes_eval=" << g_last_diagnostics.visited_nodes_eval << "\n";
    std::cout << "  visited_nodes_total="
              << (g_last_diagnostics.visited_nodes_train + g_last_diagnostics.visited_nodes_eval) << "\n";
    std::cout << "  max_decision_layer_seen=" << g_last_diagnostics.max_decision_layer_seen << "\n";
    std::cout << "  max_betting_round_seen=" << g_last_diagnostics.max_betting_round_seen << "\n";
    std::cout << "  exact_multiway_terminal_hits=" << g_last_diagnostics.exact_multiway_terminal_hits << "\n";
    std::cout << "  exact_multiway_terminal_fallback_hits="
              << g_last_diagnostics.exact_multiway_terminal_fallback_hits << "\n";
    std::cout << "  exact_topology_hits_4p=" << g_last_diagnostics.exact_hits_4p << "\n";
    std::cout << "  exact_topology_hits_3p=" << g_last_diagnostics.exact_hits_3p << "\n";
    std::cout << "  fallback_topology_4p=" << g_last_diagnostics.fallback_4p << "\n";
    std::cout << "  fallback_topology_3p=" << g_last_diagnostics.fallback_3p << "\n";
    std::cout << "  fallback_topology_other=" << g_last_diagnostics.fallback_other << "\n";
    std::cout << "  fallback_other_hu=" << g_last_diagnostics.fallback_other_hu << "\n";
    std::cout << "  fallback_other_hero_folded=" << g_last_diagnostics.fallback_other_hero_folded << "\n";
    std::cout << "  fallback_other_unsupported_topology="
              << g_last_diagnostics.fallback_other_unsupported_topology << "\n";
    std::cout << "  multiway_cache_hits=" << g_last_diagnostics.multiway_cache_hits << "\n";
    std::cout << "  multiway_cache_misses=" << g_last_diagnostics.multiway_cache_misses << "\n";
    std::cout << "  infosets_trained=" << g_last_diagnostics.infoset_count << "\n";
    std::cout << "  traversal_multiplier=" << normalized.traversal_multiplier << "\n";
    std::cout << "V4 position_mix\n";
    for (int p = 0; p < kMaxPlayers; ++p) {
        const Position pos = static_cast<Position>(p);
        const PositionMixSummary& mix = g_last_diagnostics.position_mix[static_cast<size_t>(p)];
        const double z = std::max(1.0, mix.sample_count);
        std::cout << "  " << ToString(pos)
                  << " fold=" << (100.0 * mix.fold_sum / z)
                  << "% call=" << (100.0 * mix.call_sum / z)
                  << "% raise=" << (100.0 * mix.raise_sum / z) << "%\n";
    }

    double overall_rfi = 0.0;
    std::unordered_map<std::string, double> p_by_label;
    p_by_label.reserve(solved.size());
    for (const auto& r : solved) {
        overall_rfi += r.raise_probability;
        p_by_label[r.label] = r.raise_probability;
    }
    if (!solved.empty()) {
        overall_rfi /= static_cast<double>(solved.size());
    }
    auto get_p = [&](const std::string& label) {
        const auto it = p_by_label.find(label);
        return (it == p_by_label.end()) ? -1.0 : it->second;
    };
    std::cout << "V4 summary\n";
    std::cout << "  overall_rfi=" << (overall_rfi * 100.0) << "%\n";
    std::cout << "  key_hands"
              << " A2s=" << (100.0 * get_p("A2s")) << "%"
              << " A2o=" << (100.0 * get_p("A2o")) << "%"
              << " KTs=" << (100.0 * get_p("KTs")) << "%"
              << " KTo=" << (100.0 * get_p("KTo")) << "%"
              << " 87s(78s)=" << (100.0 * get_p("87s")) << "%"
              << " 33=" << (100.0 * get_p("33")) << "%\n";
    if (!normalized.hero_test_hand_label.empty()) {
        std::cout << "  hero_test_open="
                  << (100.0 * get_p(normalized.hero_test_hand_label)) << "%\n";
    }
}

}  // namespace gto::v4

