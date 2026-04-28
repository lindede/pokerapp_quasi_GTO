#pragma once

#include "constants.h"

#include <string>
#include <vector>

namespace gto::v4 {

struct V4Config {
    std::string hero_position = constants::kDefaultHeroPosition;
    std::string hero_test_hand_label;  // Optional 169 label (e.g. "A2s", "KTo", "33")
    int iterations = constants::kDefaultIterations;
    int max_decision_layers = constants::kDefaultMaxDecisionLayers;
    bool decision_layer_on_raise_only = constants::kDefaultDecisionLayerOnRaiseOnly;
    int max_betting_rounds = constants::kDefaultMaxBettingRounds;
    int multiway_samples_train = constants::kDefaultMultiwaySamplesTrain;
    int multiway_samples_eval = constants::kDefaultMultiwaySamplesEval;
    int traversal_multiplier = constants::kDefaultTraversalMultiplier;
    int eval_rollouts_per_bucket = constants::kDefaultEvalRolloutsPerBucket;
    int parallel_threads = constants::kDefaultParallelThreads;
    int train_sync_batch_loops = constants::kDefaultTrainSyncBatchLoops;
    std::vector<double> open_sizes = {2.5, 3.5};
    std::vector<double> three_bet_sizes = {8.5, 11.0};
    std::vector<double> four_bet_sizes = {22.0, 28.0};
    bool allow_overcall = true;
    bool allow_squeeze = true;
    bool exact_multiway_terminal = true;
};

bool IsValidHeroPosition(const std::string& hero_position);
void NormalizeConfig(V4Config& config);

}  // namespace gto::v4

