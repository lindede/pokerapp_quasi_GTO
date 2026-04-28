#include "../../include/gto/v4/config.h"

#include <algorithm>
#include <array>
#include <cctype>

namespace gto::v4 {

namespace {

std::string ToUpperAscii(std::string value) {
    for (char& ch : value) {
        ch = static_cast<char>(std::toupper(static_cast<unsigned char>(ch)));
    }
    return value;
}

std::string NormalizeHandLabel(std::string value) {
    if (value.empty()) {
        return value;
    }
    value = ToUpperAscii(value);
    if (value.size() == 3) {
        if (value[2] == 'S' || value[2] == 'O') {
            value[2] = static_cast<char>(std::tolower(static_cast<unsigned char>(value[2])));
        }
    }
    return value;
}

}  // namespace

bool IsValidHeroPosition(const std::string& hero_position) {
    static constexpr std::array<const char*, 6> kAllowed = {"UTG", "HJ", "CO", "BTN", "SB", "BB"};
    const std::string normalized = ToUpperAscii(hero_position);
    for (const char* value : kAllowed) {
        if (normalized == value) {
            return true;
        }
    }
    return false;
}

void NormalizeConfig(V4Config& config) {
    config.hero_position = ToUpperAscii(config.hero_position);
    config.hero_test_hand_label = NormalizeHandLabel(config.hero_test_hand_label);
    if (!IsValidHeroPosition(config.hero_position)) {
        config.hero_position = constants::kDefaultHeroPosition;
    }

    config.iterations = std::max(1, config.iterations);
    config.max_decision_layers =
        std::clamp(config.max_decision_layers, constants::kMinDecisionLayers, constants::kMaxDecisionLayers);
    config.max_betting_rounds =
        std::clamp(config.max_betting_rounds, constants::kMinBettingRounds, constants::kMaxBettingRounds);
    config.multiway_samples_train = std::max(constants::kMinMultiwaySamples, config.multiway_samples_train);
    config.multiway_samples_eval = std::max(constants::kMinMultiwaySamples, config.multiway_samples_eval);
    config.traversal_multiplier = std::clamp(config.traversal_multiplier,
                                             constants::kMinTraversalMultiplier,
                                             constants::kMaxTraversalMultiplier);
    config.eval_rollouts_per_bucket = std::clamp(config.eval_rollouts_per_bucket,
                                                 constants::kMinEvalRolloutsPerBucket,
                                                 constants::kMaxEvalRolloutsPerBucket);
    config.parallel_threads = std::clamp(config.parallel_threads,
                                         constants::kMinParallelThreads,
                                         constants::kMaxParallelThreads);
    config.train_sync_batch_loops = std::clamp(config.train_sync_batch_loops,
                                               constants::kMinTrainSyncBatchLoops,
                                               constants::kMaxTrainSyncBatchLoops);
    if (config.open_sizes.empty()) {
        config.open_sizes = {2.5};
    }
    if (config.three_bet_sizes.empty()) {
        config.three_bet_sizes = {9.0};
    }
    if (config.four_bet_sizes.empty()) {
        config.four_bet_sizes = {22.0};
    }
}

}  // namespace gto::v4

