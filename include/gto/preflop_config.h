#pragma once

#include <string>
#include <vector>

namespace gto {

#ifndef GTO_PREFLOP_TARGET_SECONDS
#define GTO_PREFLOP_TARGET_SECONDS 60
#endif

#ifndef GTO_PREFLOP_DEFAULT_THREADS
#define GTO_PREFLOP_DEFAULT_THREADS 8
#endif

#ifndef GTO_PREFLOP_OPS_PER_SEC_PER_THREAD
#define GTO_PREFLOP_OPS_PER_SEC_PER_THREAD 2500000.0
#endif

struct PreflopSolveConfig {
    std::string game_type = "NLHE";
    int max_players = 6;
    bool allow_limp = false;
    int hand_bucket_count = 169;
    double ante_bb = 0.0;
    double effective_stack_bb = 100.0;
    int iterations = 10000;
    int worker_threads = GTO_PREFLOP_DEFAULT_THREADS;
    bool allow_jam = true;
    int max_reraise_depth = 2;  // 3bet + 4bet by default.
    std::vector<double> open_sizes = {2.5, 3.5};
    std::vector<double> three_bet_sizes = {8.5, 11.0};
    std::vector<double> four_bet_sizes = {22.0, 28.0};
    // V2 multiway posterior sampling controls.
    int v2_multiway_samples_train = 32;
    int v2_multiway_samples_eval = 80;
    int target_seconds = GTO_PREFLOP_TARGET_SECONDS;
};

struct PreflopComplexityEstimate {
    long long estimated_infosets = 0;
    long long estimated_node_visits = 0;
    double estimated_seconds = 0.0;
    bool feasible_within_target = false;
};

struct RfiBucketResult {
    std::string label;
    // Sum of root probabilities over all non-fold opens (aggregate "enter" frequency).
    double raise_probability = 0.0;
    double expected_value = 0.0;
};

PreflopComplexityEstimate EstimatePreflopComplexity(const PreflopSolveConfig& config);
std::string BuildPreflopCsvHeader();
std::string BuildPreflopCsvBootstrapRow(const PreflopSolveConfig& config);
std::vector<RfiBucketResult> SolveRfiBuckets(const PreflopSolveConfig& config);
std::vector<std::string> GenerateRfiCsvRows(const PreflopSolveConfig& config,
                                            const std::string& position,
                                            const std::vector<RfiBucketResult>& solved);
std::string BuildPreflopRfiHeatmapHtml(const PreflopSolveConfig& config,
                                       const std::string& position,
                                       const std::vector<RfiBucketResult>& solved);
std::string DescribePreflopConfig(const PreflopSolveConfig& config, const PreflopComplexityEstimate& estimate);

}  // namespace gto
