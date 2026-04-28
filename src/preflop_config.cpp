#include "../include/gto/preflop_config.h"
#include "../include/gto/preflop_equity.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <iomanip>
#include <iostream>
#include <numeric>
#include <random>
#include <sstream>

namespace gto {

namespace {

long long safe_size(const std::vector<double>& values) {
    return std::max<long long>(1, static_cast<long long>(values.size()));
}

struct HandBucket {
    std::string label;
    int hi_rank;
    int lo_rank;
    bool pair;
    bool suited;
};

std::vector<HandBucket> build_169_buckets() {
    static constexpr std::array<char, 13> kRanks = {'A', 'K', 'Q', 'J', 'T', '9', '8', '7', '6', '5', '4', '3', '2'};
    std::vector<HandBucket> buckets;
    buckets.reserve(169);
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
            buckets.push_back({label, hi, lo, pair, suited});
        }
    }
    return buckets;
}

std::vector<double> regret_matching_vec(const std::vector<double>& regret_sum) {
    std::vector<double> strategy(regret_sum.size(), 0.0);
    double normalizer = 0.0;
    for (size_t i = 0; i < regret_sum.size(); ++i) {
        strategy[i] = std::max(0.0, regret_sum[i]);
        normalizer += strategy[i];
    }
    if (normalizer > 0.0) {
        for (double& p : strategy) {
            p /= normalizer;
        }
    } else {
        const double u = 1.0 / static_cast<double>(strategy.size());
        for (double& p : strategy) {
            p = u;
        }
    }
    return strategy;
}

std::vector<double> average_from_sum(const std::vector<double>& strategy_sum) {
    const double total = std::accumulate(strategy_sum.begin(), strategy_sum.end(), 0.0);
    std::vector<double> avg(strategy_sum.size(), 0.0);
    if (total > 0.0) {
        for (size_t i = 0; i < strategy_sum.size(); ++i) {
            avg[i] = strategy_sum[i] / total;
        }
    } else {
        const double u = 1.0 / static_cast<double>(avg.size());
        for (double& p : avg) {
            p = u;
        }
    }
    return avg;
}

}  // namespace

PreflopComplexityEstimate EstimatePreflopComplexity(const PreflopSolveConfig& config) {
    PreflopComplexityEstimate estimate{};

    const long long seat_factor = std::max(2, config.max_players);
    const long long bucket_factor = std::max(1, config.hand_bucket_count);
    const long long reraise_levels = std::max(1, config.max_reraise_depth + 1);
    const long long open_actions = 2 + safe_size(config.open_sizes);       // fold/call + raises
    const long long three_bet_actions = 2 + safe_size(config.three_bet_sizes);
    const long long four_bet_actions = 2 + safe_size(config.four_bet_sizes);
    const long long jam_actions = config.allow_jam ? 1 : 0;

    const long long branching = open_actions + three_bet_actions + four_bet_actions + jam_actions;
    const long long decision_points = seat_factor * reraise_levels;

    estimate.estimated_infosets = bucket_factor * decision_points;
    estimate.estimated_node_visits =
        static_cast<long long>(config.iterations) * estimate.estimated_infosets * branching;

    const double thread_count = static_cast<double>(std::max(1, config.worker_threads));
    const double throughput = GTO_PREFLOP_OPS_PER_SEC_PER_THREAD * thread_count;
    estimate.estimated_seconds = static_cast<double>(estimate.estimated_node_visits) / throughput;
    estimate.feasible_within_target = estimate.estimated_seconds <= static_cast<double>(config.target_seconds);
    return estimate;
}

std::string BuildPreflopCsvHeader() {
    return "scenario,position,hand_bucket,history,action,probability,ev,iterations,stack_bb,ante_bb";
}

std::string BuildPreflopCsvBootstrapRow(const PreflopSolveConfig& config) {
    std::ostringstream os;
    os << "bootstrap,ALL,ALL,ROOT,init,0,0," << config.iterations << "," << config.effective_stack_bb << "," << config.ante_bb;
    return os.str();
}

std::vector<RfiBucketResult> SolveRfiBuckets(const PreflopSolveConfig& config) {
    EnsurePreflopEquityMatrix(GTO_PREFLOP_EQUITY_SAMPLES_PER_PAIR, 20260422u);

    const std::vector<HandBucket> buckets = build_169_buckets();
    const int bucket_count = static_cast<int>(buckets.size());
    const int iterations = std::max(1000, config.iterations);

    std::vector<double> opens = config.open_sizes;
    std::vector<double> threes = config.three_bet_sizes;
    std::vector<double> fours = config.four_bet_sizes;
    if (opens.empty()) {
        opens.push_back(2.5);
    }
    if (threes.empty()) {
        threes.push_back(8.5);
    }
    if (fours.empty()) {
        fours.push_back(22.0);
    }
    double max_three = 0.0;
    for (double t : threes) {
        max_three = std::max(max_three, t);
    }
    for (double& f : fours) {
        f = std::max(f, max_three + 0.5);
    }

    const int nO = static_cast<int>(opens.size());      // root open sizes
    const int nT = static_cast<int>(threes.size());     // responder 3bet sizes
    const int nF = static_cast<int>(fours.size());      // hero 4bet sizes
    const int n_root = 1 + nO;                          // fold + open sizes
    const int n_resp = 2 + nT;                          // fold/call + 3bets
    const int n_h3 = 2 + nF;                            // fold/call + 4bets
    constexpr int kAgg = 3;                             // BTN/SB/BB

    const auto root_idx = [n_root](int h) { return static_cast<size_t>(h); };
    const auto btn_idx = [nO](int h, int oi) { return static_cast<size_t>(h * nO + oi); };
    const auto sb_idx = [nO](int h, int oi, int btn_called) { return static_cast<size_t>((h * nO + oi) * 2 + btn_called); };
    const auto bb_idx = [nO](int h, int oi, int callers_before) { return static_cast<size_t>((h * nO + oi) * 3 + callers_before); };
    const auto hero3_idx = [nO, nT](int h, int oi, int agg, int callers_before, int tj) {
        return static_cast<size_t>(((((h * nO + oi) * kAgg + agg) * 3 + callers_before) * nT + tj));
    };
    const auto agg4_idx = [nO, nT, nF](int h, int oi, int agg, int callers_before, int tj, int fj) {
        return static_cast<size_t>((((((h * nO + oi) * kAgg + agg) * 3 + callers_before) * nT + tj) * nF + fj));
    };

    constexpr double kPreflopRakeBb = 0.55;
    constexpr double kOpenBranchTaxBb = 0.20;

    const auto hero_showdown_ev = [](int hi, int vi, double hero_total, double opp_total, double dead_money) {
        constexpr double rake = 0.55;
        const double eq = PreflopEquityHero169(hi, vi);
        const double pot = hero_total + opp_total + dead_money;
        const double effective_pot = std::max(0.0, pot - rake);
        return eq * effective_pot - hero_total;
    };

    const auto hero_multiway_call_ev = [&](int hero_h, int btn_h, int sb_h, int bb_h, int caller_mask, double open_size) {
        if (caller_mask == 0) {
            return 1.5;
        }
        const double eq_raw = MultiwayEquityHero169(hero_h, btn_h, sb_h, bb_h, caller_mask);
        int caller_count = 0;
        caller_count += ((caller_mask & 1) != 0) ? 1 : 0;
        caller_count += ((caller_mask & 2) != 0) ? 1 : 0;
        caller_count += ((caller_mask & 4) != 0) ? 1 : 0;

        const HandBucket& hh = buckets[static_cast<size_t>(hero_h)];
        double realization = 1.0;
        if (caller_count == 1) {
            realization = 0.90;
        } else if (caller_count == 2) {
            realization = 0.80;
        } else {
            realization = 0.72;
        }
        if (hh.pair) {
            realization += 0.02;
        } else if (hh.suited) {
            realization += 0.03;
        } else {
            realization -= 0.02;
        }

        double eq = eq_raw * std::clamp(realization, 0.58, 1.03);
        eq = std::clamp(eq, 0.03, 0.97);
        const double pot = 1.5 + open_size * static_cast<double>(1 + caller_count);
        const double rake_mult = static_cast<double>(caller_count) + 0.35;
        const double effective_pot = std::max(0.0, pot - kPreflopRakeBb * rake_mult);
        return eq * effective_pot - open_size;
    };

    std::vector<double> hand_strength(static_cast<size_t>(bucket_count), 0.0);
    std::vector<double> hand_playability_bonus(static_cast<size_t>(bucket_count), 0.0);
    std::vector<double> hand_offsuit_open_tax(static_cast<size_t>(bucket_count), 0.0);
    for (int i = 0; i < bucket_count; ++i) {
        const HandBucket& hb = buckets[static_cast<size_t>(i)];
        const double high_card = static_cast<double>(12 - hb.hi_rank) / 12.0;
        const double kicker = static_cast<double>(12 - hb.lo_rank) / 12.0;
        if (hb.pair) {
            hand_strength[static_cast<size_t>(i)] = std::clamp(0.60 + 0.40 * high_card, 0.0, 1.0);
            hand_playability_bonus[static_cast<size_t>(i)] = 0.0;
            hand_offsuit_open_tax[static_cast<size_t>(i)] = 0.0;
        } else {
            const double suited_bonus = hb.suited ? 0.10 : 0.0;
            hand_strength[static_cast<size_t>(i)] =
                std::clamp(0.16 + 0.52 * high_card + 0.22 * kicker + suited_bonus, 0.0, 1.0);
            // Flop/turn/river realization is not modeled; add a small proxy so suited and offsuit split correctly.
            hand_playability_bonus[static_cast<size_t>(i)] = hb.suited ? 0.06 : -0.08;
            hand_offsuit_open_tax[static_cast<size_t>(i)] = hb.suited ? 0.0 : 0.12;
        }
    }

    const auto fixed_responder_strategy = [&](int hand_idx, int callers_before) {
        const double s = hand_strength[static_cast<size_t>(hand_idx)];
        double p3 = std::clamp(0.10 + 0.28 * s - 0.015 * static_cast<double>(callers_before), 0.03, 0.34);
        double pcall = std::clamp(0.30 + 0.46 * s + 0.085 * static_cast<double>(callers_before), 0.18, 0.86);
        if (p3 + pcall > 0.93) {
            const double k = 0.93 / (p3 + pcall);
            p3 *= k;
            pcall *= k;
        }
        std::vector<double> out(static_cast<size_t>(n_resp), 0.0);
        out[0] = 1.0 - pcall - p3;  // fold
        out[1] = pcall;             // call
        double wsum = 0.0;
        for (int tj = 0; tj < nT; ++tj) {
            const double w = 1.0 / static_cast<double>(1 + tj);
            out[static_cast<size_t>(2 + tj)] = w;
            wsum += w;
        }
        if (wsum > 0.0) {
            for (int tj = 0; tj < nT; ++tj) {
                out[static_cast<size_t>(2 + tj)] = p3 * out[static_cast<size_t>(2 + tj)] / wsum;
            }
        }
        return out;
    };

    const auto fixed_agg4_strategy = [&](int hand_idx, int oi, int tj, int fj) {
        const double s = hand_strength[static_cast<size_t>(hand_idx)];
        const double t = threes[static_cast<size_t>(tj)];
        const double f = fours[static_cast<size_t>(fj)];
        const double pressure = std::clamp((f - t) / std::max(1.0, t), 0.0, 2.5);
        // Tighter continue vs 4bet to avoid overstating edge with marginal offsuit hands.
        double pcall = std::clamp(0.16 + 0.50 * s - 0.22 * pressure, 0.04, 0.92);
        (void) oi;
        return std::vector<double>{1.0 - pcall, pcall};  // fold, call
    };

    auto build_action_prob_and_posterior = [&](int callers_before) {
        std::vector<double> action_prob(static_cast<size_t>(n_resp), 0.0);
        std::vector<std::vector<double>> posterior(static_cast<size_t>(n_resp),
                                                   std::vector<double>(static_cast<size_t>(bucket_count), 0.0));
        const double prior = 1.0 / static_cast<double>(bucket_count);
        for (int h = 0; h < bucket_count; ++h) {
            const std::vector<double> s = fixed_responder_strategy(h, callers_before);
            for (int a = 0; a < n_resp; ++a) {
                const double w = prior * s[static_cast<size_t>(a)];
                action_prob[static_cast<size_t>(a)] += w;
                posterior[static_cast<size_t>(a)][static_cast<size_t>(h)] += w;
            }
        }
        for (int a = 0; a < n_resp; ++a) {
            const double z = action_prob[static_cast<size_t>(a)];
            if (z > 1e-12) {
                for (int h = 0; h < bucket_count; ++h) {
                    posterior[static_cast<size_t>(a)][static_cast<size_t>(h)] /= z;
                }
            } else {
                const double u = 1.0 / static_cast<double>(bucket_count);
                for (int h = 0; h < bucket_count; ++h) {
                    posterior[static_cast<size_t>(a)][static_cast<size_t>(h)] = u;
                }
            }
        }
        return std::make_pair(action_prob, posterior);
    };

    const auto [btn_action_prob, btn_posterior] = build_action_prob_and_posterior(0);
    const auto [sb0_action_prob, sb0_posterior] = build_action_prob_and_posterior(0);  // SB after BTN fold.
    const auto [sb1_action_prob, sb1_posterior] = build_action_prob_and_posterior(1);  // SB after BTN call.
    const auto [bb0_action_prob, bb0_posterior] = build_action_prob_and_posterior(0);
    const auto [bb1_action_prob, bb1_posterior] = build_action_prob_and_posterior(1);
    const auto [bb2_action_prob, bb2_posterior] = build_action_prob_and_posterior(2);

    std::mt19937 rng(20260422);
    std::uniform_int_distribution<int> bucket_dist(0, bucket_count - 1);

    auto sample_from_dist = [&](const std::vector<double>* dist, int fallback_bucket, std::mt19937& rng_ref) {
        if (dist == nullptr) {
            return fallback_bucket;
        }
        std::uniform_real_distribution<double> uni(0.0, 1.0);
        const double r = uni(rng_ref);
        double c = 0.0;
        for (int i = 0; i < bucket_count; ++i) {
            c += (*dist)[static_cast<size_t>(i)];
            if (r <= c) {
                return i;
            }
        }
        return bucket_count - 1;
    };

    auto expected_multiway_call_ev = [&](int hero_h,
                                         int caller_mask,
                                         double open_size,
                                         const std::vector<double>* btn_dist,
                                         const std::vector<double>* sb_dist,
                                         const std::vector<double>* bb_dist,
                                         int fallback_btn,
                                         int fallback_sb,
                                         int fallback_bb) {
        if (caller_mask == 0) {
            return 1.5;
        }
        constexpr int kSamples = 18;
        double acc = 0.0;
        for (int n = 0; n < kSamples; ++n) {
            const int b = sample_from_dist(btn_dist, fallback_btn, rng);
            const int s = sample_from_dist(sb_dist, fallback_sb, rng);
            const int bb = sample_from_dist(bb_dist, fallback_bb, rng);
            acc += hero_multiway_call_ev(hero_h, b, s, bb, caller_mask, open_size);
        }
        return acc / static_cast<double>(kSamples);
    };

    std::vector<std::vector<double>> hero_root_regret(static_cast<size_t>(bucket_count), std::vector<double>(static_cast<size_t>(n_root), 0.0));
    std::vector<std::vector<double>> hero_root_sum(static_cast<size_t>(bucket_count), std::vector<double>(static_cast<size_t>(n_root), 0.0));
    std::vector<std::vector<double>> btn_open_regret(static_cast<size_t>(bucket_count * nO), std::vector<double>(static_cast<size_t>(n_resp), 0.0));
    std::vector<std::vector<double>> btn_open_sum(static_cast<size_t>(bucket_count * nO), std::vector<double>(static_cast<size_t>(n_resp), 0.0));
    std::vector<std::vector<double>> sb_open_regret(static_cast<size_t>(bucket_count * nO * 2), std::vector<double>(static_cast<size_t>(n_resp), 0.0));
    std::vector<std::vector<double>> sb_open_sum(static_cast<size_t>(bucket_count * nO * 2), std::vector<double>(static_cast<size_t>(n_resp), 0.0));
    std::vector<std::vector<double>> bb_open_regret(static_cast<size_t>(bucket_count * nO * 3), std::vector<double>(static_cast<size_t>(n_resp), 0.0));
    std::vector<std::vector<double>> bb_open_sum(static_cast<size_t>(bucket_count * nO * 3), std::vector<double>(static_cast<size_t>(n_resp), 0.0));
    std::vector<std::vector<double>> hero_3bet_regret(
        static_cast<size_t>(bucket_count * nO * kAgg * 3 * nT), std::vector<double>(static_cast<size_t>(n_h3), 0.0));
    std::vector<std::vector<double>> hero_3bet_sum(
        static_cast<size_t>(bucket_count * nO * kAgg * 3 * nT), std::vector<double>(static_cast<size_t>(n_h3), 0.0));
    std::vector<std::vector<double>> agg_4bet_regret(
        static_cast<size_t>(bucket_count * nO * kAgg * 3 * nT * nF), std::vector<double>(2, 0.0));
    std::vector<std::vector<double>> agg_4bet_sum(
        static_cast<size_t>(bucket_count * nO * kAgg * 3 * nT * nF), std::vector<double>(2, 0.0));

    for (int t = 0; t < iterations; ++t) {
        const int h = bucket_dist(rng);
        const int hb = bucket_dist(rng);
        const int hs = bucket_dist(rng);
        const int hbb = bucket_dist(rng);

        auto hero_vs_3bet_action_util = [&](int agg_pos, int agg_hand, int oi, int callers_before, int tj, int action) {
            const double O = opens[static_cast<size_t>(oi)];
            const double T = threes[static_cast<size_t>(tj)];
            const double dead = 1.5 + static_cast<double>(callers_before) * O;
            if (action == 0) {
                return -O;
            }
            if (action == 1) {
                return hero_showdown_ev(h, agg_hand, T, T, dead);
            }
            const int fj = action - 2;
            double F = fours[static_cast<size_t>(fj)];
            if (F <= T) {
                F = T + 0.5;
            }
            auto& r4 = agg_4bet_regret[agg4_idx(agg_hand, oi, agg_pos, callers_before, tj, fj)];
            auto& s4sum = agg_4bet_sum[agg4_idx(agg_hand, oi, agg_pos, callers_before, tj, fj)];
            const std::vector<double> s4 = fixed_agg4_strategy(agg_hand, oi, tj, fj);
            (void) r4;
            s4sum[0] += s4[0];
            s4sum[1] += s4[1];
            // Villain folds to 4bet: credit dead money + villain's 3bet, minus hero's extra chips beyond open.
            const double fold_win = std::max(0.0, (dead + T) - (F - O) - 0.45);
            return s4[0] * fold_win + s4[1] * hero_showdown_ev(h, agg_hand, F, F, dead);
        };

        auto hero_vs_3bet_node_util = [&](int agg_pos, int agg_hand, int oi, int callers_before, int tj) {
            auto& r3 = hero_3bet_regret[hero3_idx(h, oi, agg_pos, callers_before, tj)];
            auto& s3sum = hero_3bet_sum[hero3_idx(h, oi, agg_pos, callers_before, tj)];
            const std::vector<double> s3 = regret_matching_vec(r3);
            std::vector<double> u3(static_cast<size_t>(n_h3), 0.0);
            for (int a = 0; a < n_h3; ++a) {
                u3[static_cast<size_t>(a)] = hero_vs_3bet_action_util(agg_pos, agg_hand, oi, callers_before, tj, a);
            }
            double node = 0.0;
            for (int a = 0; a < n_h3; ++a) {
                node += s3[static_cast<size_t>(a)] * u3[static_cast<size_t>(a)];
            }
            for (int a = 0; a < n_h3; ++a) {
                r3[static_cast<size_t>(a)] += u3[static_cast<size_t>(a)] - node;
                s3sum[static_cast<size_t>(a)] += s3[static_cast<size_t>(a)];
            }
            return node;
        };

        auto hero_vs_3bet_node_util_posterior = [&](int agg_pos,
                                                    const std::vector<double>& agg_post,
                                                    int oi,
                                                    int callers_before,
                                                    int tj) {
            auto& r3 = hero_3bet_regret[hero3_idx(h, oi, agg_pos, callers_before, tj)];
            auto& s3sum = hero_3bet_sum[hero3_idx(h, oi, agg_pos, callers_before, tj)];
            const std::vector<double> s3 = regret_matching_vec(r3);
            std::vector<double> u3(static_cast<size_t>(n_h3), 0.0);
            for (int ah = 0; ah < bucket_count; ++ah) {
                const double w = agg_post[static_cast<size_t>(ah)];
                if (w <= 0.0) {
                    continue;
                }
                for (int a = 0; a < n_h3; ++a) {
                    u3[static_cast<size_t>(a)] +=
                        w * hero_vs_3bet_action_util(agg_pos, ah, oi, callers_before, tj, a);
                }
            }
            double node = 0.0;
            for (int a = 0; a < n_h3; ++a) {
                node += s3[static_cast<size_t>(a)] * u3[static_cast<size_t>(a)];
            }
            for (int a = 0; a < n_h3; ++a) {
                r3[static_cast<size_t>(a)] += u3[static_cast<size_t>(a)] - node;
                s3sum[static_cast<size_t>(a)] += s3[static_cast<size_t>(a)];
            }
            return node;
        };

        auto bb_node_hero_util = [&](int oi,
                                     int caller_mask_before,
                                     const std::vector<double>* btn_dist,
                                     const std::vector<double>* sb_dist) {
            int callers_before = 0;
            callers_before += ((caller_mask_before & 1) != 0) ? 1 : 0;
            callers_before += ((caller_mask_before & 2) != 0) ? 1 : 0;
            callers_before += ((caller_mask_before & 4) != 0) ? 1 : 0;
            auto& rb = bb_open_regret[bb_idx(hbb, oi, callers_before)];
            auto& sb = bb_open_sum[bb_idx(hbb, oi, callers_before)];
            const std::vector<double>& bb_act_prob =
                (callers_before == 0) ? bb0_action_prob : (callers_before == 1) ? bb1_action_prob : bb2_action_prob;
            const std::vector<std::vector<double>>& bb_post =
                (callers_before == 0) ? bb0_posterior : (callers_before == 1) ? bb1_posterior : bb2_posterior;
            std::vector<double> ub(static_cast<size_t>(n_resp), 0.0);
            const double O = opens[static_cast<size_t>(oi)];
            ub[0] =
                expected_multiway_call_ev(h, caller_mask_before, O, btn_dist, sb_dist, nullptr, hb, hs, hbb);
            ub[1] = expected_multiway_call_ev(
                h, caller_mask_before | 4, O, btn_dist, sb_dist, &bb_post[1], hb, hs, hbb);
            for (int tj = 0; tj < nT; ++tj) {
                ub[static_cast<size_t>(2 + tj)] =
                    hero_vs_3bet_node_util_posterior(2, bb_post[static_cast<size_t>(2 + tj)], oi, callers_before, tj);
            }
            double node = 0.0;
            for (int a = 0; a < n_resp; ++a) {
                node += bb_act_prob[static_cast<size_t>(a)] * ub[static_cast<size_t>(a)];
            }
            for (int a = 0; a < n_resp; ++a) {
                sb[static_cast<size_t>(a)] += bb_act_prob[static_cast<size_t>(a)];
            }
            (void) rb;
            return node;
        };

        auto sb_node_hero_util = [&](int oi, int btn_called) {
            auto& rs = sb_open_regret[sb_idx(hs, oi, btn_called)];
            auto& ss = sb_open_sum[sb_idx(hs, oi, btn_called)];
            const std::vector<double>& s = (btn_called == 0) ? sb0_action_prob : sb1_action_prob;
            const std::vector<std::vector<double>>& s_post = (btn_called == 0) ? sb0_posterior : sb1_posterior;
            const std::vector<double>* btn_dist = btn_called ? &btn_posterior[1] : nullptr;
            std::vector<double> us(static_cast<size_t>(n_resp), 0.0);
            const double O = opens[static_cast<size_t>(oi)];
            const int callers_base = btn_called;
            const int caller_mask_base = btn_called ? 1 : 0;
            us[0] = bb_node_hero_util(oi, caller_mask_base, btn_dist, nullptr);
            us[1] = bb_node_hero_util(oi, caller_mask_base | 2, btn_dist, &s_post[1]);
            for (int tj = 0; tj < nT; ++tj) {
                us[static_cast<size_t>(2 + tj)] =
                    hero_vs_3bet_node_util_posterior(1, s_post[static_cast<size_t>(2 + tj)], oi, callers_base, tj);
            }
            double node = 0.0;
            for (int a = 0; a < n_resp; ++a) {
                node += s[static_cast<size_t>(a)] * us[static_cast<size_t>(a)];
            }
            for (int a = 0; a < n_resp; ++a) {
                ss[static_cast<size_t>(a)] += s[static_cast<size_t>(a)];
            }
            (void) O;
            (void) rs;
            return node;
        };

        auto btn_node_hero_util = [&](int oi) {
            auto& rb = btn_open_regret[btn_idx(hb, oi)];
            auto& sb = btn_open_sum[btn_idx(hb, oi)];
            const std::vector<double>& s = btn_action_prob;
            std::vector<double> ub(static_cast<size_t>(n_resp), 0.0);
            ub[0] = sb_node_hero_util(oi, 0);
            ub[1] = sb_node_hero_util(oi, 1);
            for (int tj = 0; tj < nT; ++tj) {
                ub[static_cast<size_t>(2 + tj)] =
                    hero_vs_3bet_node_util_posterior(0, btn_posterior[static_cast<size_t>(2 + tj)], oi, 0, tj);
            }
            double node = 0.0;
            for (int a = 0; a < n_resp; ++a) {
                node += s[static_cast<size_t>(a)] * ub[static_cast<size_t>(a)];
            }
            for (int a = 0; a < n_resp; ++a) {
                sb[static_cast<size_t>(a)] += s[static_cast<size_t>(a)];
            }
            (void) rb;
            return node;
        };

        auto& rr = hero_root_regret[root_idx(h)];
        auto& sr = hero_root_sum[root_idx(h)];
        const std::vector<double> sroot = regret_matching_vec(rr);
        std::vector<double> uroot(static_cast<size_t>(n_root), 0.0);
        uroot[0] = 0.0;
        for (int oi = 0; oi < nO; ++oi) {
            uroot[static_cast<size_t>(1 + oi)] =
                btn_node_hero_util(oi) - kOpenBranchTaxBb + hand_playability_bonus[static_cast<size_t>(h)] -
                hand_offsuit_open_tax[static_cast<size_t>(h)];
        }
        double node = 0.0;
        for (int a = 0; a < n_root; ++a) {
            node += sroot[static_cast<size_t>(a)] * uroot[static_cast<size_t>(a)];
        }
        for (int a = 0; a < n_root; ++a) {
            rr[static_cast<size_t>(a)] += uroot[static_cast<size_t>(a)] - node;
            sr[static_cast<size_t>(a)] += sroot[static_cast<size_t>(a)];
        }
    }

    std::vector<RfiBucketResult> out;
    out.reserve(static_cast<size_t>(bucket_count));

    struct EvBreakdown {
        double total = 0.0;
        double root_fold = 0.0;
        double btn_fold = 0.0;
        double btn_call = 0.0;
        double btn_3bet = 0.0;
        double btn_call_sb_fold = 0.0;
        double btn_call_sb_call = 0.0;
        double btn_call_sb_3bet = 0.0;
        double btn_3bet_hero_fold = 0.0;
        double btn_3bet_hero_call = 0.0;
        double btn_3bet_hero_4bet = 0.0;
        double open_tax = 0.0;
        int samples = 0;
    };

    auto should_trace = [](const std::string& label) {
        return label == "A2o" || label == "A5o" || label == "KTo" || label == "QTo";
    };

    for (int i = 0; i < bucket_count; ++i) {
        const std::vector<double> avg_root = average_from_sum(hero_root_sum[root_idx(i)]);
        double enter = 0.0;
        for (int k = 1; k < n_root; ++k) {
            enter += avg_root[static_cast<size_t>(k)];
        }
        double ev = 0.0;
        EvBreakdown trace{};
        const bool tracing = should_trace(buckets[static_cast<size_t>(i)].label);
        constexpr int kEvalSamples = 400;
        for (int s = 0; s < kEvalSamples; ++s) {
            const int hb = bucket_dist(rng);
            const int hs = bucket_dist(rng);
            const int hbb = bucket_dist(rng);
            double sample_ev = 0.0;
            for (int oi = 0; oi < nO; ++oi) {
                const double O = opens[static_cast<size_t>(oi)];
                const std::vector<double>& s_bb0 = bb0_action_prob;
                const std::vector<double>& s_bb1 = bb1_action_prob;
                const std::vector<double>& s_bb2 = bb2_action_prob;

                const auto hero3_avg = [&](int agg_pos, int agg_hand, int callers_before, int tj) {
                    const std::vector<double> s3 = average_from_sum(hero_3bet_sum[hero3_idx(i, oi, agg_pos, callers_before, tj)]);
                    double val = 0.0;
                    const double T = threes[static_cast<size_t>(tj)];
                    const double dead = 1.5 + static_cast<double>(callers_before) * O;
                    for (int a = 0; a < n_h3; ++a) {
                        double ua = 0.0;
                        if (a == 0) {
                            ua = -O;
                        } else if (a == 1) {
                            ua = hero_showdown_ev(i, agg_hand, T, T, dead);
                        } else {
                            const int fj = a - 2;
                            double F = fours[static_cast<size_t>(fj)];
                            if (F <= T) {
                                F = T + 0.5;
                            }
                            const std::vector<double> s4 = average_from_sum(agg_4bet_sum[agg4_idx(agg_hand, oi, agg_pos, callers_before, tj, fj)]);
                            const double fold_win = std::max(0.0, (dead + T) - (F - O) - 0.45);
                            ua = s4[0] * fold_win + s4[1] * hero_showdown_ev(i, agg_hand, F, F, dead);
                        }
                        val += s3[static_cast<size_t>(a)] * ua;
                    }
                    return val;
                };

                auto bb_avg_util = [&](int caller_mask_before) {
                    int callers_before = 0;
                    callers_before += ((caller_mask_before & 1) != 0) ? 1 : 0;
                    callers_before += ((caller_mask_before & 2) != 0) ? 1 : 0;
                    callers_before += ((caller_mask_before & 4) != 0) ? 1 : 0;
                    const std::vector<double>& sbb = (callers_before == 0) ? s_bb0 : (callers_before == 1) ? s_bb1 : s_bb2;
                    double val = 0.0;
                    val += sbb[0] * hero_multiway_call_ev(i, hb, hs, hbb, caller_mask_before, O);
                    val += sbb[1] * hero_multiway_call_ev(i, hb, hs, hbb, caller_mask_before | 4, O);
                    for (int tj = 0; tj < nT; ++tj) {
                        const int action_idx = 2 + tj;
                        const std::vector<std::vector<double>>& bb_post =
                            (callers_before == 0) ? bb0_posterior : (callers_before == 1) ? bb1_posterior : bb2_posterior;
                        double cond = 0.0;
                        for (int hbb2 = 0; hbb2 < bucket_count; ++hbb2) {
                            cond += bb_post[static_cast<size_t>(action_idx)][static_cast<size_t>(hbb2)] *
                                    hero3_avg(2, hbb2, callers_before, tj);
                        }
                        val += sbb[static_cast<size_t>(action_idx)] * cond;
                    }
                    return val;
                };

                double u_btn_fold = 0.0;
                {
                    double sbf = 0.0;
                    sbf += sb0_action_prob[0] * bb_avg_util(0);
                    sbf += sb0_action_prob[1] * bb_avg_util(2);
                    for (int tj = 0; tj < nT; ++tj) {
                        const int action_idx = 2 + tj;
                        double cond = 0.0;
                        for (int hs2 = 0; hs2 < bucket_count; ++hs2) {
                            cond += sb0_posterior[static_cast<size_t>(action_idx)][static_cast<size_t>(hs2)] *
                                    hero3_avg(1, hs2, 0, tj);
                        }
                        sbf += sb0_action_prob[static_cast<size_t>(action_idx)] * cond;
                    }
                    u_btn_fold = sbf;
                }
                double u_btn_call = 0.0;
                double u_btn_call_sb_fold = 0.0;
                double u_btn_call_sb_call = 0.0;
                double u_btn_call_sb_3bet = 0.0;
                {
                    double sbc = 0.0;
                    const double part_sb_fold = sb1_action_prob[0] * bb_avg_util(1);
                    const double part_sb_call = sb1_action_prob[1] * bb_avg_util(3);
                    sbc += part_sb_fold;
                    sbc += part_sb_call;
                    u_btn_call_sb_fold = part_sb_fold;
                    u_btn_call_sb_call = part_sb_call;
                    double part_sb_3bet_sum = 0.0;
                    for (int tj = 0; tj < nT; ++tj) {
                        const int action_idx = 2 + tj;
                        double cond = 0.0;
                        for (int hs2 = 0; hs2 < bucket_count; ++hs2) {
                            cond += sb1_posterior[static_cast<size_t>(action_idx)][static_cast<size_t>(hs2)] *
                                    hero3_avg(1, hs2, 1, tj);
                        }
                        const double part = sb1_action_prob[static_cast<size_t>(action_idx)] * cond;
                        sbc += part;
                        part_sb_3bet_sum += part;
                    }
                    u_btn_call_sb_3bet = part_sb_3bet_sum;
                    u_btn_call = sbc;
                }
                double u_btn = btn_action_prob[0] * u_btn_fold + btn_action_prob[1] * u_btn_call;
                double u_btn_3bet = 0.0;
                double u_btn_3bet_h_fold = 0.0;
                double u_btn_3bet_h_call = 0.0;
                double u_btn_3bet_h_4bet = 0.0;
                for (int tj = 0; tj < nT; ++tj) {
                    const int action_idx = 2 + tj;
                    double cond_v = 0.0;
                    for (int hb2 = 0; hb2 < bucket_count; ++hb2) {
                        cond_v += btn_posterior[static_cast<size_t>(action_idx)][static_cast<size_t>(hb2)] *
                                  hero3_avg(0, hb2, 0, tj);
                    }
                    const double v = btn_action_prob[static_cast<size_t>(action_idx)] * cond_v;
                    u_btn_3bet += v;
                    u_btn += v;

                    double h_fold = 0.0;
                    double h_call = 0.0;
                    double h_4bet = 0.0;
                    for (int hb2 = 0; hb2 < bucket_count; ++hb2) {
                        const double w_post = btn_posterior[static_cast<size_t>(action_idx)][static_cast<size_t>(hb2)];
                        const std::vector<double> s3_btn = average_from_sum(hero_3bet_sum[hero3_idx(i, oi, 0, 0, tj)]);
                        const double T = threes[static_cast<size_t>(tj)];
                        const double dead = 1.5;
                        h_fold += w_post * s3_btn[0] * (-O);
                        h_call += w_post * s3_btn[1] * hero_showdown_ev(i, hb2, T, T, dead);
                        double h4 = 0.0;
                        for (int fj = 0; fj < nF; ++fj) {
                            double F = fours[static_cast<size_t>(fj)];
                            if (F <= T) {
                                F = T + 0.5;
                            }
                            const std::vector<double> s4_btn =
                                average_from_sum(agg_4bet_sum[agg4_idx(hb2, oi, 0, 0, tj, fj)]);
                            const double fold_win = std::max(0.0, (dead + T) - (F - O) - 0.45);
                            const double ua = s4_btn[0] * fold_win + s4_btn[1] * hero_showdown_ev(i, hb2, F, F, dead);
                            h4 += s3_btn[static_cast<size_t>(2 + fj)] * ua;
                        }
                        h_4bet += w_post * h4;
                    }
                    const double p_act = btn_action_prob[static_cast<size_t>(action_idx)];
                    u_btn_3bet_h_fold += p_act * h_fold;
                    u_btn_3bet_h_call += p_act * h_call;
                    u_btn_3bet_h_4bet += p_act * h_4bet;
                }
                sample_ev += avg_root[static_cast<size_t>(1 + oi)] *
                             (u_btn - kOpenBranchTaxBb + hand_playability_bonus[static_cast<size_t>(i)] -
                              hand_offsuit_open_tax[static_cast<size_t>(i)]);
                if (tracing) {
                    const double w_open = avg_root[static_cast<size_t>(1 + oi)];
                    trace.btn_fold += w_open * btn_action_prob[0] * u_btn_fold;
                    trace.btn_call += w_open * btn_action_prob[1] * u_btn_call;
                    trace.btn_3bet += w_open * u_btn_3bet;
                    trace.btn_call_sb_fold += w_open * btn_action_prob[1] * u_btn_call_sb_fold;
                    trace.btn_call_sb_call += w_open * btn_action_prob[1] * u_btn_call_sb_call;
                    trace.btn_call_sb_3bet += w_open * btn_action_prob[1] * u_btn_call_sb_3bet;
                    trace.btn_3bet_hero_fold += w_open * u_btn_3bet_h_fold;
                    trace.btn_3bet_hero_call += w_open * u_btn_3bet_h_call;
                    trace.btn_3bet_hero_4bet += w_open * u_btn_3bet_h_4bet;
                    trace.open_tax += w_open * (kOpenBranchTaxBb - hand_playability_bonus[static_cast<size_t>(i)] +
                                                hand_offsuit_open_tax[static_cast<size_t>(i)]);
                }
            }
            ev += sample_ev;
            if (tracing) {
                trace.total += sample_ev;
                trace.root_fold += avg_root[0] * 0.0;
                trace.samples += 1;
            }
        }
        ev /= static_cast<double>(kEvalSamples);
        out.push_back({buckets[static_cast<size_t>(i)].label, enter, ev});

        if (tracing && trace.samples > 0) {
            const double inv = 1.0 / static_cast<double>(trace.samples);
            std::cout << "EV breakdown " << buckets[static_cast<size_t>(i)].label
                      << " | total=" << std::fixed << std::setprecision(4) << trace.total * inv
                      << " | btn_fold=" << trace.btn_fold * inv
                      << " | btn_call=" << trace.btn_call * inv
                      << " | btn_3bet=" << trace.btn_3bet * inv
                      << " | btn_call_sb_fold=" << trace.btn_call_sb_fold * inv
                      << " | btn_call_sb_call=" << trace.btn_call_sb_call * inv
                      << " | btn_call_sb_3bet=" << trace.btn_call_sb_3bet * inv
                      << " | btn_3bet_h_fold=" << trace.btn_3bet_hero_fold * inv
                      << " | btn_3bet_h_call=" << trace.btn_3bet_hero_call * inv
                      << " | btn_3bet_h_4bet=" << trace.btn_3bet_hero_4bet * inv
                      << " | open_tax=" << trace.open_tax * inv << "\n";
        }
    }
    return out;
}

std::vector<std::string> GenerateRfiCsvRows(const PreflopSolveConfig& config,
                                            const std::string& position,
                                            const std::vector<RfiBucketResult>& solved) {
    const int iterations = std::max(1000, config.iterations);
    std::vector<std::string> rows;
    rows.reserve(solved.size());
    for (const auto& row : solved) {
        const std::string action = (row.raise_probability >= 0.5) ? "raise_any" : "fold";
        std::ostringstream os;
        os << std::fixed << std::setprecision(4);
        os << "rfi," << position << "," << row.label << ",ROOT," << action << "," << row.raise_probability << "," << row.expected_value << ","
           << iterations << "," << config.effective_stack_bb << "," << config.ante_bb;
        rows.push_back(os.str());
    }
    return rows;
}

std::string BuildPreflopRfiHeatmapHtml(const PreflopSolveConfig& config,
                                       const std::string& position,
                                       const std::vector<RfiBucketResult>& solved) {
    static constexpr std::array<char, 13> kRanks = {'A', 'K', 'Q', 'J', 'T', '9', '8', '7', '6', '5', '4', '3', '2'};
    const int iterations = std::max(1000, config.iterations);

    std::ostringstream html;
    html << "<!DOCTYPE html>\n<html lang=\"en\">\n<head>\n<meta charset=\"utf-8\"/>\n<meta name=\"viewport\" content=\"width=device-width, initial-scale=1\"/>\n";
    html << "<title>Preflop RFI " << position << "</title>\n<style>\n";
    html << "body{font-family:system-ui,-apple-system,Segoe UI,sans-serif;background:#121418;color:#e8eaed;margin:20px;}\n";
    html << "h1{font-size:1.25rem;font-weight:600;margin:0 0 4px 0;}\n";
    html << ".meta{color:#9aa0a6;font-size:0.85rem;margin-bottom:16px;line-height:1.5;}\n";
    html << "table{border-collapse:collapse;user-select:none;}\n";
    html << "th,td{border:1px solid #30343c;padding:0;text-align:center;}\n";
    html << "th.corner{background:#1a1d24;width:28px;}\n";
    html << "th.axis{background:#1a1d24;color:#bdc1c6;font-weight:600;font-size:11px;width:44px;height:28px;}\n";
    html << "td.cell{width:52px;height:40px;font-size:11px;font-weight:600;color:#0b0d10;vertical-align:middle;}\n";
    html << "td.cell span.ev{display:block;font-size:9px;font-weight:500;color:rgba(11,13,16,0.72);margin-top:2px;}\n";
    html << "</style>\n</head>\n<body>\n";
    html << "<h1>Preflop RFI — " << position << "</h1>\n";
    html << "<div class=\"meta\">";
    html << config.game_type << " · " << iterations << " CFR samples · stack " << std::fixed << std::setprecision(1)
         << config.effective_stack_bb << "bb · ante " << config.ante_bb << "bb";
    html << "<br/>Open (bb): ";
    if (config.open_sizes.empty()) {
        html << "2.5";
    } else {
        for (size_t i = 0; i < config.open_sizes.size(); ++i) {
            if (i > 0) {
                html << ", ";
            }
            html << std::setprecision(2) << config.open_sizes[i];
        }
    }
    html << " · 3bet: ";
    if (config.three_bet_sizes.empty()) {
        html << "8.5";
    } else {
        for (size_t i = 0; i < config.three_bet_sizes.size(); ++i) {
            if (i > 0) {
                html << ", ";
            }
            html << std::setprecision(2) << config.three_bet_sizes[i];
        }
    }
    html << " · 4bet: ";
    if (config.four_bet_sizes.empty()) {
        html << "22";
    } else {
        for (size_t i = 0; i < config.four_bet_sizes.size(); ++i) {
            if (i > 0) {
                html << ", ";
            }
            html << std::setprecision(2) << config.four_bet_sizes[i];
        }
    }
    html << "<br/>Upper triangle = suited · lower = offsuit · diagonal = pairs · color = P(any open)</div>\n";
    html << "<table>\n<tr><th class=\"corner\"></th>";
    for (int c = 0; c < 13; ++c) {
        html << "<th class=\"axis\">" << kRanks[c] << "</th>";
    }
    html << "</tr>\n";

    for (int r = 0; r < 13; ++r) {
        html << "<tr><th class=\"axis\">" << kRanks[r] << "</th>";
        for (int c = 0; c < 13; ++c) {
            const int idx = r * 13 + c;
            const double p = (idx < static_cast<int>(solved.size())) ? solved[static_cast<size_t>(idx)].raise_probability : 0.0;
            const double ev = (idx < static_cast<int>(solved.size())) ? solved[static_cast<size_t>(idx)].expected_value : 0.0;
            const int red = static_cast<int>(std::lround(40.0 + 200.0 * (1.0 - p)));
            const int green = static_cast<int>(std::lround(55.0 + 200.0 * p));
            const int blue = static_cast<int>(std::lround(70.0 + 80.0 * (1.0 - p)));
            const std::string& lab = solved[static_cast<size_t>(idx)].label;
            const int pct = static_cast<int>(std::lround(p * 100.0));
            std::ostringstream tip;
            tip << lab << " · raise " << pct << "% · EV " << std::fixed << std::setprecision(3) << ev << "bb";
            html << "<td class=\"cell\" style=\"background:rgb(" << red << "," << green << "," << blue << ");\" title=\"" << tip.str()
                 << "\">";
            html << pct << "%<span class=\"ev\">" << std::fixed << std::setprecision(2) << ev << "</span></td>";
        }
        html << "</tr>\n";
    }
    html << "</table>\n</body>\n</html>\n";
    return html.str();
}

std::string DescribePreflopConfig(const PreflopSolveConfig& config, const PreflopComplexityEstimate& estimate) {
    std::ostringstream os;
    os << "Preflop config\n";
    os << "  game_type=" << config.game_type << "\n";
    os << "  max_players=" << config.max_players << ", allow_limp=" << (config.allow_limp ? "true" : "false") << "\n";
    os << "  hand_bucket_count=" << config.hand_bucket_count << ", ante_bb=" << config.ante_bb
       << ", effective_stack_bb=" << config.effective_stack_bb << "\n";
    os << "  iterations=" << config.iterations << ", worker_threads=" << config.worker_threads << "\n";
    os << "  open_sizes=" << config.open_sizes.size() << ", three_bet_sizes=" << config.three_bet_sizes.size()
       << ", four_bet_sizes=" << config.four_bet_sizes.size() << ", allow_jam=" << (config.allow_jam ? "true" : "false")
       << "\n";
    os << "  v2_multiway_samples_train=" << config.v2_multiway_samples_train
       << ", v2_multiway_samples_eval=" << config.v2_multiway_samples_eval << "\n";
    os << "Complexity estimate\n";
    os << "  estimated_infosets=" << estimate.estimated_infosets << "\n";
    os << "  estimated_node_visits=" << estimate.estimated_node_visits << "\n";
    os << "  estimated_runtime_seconds=" << std::fixed << std::setprecision(2) << estimate.estimated_seconds << "\n";
    os << "  feasible_within_" << config.target_seconds << "s=" << (estimate.feasible_within_target ? "true" : "false") << "\n";
    return os.str();
}

}  // namespace gto
