#include "../../include/gto/v2/preflop_v2.h"

#include "../../include/gto/preflop_equity.h"

#include <algorithm>
#include <array>
#include <fstream>
#include <iostream>
#include <random>
#include <stdexcept>
#include <unordered_map>
#include <vector>

namespace gto::v2 {

namespace {

struct HandBucket {
    std::string label;
    int hi_rank;
    int lo_rank;
    bool pair;
    bool suited;
};

std::vector<HandBucket> BuildBuckets() {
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

std::array<double, 2> RegretMatching2(const std::array<double, 2>& regret) {
    std::array<double, 2> s = {std::max(0.0, regret[0]), std::max(0.0, regret[1])};
    const double z = s[0] + s[1];
    if (z > 0.0) {
        s[0] /= z;
        s[1] /= z;
    } else {
        s = {0.5, 0.5};
    }
    return s;
}

double HeadsUpEv(int hero_bucket, int bb_bucket, double hero_invest, double bb_invest, double dead) {
    const double eq = PreflopEquityHero169(hero_bucket, bb_bucket);
    const double pot = hero_invest + bb_invest + dead;
    return eq * pot - hero_invest;
}

double RealizationFactor(double spr_like) {
    // Single uniform realization curve for all showdown branches.
    // Higher effective SPR generally lowers preflop equity realization.
    return std::clamp(0.92 - 0.10 * std::clamp(spr_like, 0.0, 4.0), 0.48, 0.92);
}

double RealizedShowdownEv(int hero_bucket,
                          int bb_bucket,
                          double hero_invest,
                          double bb_invest,
                          double dead,
                          double spr_like) {
    const double raw = HeadsUpEv(hero_bucket, bb_bucket, hero_invest, bb_invest, dead);
    const double alpha = RealizationFactor(spr_like);
    return alpha * raw;
}

double OpenOpportunityCost(double open_size, double effective_stack_bb) {
    // Uniform cost for taking an open line: rake/friction/realization drag proxy.
    // Applied identically to all hands and all open sub-branches.
    const double spr = std::max(0.0, (effective_stack_bb - open_size) / std::max(1.0, open_size));
    const double depth_drag = 0.015 * std::clamp(spr, 0.0, 8.0);
    const double size_drag = 0.030 * std::clamp(open_size, 1.5, 4.0);
    return 0.08 + depth_drag + size_drag;
}

std::array<double, 3> RegretMatching3(const std::array<double, 3>& regret) {
    std::array<double, 3> s = {std::max(0.0, regret[0]), std::max(0.0, regret[1]), std::max(0.0, regret[2])};
    const double z = s[0] + s[1] + s[2];
    if (z > 0.0) {
        s[0] /= z;
        s[1] /= z;
        s[2] /= z;
    } else {
        s = {1.0 / 3.0, 1.0 / 3.0, 1.0 / 3.0};
    }
    return s;
}

std::vector<double> UniformRange(int n) {
    return std::vector<double>(static_cast<size_t>(n), 1.0 / static_cast<double>(n));
}

template <size_t N>
std::vector<double> PropagateRange(const std::vector<double>& prior,
                                   const std::vector<std::array<double, N>>& strategy_by_hand,
                                   size_t action_idx) {
    std::vector<double> posterior(prior.size(), 0.0);
    double z = 0.0;
    for (size_t h = 0; h < prior.size(); ++h) {
        const double w = prior[h] * strategy_by_hand[h][action_idx];
        posterior[h] = w;
        z += w;
    }
    if (z <= 1e-15) {
        const double u = 1.0 / static_cast<double>(prior.size());
        for (double& v : posterior) v = u;
        return posterior;
    }
    for (double& v : posterior) v /= z;
    return posterior;
}

int SampleFromPosterior(const std::vector<double>& posterior, std::mt19937& rng) {
    std::uniform_real_distribution<double> u(0.0, 1.0);
    const double x = u(rng);
    double c = 0.0;
    for (size_t i = 0; i < posterior.size(); ++i) {
        c += posterior[i];
        if (x <= c) {
            return static_cast<int>(i);
        }
    }
    return static_cast<int>(posterior.size()) - 1;
}

double MultiCallerPosteriorEv(int hero_bucket,
                              const std::vector<std::vector<double>>& caller_posteriors,
                              double hero_invest,
                              double bb_invest,
                              double dead,
                              double spr_like,
                              std::mt19937& rng,
                              int samples) {
    if (caller_posteriors.empty()) {
        return 0.0;
    }
    const int k = std::max(1, samples);
    double acc = 0.0;
    for (int t = 0; t < k; ++t) {
        double ev_min = 1e9;
        for (const auto& post : caller_posteriors) {
            const int vb = SampleFromPosterior(post, rng);
            const double ev = RealizedShowdownEv(hero_bucket, vb, hero_invest, bb_invest, dead, spr_like);
            ev_min = std::min(ev_min, ev);
        }
        acc += ev_min;
    }
    return acc / static_cast<double>(k);
}

}  // namespace

std::vector<RfiBucketResult> SolveCoRfiV2(const PreflopSolveConfig& config) {
    EnsurePreflopEquityMatrix(GTO_PREFLOP_EQUITY_SAMPLES_PER_PAIR, 20260422u);

    const std::vector<HandBucket> buckets = BuildBuckets();
    const int n = static_cast<int>(buckets.size());
    const int iterations = std::max(2000, config.iterations);
    const double open_size = config.open_sizes.empty() ? 2.5 : config.open_sizes.front();
    const double threebet_size = config.three_bet_sizes.empty() ? 9.0 : config.three_bet_sizes.front();
    const double fourbet_size = config.four_bet_sizes.empty() ? 22.0 : config.four_bet_sizes.front();
    const double open_cost = OpenOpportunityCost(open_size, config.effective_stack_bb);
    const int multiway_samples_train = std::max(1, config.v2_multiway_samples_train);
    const int multiway_samples_eval = std::max(1, config.v2_multiway_samples_eval);

    constexpr int kSeats = 3;  // BTN, SB, BB
    const std::array<double, kSeats> dead_if_fold = {1.5, 2.0, 2.5};

    // Hero root: fold/open.
    std::vector<std::array<double, 2>> hero_root_regret(static_cast<size_t>(n), {0.0, 0.0});
    std::vector<std::array<double, 2>> hero_root_sum(static_cast<size_t>(n), {0.0, 0.0});

    // Villain seat responses vs open: fold/call/3bet.
    std::array<std::vector<std::array<double, 3>>, kSeats> seat_regret{
        std::vector<std::array<double, 3>>(static_cast<size_t>(n), {0.0, 0.0, 0.0}),
        std::vector<std::array<double, 3>>(static_cast<size_t>(n), {0.0, 0.0, 0.0}),
        std::vector<std::array<double, 3>>(static_cast<size_t>(n), {0.0, 0.0, 0.0}),
    };
    std::array<std::vector<std::array<double, 3>>, kSeats> seat_sum{
        std::vector<std::array<double, 3>>(static_cast<size_t>(n), {0.0, 0.0, 0.0}),
        std::vector<std::array<double, 3>>(static_cast<size_t>(n), {0.0, 0.0, 0.0}),
        std::vector<std::array<double, 3>>(static_cast<size_t>(n), {0.0, 0.0, 0.0}),
    };

    // Hero vs seat-3bet: fold/call/4bet.
    std::array<std::vector<std::array<double, 3>>, kSeats> hero_vs3_regret{
        std::vector<std::array<double, 3>>(static_cast<size_t>(n), {0.0, 0.0, 0.0}),
        std::vector<std::array<double, 3>>(static_cast<size_t>(n), {0.0, 0.0, 0.0}),
        std::vector<std::array<double, 3>>(static_cast<size_t>(n), {0.0, 0.0, 0.0}),
    };
    std::array<std::vector<std::array<double, 3>>, kSeats> hero_vs3_sum{
        std::vector<std::array<double, 3>>(static_cast<size_t>(n), {0.0, 0.0, 0.0}),
        std::vector<std::array<double, 3>>(static_cast<size_t>(n), {0.0, 0.0, 0.0}),
        std::vector<std::array<double, 3>>(static_cast<size_t>(n), {0.0, 0.0, 0.0}),
    };

    // Seat vs 4bet: fold/call.
    std::array<std::vector<std::array<double, 2>>, kSeats> seat_vs4_regret{
        std::vector<std::array<double, 2>>(static_cast<size_t>(n), {0.0, 0.0}),
        std::vector<std::array<double, 2>>(static_cast<size_t>(n), {0.0, 0.0}),
        std::vector<std::array<double, 2>>(static_cast<size_t>(n), {0.0, 0.0}),
    };
    std::array<std::vector<std::array<double, 2>>, kSeats> seat_vs4_sum{
        std::vector<std::array<double, 2>>(static_cast<size_t>(n), {0.0, 0.0}),
        std::vector<std::array<double, 2>>(static_cast<size_t>(n), {0.0, 0.0}),
        std::vector<std::array<double, 2>>(static_cast<size_t>(n), {0.0, 0.0}),
    };

    std::mt19937 rng(20260422);
    std::uniform_int_distribution<int> dist(0, n - 1);

    for (int t = 0; t < iterations; ++t) {
        const int hh = dist(rng);

        const auto sh = RegretMatching2(hero_root_regret[static_cast<size_t>(hh)]);
        hero_root_sum[static_cast<size_t>(hh)][0] += sh[0];
        hero_root_sum[static_cast<size_t>(hh)][1] += sh[1];
        std::array<std::array<double, 3>, kSeats> sv3{};
        for (int s = 0; s < kSeats; ++s) {
            sv3[static_cast<size_t>(s)] = RegretMatching3(hero_vs3_regret[static_cast<size_t>(s)][static_cast<size_t>(hh)]);
            hero_vs3_sum[static_cast<size_t>(s)][static_cast<size_t>(hh)][0] += sv3[static_cast<size_t>(s)][0];
            hero_vs3_sum[static_cast<size_t>(s)][static_cast<size_t>(hh)][1] += sv3[static_cast<size_t>(s)][1];
            hero_vs3_sum[static_cast<size_t>(s)][static_cast<size_t>(hh)][2] += sv3[static_cast<size_t>(s)][2];
        }

        std::array<std::vector<std::array<double, 3>>, kSeats> seat_cur{
            std::vector<std::array<double, 3>>(static_cast<size_t>(n)),
            std::vector<std::array<double, 3>>(static_cast<size_t>(n)),
            std::vector<std::array<double, 3>>(static_cast<size_t>(n)),
        };
        std::array<std::vector<std::array<double, 2>>, kSeats> seat4_cur{
            std::vector<std::array<double, 2>>(static_cast<size_t>(n)),
            std::vector<std::array<double, 2>>(static_cast<size_t>(n)),
            std::vector<std::array<double, 2>>(static_cast<size_t>(n)),
        };
        for (int s = 0; s < kSeats; ++s) {
            for (int bh = 0; bh < n; ++bh) {
                const auto a = RegretMatching3(seat_regret[static_cast<size_t>(s)][static_cast<size_t>(bh)]);
                seat_cur[static_cast<size_t>(s)][static_cast<size_t>(bh)] = a;
                seat_sum[static_cast<size_t>(s)][static_cast<size_t>(bh)][0] += a[0];
                seat_sum[static_cast<size_t>(s)][static_cast<size_t>(bh)][1] += a[1];
                seat_sum[static_cast<size_t>(s)][static_cast<size_t>(bh)][2] += a[2];

                const auto a4 = RegretMatching2(seat_vs4_regret[static_cast<size_t>(s)][static_cast<size_t>(bh)]);
                seat4_cur[static_cast<size_t>(s)][static_cast<size_t>(bh)] = a4;
                seat_vs4_sum[static_cast<size_t>(s)][static_cast<size_t>(bh)][0] += a4[0];
                seat_vs4_sum[static_cast<size_t>(s)][static_cast<size_t>(bh)][1] += a4[1];
            }
        }

        std::array<std::vector<std::array<double, 3>>, kSeats> seat_avg{
            std::vector<std::array<double, 3>>(static_cast<size_t>(n)),
            std::vector<std::array<double, 3>>(static_cast<size_t>(n)),
            std::vector<std::array<double, 3>>(static_cast<size_t>(n)),
        };
        std::array<std::vector<std::array<double, 2>>, kSeats> seat4_avg{
            std::vector<std::array<double, 2>>(static_cast<size_t>(n)),
            std::vector<std::array<double, 2>>(static_cast<size_t>(n)),
            std::vector<std::array<double, 2>>(static_cast<size_t>(n)),
        };
        for (int s = 0; s < kSeats; ++s) {
            for (int h = 0; h < n; ++h) {
                const auto sum3 = seat_sum[static_cast<size_t>(s)][static_cast<size_t>(h)];
                const double z3 = sum3[0] + sum3[1] + sum3[2];
                if (z3 > 0.0) {
                    seat_avg[static_cast<size_t>(s)][static_cast<size_t>(h)] = {sum3[0] / z3, sum3[1] / z3, sum3[2] / z3};
                } else {
                    seat_avg[static_cast<size_t>(s)][static_cast<size_t>(h)] = {1.0 / 3.0, 1.0 / 3.0, 1.0 / 3.0};
                }
                const auto sum2 = seat_vs4_sum[static_cast<size_t>(s)][static_cast<size_t>(h)];
                const double z2 = sum2[0] + sum2[1];
                if (z2 > 0.0) {
                    seat4_avg[static_cast<size_t>(s)][static_cast<size_t>(h)] = {sum2[0] / z2, sum2[1] / z2};
                } else {
                    seat4_avg[static_cast<size_t>(s)][static_cast<size_t>(h)] = {0.5, 0.5};
                }
            }
        }

        const std::vector<double> prior = UniformRange(n);
        std::array<std::vector<double>, kSeats> posterior_call{
            std::vector<double>(static_cast<size_t>(n), 0.0),
            std::vector<double>(static_cast<size_t>(n), 0.0),
            std::vector<double>(static_cast<size_t>(n), 0.0),
        };
        std::array<std::vector<double>, kSeats> posterior_3bet{
            std::vector<double>(static_cast<size_t>(n), 0.0),
            std::vector<double>(static_cast<size_t>(n), 0.0),
            std::vector<double>(static_cast<size_t>(n), 0.0),
        };
        std::array<double, kSeats> p_fold{0.0, 0.0, 0.0};
        std::array<double, kSeats> p_call{0.0, 0.0, 0.0};
        std::array<double, kSeats> p_3bet{0.0, 0.0, 0.0};
        for (int s = 0; s < kSeats; ++s) {
            posterior_call[static_cast<size_t>(s)] = PropagateRange(prior, seat_avg[static_cast<size_t>(s)], 1);
            posterior_3bet[static_cast<size_t>(s)] = PropagateRange(prior, seat_avg[static_cast<size_t>(s)], 2);
            for (int h = 0; h < n; ++h) {
                const double ph = prior[static_cast<size_t>(h)];
                p_fold[static_cast<size_t>(s)] += ph * seat_avg[static_cast<size_t>(s)][static_cast<size_t>(h)][0];
                p_call[static_cast<size_t>(s)] += ph * seat_avg[static_cast<size_t>(s)][static_cast<size_t>(h)][1];
                p_3bet[static_cast<size_t>(s)] += ph * seat_avg[static_cast<size_t>(s)][static_cast<size_t>(h)][2];
            }
        }

        const double u_fold_root = 0.0;
        const double dead = 1.5;
        const double spr_open_call = std::max(0.0, (config.effective_stack_bb - open_size) / std::max(1.0, open_size));
        const double spr_vs3_call = std::max(0.0, (config.effective_stack_bb - threebet_size) / std::max(1.0, threebet_size));
        const double spr_4bet = std::max(0.0, (config.effective_stack_bb - fourbet_size) / std::max(1.0, fourbet_size));

        std::array<double, kSeats> u_call_seat{0.0, 0.0, 0.0};
        std::array<double, kSeats> u_3bet_seat{0.0, 0.0, 0.0};
        for (int s = 0; s < kSeats; ++s) {
            for (int vb = 0; vb < n; ++vb) {
                u_call_seat[static_cast<size_t>(s)] += posterior_call[static_cast<size_t>(s)][static_cast<size_t>(vb)] *
                                                       RealizedShowdownEv(hh, vb, open_size, open_size - 1.0, dead, spr_open_call);
            }
            double u_vs3_call = 0.0;
            double u_vs3_4bet = 0.0;
            const double fold_win_4b = std::max(0.0, (dead + threebet_size) - (fourbet_size - open_size));
            for (int vb = 0; vb < n; ++vb) {
                const double p = posterior_3bet[static_cast<size_t>(s)][static_cast<size_t>(vb)];
                if (p <= 1e-15) continue;
                u_vs3_call += p * RealizedShowdownEv(hh, vb, threebet_size, threebet_size, dead, spr_vs3_call);
                const auto a4 = seat4_avg[static_cast<size_t>(s)][static_cast<size_t>(vb)];
                u_vs3_4bet += p * (a4[0] * fold_win_4b +
                                   a4[1] * RealizedShowdownEv(hh, vb, fourbet_size, fourbet_size, dead, spr_4bet));
            }
            const double u_vs3_fold = -open_size;
            const auto hero_vs3 = sv3[static_cast<size_t>(s)];
            u_3bet_seat[static_cast<size_t>(s)] = hero_vs3[0] * u_vs3_fold + hero_vs3[1] * u_vs3_call + hero_vs3[2] * u_vs3_4bet;
        }

        const double u_all_fold = dead + 1.0;

        const double u_sb_call_then =
            p_fold[2] * u_call_seat[1] +
            p_call[2] * MultiCallerPosteriorEv(
                            hh,
                            {posterior_call[1], posterior_call[2]},
                            open_size,
                            open_size - 1.0,
                            dead,
                            spr_open_call,
                            rng,
                            multiway_samples_train) +
            p_3bet[2] * u_3bet_seat[2];

        const double u_btn_call_then =
            p_fold[1] * (p_fold[2] * u_call_seat[0] +
                         p_call[2] * MultiCallerPosteriorEv(
                                         hh,
                                         {posterior_call[0], posterior_call[2]},
                                         open_size,
                                         open_size - 1.0,
                                         dead,
                                         spr_open_call,
                                         rng,
                                         multiway_samples_train) +
                         p_3bet[2] * u_3bet_seat[2]) +
            p_call[1] * (p_fold[2] * MultiCallerPosteriorEv(
                                         hh,
                                         {posterior_call[0], posterior_call[1]},
                                         open_size,
                                         open_size - 1.0,
                                         dead,
                                         spr_open_call,
                                         rng,
                                         multiway_samples_train) +
                         p_call[2] * MultiCallerPosteriorEv(
                                         hh,
                                         {posterior_call[0], posterior_call[1], posterior_call[2]},
                                         open_size,
                                         open_size - 1.0,
                                         dead,
                                         spr_open_call,
                                         rng,
                                         multiway_samples_train) +
                         p_3bet[2] * u_3bet_seat[2]) +
            p_3bet[1] * u_3bet_seat[1];

        const double u_after_btn =
            p_fold[0] * (p_fold[1] * (p_fold[2] * u_all_fold + p_call[2] * u_call_seat[2] + p_3bet[2] * u_3bet_seat[2]) +
                         p_call[1] * u_sb_call_then + p_3bet[1] * u_3bet_seat[1]) +
            p_call[0] * u_btn_call_then + p_3bet[0] * u_3bet_seat[0];
        const double u_open = u_after_btn - open_cost;
        const double node_root = sh[0] * u_fold_root + sh[1] * u_open;

        hero_root_regret[static_cast<size_t>(hh)][0] += u_fold_root - node_root;
        hero_root_regret[static_cast<size_t>(hh)][1] += u_open - node_root;

        for (int s = 0; s < kSeats; ++s) {
            const double reach_to_seat =
                sh[1] * ((s == 0) ? 1.0 : (p_fold[0] * (s == 1 ? 1.0 : p_fold[1])));
            const double fold_payoff = (s == 2) ? u_all_fold : dead_if_fold[static_cast<size_t>(s)];
            for (int bh = 0; bh < n; ++bh) {
                const auto a = seat_cur[static_cast<size_t>(s)][static_cast<size_t>(bh)];
                const auto a4 = seat4_cur[static_cast<size_t>(s)][static_cast<size_t>(bh)];
                const double v_fold = -fold_payoff;
                double v_call = -RealizedShowdownEv(hh, bh, open_size, open_size - 1.0, dead, spr_open_call);
                if (s == 0) {
                    v_call = -u_btn_call_then;
                } else if (s == 1) {
                    v_call = -u_sb_call_then;
                }
                const double fold_win_4b = std::max(0.0, (dead + threebet_size) - (fourbet_size - open_size));
                const double hero_vs3_call = RealizedShowdownEv(hh, bh, threebet_size, threebet_size, dead, spr_vs3_call);
                const double hero_vs3_4bet =
                    a4[0] * fold_win_4b + a4[1] * RealizedShowdownEv(hh, bh, fourbet_size, fourbet_size, dead, spr_4bet);
                const double v_3bet = -(sv3[static_cast<size_t>(s)][0] * (-open_size) +
                                        sv3[static_cast<size_t>(s)][1] * hero_vs3_call +
                                        sv3[static_cast<size_t>(s)][2] * hero_vs3_4bet);
                const double v_node = a[0] * v_fold + a[1] * v_call + a[2] * v_3bet;
                seat_regret[static_cast<size_t>(s)][static_cast<size_t>(bh)][0] += reach_to_seat * (v_fold - v_node);
                seat_regret[static_cast<size_t>(s)][static_cast<size_t>(bh)][1] += reach_to_seat * (v_call - v_node);
                seat_regret[static_cast<size_t>(s)][static_cast<size_t>(bh)][2] += reach_to_seat * (v_3bet - v_node);

                const double v4_fold = -fold_win_4b;
                const double v4_call = -RealizedShowdownEv(hh, bh, fourbet_size, fourbet_size, dead, spr_4bet);
                const double v4_node = a4[0] * v4_fold + a4[1] * v4_call;
                const double reach_4bet = reach_to_seat * a[2] * sv3[static_cast<size_t>(s)][2];
                seat_vs4_regret[static_cast<size_t>(s)][static_cast<size_t>(bh)][0] += reach_4bet * (v4_fold - v4_node);
                seat_vs4_regret[static_cast<size_t>(s)][static_cast<size_t>(bh)][1] += reach_4bet * (v4_call - v4_node);
            }

            const double u_vs3_fold = -open_size;
            const double v3_node = sv3[static_cast<size_t>(s)][0] * u_vs3_fold +
                                   sv3[static_cast<size_t>(s)][1] * (u_3bet_seat[static_cast<size_t>(s)] - sv3[static_cast<size_t>(s)][0] * u_vs3_fold - sv3[static_cast<size_t>(s)][2] * 0.0) +
                                   sv3[static_cast<size_t>(s)][2] * (u_3bet_seat[static_cast<size_t>(s)] - sv3[static_cast<size_t>(s)][0] * u_vs3_fold - sv3[static_cast<size_t>(s)][1] * 0.0);
            // Recompute clean components to update hero vs 3bet regrets.
            double u_vs3_call = 0.0;
            double u_vs3_4bet = 0.0;
            const double fold_win_4b = std::max(0.0, (dead + threebet_size) - (fourbet_size - open_size));
            for (int vb = 0; vb < n; ++vb) {
                const double p = posterior_3bet[static_cast<size_t>(s)][static_cast<size_t>(vb)];
                if (p <= 1e-15) continue;
                u_vs3_call += p * RealizedShowdownEv(hh, vb, threebet_size, threebet_size, dead, spr_vs3_call);
                const auto a4 = seat4_avg[static_cast<size_t>(s)][static_cast<size_t>(vb)];
                u_vs3_4bet += p * (a4[0] * fold_win_4b +
                                   a4[1] * RealizedShowdownEv(hh, vb, fourbet_size, fourbet_size, dead, spr_4bet));
            }
            const double hero_node = sv3[static_cast<size_t>(s)][0] * u_vs3_fold +
                                     sv3[static_cast<size_t>(s)][1] * u_vs3_call +
                                     sv3[static_cast<size_t>(s)][2] * u_vs3_4bet;
            hero_vs3_regret[static_cast<size_t>(s)][static_cast<size_t>(hh)][0] += u_vs3_fold - hero_node;
            hero_vs3_regret[static_cast<size_t>(s)][static_cast<size_t>(hh)][1] += u_vs3_call - hero_node;
            hero_vs3_regret[static_cast<size_t>(s)][static_cast<size_t>(hh)][2] += u_vs3_4bet - hero_node;
            (void)v3_node;
        }
    }

    std::vector<RfiBucketResult> out;
    out.reserve(static_cast<size_t>(n));
    std::array<std::vector<std::array<double, 3>>, kSeats> seat_avg{
        std::vector<std::array<double, 3>>(static_cast<size_t>(n)),
        std::vector<std::array<double, 3>>(static_cast<size_t>(n)),
        std::vector<std::array<double, 3>>(static_cast<size_t>(n)),
    };
    std::array<std::vector<std::array<double, 2>>, kSeats> seat4_avg{
        std::vector<std::array<double, 2>>(static_cast<size_t>(n)),
        std::vector<std::array<double, 2>>(static_cast<size_t>(n)),
        std::vector<std::array<double, 2>>(static_cast<size_t>(n)),
    };
    for (int s = 0; s < kSeats; ++s) {
        for (int h = 0; h < n; ++h) {
            const auto sum3 = seat_sum[static_cast<size_t>(s)][static_cast<size_t>(h)];
            const double z3 = sum3[0] + sum3[1] + sum3[2];
            if (z3 > 0.0) {
                seat_avg[static_cast<size_t>(s)][static_cast<size_t>(h)] = {sum3[0] / z3, sum3[1] / z3, sum3[2] / z3};
            } else {
                seat_avg[static_cast<size_t>(s)][static_cast<size_t>(h)] = {1.0 / 3.0, 1.0 / 3.0, 1.0 / 3.0};
            }
            const auto sum2 = seat_vs4_sum[static_cast<size_t>(s)][static_cast<size_t>(h)];
            const double z2 = sum2[0] + sum2[1];
            if (z2 > 0.0) {
                seat4_avg[static_cast<size_t>(s)][static_cast<size_t>(h)] = {sum2[0] / z2, sum2[1] / z2};
            } else {
                seat4_avg[static_cast<size_t>(s)][static_cast<size_t>(h)] = {0.5, 0.5};
            }
        }
    }
    const std::vector<double> prior = UniformRange(n);
    std::array<std::vector<double>, kSeats> posterior_call{
        std::vector<double>(static_cast<size_t>(n), 0.0),
        std::vector<double>(static_cast<size_t>(n), 0.0),
        std::vector<double>(static_cast<size_t>(n), 0.0),
    };
    std::array<std::vector<double>, kSeats> posterior_3bet{
        std::vector<double>(static_cast<size_t>(n), 0.0),
        std::vector<double>(static_cast<size_t>(n), 0.0),
        std::vector<double>(static_cast<size_t>(n), 0.0),
    };
    std::array<double, kSeats> p_fold{0.0, 0.0, 0.0};
    std::array<double, kSeats> p_call{0.0, 0.0, 0.0};
    std::array<double, kSeats> p_3bet{0.0, 0.0, 0.0};
    for (int s = 0; s < kSeats; ++s) {
        posterior_call[static_cast<size_t>(s)] = PropagateRange(prior, seat_avg[static_cast<size_t>(s)], 1);
        posterior_3bet[static_cast<size_t>(s)] = PropagateRange(prior, seat_avg[static_cast<size_t>(s)], 2);
        for (int h = 0; h < n; ++h) {
            const double ph = prior[static_cast<size_t>(h)];
            p_fold[static_cast<size_t>(s)] += ph * seat_avg[static_cast<size_t>(s)][static_cast<size_t>(h)][0];
            p_call[static_cast<size_t>(s)] += ph * seat_avg[static_cast<size_t>(s)][static_cast<size_t>(h)][1];
            p_3bet[static_cast<size_t>(s)] += ph * seat_avg[static_cast<size_t>(s)][static_cast<size_t>(h)][2];
        }
    }

    for (int i = 0; i < n; ++i) {
        const auto sum = hero_root_sum[static_cast<size_t>(i)];
        const double total = sum[0] + sum[1];
        const double p_open = (total > 0.0) ? (sum[1] / total) : 0.5;

        const double dead = 1.5;
        const double spr_open_call = std::max(0.0, (config.effective_stack_bb - open_size) / std::max(1.0, open_size));
        const double spr_vs3_call = std::max(0.0, (config.effective_stack_bb - threebet_size) / std::max(1.0, threebet_size));
        const double spr_4bet = std::max(0.0, (config.effective_stack_bb - fourbet_size) / std::max(1.0, fourbet_size));
        const double fold_win_4b = std::max(0.0, (dead + threebet_size) - (fourbet_size - open_size));

        std::array<double, kSeats> seat_call_ev{0.0, 0.0, 0.0};
        std::array<double, kSeats> seat_3bet_ev{0.0, 0.0, 0.0};
        for (int s = 0; s < kSeats; ++s) {
            std::array<double, 3> hv3 = hero_vs3_sum[static_cast<size_t>(s)][static_cast<size_t>(i)];
            const double zh = hv3[0] + hv3[1] + hv3[2];
            if (zh > 0.0) {
                hv3 = {hv3[0] / zh, hv3[1] / zh, hv3[2] / zh};
            } else {
                hv3 = {1.0 / 3.0, 1.0 / 3.0, 1.0 / 3.0};
            }
            double u_call = 0.0;
            double u_vs3_call = 0.0;
            double u_vs3_4bet = 0.0;
            for (int bh = 0; bh < n; ++bh) {
                u_call += posterior_call[static_cast<size_t>(s)][static_cast<size_t>(bh)] *
                          RealizedShowdownEv(i, bh, open_size, open_size - 1.0, dead, spr_open_call);
                u_vs3_call += posterior_3bet[static_cast<size_t>(s)][static_cast<size_t>(bh)] *
                              RealizedShowdownEv(i, bh, threebet_size, threebet_size, dead, spr_vs3_call);
                const auto a4 = seat4_avg[static_cast<size_t>(s)][static_cast<size_t>(bh)];
                u_vs3_4bet += posterior_3bet[static_cast<size_t>(s)][static_cast<size_t>(bh)] *
                              (a4[0] * fold_win_4b +
                               a4[1] * RealizedShowdownEv(i, bh, fourbet_size, fourbet_size, dead, spr_4bet));
            }
            seat_call_ev[static_cast<size_t>(s)] = u_call;
            seat_3bet_ev[static_cast<size_t>(s)] =
                hv3[0] * (-open_size) + hv3[1] * u_vs3_call + hv3[2] * u_vs3_4bet;
        }

        std::mt19937 eval_rng(20260423u + static_cast<uint32_t>(i));
        const double u_all_fold = dead + 1.0;
        const double ev_sb_call_then =
            p_fold[2] * seat_call_ev[1] +
            p_call[2] * MultiCallerPosteriorEv(
                            i,
                            {posterior_call[1], posterior_call[2]},
                            open_size,
                            open_size - 1.0,
                            dead,
                            spr_open_call,
                            eval_rng,
                            multiway_samples_eval) +
            p_3bet[2] * seat_3bet_ev[2];
        const double ev_btn_call_then =
            p_fold[1] * (p_fold[2] * seat_call_ev[0] +
                         p_call[2] * MultiCallerPosteriorEv(
                                         i,
                                         {posterior_call[0], posterior_call[2]},
                                         open_size,
                                         open_size - 1.0,
                                         dead,
                                         spr_open_call,
                                         eval_rng,
                                         multiway_samples_eval) +
                         p_3bet[2] * seat_3bet_ev[2]) +
            p_call[1] * (p_fold[2] * MultiCallerPosteriorEv(
                                         i,
                                         {posterior_call[0], posterior_call[1]},
                                         open_size,
                                         open_size - 1.0,
                                         dead,
                                         spr_open_call,
                                         eval_rng,
                                         multiway_samples_eval) +
                         p_call[2] * MultiCallerPosteriorEv(
                                         i,
                                         {posterior_call[0], posterior_call[1], posterior_call[2]},
                                         open_size,
                                         open_size - 1.0,
                                         dead,
                                         spr_open_call,
                                         eval_rng,
                                         multiway_samples_eval) +
                         p_3bet[2] * seat_3bet_ev[2]) +
            p_3bet[1] * seat_3bet_ev[1];
        const double ev_open =
            p_fold[0] * (p_fold[1] * (p_fold[2] * u_all_fold + p_call[2] * seat_call_ev[2] + p_3bet[2] * seat_3bet_ev[2]) +
                         p_call[1] * ev_sb_call_then + p_3bet[1] * seat_3bet_ev[1]) +
            p_call[0] * ev_btn_call_then + p_3bet[0] * seat_3bet_ev[0] - open_cost;
        out.push_back({buckets[static_cast<size_t>(i)].label, p_open, p_open * ev_open});
    }
    return out;
}

void RunPreflopV2(const PreflopSolveConfig& config,
                  const std::string& position,
                  const std::string& html_path,
                  const std::string& csv_path,
                  bool write_csv) {
    const std::vector<RfiBucketResult> solved = SolveCoRfiV2(config);
    double overall_rfi = 0.0;
    for (const auto& r : solved) {
        overall_rfi += r.raise_probability;
    }
    if (!solved.empty()) {
        overall_rfi /= static_cast<double>(solved.size());
    }

    std::unordered_map<std::string, const RfiBucketResult*> by_label;
    by_label.reserve(solved.size());
    for (const auto& r : solved) {
        by_label[r.label] = &r;
    }
    auto warn_if = [&](bool cond, const std::string& msg) {
        if (cond) {
            std::cerr << "V2 sanity warning: " << msg << "\n";
        }
    };
    if (by_label.count("A2s") && by_label.count("A2o")) {
        warn_if(by_label["A2s"]->raise_probability + 1e-6 < by_label["A2o"]->raise_probability, "A2s should be >= A2o");
    }
    if (by_label.count("KTs") && by_label.count("KTo")) {
        warn_if(by_label["KTs"]->raise_probability + 1e-6 < by_label["KTo"]->raise_probability, "KTs should be >= KTo");
    }
    if (by_label.count("A2o")) {
        warn_if(by_label["A2o"]->raise_probability > 0.70, "A2o raise probability > 70%");
    }
    std::cout << "V2 summary: overall_rfi=" << (overall_rfi * 100.0) << "%\n";

    const std::string html = BuildPreflopRfiHeatmapHtml(config, position, solved);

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
        csv << BuildPreflopCsvBootstrapRow(config) << "\n";
        const std::vector<std::string> rows = GenerateRfiCsvRows(config, position, solved);
        for (const auto& row : rows) {
            csv << row << "\n";
        }
    }
}

}  // namespace gto::v2

