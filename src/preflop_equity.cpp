#include "../include/gto/preflop_equity.h"

#include <algorithm>
#include <array>
#include <cstdint>
#include <iostream>
#include <mutex>
#include <random>
#include <unordered_map>
#include <utility>
#include <vector>

namespace gto {

namespace {

constexpr int kBuckets = 169;

int popcount64(uint64_t x) {
    int n = 0;
    while (x != 0ULL) {
        n += static_cast<int>(x & 1ULL);
        x >>= 1;
    }
    return n;
}

struct FiveEval {
    uint8_t cat;  // 8 straight flush .. 0 high card
    std::array<uint8_t, 5> k{};

    bool operator<(const FiveEval& o) const {
        if (cat != o.cat) {
            return cat < o.cat;
        }
        for (int i = 0; i < 5; ++i) {
            if (k[i] != o.k[i]) {
                return k[i] < o.k[i];
            }
        }
        return false;
    }
};

inline uint8_t strength_from_id(uint8_t id) {
    const int r = id / 4;
    return static_cast<uint8_t>(12 - r);
}

inline uint8_t suit_from_id(uint8_t id) {
    return static_cast<uint8_t>(id % 4);
}

FiveEval worst_eval() {
    return {0, {0, 0, 0, 0, 0}};
}

FiveEval eval5(const std::array<uint8_t, 5>& ids) {
    std::array<uint8_t, 5> sr{};
    std::array<uint8_t, 5> su{};
    for (int i = 0; i < 5; ++i) {
        sr[i] = strength_from_id(ids[i]);
        su[i] = suit_from_id(ids[i]);
    }

    const bool flush = (su[0] == su[1] && su[0] == su[2] && su[0] == su[3] && su[0] == su[4]);

    std::array<uint8_t, 5> sorted = sr;
    std::sort(sorted.begin(), sorted.end(), std::greater<uint8_t>());

    std::array<uint8_t, 5> uniq{};
    int nu = 0;
    for (int i = 0; i < 5; ++i) {
        const uint8_t v = sorted[static_cast<size_t>(i)];
        if (nu == 0 || uniq[static_cast<size_t>(nu - 1)] != v) {
            uniq[static_cast<size_t>(nu++)] = v;
        }
    }

    int freq[13] = {};
    for (int i = 0; i < 5; ++i) {
        ++freq[sr[i]];
    }

    bool straight = false;
    uint8_t straight_high = 0;
    if (nu == 5) {
        const bool wheel =
            (uniq[0] == 12 && uniq[1] == 3 && uniq[2] == 2 && uniq[3] == 1 && uniq[4] == 0);
        if (wheel) {
            straight = true;
            straight_high = 3;
        } else if (uniq[0] - uniq[4] == 4) {
            straight = true;
            straight_high = uniq[0];
        }
    }

    if (flush && straight) {
        return {8, {straight_high, 0, 0, 0, 0}};
    }

    int quad_rank = -1;
    int trip_rank = -1;
    int pair_ranks[2] = {-1, -1};
    int pair_count = 0;
    for (int r = 12; r >= 0; --r) {
        if (freq[r] == 4) {
            quad_rank = r;
        } else if (freq[r] == 3) {
            trip_rank = r;
        } else if (freq[r] == 2) {
            if (pair_count < 2) {
                pair_ranks[pair_count++] = r;
            }
        }
    }

    if (quad_rank >= 0) {
        uint8_t kicker = 0;
        for (int r = 12; r >= 0; --r) {
            if (freq[r] == 1) {
                kicker = static_cast<uint8_t>(r);
                break;
            }
        }
        return {7, {static_cast<uint8_t>(quad_rank), kicker, 0, 0, 0}};
    }

    if (trip_rank >= 0 && pair_count >= 1) {
        const int pr = pair_ranks[0];
        return {6, {static_cast<uint8_t>(trip_rank), static_cast<uint8_t>(pr), 0, 0, 0}};
    }

    if (flush) {
        return {5, sorted};
    }

    if (straight) {
        return {4, {straight_high, 0, 0, 0, 0}};
    }

    if (trip_rank >= 0) {
        std::array<uint8_t, 5> out{};
        out[0] = static_cast<uint8_t>(trip_rank);
        int idx = 1;
        for (int r = 12; r >= 0 && idx < 5; --r) {
            if (freq[r] == 1) {
                out[idx++] = static_cast<uint8_t>(r);
            }
        }
        return {3, out};
    }

    if (pair_count == 2) {
        const int hi = std::max(pair_ranks[0], pair_ranks[1]);
        const int lo = std::min(pair_ranks[0], pair_ranks[1]);
        uint8_t kick = 0;
        for (int r = 12; r >= 0; --r) {
            if (freq[r] == 1) {
                kick = static_cast<uint8_t>(r);
                break;
            }
        }
        return {2, {static_cast<uint8_t>(hi), static_cast<uint8_t>(lo), kick, 0, 0}};
    }

    if (pair_count == 1) {
        const int pr = pair_ranks[0];
        std::array<uint8_t, 5> out{};
        out[0] = static_cast<uint8_t>(pr);
        int idx = 1;
        for (int r = 12; r >= 0 && idx < 5; --r) {
            if (freq[r] == 1) {
                out[idx++] = static_cast<uint8_t>(r);
            }
        }
        return {1, out};
    }

    return {0, sorted};
}

FiveEval best_of_seven(const std::array<uint8_t, 7>& ids) {
    FiveEval best = worst_eval();
    std::array<uint8_t, 5> pick{};
    for (int a = 0; a < 7; ++a) {
        for (int b = a + 1; b < 7; ++b) {
            int p = 0;
            for (int c = 0; c < 7; ++c) {
                if (c == a || c == b) {
                    continue;
                }
                pick[static_cast<size_t>(p++)] = ids[static_cast<size_t>(c)];
            }
            const FiveEval e = eval5(pick);
            if (best < e) {
                best = e;
            }
        }
    }
    return best;
}

void decode_bucket(int idx, int& hi, int& lo, bool& pair, bool& suited) {
    const int i = idx / 13;
    const int j = idx % 13;
    pair = (i == j);
    suited = (i < j);
    hi = std::min(i, j);
    lo = std::max(i, j);
}

void build_combos_for_bucket(int idx, std::vector<std::pair<uint8_t, uint8_t>>& out) {
    out.clear();
    int hi = 0;
    int lo = 0;
    bool pair = false;
    bool suited = false;
    decode_bucket(idx, hi, lo, pair, suited);

    auto push_sorted = [&out](int c1, int c2) {
        if (c1 > c2) {
            std::swap(c1, c2);
        }
        out.push_back({static_cast<uint8_t>(c1), static_cast<uint8_t>(c2)});
    };

    if (pair) {
        const int r = hi;
        for (int s1 = 0; s1 < 4; ++s1) {
            for (int s2 = s1 + 1; s2 < 4; ++s2) {
                push_sorted(r * 4 + s1, r * 4 + s2);
            }
        }
        return;
    }
    if (suited) {
        for (int s = 0; s < 4; ++s) {
            push_sorted(hi * 4 + s, lo * 4 + s);
        }
        return;
    }
    for (int s1 = 0; s1 < 4; ++s1) {
        for (int s2 = 0; s2 < 4; ++s2) {
            if (s1 != s2) {
                push_sorted(hi * 4 + s1, lo * 4 + s2);
            }
        }
    }
}

double sample_equity_between_buckets(const std::vector<std::pair<uint8_t, uint8_t>>& hero_combos,
                                     const std::vector<std::pair<uint8_t, uint8_t>>& vil_combos,
                                     std::mt19937& rng,
                                     int samples) {
    if (hero_combos.empty() || vil_combos.empty()) {
        return 0.5;
    }

    std::uniform_int_distribution<int> dh(0, static_cast<int>(hero_combos.size()) - 1);
    std::uniform_int_distribution<int> dv(0, static_cast<int>(vil_combos.size()) - 1);

    int wins = 0;
    int ties = 0;
    int used_trials = 0;
    int attempts = 0;
    const int max_attempts = std::max(samples * 400, samples + 1);

    std::array<int, 48> remaining{};

    while (used_trials < samples && attempts < max_attempts) {
        ++attempts;
        const auto& h = hero_combos[static_cast<size_t>(dh(rng))];
        const auto& v = vil_combos[static_cast<size_t>(dv(rng))];
        const uint64_t mask =
            (1ULL << h.first) | (1ULL << h.second) | (1ULL << v.first) | (1ULL << v.second);
        if (popcount64(mask) != 4) {
            continue;
        }

        int n = 0;
        for (int c = 0; c < 52; ++c) {
            if ((mask & (1ULL << c)) == 0ULL) {
                remaining[static_cast<size_t>(n++)] = c;
            }
        }

        for (int i = 0; i < 5; ++i) {
            std::uniform_int_distribution<int> pick_idx(i, n - 1);
            const int j = pick_idx(rng);
            std::swap(remaining[static_cast<size_t>(i)], remaining[static_cast<size_t>(j)]);
        }

        std::array<uint8_t, 7> hero_ids{h.first, h.second};
        std::array<uint8_t, 7> vil_ids{v.first, v.second};
        for (int i = 0; i < 5; ++i) {
            const uint8_t card = static_cast<uint8_t>(remaining[static_cast<size_t>(i)]);
            hero_ids[static_cast<size_t>(i + 2)] = card;
            vil_ids[static_cast<size_t>(i + 2)] = card;
        }

        const FiveEval eh = best_of_seven(hero_ids);
        const FiveEval ev = best_of_seven(vil_ids);
        if (eh < ev) {
            // loss
        } else if (ev < eh) {
            ++wins;
        } else {
            ++ties;
        }
        ++used_trials;
    }

    if (used_trials == 0) {
        return 0.5;
    }
    return (static_cast<double>(wins) + 0.5 * static_cast<double>(ties)) / static_cast<double>(used_trials);
}

std::vector<std::vector<std::pair<uint8_t, uint8_t>>> g_combos;
std::vector<double> g_equity;
std::unordered_map<uint64_t, double> g_multiway_equity_cache;
bool g_ready = false;
int g_multiway_samples = 96;
uint64_t g_multiway_cache_hits = 0;
uint64_t g_multiway_cache_misses = 0;
std::mutex g_multiway_cache_mutex;

}  // namespace

void EnsurePreflopEquityMatrix(const int samples_per_pair, const uint32_t seed) {
    if (g_ready) {
        return;
    }

    g_combos.resize(static_cast<size_t>(kBuckets));
    for (int i = 0; i < kBuckets; ++i) {
        build_combos_for_bucket(i, g_combos[static_cast<size_t>(i)]);
    }

    std::cerr << "Building 169x169 preflop equity matrix (" << samples_per_pair << " samples/pair)...\n";

    g_equity.assign(static_cast<size_t>(kBuckets * kBuckets), 0.5);
    std::mt19937 rng(seed ? seed : 0xC0FFEEu);

    for (int bi = 0; bi < kBuckets; ++bi) {
        for (int bj = 0; bj < kBuckets; ++bj) {
            const double eq = sample_equity_between_buckets(g_combos[static_cast<size_t>(bi)],
                                                            g_combos[static_cast<size_t>(bj)], rng, samples_per_pair);
            g_equity[static_cast<size_t>(bi * kBuckets + bj)] = eq;
        }
    }

    g_ready = true;
    std::cerr << "Preflop equity matrix ready.\n";
}

void SetMultiwayEquitySamples(const int samples) {
    std::lock_guard<std::mutex> lock(g_multiway_cache_mutex);
    g_multiway_samples = std::max(1, samples);
    g_multiway_equity_cache.clear();
}

void ResetMultiwayEquityCacheStats() {
    std::lock_guard<std::mutex> lock(g_multiway_cache_mutex);
    g_multiway_cache_hits = 0;
    g_multiway_cache_misses = 0;
}

uint64_t GetMultiwayEquityCacheHits() {
    std::lock_guard<std::mutex> lock(g_multiway_cache_mutex);
    return g_multiway_cache_hits;
}

uint64_t GetMultiwayEquityCacheMisses() {
    std::lock_guard<std::mutex> lock(g_multiway_cache_mutex);
    return g_multiway_cache_misses;
}

double PreflopEquityHero169(const int hero_bucket, const int villain_bucket) {
    if (!g_ready) {
        EnsurePreflopEquityMatrix(GTO_PREFLOP_EQUITY_SAMPLES_PER_PAIR, 0xC0FFEEu);
    }
    if (hero_bucket < 0 || hero_bucket >= kBuckets || villain_bucket < 0 || villain_bucket >= kBuckets) {
        return 0.5;
    }
    return g_equity[static_cast<size_t>(hero_bucket * kBuckets + villain_bucket)];
}

double MultiwayEquityHero169(const int hero_bucket,
                             const int btn_bucket,
                             const int sb_bucket,
                             const int bb_bucket,
                             const int caller_mask) {
    if (!g_ready) {
        EnsurePreflopEquityMatrix(GTO_PREFLOP_EQUITY_SAMPLES_PER_PAIR, 0xC0FFEEu);
    }
    if (hero_bucket < 0 || hero_bucket >= kBuckets || btn_bucket < 0 || btn_bucket >= kBuckets ||
        sb_bucket < 0 || sb_bucket >= kBuckets || bb_bucket < 0 || bb_bucket >= kBuckets) {
        return 0.5;
    }
    if (caller_mask == 0) {
        return 1.0;
    }

    const uint64_t key = (static_cast<uint64_t>(hero_bucket) << 24) |
                         (static_cast<uint64_t>(btn_bucket) << 16) |
                         (static_cast<uint64_t>(sb_bucket) << 8) |
                         static_cast<uint64_t>(bb_bucket) |
                         (static_cast<uint64_t>(caller_mask) << 32);
    {
        std::lock_guard<std::mutex> lock(g_multiway_cache_mutex);
        auto it = g_multiway_equity_cache.find(key);
        if (it != g_multiway_equity_cache.end()) {
            g_multiway_cache_hits += 1;
            return it->second;
        }
        g_multiway_cache_misses += 1;
    }

    std::mt19937 rng(static_cast<uint32_t>(0xBADC0DEu ^ static_cast<uint32_t>(key) ^
                                           static_cast<uint32_t>(key >> 32)));

    const auto& hero_combos = g_combos[static_cast<size_t>(hero_bucket)];
    const auto& btn_combos = g_combos[static_cast<size_t>(btn_bucket)];
    const auto& sb_combos = g_combos[static_cast<size_t>(sb_bucket)];
    const auto& bb_combos = g_combos[static_cast<size_t>(bb_bucket)];

    std::uniform_int_distribution<int> dhero(0, static_cast<int>(hero_combos.size()) - 1);
    std::uniform_int_distribution<int> dbtn(0, static_cast<int>(btn_combos.size()) - 1);
    std::uniform_int_distribution<int> dsb(0, static_cast<int>(sb_combos.size()) - 1);
    std::uniform_int_distribution<int> dbb(0, static_cast<int>(bb_combos.size()) - 1);

    const int kSamples = std::max(1, g_multiway_samples);
    const int kMaxAttempts = kSamples * 120;

    int used = 0;
    double hero_share_sum = 0.0;
    std::array<int, 52> remaining{};

    for (int attempt = 0; attempt < kMaxAttempts && used < kSamples; ++attempt) {
        const auto h = hero_combos[static_cast<size_t>(dhero(rng))];
        const auto b = btn_combos[static_cast<size_t>(dbtn(rng))];
        const auto s = sb_combos[static_cast<size_t>(dsb(rng))];
        const auto bb = bb_combos[static_cast<size_t>(dbb(rng))];

        uint64_t mask = (1ULL << h.first) | (1ULL << h.second);
        if ((caller_mask & 1) != 0) {
            mask |= (1ULL << b.first) | (1ULL << b.second);
        }
        if ((caller_mask & 2) != 0) {
            mask |= (1ULL << s.first) | (1ULL << s.second);
        }
        if ((caller_mask & 4) != 0) {
            mask |= (1ULL << bb.first) | (1ULL << bb.second);
        }

        const int players = 1 + (((caller_mask & 1) != 0) ? 1 : 0) + (((caller_mask & 2) != 0) ? 1 : 0) +
                            (((caller_mask & 4) != 0) ? 1 : 0);
        if (popcount64(mask) != players * 2) {
            continue;
        }

        int n = 0;
        for (int c = 0; c < 52; ++c) {
            if ((mask & (1ULL << c)) == 0ULL) {
                remaining[static_cast<size_t>(n++)] = c;
            }
        }
        for (int i = 0; i < 5; ++i) {
            std::uniform_int_distribution<int> pick_idx(i, n - 1);
            const int j = pick_idx(rng);
            std::swap(remaining[static_cast<size_t>(i)], remaining[static_cast<size_t>(j)]);
        }

        std::array<uint8_t, 7> hero_ids{h.first, h.second};
        std::array<uint8_t, 7> btn_ids{b.first, b.second};
        std::array<uint8_t, 7> sb_ids{s.first, s.second};
        std::array<uint8_t, 7> bb_ids{bb.first, bb.second};
        for (int i = 0; i < 5; ++i) {
            const uint8_t c = static_cast<uint8_t>(remaining[static_cast<size_t>(i)]);
            hero_ids[static_cast<size_t>(i + 2)] = c;
            btn_ids[static_cast<size_t>(i + 2)] = c;
            sb_ids[static_cast<size_t>(i + 2)] = c;
            bb_ids[static_cast<size_t>(i + 2)] = c;
        }

        const FiveEval eh = best_of_seven(hero_ids);
        std::vector<FiveEval> evals;
        evals.reserve(4);
        evals.push_back(eh);
        if ((caller_mask & 1) != 0) {
            evals.push_back(best_of_seven(btn_ids));
        }
        if ((caller_mask & 2) != 0) {
            evals.push_back(best_of_seven(sb_ids));
        }
        if ((caller_mask & 4) != 0) {
            evals.push_back(best_of_seven(bb_ids));
        }
        FiveEval best = evals[0];
        for (size_t i = 1; i < evals.size(); ++i) {
            if (best < evals[i]) {
                best = evals[i];
            }
        }
        if (!(eh < best) && !(best < eh)) {
            int winners = 0;
            for (const auto& e : evals) {
                if (!(e < best) && !(best < e)) {
                    ++winners;
                }
            }
            hero_share_sum += 1.0 / static_cast<double>(std::max(1, winners));
        }
        ++used;
    }

    const double eq = (used > 0) ? (hero_share_sum / static_cast<double>(used)) : 0.5;
    {
        std::lock_guard<std::mutex> lock(g_multiway_cache_mutex);
        g_multiway_equity_cache.emplace(key, eq);
    }
    return eq;
}

}  // namespace gto
