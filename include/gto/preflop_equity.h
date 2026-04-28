#pragma once

#include <cstdint>

namespace gto {

// Higher = more accurate table, slower first-time build (~169^2 × samples MC showdowns).
#ifndef GTO_PREFLOP_EQUITY_SAMPLES_PER_PAIR
#define GTO_PREFLOP_EQUITY_SAMPLES_PER_PAIR 160
#endif

// Builds (once) a 169×169 hero-equity table: P(hero wins + 0.5 tie | disjoint combos).
void EnsurePreflopEquityMatrix(int samples_per_pair = GTO_PREFLOP_EQUITY_SAMPLES_PER_PAIR,
                               uint32_t seed = 0xC0FFEEu);

// Hero bucket index 0..168 (same layout as build_169_buckets row-major 13×13).
double PreflopEquityHero169(int hero_bucket, int villain_bucket);

// caller_mask bits: BTN=1, SB=2, BB=4.
// Returns hero equity share in multiway all-in simulation under disjoint combos.
void SetMultiwayEquitySamples(int samples);
void ResetMultiwayEquityCacheStats();
uint64_t GetMultiwayEquityCacheHits();
uint64_t GetMultiwayEquityCacheMisses();

double MultiwayEquityHero169(int hero_bucket,
                             int btn_bucket,
                             int sb_bucket,
                             int bb_bucket,
                             int caller_mask);

}  // namespace gto
