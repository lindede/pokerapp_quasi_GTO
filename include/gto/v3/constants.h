#pragma once

namespace gto::v3::constants {

constexpr int kDefaultIterations = 64;
constexpr int kDefaultMaxDecisionLayers = 6;
constexpr int kMinDecisionLayers = 1;
constexpr int kMaxDecisionLayers = 8;
constexpr bool kDefaultDecisionLayerOnRaiseOnly = true;

constexpr int kDefaultMaxBettingRounds = 3;
constexpr int kMinBettingRounds = 1;
constexpr int kMaxBettingRounds = 8;

constexpr int kDefaultMultiwaySamplesTrain = 128;
constexpr int kDefaultMultiwaySamplesEval = 256;
constexpr int kMinMultiwaySamples = 1;

constexpr int kDefaultTraversalMultiplier = 1;
constexpr int kMinTraversalMultiplier = 1;
constexpr int kMaxTraversalMultiplier = 16;

constexpr int kDefaultEvalRolloutsPerBucket = 48;
constexpr int kMinEvalRolloutsPerBucket = 1;
constexpr int kMaxEvalRolloutsPerBucket = 256;

constexpr const char* kDefaultHeroPosition = "CO";
constexpr const char* kDefaultHtmlOutput = "preflop_chart_v3.html";

}  // namespace gto::v3::constants

