#pragma once

#include "../preflop_config.h"
#include "config.h"

#include <string>
#include <vector>

namespace gto::v3 {

std::vector<RfiBucketResult> SolvePreflopV3(const V3Config& config);

void RunPreflopV3(const V3Config& config,
                  const std::string& html_path,
                  const std::string& csv_path,
                  bool write_csv);

}  // namespace gto::v3

