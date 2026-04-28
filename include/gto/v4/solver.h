#pragma once

#include "../preflop_config.h"
#include "config.h"

#include <string>
#include <vector>

namespace gto::v4 {

std::vector<RfiBucketResult> SolvePreflopV4(const V4Config& config);

void RunPreflopV4(const V4Config& config,
                  const std::string& html_path,
                  const std::string& csv_path,
                  bool write_csv);

}  // namespace gto::v4

