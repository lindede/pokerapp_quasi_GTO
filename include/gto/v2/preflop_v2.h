#pragma once

#include "../preflop_config.h"

#include <string>
#include <vector>

namespace gto::v2 {

std::vector<RfiBucketResult> SolveCoRfiV2(const PreflopSolveConfig& config);

void RunPreflopV2(const PreflopSolveConfig& config,
                  const std::string& position,
                  const std::string& html_path,
                  const std::string& csv_path,
                  bool write_csv);

}  // namespace gto::v2

