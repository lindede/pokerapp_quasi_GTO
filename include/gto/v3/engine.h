#pragma once

#include "actions.h"

namespace gto::v3 {

struct ExecutionPlan {
    int expanded_nodes = 0;
    int terminal_nodes = 0;
    int max_depth_reached = 0;
};

ExecutionPlan BuildExecutionPlan(const V3Config& config);

}  // namespace gto::v3

