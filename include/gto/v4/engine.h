#pragma once

#include "actions.h"

namespace gto::v4 {

struct ExecutionPlan {
    int expanded_nodes = 0;
    int terminal_nodes = 0;
    int max_depth_reached = 0;
};

ExecutionPlan BuildExecutionPlan(const V4Config& config);

}  // namespace gto::v4

