cmake_minimum_required(VERSION 3.20)
project(gto_m1 LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)
set(CMAKE_EXPORT_COMPILE_COMMANDS ON)

add_executable(gto_m1
    src/main.cpp
    src/kuhn_state.cpp
    src/cfr_trainer.cpp
    src/leduc_trainer.cpp
    src/preflop_config.cpp
    src/preflop_equity.cpp
    src/v2/preflop_v2.cpp
    src/v3/config.cpp
    src/v3/state.cpp
    src/v3/actions.cpp
    src/v3/engine.cpp
    src/v3/solver.cpp
    src/v4/config.cpp
    src/v4/state.cpp
    src/v4/actions.cpp
    src/v4/engine.cpp
    src/v4/solver.cpp
)

target_include_directories(gto_m1 PRIVATE include)
