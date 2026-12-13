cmake_minimum_required(VERSION 3.16)
project(pairs_kalman CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
if(NOT CMAKE_BUILD_TYPE)
  set(CMAKE_BUILD_TYPE Release)
endif()
# -ffp-contract=off: no fused multiply-add, so results match Python/NumPy to ~1e-12
add_compile_options(-Wall -Wextra -Wpedantic -ffp-contract=off)

add_executable(kalman_cli kalman_cli.cpp)
add_executable(test_kalman test_kalman.cpp)

enable_testing()
add_test(NAME kalman_unit_tests COMMAND test_kalman)
