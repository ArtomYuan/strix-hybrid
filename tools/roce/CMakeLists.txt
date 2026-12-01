# tools/roce/CMakeLists.txt — mirror of the Makefile for CMake users.
cmake_minimum_required(VERSION 3.16)
project(roce_transport CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

find_package(PkgConfig REQUIRED)
pkg_check_modules(IBVERBS REQUIRED libibverbs)

add_library(roce_transport STATIC verbs.cpp mem.cpp rail.cpp ops.cpp)
target_include_directories(roce_transport PUBLIC ${CMAKE_CURRENT_SOURCE_DIR})
target_compile_options(roce_transport PRIVATE -Wall -Wextra)
target_include_directories(roce_transport PUBLIC ${IBVERBS_INCLUDE_DIRS})
target_link_libraries(roce_transport PUBLIC ${IBVERBS_LIBRARIES})

add_executable(roce-test test.cpp)
target_link_libraries(roce-test PRIVATE roce_transport)

add_executable(roce-bench bench.cpp)
target_link_libraries(roce-bench PRIVATE roce_transport)
