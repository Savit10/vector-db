cmake_minimum_required(VERSION 3.16)
project(vectordb CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_EXPORT_COMPILE_COMMANDS ON)

if(NOT CMAKE_BUILD_TYPE)
  set(CMAKE_BUILD_TYPE Release)
endif()

add_compile_options(-Wall -Wextra -Wpedantic)
set(CMAKE_CXX_FLAGS_RELEASE "-O3 -march=native")

# Every .cpp in src/ goes into the library; CONFIGURE_DEPENDS re-scans when files are added.
file(GLOB VDB_SOURCES CONFIGURE_DEPENDS ${CMAKE_SOURCE_DIR}/src/*.cpp)
add_library(vdb ${VDB_SOURCES})
target_include_directories(vdb PUBLIC include)

enable_testing()
add_executable(test_flat_index tests/test_flat_index.cpp)
target_link_libraries(test_flat_index PRIVATE vdb)
add_test(NAME flat_index COMMAND test_flat_index)

add_executable(bench_flat bench/bench_flat.cpp)
target_link_libraries(bench_flat PRIVATE vdb)

# search_batch: these targets compile only once FlatIndex::search_batch exists.
add_executable(test_search_batch tests/test_search_batch.cpp)
target_link_libraries(test_search_batch PRIVATE vdb)
add_test(NAME search_batch COMMAND test_search_batch)

add_executable(bench_batch bench/bench_batch.cpp)
target_link_libraries(bench_batch PRIVATE vdb)

# Step 3: recall harness on SIFT1M (run scripts/download_sift.sh first).
add_executable(test_eval tests/test_eval.cpp)
target_link_libraries(test_eval PRIVATE vdb)
add_test(NAME eval COMMAND test_eval)

add_executable(bench_sift bench/bench_sift.cpp)
target_link_libraries(bench_sift PRIVATE vdb)

# Step 4: IVF. The test target appears once include/vdb/ivf_index.h exists
# (re-run `cmake -S . -B build` after creating it). bench_sift adds IVF rows
# automatically via __has_include.
if(EXISTS ${CMAKE_SOURCE_DIR}/include/vdb/ivf_index.h)
  add_executable(test_ivf_index tests/test_ivf_index.cpp)
  target_link_libraries(test_ivf_index PRIVATE vdb)
  add_test(NAME ivf_index COMMAND test_ivf_index)
endif()

# Step 4b: clustering (Lloyd vs e-means) for the IVF coarse quantizer.
add_executable(test_clustering tests/test_clustering.cpp)
target_link_libraries(test_clustering PRIVATE vdb)
add_test(NAME clustering COMMAND test_clustering)
