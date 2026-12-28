cmake_minimum_required(VERSION 3.21)
project(lfdb VERSION 0.1.0 LANGUAGES CXX)

find_package(Threads REQUIRED)

add_library(lfdb INTERFACE)
add_library(lfdb::lfdb ALIAS lfdb)
target_include_directories(lfdb INTERFACE "${CMAKE_CURRENT_SOURCE_DIR}/include")
target_compile_features(lfdb INTERFACE cxx_std_20)
target_link_libraries(lfdb INTERFACE Threads::Threads)

option(LFDB_BUILD_TOOLS "Build the interactive LFDB shell" ${PROJECT_IS_TOP_LEVEL})
if(LFDB_BUILD_TOOLS)
  add_executable(lfdb-cli tools/lfdb_cli.cpp)
  target_link_libraries(lfdb-cli PRIVATE lfdb::lfdb)
  target_compile_options(lfdb-cli PRIVATE -Wall -Wextra -Wpedantic)
  set_target_properties(lfdb-cli PROPERTIES CXX_EXTENSIONS OFF)
endif()
