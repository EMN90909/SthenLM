cmake_minimum_required(VERSION 3.14)
project(sthenlm LANGUAGES C CXX)

set(CMAKE_C_STANDARD 11)
set(CMAKE_C_STANDARD_REQUIRED ON)
set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_RUNTIME_OUTPUT_DIRECTORY ${CMAKE_BINARY_DIR}/bin)

find_package(Threads REQUIRED)

set(STHEN_ROOT "${CMAKE_CURRENT_SOURCE_DIR}/../Sthen" CACHE PATH "Path to Sthen repo")
find_library(STHEN_LIB NAMES sthen HINTS "${STHEN_ROOT}/build" "${STHEN_ROOT}/build-noqeri" REQUIRED)
set(STHEN_INCLUDE_DIR "${STHEN_ROOT}/include")

add_library(sthenlm STATIC
    src/sophia_train.cpp
)
target_include_directories(sthenlm PUBLIC include "${STHEN_INCLUDE_DIR}")
target_link_libraries(sthenlm PUBLIC "${STHEN_LIB}" m brotlienc brotlidec ${CMAKE_DL_LIBS} Threads::Threads)

enable_testing()

add_executable(sophia_loop_test tests/sophia_loop_test.cpp)
target_link_libraries(sophia_loop_test PRIVATE sthenlm)
add_test(NAME sophia_loop_test COMMAND sophia_loop_test)
