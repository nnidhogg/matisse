cmake_minimum_required(VERSION 3.20.6)
cmake_policy(SET CMP0097 NEW)
project(matisse_common)

# The tests' and the probes' shared helpers; the target lives in the build tree alone, neither installed nor exported.
add_library(${PROJECT_NAME}
        src/sha256.cpp
)

target_compile_features(${PROJECT_NAME} PUBLIC cxx_std_23)

target_include_directories(${PROJECT_NAME}
        PUBLIC
        $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/include>
)
