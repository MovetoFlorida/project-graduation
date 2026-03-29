cmake_minimum_required(VERSION 3.14)
project(dmdc_rom LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

# --- Eigen dependency ---
# Try system-installed Eigen first; fall back to FetchContent
find_package(Eigen3 3.3 QUIET)
if(NOT Eigen3_FOUND)
    message(STATUS "Eigen3 not found locally — downloading via FetchContent")
    include(FetchContent)
    FetchContent_Declare(
        eigen
        GIT_REPOSITORY https://gitlab.com/libeigen/eigen.git
        GIT_TAG        3.4.0
        GIT_SHALLOW    TRUE
    )
    FetchContent_MakeAvailable(eigen)
endif()

add_executable(dmdc_rom
    src/main.cpp
    src/dmdc.cpp
    src/io.cpp
)

target_link_libraries(dmdc_rom PRIVATE Eigen3::Eigen)

# Optimisation flags for Release builds
if(MSVC)
    target_compile_options(dmdc_rom PRIVATE /O2 /W3)
else()
    target_compile_options(dmdc_rom PRIVATE -O2 -Wall -Wextra)
endif()
