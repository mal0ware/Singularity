# ----------------------------------------------------------------------------
# C++ unit tests — Catch2 v3 (single-header, vendored in third_party/catch2).
# Runs on the CPU build of the physics core to catch logic bugs before they
# reach any GPU backend.
# ----------------------------------------------------------------------------

set(TEST_SOURCES
    test_schwarzschild.cpp
    test_adaptive_step.cpp
    test_integrator.cpp
    test_kerr.cpp
    test_conserved.cpp
    test_redshift.cpp
    test_disc.cpp
    test_disc_intersection.cpp
    test_kerr_geodesic.cpp
    test_kerr_hamilton.cpp
    test_scene_config.cpp
)

# Catch2's amalgamated source is compiled once into a static library and
# shared by both test executables below.
add_library(singularity_catch2 STATIC
    ${CMAKE_SOURCE_DIR}/third_party/catch2/catch_amalgamated.cpp
)
target_include_directories(singularity_catch2 PUBLIC
    ${CMAKE_SOURCE_DIR}/third_party/catch2
)
# Catch2's own amalgamated source trips a few of our strict warnings; we
# don't want to police upstream's style, so silence them for that target.
if(NOT MSVC)
    target_compile_options(singularity_catch2 PRIVATE -w)
else()
    target_compile_options(singularity_catch2 PRIVATE /w)
endif()

add_executable(singularity_tests ${TEST_SOURCES})
target_link_libraries(singularity_tests PRIVATE singularity::core singularity_catch2)

include(CTest)
add_test(NAME singularity_tests COMMAND singularity_tests)
set_tests_properties(singularity_tests PROPERTIES LABELS "unit")

# Physics gate: checks the shared integrator against known Schwarzschild and
# Kerr results (shadow b_c, photon sphere, weak-field deflection,
# conservation). CPU only. Run it alone with `ctest -L physics-gate`.
add_executable(singularity_physics_gate test_physics_gate.cpp)
target_link_libraries(singularity_physics_gate PRIVATE singularity::core singularity_catch2)
target_compile_definitions(singularity_physics_gate PRIVATE
    SINGULARITY_GOLDEN_DIR="${CMAKE_CURRENT_SOURCE_DIR}/golden")
add_test(NAME physics_gate COMMAND singularity_physics_gate)
set_tests_properties(physics_gate PROPERTIES LABELS "physics-gate" TIMEOUT 600)
