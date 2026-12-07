set(OpenCaustics_DIR "${OC_A_DIR}")
find_package(OpenCaustics 0.3 REQUIRED CONFIG)
add_library(use_a STATIC a.cpp)
target_link_libraries(use_a PRIVATE OpenCaustics::runtime)
