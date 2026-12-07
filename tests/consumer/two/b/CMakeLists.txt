set(OpenCaustics_DIR "${OC_B_DIR}")
find_package(OpenCaustics 0.3 REQUIRED CONFIG)
add_library(use_b STATIC b.cpp)
target_link_libraries(use_b PRIVATE OpenCaustics::runtime)
