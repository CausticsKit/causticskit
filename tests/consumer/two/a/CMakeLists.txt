set(CausticsKit_DIR "${CSK_A_DIR}")
find_package(CausticsKit 0.5 REQUIRED CONFIG)
add_library(use_a STATIC a.cpp)
target_link_libraries(use_a PRIVATE CausticsKit::runtime)
