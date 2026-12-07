cmake_minimum_required(VERSION 3.25)
project(oc_consumer LANGUAGES C CXX)

find_package(OpenCaustics 0.4 REQUIRED CONFIG)
# The public headers' standards: C++17 here, C99 below.
set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_EXTENSIONS OFF)

add_executable(consumer consumer.cpp)
target_link_libraries(consumer PRIVATE OpenCaustics::runtime)
if(TARGET OpenCaustics::gpu) # a GPU build's
    target_link_libraries(consumer PRIVATE OpenCaustics::gpu)
endif()

# The C ABI from C99; a static runtime still needs the C++ linker.
add_executable(consumer_c consumer_c.c)
target_link_libraries(consumer_c PRIVATE OpenCaustics::runtime)
set_target_properties(consumer_c PROPERTIES C_STANDARD 99 C_STANDARD_REQUIRED ON
                                            LINKER_LANGUAGE CXX)
