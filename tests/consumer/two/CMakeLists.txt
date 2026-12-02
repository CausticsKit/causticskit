# Two builds of the library, each in its own API namespace, in one process.
cmake_minimum_required(VERSION 3.25)
project(oc_two LANGUAGES CXX)

add_subdirectory(a)
add_subdirectory(b)
add_executable(two main.cpp)
target_link_libraries(two PRIVATE use_a use_b)
