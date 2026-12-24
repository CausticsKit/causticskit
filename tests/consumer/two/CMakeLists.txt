# Two builds of the library, each in its own API namespace, in one process.
cmake_minimum_required(VERSION 3.25)
project(csk_two LANGUAGES CXX)
set(CMAKE_CXX_STANDARD 17) # the standard of the public headers
set(CMAKE_CXX_EXTENSIONS OFF)

add_subdirectory(a)
add_subdirectory(b)
add_executable(two main.cpp)
target_link_libraries(two PRIVATE use_a use_b)
