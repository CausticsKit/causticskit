cmake_minimum_required(VERSION 3.25)
project(csk_consumer LANGUAGES C CXX)

find_package(CausticsKit 0.7 REQUIRED CONFIG OPTIONAL_COMPONENTS gpu beams)
# The public headers' standards: C++17 here, C99 below.
set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_EXTENSIONS OFF)

add_executable(consumer consumer.cpp)
target_link_libraries(consumer PRIVATE CausticsKit::runtime)
target_compile_definitions(consumer PRIVATE "GPU_FOUND=$<BOOL:${CausticsKit_gpu_FOUND}>"
                                            "BEAMS_FOUND=$<BOOL:${CausticsKit_beams_FOUND}>")
if(CausticsKit_gpu_FOUND) # only in a GPU build
    target_link_libraries(consumer PRIVATE CausticsKit::gpu)
endif()

# The C ABI from C99; a static runtime still needs the C++ linker.
add_executable(consumer_c consumer_c.c)
target_link_libraries(consumer_c PRIVATE CausticsKit::runtime)
set_target_properties(consumer_c PROPERTIES C_STANDARD 99 C_STANDARD_REQUIRED ON
                                            LINKER_LANGUAGE CXX)
