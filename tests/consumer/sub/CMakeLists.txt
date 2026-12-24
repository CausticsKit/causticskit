# The library embedded, as FetchContent does, in a host that has its own TBB::tbb and
# embree targets: the runtime links those, and no lookup of either package succeeds.
cmake_minimum_required(VERSION 3.25)
project(csk_sub LANGUAGES C CXX)
set(CMAKE_CXX_STANDARD 17) # the standard of the public headers
set(CMAKE_CXX_EXTENSIONS OFF)

if(CAUSTICSKIT_TASKING STREQUAL "TBB")
    find_package(TBB REQUIRED CONFIG COMPONENTS tbb)
endif()
if(CAUSTICSKIT_ENABLE_BEAMS)
    find_package(embree 4 REQUIRED CONFIG)
endif()
# A REQUIRED lookup of a disabled package fails the configure.
set(CMAKE_DISABLE_FIND_PACKAGE_TBB ON)
set(CMAKE_DISABLE_FIND_PACKAGE_embree ON)
add_subdirectory("${CSK_SOURCE}" causticskit)

get_target_property(libs causticskit LINK_LIBRARIES)
foreach(t IN ITEMS TBB::tbb embree)
    if(TARGET ${t} AND NOT t IN_LIST libs)
        message(FATAL_ERROR "the runtime does not link the host's ${t}: ${libs}")
    endif()
endforeach()

add_executable(sub ../app/consumer.cpp)
target_link_libraries(sub PRIVATE CausticsKit::runtime)
target_compile_definitions(sub PRIVATE "GPU_FOUND=$<BOOL:${CAUSTICSKIT_ENABLE_GPU}>"
                                       "BEAMS_FOUND=$<BOOL:${CAUSTICSKIT_ENABLE_BEAMS}>")
