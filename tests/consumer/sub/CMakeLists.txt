# The library embedded, as FetchContent does, in a host that has its own TBB::tbb and
# embree targets: the runtime links those and looks up neither package.
cmake_minimum_required(VERSION 3.25)
project(oc_sub LANGUAGES C CXX)
set(CMAKE_CXX_STANDARD 17) # the public headers'
set(CMAKE_CXX_EXTENSIONS OFF)

if(OPENCAUSTICS_TASKING STREQUAL "TBB")
    find_package(TBB REQUIRED CONFIG COMPONENTS tbb)
endif()
if(OPENCAUSTICS_ENABLE_BEAMS)
    find_package(embree 4 REQUIRED CONFIG)
endif()
# A REQUIRED lookup of a disabled package fails the configure.
set(CMAKE_DISABLE_FIND_PACKAGE_TBB ON)
set(CMAKE_DISABLE_FIND_PACKAGE_embree ON)
add_subdirectory("${OC_SOURCE}" opencaustics)

get_target_property(libs opencaustics LINK_LIBRARIES)
foreach(t IN ITEMS TBB::tbb embree)
    if(TARGET ${t} AND NOT t IN_LIST libs)
        message(FATAL_ERROR "the runtime does not link the host's ${t}: ${libs}")
    endif()
endforeach()

add_executable(sub ../app/consumer.cpp)
target_link_libraries(sub PRIVATE OpenCaustics::runtime)
