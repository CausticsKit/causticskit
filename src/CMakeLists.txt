add_library(opencaustics
    c_api.cpp
    device.cpp
    guiding.cpp
    pass.cpp
    photon_map.cpp)
add_library(OpenCaustics::runtime ALIAS opencaustics)

set_target_properties(opencaustics PROPERTIES
    EXPORT_NAME runtime
    OUTPUT_NAME "${OC_LIBRARY_NAME}"
    VERSION "${PROJECT_VERSION}"
    # Before 1.0 a minor version may break the ABI (SemVer 0.x); from 1.0, MAJOR.
    SOVERSION "${PROJECT_VERSION_MAJOR}.${PROJECT_VERSION_MINOR}"
    CXX_VISIBILITY_PRESET hidden
    C_VISIBILITY_PRESET hidden
    VISIBILITY_INLINES_HIDDEN ON
    POSITION_INDEPENDENT_CODE ON
    # Non-system dependency directories go in the installed library's RUNPATH.
    INSTALL_RPATH_USE_LINK_PATH ON)
target_compile_features(opencaustics PUBLIC cxx_std_17 PRIVATE cxx_std_20)
target_compile_definitions(opencaustics PRIVATE OC_BUILDING_LIBRARY)
target_link_libraries(opencaustics
    PUBLIC  opencaustics_core
    PRIVATE $<BUILD_INTERFACE:oc_options>)
if(OPENCAUSTICS_TASKING STREQUAL "TBB")
    target_link_libraries(opencaustics PRIVATE TBB::tbb)
endif()
if(OPENCAUSTICS_ENABLE_BEAMS)
    target_sources(opencaustics PRIVATE beam_map.cpp)
    target_link_libraries(opencaustics PRIVATE embree)
endif()
