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
if(OPENCAUSTICS_ENABLE_GPU)
    target_sources(opencaustics PRIVATE gpu/accel.cpp gpu/beam_map.cpp gpu/deposits.cpp
                                       gpu/deposits.cu gpu/device.cpp gpu/device.cu gpu/guide.cpp
                                       gpu/photon_map.cpp)
    # OptiX's types and OPTIX_ABI_VERSION, for calls through the host's function table.
    target_include_directories(opencaustics SYSTEM PRIVATE "${OC_OPTIX_INCLUDE}")
    set_target_properties(opencaustics PROPERTIES
        CUDA_ARCHITECTURES "${OPENCAUSTICS_CUDA_ARCHITECTURES}"
        CUDA_VISIBILITY_PRESET hidden)
    target_compile_features(opencaustics PRIVATE cuda_std_20)
    # The shared runtime (CMAKE_CUDA_RUNTIME_LIBRARY), also in a static library's link interface.
    target_link_libraries(opencaustics PRIVATE CUDA::cudart)
    # CUB as oc::cub, or <API namespace>::cub (cub/util_namespace.cuh:44-45), so neither a
    # host's CUB nor a second, namespaced copy of the library shares its symbols; the library's
    # code, inside those namespaces, still names it cub::.
    set(_oc_cub oc)
    if(OPENCAUSTICS_API_NAMESPACE)
        set(_oc_cub "${OPENCAUSTICS_API_NAMESPACE}")
    endif()
    target_compile_definitions(opencaustics PRIVATE
        $<$<COMPILE_LANGUAGE:CUDA>:THRUST_CUB_WRAPPED_NAMESPACE=${_oc_cub}>)
endif()
