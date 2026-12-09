add_library(causticskit
    c_api.cpp
    device.cpp
    guiding.cpp
    pass.cpp
    photon_map.cpp)
add_library(CausticsKit::runtime ALIAS causticskit)

set_target_properties(causticskit PROPERTIES
    EXPORT_NAME runtime
    OUTPUT_NAME "${CSK_LIBRARY_NAME}"
    VERSION "${PROJECT_VERSION}"
    # Before 1.0 a minor version may break the ABI (SemVer 0.x); from 1.0, MAJOR.
    SOVERSION "${PROJECT_VERSION_MAJOR}.${PROJECT_VERSION_MINOR}"
    CXX_VISIBILITY_PRESET hidden
    C_VISIBILITY_PRESET hidden
    VISIBILITY_INLINES_HIDDEN ON
    POSITION_INDEPENDENT_CODE ON
    # Non-system dependency directories go in the installed library's RUNPATH.
    INSTALL_RPATH_USE_LINK_PATH ON)
target_compile_features(causticskit PUBLIC cxx_std_17 PRIVATE cxx_std_20)
target_compile_definitions(causticskit PRIVATE CSK_BUILDING_LIBRARY)
target_link_libraries(causticskit
    PUBLIC  causticskit_core
    PRIVATE $<BUILD_INTERFACE:csk_options>)
if(CAUSTICSKIT_TASKING STREQUAL "TBB" OR CSK_EMBREE_TBB)
    target_link_libraries(causticskit PRIVATE TBB::tbb)
endif()
if(CAUSTICSKIT_ENABLE_BEAMS)
    target_sources(causticskit PRIVATE beam_gather.cpp beam_map.cpp)
    target_link_libraries(causticskit PRIVATE embree)
    target_compile_definitions(causticskit PRIVATE CSK_EMBREE_TBB=$<BOOL:${CSK_EMBREE_TBB}>)
    csk_add_isa_variant(causticskit beam_gather.cpp) # causticskit_v3, where it can be made
    # Embree's SIMD library (common/simd), which no install ships: its headers, vendored as
    # Open PGL vendors them (third-party/embree/README.md).
    target_include_directories(causticskit SYSTEM PRIVATE
        "${PROJECT_SOURCE_DIR}/third-party/embree")
    # Embree's own flags for those headers (its common/cmake/msvc.cmake and gnu.cmake).
    if(CMAKE_SYSTEM_PROCESSOR MATCHES "^(aarch64|arm64|ARM64)$")
        if(CMAKE_CXX_COMPILER_ID STREQUAL "GNU")
            set_source_files_properties(beam_gather.cpp PROPERTIES
                COMPILE_OPTIONS "-flax-vector-conversions")
        endif()
    elseif(CMAKE_CXX_COMPILER_ID STREQUAL "MSVC")
        set_source_files_properties(beam_gather.cpp PROPERTIES
            COMPILE_DEFINITIONS "__SSE__;__SSE2__")
    endif()
endif()
if(CAUSTICSKIT_ENABLE_GPU)
    target_sources(causticskit PRIVATE gpu/accel.cpp gpu/beam_map.cpp gpu/beams.cpp
                                       gpu/cull_mask.cpp gpu/deposits.cpp gpu/deposits.cu gpu/device.cpp
                                       gpu/device.cu gpu/guide.cpp gpu/kd.cu gpu/knn.cu
                                       gpu/photon_map.cpp gpu/store.cpp)
    # No fused multiply-add: knn.cu's radii, and device.cu's beam refusals and pieces, are the CPU's bit for bit
    # (CausticsKitOptions.cmake).
    set_source_files_properties(gpu/knn.cu gpu/device.cu PROPERTIES COMPILE_OPTIONS
        "$<IF:$<CUDA_COMPILER_ID:NVIDIA>,-fmad=false,-ffp-contract=off>")
    # OptiX's types and OPTIX_ABI_VERSION, for calls through the host's function table.
    target_include_directories(causticskit SYSTEM PRIVATE "${CSK_OPTIX_INCLUDE}")
    set_target_properties(causticskit PROPERTIES
        CUDA_ARCHITECTURES "${CAUSTICSKIT_CUDA_ARCHITECTURES}"
        CUDA_VISIBILITY_PRESET hidden)
    target_compile_features(causticskit PRIVATE cuda_std_20)
    # The shared runtime (CMAKE_CUDA_RUNTIME_LIBRARY), also in a static library's link interface.
    target_link_libraries(causticskit PRIVATE CUDA::cudart)
    # CUB as csk::cub, or <API namespace>::cub (cub/util_namespace.cuh:44-45), so neither a
    # host's CUB nor a second, namespaced copy of the library shares its symbols; the library's
    # code, inside those namespaces, still names it cub::.
    set(_csk_cub csk)
    if(CAUSTICSKIT_API_NAMESPACE)
        set(_csk_cub "${CAUSTICSKIT_API_NAMESPACE}")
    endif()
    target_compile_definitions(causticskit PRIVATE
        $<$<COMPILE_LANGUAGE:CUDA>:THRUST_CUB_WRAPPED_NAMESPACE=${_csk_cub}>)
endif()
