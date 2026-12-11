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
    target_sources(causticskit PRIVATE gpu_accel.cpp gpu_beam_map.cpp gpu_beams.cpp
                                       gpu_cull_mask.cpp gpu_deposits.cpp gpu_deposits.cu gpu_device.cpp
                                       gpu_device.cu gpu_guide.cpp gpu_guide.cu gpu_kd.cu gpu_knn.cu
                                       gpu_module.cpp gpu_pairs.cpp gpu_pairs.cu gpu_photon_map.cpp
                                       gpu_store.cpp)
    # No fused multiply-add: gpu_knn.cu's radii, gpu_device.cu's beam refusals and pieces, and the pairs a
    # find finds are the CPU's bit for bit (CausticsKitOptions.cmake).
    set(_csk_no_fma "$<IF:$<CUDA_COMPILER_ID:NVIDIA>,-fmad=false,-ffp-contract=off>")
    set_source_files_properties(gpu_knn.cu gpu_device.cu gpu_pairs.cu PROPERTIES COMPILE_OPTIONS
        "${_csk_no_fma}")
    # The guide's fold as the CPU's, which runs under FTZ and DAZ (fp_env.h).
    set_source_files_properties(gpu_guide.cu PROPERTIES COMPILE_OPTIONS
        "${_csk_no_fma};$<IF:$<CUDA_COMPILER_ID:NVIDIA>,-ftz=true,-fgpu-flush-denormals-to-zero>")
    # The library's OptiX modules, PTX for the lowest architecture's virtual one, embedded:
    # CMake emits OptiX-IR only from 3.27. Pairs and picks are separate modules, since OptiX
    # checks each program against its pipeline's payload words.
    set(_csk_arch "")
    foreach(_a IN LISTS CAUSTICSKIT_CUDA_ARCHITECTURES)
        string(REGEX REPLACE "-(real|virtual)$" "" _a "${_a}")
        if(_a MATCHES "^[0-9]+$" AND (NOT _csk_arch OR _a LESS _csk_arch))
            set(_csk_arch "${_a}")
        endif()
    endforeach()
    if(NOT _csk_arch) # all, all-major, native: the option's default
        set(_csk_arch 75)
    endif()
    foreach(_m IN ITEMS pairs picks)
        set(_t causticskit_optix_${_m})
        add_library(${_t} OBJECT optix_${_m}.cu)
        set_target_properties(${_t} PROPERTIES
            CUDA_PTX_COMPILATION ON
            CUDA_ARCHITECTURES "${_csk_arch}-virtual")
        target_compile_features(${_t} PRIVATE cuda_std_17)
        target_compile_options(${_t} PRIVATE "${_csk_no_fma}")
        target_include_directories(${_t} SYSTEM PRIVATE "${CSK_OPTIX_INCLUDE}")
        target_link_libraries(${_t} PRIVATE causticskit_core csk_options)
        set(_csk_ptx "${CMAKE_CURRENT_BINARY_DIR}/optix_${_m}_ptx.cpp")
        add_custom_command(OUTPUT "${_csk_ptx}"
            COMMAND "${CMAKE_COMMAND}" -DNAME=${_m}_ptx
                    "-DINPUT=$<TARGET_OBJECTS:${_t}>" "-DOUTPUT=${_csk_ptx}"
                    -P "${PROJECT_SOURCE_DIR}/cmake/CausticsKitEmbed.cmake"
            DEPENDS "$<TARGET_OBJECTS:${_t}>" "${PROJECT_SOURCE_DIR}/cmake/CausticsKitEmbed.cmake"
            VERBATIM)
        # $<TARGET_OBJECTS> in DEPENDS orders nothing under Makefiles; add_custom_command
        # documents a target-level dependency only for a target's name.
        add_dependencies(causticskit ${_t})
        target_sources(causticskit PRIVATE "${_csk_ptx}")
    endforeach()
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
