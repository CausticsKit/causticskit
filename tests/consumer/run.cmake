# Installs the library in several configurations and builds and runs a host against
# each: static, shared, and two namespaced shared copies in one process; then embeds it in
# a host with its own dependency targets. Run by CTest (tests/CMakeLists.txt), which passes
# lists '|'-joined. A GPU build's hosts make a GPU device on CUDA device 0; with
# OC_CONSUMER_NO_CUDA_DEVICE set in the environment, a run without one (CI's), they expect its
# refusal instead.
cmake_minimum_required(VERSION 3.25)

function(oc_run)
    execute_process(COMMAND ${ARGN} RESULT_VARIABLE r OUTPUT_VARIABLE out ERROR_VARIABLE out)
    if(NOT r EQUAL 0)
        message(FATAL_ERROR "failed (${r}): ${ARGN}\n${out}")
    endif()
endfunction()

foreach(v IN ITEMS CONFIG:Release TASKING:TBB BEAMS:ON GPU:OFF)   # defaults when run by hand
    string(REPLACE ":" ";" v "${v}")
    list(GET v 0 name)
    if(NOT DEFINED OC_${name})
        list(GET v 1 OC_${name})
    endif()
endforeach()
string(REPLACE "|" ";" dll_dirs "${OC_DLL_DIRS}")
# A list cannot survive the command lines below, so the prefix path goes in an initial
# cache; the dependencies are the outer build's.
string(REPLACE "|" ";" prefix_path "${OC_PREFIX_PATH}")
file(MAKE_DIRECTORY "${OC_WORK}")
file(WRITE "${OC_WORK}/init.cmake" "set(CMAKE_PREFIX_PATH [==[${prefix_path}]==] CACHE STRING \"\")\n")
set(common -G "${OC_GENERATOR}" -C "${OC_WORK}/init.cmake" "-DCMAKE_BUILD_TYPE=${OC_CONFIG}"
    "-DCMAKE_C_COMPILER=${OC_C_COMPILER}" "-DCMAKE_CXX_COMPILER=${OC_CXX_COMPILER}")
if(OC_PLATFORM)
    list(APPEND common -A "${OC_PLATFORM}")
endif()
if(OC_TOOLSET)
    list(APPEND common -T "${OC_TOOLSET}")
endif()
foreach(v IN ITEMS TOOLCHAIN:CMAKE_TOOLCHAIN_FILE TBB_DIR:TBB_DIR EMBREE_DIR:embree_DIR)
    string(REPLACE ":" ";" v "${v}")
    list(GET v 0 from)
    list(GET v 1 to)
    if(OC_${from})
        list(APPEND common "-D${to}=${OC_${from}}")
    endif()
endforeach()
set(library_options "-DOPENCAUSTICS_TASKING=${OC_TASKING}" "-DOPENCAUSTICS_ENABLE_BEAMS=${OC_BEAMS}"
    "-DOPENCAUSTICS_ENABLE_GPU=${OC_GPU}")
if(OC_GPU)
    get_filename_component(cuda_root "${OC_CUDA_BIN}" DIRECTORY)
    list(APPEND common "-DCUDAToolkit_ROOT=${cuda_root}")
    list(APPEND library_options "-DCMAKE_CUDA_COMPILER=${OC_CUDA_COMPILER}"
                                "-DCMAKE_CUDA_HOST_COMPILER=${OC_CUDA_HOST_COMPILER}"
                                "-DOPENCAUSTICS_OPTIX_INCLUDE=${OC_OPTIX_INCLUDE}")
endif()

function(oc_install name)
    set(b "${OC_WORK}/build-${name}")
    oc_run("${CMAKE_COMMAND}" -S "${OC_SOURCE}" -B "${b}" ${common}
           "-DCMAKE_INSTALL_PREFIX=${OC_WORK}/prefix-${name}" -DCMAKE_INSTALL_LIBDIR=lib
           -DOPENCAUSTICS_BUILD_TESTS=OFF -DOPENCAUSTICS_BUILD_EXAMPLES=OFF ${library_options} ${ARGN})
    oc_run("${CMAKE_COMMAND}" --build "${b}" --config "${OC_CONFIG}" --parallel)
    oc_run("${CMAKE_COMMAND}" --install "${b}" --config "${OC_CONFIG}")
endfunction()

# Builds tests/consumer/<project> into <name> with ARGN, then runs each executable.
function(oc_host project name)
    cmake_parse_arguments(H "" "" "DEFS;RUN;PATHS" ${ARGN})
    set(b "${OC_WORK}/host-${name}")
    oc_run("${CMAKE_COMMAND}" -S "${CMAKE_CURRENT_LIST_DIR}/${project}" -B "${b}" ${common} ${H_DEFS})
    oc_run("${CMAKE_COMMAND}" --build "${b}" --config "${OC_CONFIG}" --parallel)
    set(env)
    foreach(p IN LISTS H_PATHS dll_dirs)   # DLLs on Windows
        list(APPEND env --modify "PATH=path_list_prepend:${p}")
    endforeach()
    foreach(exe IN LISTS H_RUN)
        # This config's binary: multi-config generators keep every config's side by side.
        file(GLOB found "${b}/${OC_CONFIG}/${exe}" "${b}/${OC_CONFIG}/${exe}.exe" "${b}/${exe}"
             "${b}/${exe}.exe")
        list(GET found 0 path)
        oc_run("${CMAKE_COMMAND}" -E env ${env} "${path}")
    endforeach()
endfunction()

# Critic G7: a GPU build's CUDA calls go to the shared runtime, libcudart.so.<major>, the one
# its host links, so the two share one last-error state. A static runtime would be linked into
# the file, its symbols defined there or hidden from nm -D. Critic G6 and G8: it calls the
# driver through cudart's entry points and OptiX through the host's table, so it names neither.
# M5 critic G14: the file loads the shared runtime itself (readelf -d NEEDED).
function(oc_check_cudart file)
    execute_process(COMMAND "${OC_READELF}" -d "${file}" RESULT_VARIABLE r OUTPUT_VARIABLE out)
    if(NOT r EQUAL 0 OR NOT out MATCHES "\\(NEEDED\\)[^\n]*\\[libcudart\\.so\\.${OC_CUDA_MAJOR}\\]")
        message(FATAL_ERROR
            "${file} does not load libcudart.so.${OC_CUDA_MAJOR} (readelf -d, ${r}):\n${out}")
    endif()
    execute_process(COMMAND "${OC_NM}" -D "${file}" RESULT_VARIABLE r OUTPUT_VARIABLE out)
    if(NOT r EQUAL 0)
        message(FATAL_ERROR "nm -D ${file} failed (${r})")
    endif()
    if(out MATCHES "[^\n]* (cu[A-Z]|optix|g_optixFunctionTable)[A-Za-z0-9_]*[^\n]*")
        message(FATAL_ERROR "${file}: names the CUDA driver or OptiX: ${CMAKE_MATCH_0}")
    endif()
    string(REGEX MATCHALL "[^\n]* _*cuda[A-Za-z0-9_]*[^\n]*" symbols "${out}")
    foreach(s IN LISTS symbols)
        if(NOT s MATCHES "^ +U _*cuda[A-Za-z0-9_]*@libcudart\\.so\\.${OC_CUDA_MAJOR}$")
            message(FATAL_ERROR "${file}: not the shared CUDA runtime's: ${s}")
        endif()
    endforeach()
    if(NOT symbols)
        message(FATAL_ERROR "${file} calls no shared CUDA runtime")
    endif()
endfunction()

oc_install(static -DBUILD_SHARED_LIBS=OFF)
oc_host(app static DEFS "-DOpenCaustics_DIR=${OC_WORK}/prefix-static/lib/cmake/OpenCaustics"
        RUN consumer consumer_c)

oc_install(shared -DBUILD_SHARED_LIBS=ON)
oc_host(app shared DEFS "-DOpenCaustics_DIR=${OC_WORK}/prefix-shared/lib/cmake/OpenCaustics"
        RUN consumer consumer_c PATHS "${OC_WORK}/prefix-shared/bin")
if(OC_GPU)
    oc_check_cudart("${OC_WORK}/prefix-shared/lib/libopencaustics.so")
    oc_check_cudart("${OC_WORK}/host-static/consumer")
endif()

# Library names default to opencaustics_<namespace>, so the two SONAMEs differ.
oc_install(ns_a -DBUILD_SHARED_LIBS=ON -DOPENCAUSTICS_API_NAMESPACE=oc_a)
oc_install(ns_b -DBUILD_SHARED_LIBS=ON -DOPENCAUSTICS_API_NAMESPACE=oc_b)
oc_host(two two DEFS "-DOC_A_DIR=${OC_WORK}/prefix-ns_a/lib/cmake/OpenCaustics"
                     "-DOC_B_DIR=${OC_WORK}/prefix-ns_b/lib/cmake/OpenCaustics"
        RUN two PATHS "${OC_WORK}/prefix-ns_a/bin" "${OC_WORK}/prefix-ns_b/bin")

oc_host(sub sub DEFS "-DOC_SOURCE=${OC_SOURCE}" ${library_options} RUN sub)
