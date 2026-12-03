# Installs the library in several configurations and builds and runs a host against
# each: static, shared, and two namespaced shared copies in one process; then embeds it in
# a host with its own dependency targets. Run by CTest (tests/CMakeLists.txt), which passes
# lists '|'-joined.
cmake_minimum_required(VERSION 3.25)

function(oc_run)
    execute_process(COMMAND ${ARGN} RESULT_VARIABLE r OUTPUT_VARIABLE out ERROR_VARIABLE out)
    if(NOT r EQUAL 0)
        message(FATAL_ERROR "failed (${r}): ${ARGN}\n${out}")
    endif()
endfunction()

foreach(v IN ITEMS CONFIG:Release TASKING:TBB BEAMS:ON)   # defaults when run by hand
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
set(library_options "-DOPENCAUSTICS_TASKING=${OC_TASKING}" "-DOPENCAUSTICS_ENABLE_BEAMS=${OC_BEAMS}")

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

oc_install(static -DBUILD_SHARED_LIBS=OFF)
oc_host(app static DEFS "-DOpenCaustics_DIR=${OC_WORK}/prefix-static/lib/cmake/OpenCaustics"
        RUN consumer consumer_c)

oc_install(shared -DBUILD_SHARED_LIBS=ON)
oc_host(app shared DEFS "-DOpenCaustics_DIR=${OC_WORK}/prefix-shared/lib/cmake/OpenCaustics"
        RUN consumer consumer_c PATHS "${OC_WORK}/prefix-shared/bin")

# Library names default to opencaustics_<namespace>, so the two SONAMEs differ.
oc_install(ns_a -DBUILD_SHARED_LIBS=ON -DOPENCAUSTICS_API_NAMESPACE=oc_a)
oc_install(ns_b -DBUILD_SHARED_LIBS=ON -DOPENCAUSTICS_API_NAMESPACE=oc_b)
oc_host(two two DEFS "-DOC_A_DIR=${OC_WORK}/prefix-ns_a/lib/cmake/OpenCaustics"
                     "-DOC_B_DIR=${OC_WORK}/prefix-ns_b/lib/cmake/OpenCaustics"
        RUN two PATHS "${OC_WORK}/prefix-ns_a/bin" "${OC_WORK}/prefix-ns_b/bin")

oc_host(sub sub DEFS "-DOC_SOURCE=${OC_SOURCE}" ${library_options} RUN sub)
