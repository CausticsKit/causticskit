# Installs the library static, shared and as two namespaced shared copies that one host loads
# together, runs a host against each configuration, then embeds it in a host with its own
# dependency targets. CTest passes lists '|'-joined.
# With CSK_CONSUMER_NO_CUDA_DEVICE set, the hosts of a GPU build expect the GPU device's refusal.
cmake_minimum_required(VERSION 3.25)

function(csk_run)
    execute_process(COMMAND ${ARGN} RESULT_VARIABLE r OUTPUT_VARIABLE out ERROR_VARIABLE out)
    if(NOT r EQUAL 0)
        message(FATAL_ERROR "failed (${r}): ${ARGN}\n${out}")
    endif()
endfunction()

foreach(v IN ITEMS CONFIG:Release TASKING:TBB BEAMS:ON GPU:OFF)   # defaults when run by hand
    string(REPLACE ":" ";" v "${v}")
    list(GET v 0 name)
    if(NOT DEFINED CSK_${name})
        list(GET v 1 CSK_${name})
    endif()
endforeach()
string(REPLACE "|" ";" dll_dirs "${CSK_DLL_DIRS}")
# A list cannot survive the command lines below, so the lists go in an initial cache: the
# outer build's prefix path, and each compiler with its arguments (CXX="ccache g++").
string(REPLACE "|" ";" prefix_path "${CSK_PREFIX_PATH}")
file(MAKE_DIRECTORY "${CSK_WORK}")
file(WRITE "${CSK_WORK}/init.cmake" "set(CMAKE_PREFIX_PATH [==[${prefix_path}]==] CACHE STRING \"\")\n")
foreach(lang IN ITEMS C CXX)
    separate_arguments(arg1 NATIVE_COMMAND "${CSK_${lang}_COMPILER_ARG1}")
    set(compiler "${CSK_${lang}_COMPILER}" ${arg1})
    file(APPEND "${CSK_WORK}/init.cmake"
         "set(CMAKE_${lang}_COMPILER [==[${compiler}]==] CACHE FILEPATH \"\")\n")
endforeach()
set(common -G "${CSK_GENERATOR}" -C "${CSK_WORK}/init.cmake" "-DCMAKE_BUILD_TYPE=${CSK_CONFIG}")
if(CSK_PLATFORM)
    list(APPEND common -A "${CSK_PLATFORM}")
endif()
if(CSK_TOOLSET)
    list(APPEND common -T "${CSK_TOOLSET}")
endif()
foreach(v IN ITEMS TOOLCHAIN:CMAKE_TOOLCHAIN_FILE TBB_DIR:TBB_DIR EMBREE_DIR:embree_DIR)
    string(REPLACE ":" ";" v "${v}")
    list(GET v 0 from)
    list(GET v 1 to)
    if(CSK_${from})
        list(APPEND common "-D${to}=${CSK_${from}}")
    endif()
endforeach()
set(library_options "-DCAUSTICSKIT_TASKING=${CSK_TASKING}" "-DCAUSTICSKIT_ENABLE_BEAMS=${CSK_BEAMS}"
    "-DCAUSTICSKIT_ENABLE_GPU=${CSK_GPU}")
if(CSK_GPU)
    get_filename_component(cuda_root "${CSK_CUDA_BIN}" DIRECTORY)
    list(APPEND common "-DCUDAToolkit_ROOT=${cuda_root}")
    list(APPEND library_options "-DCMAKE_CUDA_COMPILER=${CSK_CUDA_COMPILER}"
                                "-DCMAKE_CUDA_HOST_COMPILER=${CSK_CUDA_HOST_COMPILER}"
                                "-DCAUSTICSKIT_OPTIX_INCLUDE=${CSK_OPTIX_INCLUDE}")
endif()

function(csk_install name)
    set(b "${CSK_WORK}/build-${name}")
    csk_run("${CMAKE_COMMAND}" -S "${CSK_SOURCE}" -B "${b}" ${common}
            "-DCMAKE_INSTALL_PREFIX=${CSK_WORK}/prefix-${name}" -DCMAKE_INSTALL_LIBDIR=lib
            -DCAUSTICSKIT_BUILD_TESTS=OFF -DCAUSTICSKIT_BUILD_EXAMPLES=OFF ${library_options} ${ARGN})
    csk_run("${CMAKE_COMMAND}" --build "${b}" --config "${CSK_CONFIG}" --parallel)
    csk_run("${CMAKE_COMMAND}" --install "${b}" --config "${CSK_CONFIG}")
endfunction()

# Builds tests/consumer/<project> into <name> with ARGN, then runs each executable.
function(csk_host project name)
    cmake_parse_arguments(H "" "" "DEFS;RUN;PATHS" ${ARGN})
    set(b "${CSK_WORK}/host-${name}")
    csk_run("${CMAKE_COMMAND}" -S "${CMAKE_CURRENT_LIST_DIR}/${project}" -B "${b}" ${common} ${H_DEFS})
    csk_run("${CMAKE_COMMAND}" --build "${b}" --config "${CSK_CONFIG}" --parallel)
    set(env)
    foreach(p IN LISTS H_PATHS dll_dirs)   # DLLs on Windows
        list(APPEND env --modify "PATH=path_list_prepend:${p}")
    endforeach()
    foreach(exe IN LISTS H_RUN)
        # This config's binary: multi-config generators keep every config's side by side.
        file(GLOB found "${b}/${CSK_CONFIG}/${exe}" "${b}/${CSK_CONFIG}/${exe}.exe" "${b}/${exe}"
             "${b}/${exe}.exe")
        list(GET found 0 path)
        csk_run("${CMAKE_COMMAND}" -E env ${env} "${path}")
    endforeach()
endfunction()

# Checks that a GPU build's CUDA calls go to the shared runtime libcudart.so.<major>, which its
# host links too, so the two share one last-error state. The file must load that runtime
# (readelf -d NEEDED), import every cuda* symbol from it, and name neither the CUDA driver nor
# OptiX (nm -D): it reaches those through cudart and the host's function table.
function(csk_check_cudart file)
    execute_process(COMMAND "${CSK_READELF}" -d "${file}" RESULT_VARIABLE r OUTPUT_VARIABLE out)
    if(NOT r EQUAL 0 OR NOT out MATCHES "\\(NEEDED\\)[^\n]*\\[libcudart\\.so\\.${CSK_CUDA_MAJOR}\\]")
        message(FATAL_ERROR
            "${file} does not load libcudart.so.${CSK_CUDA_MAJOR} (readelf -d, ${r}):\n${out}")
    endif()
    execute_process(COMMAND "${CSK_NM}" -D "${file}" RESULT_VARIABLE r OUTPUT_VARIABLE out)
    if(NOT r EQUAL 0)
        message(FATAL_ERROR "nm -D ${file} failed (${r})")
    endif()
    if(out MATCHES "[^\n]* (cu[A-Z]|optix|g_optixFunctionTable)[A-Za-z0-9_]*[^\n]*")
        message(FATAL_ERROR "${file}: names the CUDA driver or OptiX: ${CMAKE_MATCH_0}")
    endif()
    string(REGEX MATCHALL "[^\n]* _*cuda[A-Za-z0-9_]*[^\n]*" symbols "${out}")
    foreach(s IN LISTS symbols)
        if(NOT s MATCHES "^ +U _*cuda[A-Za-z0-9_]*@libcudart\\.so\\.${CSK_CUDA_MAJOR}$")
            message(FATAL_ERROR "${file}: not the shared CUDA runtime's: ${s}")
        endif()
    endforeach()
    if(NOT symbols)
        message(FATAL_ERROR "${file} calls no shared CUDA runtime")
    endif()
endfunction()

# The same on Windows, by dumpbin: the file imports its cuda* calls from cudart64_<major>.dll
# alone, delay-loaded or not, exports none, and names neither the driver nor OptiX.
function(csk_check_cudart_dll file)
    get_filename_component(bin "${CSK_CXX_COMPILER}" DIRECTORY)
    find_program(dumpbin dumpbin HINTS "${bin}" REQUIRED)
    foreach(what IN ITEMS imports exports)
        execute_process(COMMAND "${dumpbin}" /nologo /${what} "${file}" RESULT_VARIABLE r
                        OUTPUT_VARIABLE ${what})
        if(NOT r EQUAL 0)
            message(FATAL_ERROR "dumpbin /${what} ${file} failed (${r}):\n${${what}}")
        endif()
    endforeach()
    set(cudart "cudart64_${CSK_CUDA_MAJOR}.dll")
    set(dll "")
    set(calls 0)
    string(REGEX REPLACE "[][;]" "" lines "${imports}") # nothing that splits or nests a list
    string(REGEX REPLACE "\r?\n" ";" lines "${lines}")
    foreach(line IN LISTS lines)
        if(line MATCHES "^    ([^ ]+\\.[Dd][Ll][Ll])$") # a DLL's imports follow
            string(TOLOWER "${CMAKE_MATCH_1}" dll)
        elseif(line MATCHES "^[ 0-9A-F]+ (_*(cu[A-Z]|optix|g_optixFunctionTable)[A-Za-z0-9_]*)$")
            message(FATAL_ERROR "${file} names the CUDA driver or OptiX: ${CMAKE_MATCH_1} (${dll})")
        elseif(line MATCHES "^[ 0-9A-F]+ (_*cuda[A-Za-z0-9_]*)$")
            if(NOT dll STREQUAL cudart)
                message(FATAL_ERROR "${file}: ${CMAKE_MATCH_1} from ${dll}, not ${cudart}")
            endif()
            math(EXPR calls "${calls} + 1")
        endif()
    endforeach()
    if(calls EQUAL 0)
        message(FATAL_ERROR "${file} calls no ${cudart}:\n${imports}")
    endif()
    set(name "_*(cu[A-Z]|cuda|optix|g_optixFunctionTable)[A-Za-z0-9_]*")
    if(exports MATCHES "\n[ 0-9A-F]+ (${name})")
        message(FATAL_ERROR "${file} exports ${CMAKE_MATCH_1}")
    endif()
endfunction()

# On Windows a file that links TBB must link the TBB that Embree's DLL links, so that its host
# loads one TBB runtime in any configuration (cmake/CausticsKitTbbLikeEmbree.cmake).
function(csk_check_tbb_like_embree file)
    get_filename_component(bin "${CSK_CXX_COMPILER}" DIRECTORY)
    find_program(dumpbin dumpbin HINTS "${bin}" REQUIRED)
    find_file(embree_dll embree4.dll PATHS ${dll_dirs} NO_DEFAULT_PATH)
    if(NOT embree_dll)
        return()   # a static Embree
    endif()
    set(tbb "")
    foreach(f IN ITEMS "${embree_dll}" "${file}")
        execute_process(COMMAND "${dumpbin}" /nologo /dependents "${f}" RESULT_VARIABLE r
                        OUTPUT_VARIABLE out)
        if(NOT r EQUAL 0)
            message(FATAL_ERROR "dumpbin /dependents ${f} failed (${r}):\n${out}")
        endif()
        string(TOLOWER "${out}" out)
        if(NOT out MATCHES "\n +(tbb[0-9]*(_debug)?\\.dll)")
            return()   # Embree on its own tasking, or a file that links no TBB
        endif()
        list(APPEND tbb "${CMAKE_MATCH_1}")
    endforeach()
    list(GET tbb 0 embree)
    list(GET tbb 1 got)
    if(NOT got STREQUAL embree)
        message(FATAL_ERROR "${file} links ${got} and Embree ${embree}: two TBB runtimes")
    endif()
endfunction()

csk_install(static -DBUILD_SHARED_LIBS=OFF)
csk_host(app static DEFS "-DCausticsKit_DIR=${CSK_WORK}/prefix-static/lib/cmake/CausticsKit"
         RUN consumer consumer_c)

csk_install(shared -DBUILD_SHARED_LIBS=ON)
csk_host(app shared DEFS "-DCausticsKit_DIR=${CSK_WORK}/prefix-shared/lib/cmake/CausticsKit"
         RUN consumer consumer_c PATHS "${CSK_WORK}/prefix-shared/bin")
if(CSK_GPU AND WIN32)
    csk_check_cudart_dll("${CSK_WORK}/prefix-shared/bin/causticskit.dll")
    file(GLOB host "${CSK_WORK}/host-static/${CSK_CONFIG}/consumer.exe"
         "${CSK_WORK}/host-static/consumer.exe")
    csk_check_cudart_dll("${host}")
elseif(CSK_GPU)
    csk_check_cudart("${CSK_WORK}/prefix-shared/lib/libcausticskit.so")
    csk_check_cudart("${CSK_WORK}/host-static/consumer")
endif()
if(WIN32 AND CSK_BEAMS)
    csk_check_tbb_like_embree("${CSK_WORK}/prefix-shared/bin/causticskit.dll")
    file(GLOB host "${CSK_WORK}/host-static/${CSK_CONFIG}/consumer.exe"
         "${CSK_WORK}/host-static/consumer.exe")
    csk_check_tbb_like_embree("${host}")
endif()

# Library names default to causticskit_<namespace>, so the two SONAMEs differ.
csk_install(ns_a -DBUILD_SHARED_LIBS=ON -DCAUSTICSKIT_API_NAMESPACE=csk_a)
csk_install(ns_b -DBUILD_SHARED_LIBS=ON -DCAUSTICSKIT_API_NAMESPACE=csk_b)
csk_host(two two DEFS "-DCSK_A_DIR=${CSK_WORK}/prefix-ns_a/lib/cmake/CausticsKit"
                      "-DCSK_B_DIR=${CSK_WORK}/prefix-ns_b/lib/cmake/CausticsKit"
         RUN two PATHS "${CSK_WORK}/prefix-ns_a/bin" "${CSK_WORK}/prefix-ns_b/bin")

csk_host(sub sub DEFS "-DCSK_SOURCE=${CSK_SOURCE}" ${library_options} RUN sub)
