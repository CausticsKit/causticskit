# cmake -DOBJ=<object> -DSUFFIX=<suffix> -DREADELF=<readelf> -DOBJCOPY=<objcopy>
#       -P CausticsKitIsaPrivatize.cmake
#
# mr-sanders cmake/IsaPrivatize.cmake (9298d4a), with the library's minimum CMake version.
# Renames an instruction-set variant's code COMDATs to <name><SUFFIX>, leaving its data
# shared, and fails where its code could still run for other callers or CPUs: LTO bytecode,
# which objcopy cannot rename; an IFUNC; COMDAT data pointing at renamed code, as the library
# may link that copy; a constructor or destructor the implementation does not reserve
# (priority above 100), as those run on every CPU.
cmake_minimum_required(VERSION 3.25)   # a -P script sets no policies (IN_LIST needs CMP0057)

function(elf flag out)
    execute_process(COMMAND "${READELF}" -W ${flag} "${OBJ}"
                    OUTPUT_VARIABLE text COMMAND_ERROR_IS_FATAL ANY)
    string(REGEX MATCHALL "[^\n]+" lines "${text}")
    set(${out} "${lines}" PARENT_SCOPE)
endfunction()

elf(--section-headers lines)
foreach(line IN LISTS lines)
    if(line MATCHES "\\] \\.gnu\\.lto_")
        message(FATAL_ERROR "${OBJ} holds LTO bytecode")
    elseif(line MATCHES "\\] \\.(ctors|dtors)")   # legacy: priorities run backwards there
        message(FATAL_ERROR "${OBJ} has a constructor or destructor (.${CMAKE_MATCH_1})")
    elseif(line MATCHES "\\] \\.(init|fini)_array(\\.([0-9]+))? ")
        if("${CMAKE_MATCH_3}" STREQUAL "" OR CMAKE_MATCH_3 GREATER 100)
            message(FATAL_ERROR "${OBJ} has a constructor or destructor (.${CMAKE_MATCH_1}_array${CMAKE_MATCH_2})")
        endif()
    endif()
endforeach()

set(code "")
set(data "")
elf(--syms lines)
foreach(line IN LISTS lines)
    if(line MATCHES " FUNC +WEAK +[A-Z]+ +[0-9]+ +([^ ]+)$")
        list(APPEND code "${CMAKE_MATCH_1}")
    elseif(line MATCHES " (OBJECT|TLS) +[A-Z]+ +[A-Z]+ +[0-9]+ +([^ ]+)$")
        list(APPEND data "${CMAKE_MATCH_2}")
    elseif(line MATCHES " IFUNC +[A-Z]+ +[A-Z]+ +[0-9]+ +([^ ]+)$")
        message(FATAL_ERROR "${OBJ} defines the IFUNC ${CMAKE_MATCH_1}")
    endif()
endforeach()

# A COMDAT group holding code is renamed, unless keyed by data (Clang groups a
# variable's initialiser with it); the rest are the shared data whose relocations
# are checked. Plain groups (Clang's per-function metadata; "(unknown)" to LLVM's
# readelf) are never merged. A group whose flags binutils' readelf cannot name is refused.
set(renamed "")
set(shared "")
macro(close_group)
    if(NOT group STREQUAL "")
        if(members MATCHES "(^|;)\\.text" AND NOT group IN_LIST data)
            list(APPEND code "${group}")
            list(APPEND renamed ${members})
        else()
            list(APPEND shared ${members})
        endif()
    endif()
endmacro()
set(group "")
elf(--section-groups lines)
foreach(line IN LISTS lines)
    if(line MATCHES "^(COMDAT |\\(unknown\\) )?group section .* \\[([^]]+)\\] contains")
        set(next "")
        if(CMAKE_MATCH_1 STREQUAL "COMDAT ")
            set(next "${CMAKE_MATCH_2}")
        endif()
        close_group()
        set(group "${next}")
        set(members "")
    elseif(line MATCHES "group section")
        message(FATAL_ERROR "${OBJ} has a group of unknown flags: ${line}")
    elseif(line MATCHES "^ +\\[ *[0-9]+\\] +([^ ]+)$")
        list(APPEND members "${CMAKE_MATCH_1}")
    endif()
endforeach()
close_group()

set(check OFF)
elf(--relocs lines)
foreach(line IN LISTS lines)
    if(line MATCHES "^Relocation section '([^']+)'")
        set(section "${CMAKE_MATCH_1}")
        set(check OFF)
        if(section IN_LIST shared)
            set(check ON)
        endif()
    elseif(check AND line MATCHES "^[0-9a-f]+ +[0-9a-f]+ +R_[A-Z0-9_]+ +[0-9a-f]+ +([^ ]+)")
        if(CMAKE_MATCH_1 IN_LIST code OR CMAKE_MATCH_1 IN_LIST renamed)
            message(FATAL_ERROR "${section} in ${OBJ} points at variant code ${CMAKE_MATCH_1}")
        endif()
    endif()
endforeach()

list(REMOVE_DUPLICATES code)
set(map "")
foreach(name IN LISTS code)
    string(APPEND map "${name} ${name}${SUFFIX}\n")
endforeach()
file(WRITE "${OBJ}.syms" "${map}")
execute_process(COMMAND "${OBJCOPY}" "--redefine-syms=${OBJ}.syms" "${OBJ}"
                COMMAND_ERROR_IS_FATAL ANY)

# Every weak function and code group must now carry the suffix.
elf(--syms lines)
foreach(line IN LISTS lines)
    if(line MATCHES " FUNC +WEAK +[A-Z]+ +[0-9]+ +([^ ]+)$")
        set(name "${CMAKE_MATCH_1}")   # the next MATCHES clears it
        if(NOT name MATCHES "\\${SUFFIX}$")
            message(FATAL_ERROR "${OBJ} kept the weak function ${name}")
        endif()
    endif()
endforeach()
elf(--section-groups lines)
foreach(line IN LISTS lines)
    if(line MATCHES "^(COMDAT |\\(unknown\\) )?group section .* \\[([^]]+)\\] contains")
        set(group "")
        if(CMAKE_MATCH_1 STREQUAL "COMDAT ")
            set(group "${CMAKE_MATCH_2}")
        endif()
    elseif(line MATCHES "^ +\\[ *[0-9]+\\] +\\.text" AND NOT group STREQUAL ""
           AND NOT group MATCHES "\\${SUFFIX}$" AND NOT group IN_LIST data)
        message(FATAL_ERROR "${OBJ} kept the code group ${group}")
    endif()
endforeach()
