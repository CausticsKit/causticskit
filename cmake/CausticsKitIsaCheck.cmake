# cmake -DOBJS=<object>[,<object>...] -DNS=<namespace> -DNM=<nm> -DOBJDUMP=<objdump>
#       -P CausticsKitIsaCheck.cmake
#
# Checks the objects of an instruction-set variant where the build does not rename their inline
# functions (Mach-O, see CausticsKitIsa.cmake). Fails unless every non-local symbol an object
# defines names namespace detail::<NS>, which no object compiled at other flags can define too,
# and the object has no constructor or destructor, which would run on every CPU.
cmake_minimum_required(VERSION 3.25)

set(off "-DCAUSTICSKIT_ISA_DISPATCH=OFF builds without the variant.")
string(LENGTH "${NS}" length)
string(REPLACE "," ";" objects "${OBJS}")
foreach(object IN LISTS objects)
    execute_process(COMMAND "${NM}" "${object}" OUTPUT_VARIABLE text COMMAND_ERROR_IS_FATAL ANY)
    string(REGEX MATCHALL "[^\n]+" lines "${text}")
    set(found 0)
    foreach(line IN LISTS lines)
        if(line MATCHES "^[0-9a-f]+ [A-TV-Z] (.+)$") # defined, and not local
            set(name "${CMAKE_MATCH_1}") # the next MATCHES clears it
            # The Itanium mangling has 6detail<n><NS> where a symbol first names detail::<NS>. A
            # symbol that names detail earlier abbreviates it and is refused, which is safe.
            if(name MATCHES "6detail${length}${NS}")
                math(EXPR found "${found} + 1")
            else()
                message(FATAL_ERROR
                    "${object} defines ${name} outside namespace detail::${NS} (an inline "
                    "function the compiler did not inline?), which the link could keep for "
                    "callers on other CPUs. Build with optimisation. ${off}")
            endif()
        endif()
    endforeach()
    if(found EQUAL 0)
        message(FATAL_ERROR "${object}: ${NM} lists nothing in namespace detail::${NS} (a "
                            "link-time-optimisation object?). ${off}")
    endif()
    execute_process(COMMAND "${OBJDUMP}" -h "${object}"
                    OUTPUT_VARIABLE text COMMAND_ERROR_IS_FATAL ANY)
    if(NOT text MATCHES " __text ") # or the absence below would show nothing
        message(FATAL_ERROR "${object}: ${OBJDUMP} -h lists no __text section. ${off}")
    elseif(text MATCHES "__mod_init_func|__init_offsets|__mod_term_func")
        message(FATAL_ERROR "${object} has a constructor or destructor (${CMAKE_MATCH_0}), "
                            "which would run the variant's code on every CPU. ${off}")
    endif()
endforeach()
