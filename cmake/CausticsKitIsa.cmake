# A kernel's second object for x86-64-v3 (AVX2: eight lanes of Embree's SIMD), which a device
# picks on a CPU of that level (src/isa.h). mr-sanders cmake/IsaDispatch.cmake (5dd3702) for
# one variant beside the library's own flags.
include(CheckCXXSourceCompiles)

# csk_add_isa_variant(<target> <source>...): the sources compiled again into <target> with
# -march=x86-64-v3 and CSK_ISA_NS=v3, as the target <target>_v3, and CSK_ISA_V3 defined for
# both. Where the variant cannot be made it says why and does nothing.
function(csk_add_isa_variant target)
    if(NOT CAUSTICSKIT_ISA_DISPATCH OR NOT CMAKE_SYSTEM_PROCESSOR MATCHES "x86_64|AMD64")
        return()
    endif()
    # CausticsKitIsaPrivatize.cmake reads ELF objects with readelf and objcopy, binutils' or
    # LLVM's.
    set(why "")
    if(NOT CMAKE_CXX_COMPILER_ID MATCHES "GNU|Clang" OR
       NOT CMAKE_EXECUTABLE_FORMAT STREQUAL "ELF" OR NOT CMAKE_SIZEOF_VOID_P EQUAL 8)
        set(why "not GCC or Clang for 64-bit ELF")
    elseif(NOT CMAKE_READELF OR NOT CMAKE_OBJCOPY)
        set(why "no readelf or objcopy")
    else()
        # Before libstdc++ 13, <iostream> (Embree's SIMD headers include it) gives every
        # object a constructor, which would run the variant's code on every CPU. Other
        # standard libraries are untried.
        check_cxx_source_compiles("#include <cstddef>
#if !defined(_GLIBCXX_RELEASE) || _GLIBCXX_RELEASE < 13
#error
#endif
int main() {}" CSK_HAVE_LIBSTDCXX_13)
        if(NOT CSK_HAVE_LIBSTDCXX_13)
            set(why "not libstdc++ 13 or later")
        endif()
    endif()
    if(why)
        message(STATUS "CausticsKit: no x86-64-v3 object of ${target}'s kernels: ${why}")
        return()
    endif()

    set(lib ${target}_v3)
    add_library(${lib} OBJECT ${ARGN})
    # The target's own macros, directories, options and visibility: a header that branches
    # on one of them must not lay a struct out two ways.
    foreach(property CXX_VISIBILITY_PRESET VISIBILITY_INLINES_HIDDEN POSITION_INDEPENDENT_CODE)
        get_target_property(value ${target} ${property})
        set_target_properties(${lib} PROPERTIES ${property} "${value}")
    endforeach()
    target_compile_features(${lib} PRIVATE cxx_std_20)
    target_compile_definitions(${target} PRIVATE CSK_ISA_V3=1)
    target_compile_definitions(${lib} PRIVATE
        CSK_ISA_NS=v3 $<TARGET_PROPERTY:${target},COMPILE_DEFINITIONS>)
    target_include_directories(${lib} SYSTEM PRIVATE
        $<TARGET_PROPERTY:${target},INCLUDE_DIRECTORIES>)
    # -march last on the command line, so over a host's own. objcopy renames in native
    # objects only: no LTO.
    target_compile_options(${lib} PRIVATE
        $<TARGET_PROPERTY:${target},COMPILE_OPTIONS> -march=x86-64-v3 -fno-lto)

    # The link keeps one copy of an inline function for all its callers, so the variant's
    # would run on CPUs it was not picked for (Tallam, "COMDAT Safe Module Level Multi
    # versioning", gcc-patches, May 2015). It links as one object whose code COMDATs are
    # renamed <name>.csk_v3, the local copies Biener suggested there.
    set(obj ${CMAKE_CURRENT_BINARY_DIR}/${lib}.o)
    set(script ${CMAKE_CURRENT_FUNCTION_LIST_DIR}/CausticsKitIsaPrivatize.cmake)
    add_custom_command(OUTPUT ${obj}
        COMMAND ${CMAKE_CXX_COMPILER} -r -nostdlib -o ${obj} $<TARGET_OBJECTS:${lib}>
        COMMAND ${CMAKE_COMMAND} -DOBJ=${obj} -DSUFFIX=.csk_v3
                -DREADELF=${CMAKE_READELF} -DOBJCOPY=${CMAKE_OBJCOPY} -P ${script}
        DEPENDS ${lib} $<TARGET_OBJECTS:${lib}> ${script}
        BYPRODUCTS ${obj}.syms
        COMMAND_EXPAND_LISTS VERBATIM)
    target_sources(${target} PRIVATE ${obj})
endfunction()
