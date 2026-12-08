# A kernel's second object for x86-64-v3 (AVX2: eight lanes of Embree's SIMD), which a device
# picks on a CPU of that level (src/isa.h). mr-sanders cmake/IsaDispatch.cmake (5dd3702) for
# one variant beside the library's own flags.
#
# The link keeps one copy of an inline function for all its callers, so the variant's would
# run on CPUs it was not picked for (Tallam, "COMDAT Safe Module Level Multi versioning",
# gcc-patches, May 2015; Dawson, "VC++ /arch:AVX option - unsafe at any speed", 2016).
# - ELF: the variant links as one object whose code COMDATs are renamed <name>.csk_v3, the
#   local copies Biener suggested there (CausticsKitIsaPrivatize.cmake).
# - Mach-O: this build renames nothing. The variant is as Embree and Skia make theirs, a
#   source compiled at other flags whose inline calls must all be inlined, and every build
#   checks that they were (CausticsKitIsaCheck.cmake). A Debug build inlines nothing, so
#   there the variant is the library's own code a second time.
# - COFF with MSVC: no object passes that check, as its standard library defines functions in
#   every object (<iomanip>, which Embree's headers include, instantiates std::time_get's
#   _Getvals), and MSVC has nothing that renames. LLVM's objcopy does, where it is found
#   (CausticsKitIsaPrivatizeCoff.cmake; PLAN.md 27).
include(CheckCXXSourceCompiles)

# csk_add_isa_variant(<target> <source>...): the sources compiled again into <target> with
# the variant's flags and CSK_ISA_NS=v3, as the target <target>_v3, and CSK_ISA_V3 defined
# for both. Where the variant cannot be made it says why and does nothing.
function(csk_add_isa_variant target)
    # What the objects are for: Apple's architectures say it where they are set.
    set(arch "${CMAKE_SYSTEM_PROCESSOR}")
    if(APPLE AND CMAKE_OSX_ARCHITECTURES)
        set(arch "${CMAKE_OSX_ARCHITECTURES}")
    endif()
    if(NOT CAUSTICSKIT_ISA_DISPATCH OR NOT arch MATCHES "x86_64|AMD64")
        return()
    endif()
    set(why "")
    set(check OFF) # Mach-O: checked, not renamed
    set(coff OFF) # MSVC: renamed with LLVM's tools
    if(NOT CMAKE_SIZEOF_VOID_P EQUAL 8)
        set(why "not 64-bit")
    elseif(arch MATCHES ";")
        set(why "one compile for several architectures")
    elseif(CMAKE_CXX_COMPILER_ID MATCHES "GNU|Clang" AND CMAKE_EXECUTABLE_FORMAT STREQUAL "ELF")
        # CausticsKitIsaPrivatize.cmake reads objects with readelf and objcopy, binutils' or
        # LLVM's.
        if(NOT CMAKE_READELF OR NOT CMAKE_OBJCOPY)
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
    elseif(APPLE AND CMAKE_CXX_COMPILER_ID MATCHES "Clang" AND CMAKE_NM AND CMAKE_OBJDUMP)
        set(check ON)
        # The address and thread sanitizers and the fuzzer give an object a constructor.
        if(CAUSTICSKIT_ENABLE_SANITIZERS OR CAUSTICSKIT_ENABLE_TSAN OR CAUSTICSKIT_BUILD_FUZZERS)
            set(why "not with a sanitizer or a fuzzer")
        endif()
    elseif(CMAKE_CXX_COMPILER_ID STREQUAL "MSVC"
           AND CMAKE_CXX_COMPILER_ARCHITECTURE_ID STREQUAL "x64") # not -A ARM64 on an x64 host
        # CausticsKitIsaPrivatizeCoff.cmake reads objects with LLVM's readobj and objcopy:
        # Visual Studio's Clang tools have them, beside the compiler's own directory
        # (VC/Tools/MSVC/<version>/bin/Host<arch>/<arch>), or the PATH.
        cmake_path(GET CMAKE_CXX_COMPILER PARENT_PATH tools)
        set(tools "${tools}/../../../../../Llvm/x64/bin")
        find_program(CAUSTICSKIT_LLVM_READOBJ llvm-readobj HINTS "${tools}")
        find_program(CAUSTICSKIT_LLVM_OBJCOPY llvm-objcopy HINTS "${tools}")
        set(coff ON)
        if(NOT CAUSTICSKIT_LLVM_READOBJ OR NOT CAUSTICSKIT_LLVM_OBJCOPY)
            set(why "no llvm-readobj and llvm-objcopy (Visual Studio's Clang tools, or LLVM's)")
        endif()
    else()
        set(why "untried with these tools")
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
    # The variant's flags last on the command line, so over a host's own; native objects,
    # which the tools read: no LTO. MSVC's as Embree's common/cmake/msvc.cmake has FLAGS_AVX2:
    # cl defines no macro for the levels below AVX.
    set(flags -march=x86-64-v3 -fno-lto)
    if(coff)
        set(flags /arch:AVX2 /GL- /D__SSE3__ /D__SSSE3__ /D__SSE4_1__ /D__SSE4_2__)
    endif()
    set(on 1)
    if(check)
        # Not where nothing inlines: Debug, and no configuration.
        set(on "$<NOT:$<OR:$<CONFIG:Debug>,$<STREQUAL:$<CONFIG>,>>>")
    endif()
    target_compile_options(${lib} PRIVATE
        $<TARGET_PROPERTY:${target},COMPILE_OPTIONS> "$<${on}:${flags}>")

    if(check)
        target_sources(${target} PRIVATE $<TARGET_OBJECTS:${lib}>)
        add_custom_command(TARGET ${target} PRE_LINK
            COMMAND ${CMAKE_COMMAND}
                    "-DOBJS=$<${on}:$<JOIN:$<TARGET_OBJECTS:${lib}>,$<COMMA>>>" -DNS=v3
                    "-DNM=${CMAKE_NM}" "-DOBJDUMP=${CMAKE_OBJDUMP}"
                    -P ${CMAKE_CURRENT_FUNCTION_LIST_DIR}/CausticsKitIsaCheck.cmake
            VERBATIM)
        return()
    endif()
    if(coff)
        # An object each, renamed alike: a unity build would make one of them all.
        set_target_properties(${lib} PROPERTIES UNITY_BUILD OFF)
        set(objs "")
        set(maps "")
        foreach(source IN LISTS ARGN)
            cmake_path(GET source STEM stem)
            list(APPEND objs ${CMAKE_CURRENT_BINARY_DIR}/${lib}-$<CONFIG>-${stem}.obj)
            list(APPEND maps ${CMAKE_CURRENT_BINARY_DIR}/${lib}-$<CONFIG>-${stem}.obj.syms)
        endforeach()
        set(script ${CMAKE_CURRENT_FUNCTION_LIST_DIR}/CausticsKitIsaPrivatizeCoff.cmake)
        add_custom_command(OUTPUT ${objs}
            COMMAND ${CMAKE_COMMAND} "-DIN=$<JOIN:$<TARGET_OBJECTS:${lib}>,$<COMMA>>"
                    "-DOUT=$<JOIN:${objs},$<COMMA>>" -DSUFFIX=.csk_v3
                    "-DREADOBJ=${CAUSTICSKIT_LLVM_READOBJ}"
                    "-DOBJCOPY=${CAUSTICSKIT_LLVM_OBJCOPY}" -P ${script}
            DEPENDS ${lib} $<TARGET_OBJECTS:${lib}> ${script}
            BYPRODUCTS ${maps}
            VERBATIM)
        target_sources(${target} PRIVATE ${objs})
        return()
    endif()
    set(obj ${CMAKE_CURRENT_BINARY_DIR}/${lib}-$<CONFIG>.o) # each configuration's own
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
