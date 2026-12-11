# cmake -DIN=<object>[,<object>...] -DOUT=<object>[,<object>...] -DSUFFIX=<suffix>
#       -DREADOBJ=<llvm-readobj> -DOBJCOPY=<llvm-objcopy> -P CausticsKitIsaPrivatizeCoff.cmake
#
# CausticsKitIsaPrivatize.cmake for COFF, where each object is renamed by itself: the names
# with the suffix are shared among a variant's objects and with no other. Writes each <IN>
# as <OUT> with the functions of its shared code renamed <name><SUFFIX>, leaving its data
# shared, and fails where its code could still run for other callers or CPUs: an object that
# is not COFF (/GL, LTO); shared data, or a weak external's default, that leads to its code,
# as the link may keep that copy for every caller; an initialiser or terminator (.CRT$X),
# as those run on every CPU; a listing it cannot account for. Shared is a COMDAT the link
# may replace by another object's: every selection but "no duplicates", which a function of
# its own section has (/Gy), and "associative", which goes with its function.
cmake_minimum_required(VERSION 3.25)   # a -P script sets no policies (IN_LIST needs CMP0057)

set(off "-DCAUSTICSKIT_ISA_DISPATCH=OFF builds without the variant.")

# code: the names <object> defines in shared code.
function(read object)
    execute_process(COMMAND "${READOBJ}" --file-headers --sections --section-relocations
                            --symbols "${object}"
                    OUTPUT_VARIABLE text COMMAND_ERROR_IS_FATAL ANY)
    string(REGEX REPLACE "[][;]" "|" text "${text}")   # a line each, whatever it holds
    string(REGEX MATCHALL "[^\r\n]+" lines "${text}")
    set(text_sections "")
    set(shared "")
    set(defaults "")   # the symbols weak externals fall back to
    set(block "")
    set(index 0)       # the symbol's: one entry each, and one for each auxiliary record
    set(symbols "")
    set(unread 0)      # relocations the section headers count, less those read below
    set(unlinked 0)    # weak externals, less the defaults read
    set(fields 0)      # names, sections and classes read, less three a symbol
    set(unselected 0)  # sections flagged COMDAT, less the selections named
    foreach(line IN LISTS lines)
        if(line MATCHES "^  SymbolCount: ([0-9]+)")
            set(symbols ${CMAKE_MATCH_1})
        elseif(line MATCHES "^  (Section|Symbol) {")
            set(block ${CMAKE_MATCH_1})
        elseif(block STREQUAL "Section")
            if(line MATCHES "^    Number: ([0-9]+)")
                set(n ${CMAKE_MATCH_1})
            elseif(line MATCHES "^    Name: (\\.CRT\\$X[^ ]*)")
                message(FATAL_ERROR
                    "${object} has an initialiser or terminator (${CMAKE_MATCH_1}). ${off}")
            elseif(line MATCHES "^    RelocationCount: ([0-9]+)")
                math(EXPR unread "${unread} + ${CMAKE_MATCH_1}")
            elseif(line MATCHES "IMAGE_SCN_CNT_CODE")
                list(APPEND text_sections ${n})
            elseif(line MATCHES "IMAGE_SCN_LNK_COMDAT")
                list(APPEND shared ${n})
                math(EXPR unselected "${unselected} + 1")
            elseif(line MATCHES "^      0x[0-9A-F]+ IMAGE_REL_.* \\(([0-9]+)\\)$")
                list(APPEND relocations_${n} ${CMAKE_MATCH_1})
                math(EXPR unread "${unread} - 1")
            endif()
        elseif(line MATCHES "^    Name: (.*)$")
            set(name_${index} "${CMAKE_MATCH_1}")
            math(EXPR fields "${fields} + 1")
        elseif(line MATCHES "^    Section: .*\\((-?[0-9]+)\\)$")
            set(n ${CMAKE_MATCH_1})
            set(section_${index} ${n})
            math(EXPR fields "${fields} + 1")
        elseif(line MATCHES "^    StorageClass: ([A-Za-z]+) ")
            math(EXPR fields "${fields} + 1")
            if(CMAKE_MATCH_1 STREQUAL "External")
                list(APPEND defined_${n} "${name_${index}}")
            elseif(CMAKE_MATCH_1 STREQUAL "WeakExternal")
                math(EXPR unlinked "${unlinked} + 1")
            endif()
        elseif(line MATCHES "^    AuxSymbolCount: ([0-9]+)")
            math(EXPR index "${index} + 1 + ${CMAKE_MATCH_1}")
            math(EXPR fields "${fields} - 3")
        elseif(line MATCHES "^      Selection: ([A-Za-z]+) ")
            math(EXPR unselected "${unselected} - 1")
            if(CMAKE_MATCH_1 MATCHES "^(NoDuplicates|Associative)$")
                list(REMOVE_ITEM shared ${n})
            endif()
        elseif(line MATCHES "^      Linked: .* \\(([0-9]+)\\)$")
            list(APPEND defaults ${CMAKE_MATCH_1})
            math(EXPR unlinked "${unlinked} - 1")
        endif()
    endforeach()
    # All of the below is from the listing: a form this cannot read must not pass.
    if(NOT "${index} ${unread} ${unlinked} ${fields} ${unselected}" STREQUAL "${symbols} 0 0 0 0")
        message(FATAL_ERROR "${READOBJ} lists ${object} in a form this script cannot read "
                            "(${index} of ${symbols} symbols; unread: ${unread} relocations, "
                            "${unlinked} weak externals, ${fields} symbol fields, "
                            "${unselected} selections). ${off}")
    endif()
    if(NOT text_sections)
        message(FATAL_ERROR "${object} has no code: a /GL or LTO object? ${off}")
    endif()
    # What stays shared must not lead into this object's code, renamed or not.
    set(code "")
    foreach(n IN LISTS shared)
        if(n IN_LIST text_sections)
            list(APPEND code ${defined_${n}})
            continue()
        endif()
        foreach(i IN LISTS relocations_${n})
            if(NOT DEFINED section_${i} OR section_${i} IN_LIST text_sections)
                message(FATAL_ERROR "shared data of ${object} (${defined_${n}}) points at "
                                    "the variant's code ${name_${i}}. ${off}")
            endif()
        endforeach()
    endforeach()
    foreach(i IN LISTS defaults)
        if(NOT DEFINED section_${i} OR section_${i} IN_LIST text_sections)
            message(FATAL_ERROR "a weak external of ${object} defaults to the variant's code "
                                "${name_${i}}. ${off}")
        endif()
    endforeach()
    set(code "${code}" PARENT_SCOPE)
endfunction()

string(REPLACE "," ";" ins "${IN}")
string(REPLACE "," ";" outs "${OUT}")
foreach(in out IN ZIP_LISTS ins outs)
    read("${in}")
    set(map "")
    foreach(name IN LISTS code)
        string(APPEND map "${name} ${name}${SUFFIX}\n")
    endforeach()
    file(WRITE "${out}.syms" "${map}")
    execute_process(COMMAND "${OBJCOPY}" "--redefine-syms=${out}.syms" "${in}" "${out}"
                    COMMAND_ERROR_IS_FATAL ANY)
    read("${out}")
    foreach(name IN LISTS code)
        if(NOT name MATCHES "\\${SUFFIX}$")
            message(FATAL_ERROR "${out} kept the shared function ${name}. ${off}")
        endif()
    endforeach()
endforeach()
