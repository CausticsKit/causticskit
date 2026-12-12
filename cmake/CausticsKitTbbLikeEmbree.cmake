# oneTBB's Windows package and a source build have a debug library; Embree's packages link the
# release one. A build linking TBB's debug library would load two runtimes, and the thread cap
# and FP mode set through ours would miss Embree's threads, so TBB::tbb takes its release
# library. Call only on a TBB::tbb this lookup made.
function(csk_tbb_like_embree)
    if(NOT TARGET TBB::tbb OR NOT TARGET embree)
        return()
    endif()
    get_target_property(tbb TBB::tbb IMPORTED_CONFIGURATIONS)
    get_target_property(embree embree IMPORTED_CONFIGURATIONS)
    if(NOT tbb OR NOT embree)
        return()
    endif()
    string(TOUPPER "${tbb}" tbb)
    string(TOUPPER "${embree}" embree)
    if("DEBUG" IN_LIST tbb AND "RELEASE" IN_LIST tbb AND NOT "DEBUG" IN_LIST embree)
        # A source build lists DEBUG first, which unmapped configurations take
        foreach(config IN ITEMS DEBUG RELWITHDEBINFO MINSIZEREL)
            set_property(TARGET TBB::tbb PROPERTY MAP_IMPORTED_CONFIG_${config} RELEASE)
        endforeach()
        if(WIN32)   # else oneTBB's headers ask MSVC for the debug library (#pragma comment)
            set_property(TARGET TBB::tbb APPEND PROPERTY
                         INTERFACE_COMPILE_DEFINITIONS __TBB_NO_IMPLICIT_LINKAGE=1)
        endif()
    endif()
endfunction()
