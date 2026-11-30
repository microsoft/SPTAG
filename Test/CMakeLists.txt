# Copyright (c) Microsoft Corporation. All rights reserved.
# Licensed under the MIT License.

if (NOT LIBRARYONLY)
    if(NOT WIN32)
      ADD_DEFINITIONS(-DBOOST_TEST_DYN_LINK)
      message (STATUS "BOOST_TEST_DYN_LINK")
    endif()

    find_package(Boost 1.66 COMPONENTS system thread serialization wserialization regex filesystem unit_test_framework)
    if (Boost_FOUND)
        include_directories (${Boost_INCLUDE_DIR})
        link_directories (${Boost_LIBRARY_DIR})
        message (STATUS "Found Boost.")
        message (STATUS "Include Path: ${Boost_INCLUDE_DIRS}")
        message (STATUS "Library Path: ${Boost_LIBRARY_DIRS}")
        message (STATUS "Library: ${Boost_LIBRARIES}")
    else()
        message (FATAL_ERROR "Could not find Boost 1.67!")
    endif()

    include_directories(${PROJECT_SOURCE_DIR}/AnnService ${PROJECT_SOURCE_DIR}/Test ${PROJECT_SOURCE_DIR}/ThirdParty/spdk/build/include)

    file(GLOB TEST_HDR_FILES ${PROJECT_SOURCE_DIR}/Test/inc/Test.h)
    file(GLOB TEST_SRC_FILES ${PROJECT_SOURCE_DIR}/Test/src/*.cpp)
    list(REMOVE_ITEM TEST_SRC_FILES ${PROJECT_SOURCE_DIR}/Test/src/FailureTestAPI.cpp)

    if (NOT RABITQ)
        list(REMOVE_ITEM TEST_SRC_FILES
            ${PROJECT_SOURCE_DIR}/Test/src/RaBitQQuantizerTest.cpp)
    endif()

    add_executable(SPTAGTest ${TEST_SRC_FILES} ${TEST_HDR_FILES})
    target_link_libraries(SPTAGTest SPTAGLibStatic ssdservingLib ${Boost_LIBRARIES} ${TiKV_LIBRARIES})
    if (TIKV)
        # gRPC's static libs require these absl symbols; only link when the
        # TiKV backend (and thus gRPC) is in the dependency closure.
        target_link_libraries(SPTAGTest absl_synchronization absl_cord absl_cordz_info absl_cord_internal absl_cordz_functions absl_cordz_handle)
    endif()

    install(TARGETS SPTAGTest
      RUNTIME DESTINATION bin  
      ARCHIVE DESTINATION lib
      LIBRARY DESTINATION lib)
endif()

if (SPTAG_FAILURE_TESTS)
    find_package(Threads REQUIRED)

    add_executable(FailureTestAPITest failure_recovery/FailureTestAPITest.cpp src/FailureTestAPI.cpp)
    target_include_directories(FailureTestAPITest PRIVATE ${PROJECT_SOURCE_DIR}/Test)
    target_link_libraries(FailureTestAPITest Threads::Threads)
    add_test(NAME FailureTestAPI COMMAND FailureTestAPITest)

    add_executable(FailureStorageAPITest failure_recovery/FailureStorageAPITest.cpp src/FailureTestAPI.cpp)
    target_include_directories(FailureStorageAPITest PRIVATE
        ${PROJECT_SOURCE_DIR}/AnnService ${PROJECT_SOURCE_DIR}/Test)
    target_link_libraries(FailureStorageAPITest Threads::Threads)
    add_test(NAME FailureStorageAPI COMMAND FailureStorageAPITest)
endif()

if (SPTAG_FAILURE_TESTS AND TIKV AND ROCKSDB)
    add_executable(FailureRecoveryCases failure_recovery/FailureRecoveryCases.cpp)
    find_path(FAILURE_JSON_INCLUDE nlohmann/json.hpp)
    if (NOT FAILURE_JSON_INCLUDE)
        message(FATAL_ERROR "Failure cases need nlohmann/json.hpp (set FAILURE_JSON_INCLUDE)")
    endif()
    target_include_directories(FailureRecoveryCases PRIVATE ${FAILURE_JSON_INCLUDE}
        ${PROJECT_SOURCE_DIR}/AnnService ${PROJECT_SOURCE_DIR}/Test)
    target_link_libraries(FailureRecoveryCases SPTAGLibStatic ${Boost_LIBRARIES} ${TiKV_LIBRARIES})
endif()
