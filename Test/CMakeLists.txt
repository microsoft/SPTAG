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
    file(GLOB TEST_SOCKET_FILES ${PROJECT_SOURCE_DIR}/AnnService/src/Socket/*.cpp)
    set(TEST_SERVICE_FILES
        ${PROJECT_SOURCE_DIR}/AnnService/src/Server/QueryParser.cpp
        ${PROJECT_SOURCE_DIR}/AnnService/src/Server/SearchExecutionContext.cpp
        ${PROJECT_SOURCE_DIR}/AnnService/src/Server/SearchExecutor.cpp
        ${PROJECT_SOURCE_DIR}/AnnService/src/Server/SearchService.cpp
        ${PROJECT_SOURCE_DIR}/AnnService/src/Server/ServiceContext.cpp
        ${PROJECT_SOURCE_DIR}/AnnService/src/Server/ServiceSettings.cpp
        ${PROJECT_SOURCE_DIR}/AnnService/src/Aggregator/AggregatorContext.cpp
        ${PROJECT_SOURCE_DIR}/AnnService/src/Aggregator/AggregatorExecutionContext.cpp
        ${PROJECT_SOURCE_DIR}/AnnService/src/Aggregator/AggregatorService.cpp
        ${PROJECT_SOURCE_DIR}/AnnService/src/Aggregator/AggregatorSettings.cpp
        ${PROJECT_SOURCE_DIR}/AnnService/src/Client/ClientWrapper.cpp
        ${PROJECT_SOURCE_DIR}/AnnService/src/Client/Options.cpp
    )
    add_executable(SPTAGTest ${TEST_SRC_FILES} ${TEST_HDR_FILES} ${TEST_SOCKET_FILES} ${TEST_SERVICE_FILES})
    target_link_libraries(SPTAGTest SPTAGLibStatic ssdservingLib ${Boost_LIBRARIES})

    install(TARGETS SPTAGTest
      RUNTIME DESTINATION bin  
      ARCHIVE DESTINATION lib
      LIBRARY DESTINATION lib)
endif()
