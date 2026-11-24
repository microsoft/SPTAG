# Copyright (c) Microsoft Corporation. All rights reserved.
# Licensed under the MIT License.

cmake_minimum_required (VERSION 3.12)

project (SPTAGLib)
enable_testing()

function(CXX_COMPILER_DUMPVERSION _OUTPUT_VERSION)
  exec_program(${CMAKE_CXX_COMPILER}
    ARGS ${CMAKE_CXX_COMPILER_ARG1} -dumpversion
    OUTPUT_VARIABLE COMPILER_VERSION
  )

  set(${_OUTPUT_VERSION} ${COMPILER_VERSION} PARENT_SCOPE)
endfunction()

if(NOT WIN32)
    CXX_COMPILER_DUMPVERSION(CXX_COMPILER_VERSION)
endif()

option(USE_ASAN "Enable AddressSanitizer (ASAN) for memory debugging" OFF)

if(${CMAKE_CXX_COMPILER_ID} STREQUAL "GNU")
    # require at least gcc 5.0
    if (CXX_COMPILER_VERSION VERSION_LESS 5.0)
        message(FATAL_ERROR "GCC version must be at least 5.0!")
    endif()
    set (CMAKE_CXX_FLAGS "-Wall -Wunreachable-code -Wno-reorder -Wno-pessimizing-move -Wno-delete-non-virtual-dtor -Wno-sign-compare -Wno-unknown-pragmas -Wcast-align -lm -lrt -std=c++20 -fopenmp  -fno-omit-frame-pointer")
    set (CMAKE_CXX_FLAGS_RELEASE "-DNDEBUG -O3")
    set (CMAKE_C_FLAGS_RELEASE "-DNDEBUG -O3")
    set (CMAKE_CXX_FLAGS_DEBUG   "-g -DDEBUG")

    if(USE_ASAN)
        message(STATUS "ASAN is enabled")
        set(CMAKE_C_FLAGS "${CMAKE_C_FLAGS} -fsanitize=address -fno-omit-frame-pointer")
        set(CMAKE_CXX_FLAGS "${CMAKE_CXX_FLAGS} -fsanitize=address -fno-omit-frame-pointer")
        set(CMAKE_EXE_LINKER_FLAGS "${CMAKE_EXE_LINKER_FLAGS} -fsanitize=address")
        set(CMAKE_SHARED_LINKER_FLAGS "${CMAKE_SHARED_LINKER_FLAGS} -fsanitize=address")
    endif()

    find_path(NUMA_INCLUDE_DIR NAME numa.h
      HINTS $ENV{HOME}/local/include /opt/local/include /usr/local/include /usr/include)
  
    find_library(NUMA_LIBRARY NAME libnuma.so
      HINTS $ENV{HOME}/local/lib64 $ENV{HOME}/local/lib /usr/local/lib64 /usr/local/lib /opt/local/lib64 /opt/local/lib /usr/lib64 /usr/lib)

    find_library(NUMA_LIBRARY_STATIC NAME libnuma.a
      HINTS $ENV{HOME}/local/lib64 $ENV{HOME}/local/lib /usr/local/lib64 /usr/local/lib /opt/local/lib64 /opt/local/lib /usr/lib64 /usr/lib)
  
    if (NUMA_INCLUDE_DIR AND NUMA_LIBRARY AND NUMA_LIBRARY_STATIC)
        set (CMAKE_C_FLAGS "${CMAKE_C_FLAGS} -lnuma")
        set (CMAKE_CXX_FLAGS "${CMAKE_CXX_FLAGS} -lnuma")

        include_directories (${NUMA_INCLUDE_DIR})
        message (STATUS "Found numa library: inc=${NUMA_INCLUDE_DIR}, lib=${NUMA_LIBRARY}, staticlib=${NUMA_LIBRARY_STATIC}")
        add_definitions(-DNUMA)
    else ()
        set (NUMA_LIBRARY "")
        set (NUMA_LIBRARY_STATIC "")
        message (STATUS "WARNING: Numa library not found.")
        message (STATUS "Try: 'sudo yum install numactl numactl-devel' (or sudo apt-get install libnuma libnuma-dev)")
    endif ()

elseif(WIN32)
    if(NOT MSVC14)
         message(FATAL_ERROR "On Windows, only MSVC version 14 are supported!") 
    endif()
    set (CMAKE_CXX_FLAGS "${CMAKE_CXX_FLAGS} /std:c++20")
    set (NUMA_LIBRARY "")
    set (NUMA_LIBRARY_STATIC "")
    message(STATUS "CMAKE_CXX_FLAGS: ${CMAKE_CXX_FLAGS}")
else ()
    message(FATAL_ERROR "Unrecognized compiler (use GCC or MSVC)!")
endif()

if (NOT CMAKE_BUILD_TYPE)
    set (CMAKE_BUILD_TYPE Release CACHE STRING "Build types: Release Debug" FORCE)
endif()
message (STATUS "Build type: ${CMAKE_BUILD_TYPE}")

if (${CMAKE_SIZEOF_VOID_P} EQUAL "8")
    set (PROJECTNAME_ARCHITECTURE "x64")
else ()
    set (PROJECTNAME_ARCHITECTURE "x86")
endif ()
message (STATUS "Platform type: ${PROJECTNAME_ARCHITECTURE}")

set(Boost_USE_MULTITHREADED ON)

if (WIN32)
    set(Boost_USE_STATIC_LIBS ON)

    set(CMAKE_CONFIGURATION_TYPES ${CMAKE_BUILD_TYPE})
    set(CMAKE_RUNTIME_OUTPUT_DIRECTORY ${CMAKE_BINARY_DIR})
    set(CMAKE_LIBRARY_OUTPUT_DIRECTORY ${CMAKE_BINARY_DIR})
    set(CMAKE_ARCHIVE_OUTPUT_DIRECTORY ${CMAKE_BINARY_DIR})

    set (LIBRARY_OUTPUT_PATH ${CMAKE_BINARY_DIR}/${CMAKE_CFG_INTDIR})
    set (EXECUTABLE_OUTPUT_PATH ${CMAKE_BINARY_DIR}/${CMAKE_CFG_INTDIR})
else()
    set (LIBRARY_OUTPUT_PATH "${PROJECT_SOURCE_DIR}/${CMAKE_BUILD_TYPE}/")
    set (EXECUTABLE_OUTPUT_PATH "${PROJECT_SOURCE_DIR}/${CMAKE_BUILD_TYPE}/")
endif()

set (CMAKE_MODULE_PATH ${CMAKE_CURRENT_SOURCE_DIR})

find_package(OpenMP)
if (OpenMP_FOUND)
    set (CMAKE_C_FLAGS "${CMAKE_C_FLAGS} ${OpenMP_C_FLAGS}")
    set (CMAKE_CXX_FLAGS "${CMAKE_CXX_FLAGS} ${OpenMP_CXX_FLAGS}")
    set (CMAKE_EXE_LINKER_FLAGS "${CMAKE_EXE_LINKER_FLAGS} ${OpenMP_EXE_LINKER_FLAGS}")
    message (STATUS "Found openmp.")
else()
    message (FATAL_ERROR "Could no find openmp!")
endif()

find_package(Boost 1.66 COMPONENTS system thread serialization wserialization regex filesystem)
if (Boost_FOUND)
    include_directories (${Boost_INCLUDE_DIR})
    link_directories (${Boost_LIBRARY_DIR})
    message (STATUS "Found Boost.")
    message (STATUS "Include Path: ${Boost_INCLUDE_DIRS}")
    message (STATUS "Library Path: ${Boost_LIBRARY_DIRS}")
    message (STATUS "Library: ${Boost_LIBRARIES}")
else()
    message (FATAL_ERROR "Could not find Boost >= 1.67!")
endif()

option(GPU "GPU" OFF)
option(LIBRARYONLY "LIBRARYONLY" OFF)
option(ROCKSDB "ROCKSDB" OFF)
option(MULTITENANT "Build single-node multi-tenant support" OFF)
option(SPDK "SPDK" OFF)
option(TIKV "TIKV" OFF)
option(TBB "TBB" ON)
option(FOLLY "FOLLY" ON)
option(URING "URING" OFF)
option(LARGEVID "LARGEVID" OFF)
option(RABITQ "RABITQ" OFF)

if (MULTITENANT)
    set(ROCKSDB ON CACHE BOOL "ROCKSDB (required by MULTITENANT)" FORCE)
    add_definitions(-DMULTITENANT)
endif()

if (URING)
    find_path(uring_INCLUDE_DIR NAMES liburing.h)
    find_library(uring_LIBRARIES NAMES liburing.a liburing)

    if (uring_INCLUDE_DIR AND uring_LIBRARIES)
        add_library(uring::uring INTERFACE IMPORTED)
        set_target_properties(uring::uring PROPERTIES
            INTERFACE_LINK_LIBRARIES "${uring_LIBRARIES}"
            INTERFACE_INCLUDE_DIRECTORIES "${uring_INCLUDE_DIR}"
        )
        add_definitions(-DURING)
        set(uring_LIBRARIES uring::uring)
        message (STATUS "Found uring ${uring_LIBRARIES}")
    else()
        message (FATAL_ERROR "Could not find uring!")
    endif()
else()
    set(uring_LIBRARIES "")
endif()


set(RocksDB_LIBRARIES "")
if (ROCKSDB)
    find_package(RocksDB CONFIG)
    if((DEFINED RocksDB_DIR) AND RocksDB_DIR)
        if (TARGET RocksDB::rocksdb-shared)
            list(APPEND RocksDB_LIBRARIES RocksDB::rocksdb-shared)
        else()
            list(APPEND RocksDB_LIBRARIES RocksDB::rocksdb)
        endif()
        add_definitions(-DROCKSDB)
        message (STATUS "Found RocksDB ${RocksDB_VERSION} ${RocksDB_LIBRARIES}")
        message (STATUS "RocksDB: ${RocksDB_DIR}")
    else()
        set(RocksDB_LIBRARIES "")
        set(uring_LIBRARIES "")
        message (FATAL_ERROR "Could not find RocksDB!")
    endif()
endif()

set(TiKV_LIBRARIES "")
set(TiKV_PROTO_SOURCES "")
if (TIKV)
    find_package(Protobuf REQUIRED)
    find_package(gRPC CONFIG)
    if (gRPC_FOUND)
        set(TiKV_LIBRARIES gRPC::grpc++ protobuf::libprotobuf)
        add_definitions(-DTIKV)
        message (STATUS "Found gRPC for TiKV backend")
    else()
        # Fallback: try pkg-config
        find_package(PkgConfig REQUIRED)
        pkg_check_modules(GRPC REQUIRED grpc++ protobuf)
        set(TiKV_LIBRARIES ${GRPC_LIBRARIES})
        include_directories(${GRPC_INCLUDE_DIRS})
        add_definitions(-DTIKV)
        message (STATUS "Found gRPC (via pkg-config) for TiKV backend")
    endif()

    # Include generated kvproto C++ stubs
    set(KVPROTO_GEN_DIR "${PROJECT_SOURCE_DIR}/ThirdParty/kvproto/generated" CACHE PATH
        "Directory containing kvproto C++ stubs generated with the selected protobuf/gRPC tools")
    if (EXISTS "${KVPROTO_GEN_DIR}/kvproto")
        include_directories(${KVPROTO_GEN_DIR})
        file(GLOB TiKV_PROTO_SOURCES "${KVPROTO_GEN_DIR}/kvproto/*.cc")
        message (STATUS "Found kvproto generated sources: ${TiKV_PROTO_SOURCES}")
    else()
        message (WARNING "kvproto generated stubs not found at ${KVPROTO_GEN_DIR}. "
                         "Run ThirdParty/kvproto/generate_cpp.sh first!")
    endif()
endif()

set (TBB_LIBRARIES "")
if (TBB)
    find_package(TBB CONFIG)

    if (TBB_FOUND)
        list(APPEND TBB_LIBRARIES TBB::tbb)
        add_definitions(-DTBB)
        message (STATUS "Found TBB ${TBB_LIBRARIES}")
    else()
        set (TBB_INCLUDE_DIR "/usr/include/tbb")
        set (TBB_LIBRARY_PATH "/usr/lib/x86_64-linux-gnu/libtbb.so")
        if (EXISTS "${TBB_INCLUDE_DIR}")
            include_directories(${TBB_INCLUDE_DIR})
            list(APPEND TBB_LIBRARIES TBB::tbb)
            add_definitions(-DTBB)

            add_library(TBB::tbb SHARED IMPORTED)
            set_target_properties(TBB::tbb PROPERTIES
                INTERFACE_INCLUDE_DIRECTORIES "${TBB_INCLUDE_DIR}"
                IMPORTED_LOCATION "${TBB_LIBRARY_PATH}"
            )
            message (STATUS "Found TBB ${TBB_LIBRARIES}")
        else()
            message (FATAL_ERROR "Could not find TBB!")
        endif()
    endif()
endif()

set (FOLLY_LIBRARIES "")
if (FOLLY)
    set (FOLLY_INCLUDE_DIR "${PROJECT_SOURCE_DIR}/ThirdParty/folly/")
    set (FOLLY_LIBRARY_PATH "${PROJECT_SOURCE_DIR}/ThirdParty/folly/_build/libfolly.so")
    if (NOT EXISTS "${FOLLY_LIBRARY_PATH}")
        execute_process(COMMAND cmake -DBUILD_SHARED_LIBS=ON -DCMAKE_POSITION_INDEPENDENT_CODE=ON -B "${PROJECT_SOURCE_DIR}/ThirdParty/folly/_build" -S "${PROJECT_SOURCE_DIR}/ThirdParty/folly/")
        execute_process(COMMAND cmake --build "${PROJECT_SOURCE_DIR}/ThirdParty/folly/_build")
    endif()
    list (APPEND FOLLY_INCLUDE_DIR "${PROJECT_SOURCE_DIR}/ThirdParty/folly/_build/")
    if (EXISTS "${FOLLY_LIBRARY_PATH}")
        find_package(glog REQUIRED)
        include_directories(${FOLLY_INCLUDE_DIR})
        list (APPEND FOLLY_LIBRARIES FOLLY::folly glog::glog)
        add_definitions(-DFOLLY)

        add_library(FOLLY::folly SHARED IMPORTED)
        set_target_properties(FOLLY::folly PROPERTIES
            INTERFACE_INCLUDE_DIRECTORIES "${FOLLY_INCLUDE_DIR}"
            IMPORTED_LOCATION "${FOLLY_LIBRARY_PATH}"
        )
        message (STATUS "Found FOLLY ${FOLLY_LIBRARIES}")
    else ()
        message (FATAL_ERROR "Could not find FOLLY! Please build FOLLY at ${PROJECT_SOURCE_DIR}/ThirdParty/folly/ using \"cmake -DBUILD_SHARED_LIBS=ON -DCMAKE_POSITION_INDEPENDENT_CODE=ON -B _build & cmake --build _build\"")
    endif()
endif()

if (LARGEVID)
    add_definitions(-DLARGEVID)
    message (STATUS "Found LARGEVID! VID type: int64")
else()
    message (STATUS "VID type: int32")
endif()

add_subdirectory (ThirdParty/zstd/build/cmake)

add_subdirectory (AnnService)
add_subdirectory (Test)
add_subdirectory (GPUSupport)
add_subdirectory (Wrappers)
