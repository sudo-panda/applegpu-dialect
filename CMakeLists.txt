cmake_minimum_required(VERSION 3.20.0)
project(applegpu-dialect LANGUAGES CXX C)

set(CMAKE_BUILD_WITH_INSTALL_NAME_DIR ON)

set(CMAKE_CXX_STANDARD 17 CACHE STRING "C++ standard to conform to")

if(CMAKE_SOURCE_DIR STREQUAL CMAKE_CURRENT_SOURCE_DIR)
  set(EXTERNAL_PROJECT_BUILD FALSE)
  find_package(MLIR REQUIRED CONFIG)

  # Define the default argument to use by `lit` when testing.
  set(LLVM_LIT_ARGS "-sv" CACHE STRING "Default options for lit")

  message(STATUS "Using MLIRConfig.cmake in: ${MLIR_DIR}")
  message(STATUS "Using LLVMConfig.cmake in: ${LLVM_DIR}")

  set(LLVM_RUNTIME_OUTPUT_INTDIR ${CMAKE_BINARY_DIR}/bin)
  set(LLVM_LIBRARY_OUTPUT_INTDIR ${CMAKE_BINARY_DIR}/lib)
  set(MLIR_BINARY_DIR ${CMAKE_BINARY_DIR})

  list(APPEND CMAKE_MODULE_PATH "${MLIR_CMAKE_DIR}")
  list(APPEND CMAKE_MODULE_PATH "${LLVM_CMAKE_DIR}")

  include(TableGen)
  include(AddLLVM)
  include(AddMLIR)
  include(HandleLLVMOptions)
else()
  set(EXTERNAL_PROJECT_BUILD TRUE)
  # Build via external projects mechanism
  set(LLVM_RUNTIME_OUTPUT_INTDIR ${CMAKE_BINARY_DIR}/bin)
  set(LLVM_LIBRARY_OUTPUT_INTDIR ${CMAKE_BINARY_DIR}/tools/AppleGPU/lib)

  set(MLIR_BINARY_DIR ${CMAKE_BINARY_DIR})
  set(MLIR_MAIN_SRC_DIR ${LLVM_MAIN_SRC_DIR}/../mlir)
  set(MLIR_INCLUDE_DIR ${MLIR_MAIN_SRC_DIR}/include)
  set(MLIR_GENERATED_INCLUDE_DIR ${LLVM_BINARY_DIR}/tools/mlir/include)
  set(MLIR_INCLUDE_DIRS "${MLIR_INCLUDE_DIR};${MLIR_GENERATED_INCLUDE_DIR}")

  list(APPEND CMAKE_MODULE_PATH "${MLIR_MAIN_SRC_DIR}/cmake/modules")
  list(APPEND CMAKE_MODULE_PATH "${LLVM_MAIN_SRC_DIR}/cmake/modules")
endif()

set(APPLEGPU_SOURCE_DIR ${PROJECT_SOURCE_DIR})
set(APPLEGPU_BINARY_DIR ${PROJECT_BINARY_DIR})
include_directories(${LLVM_INCLUDE_DIRS})
include_directories(${MLIR_INCLUDE_DIRS})
include_directories(${APPLEGPU_SOURCE_DIR}/include)
include_directories(${APPLEGPU_BINARY_DIR}/include)
link_directories(${LLVM_BUILD_LIBRARY_DIR})
add_definitions(${LLVM_DEFINITIONS})

add_subdirectory(include)
add_subdirectory(lib)

# Triton support: the Triton plugin in triton-plugin/ and the Triton tests.
# Off by default; without it nothing of Triton is looked for, built or tested.
# Nothing here links Triton: its tools run as outside programs, and the plugin
# is a separate CMake project built with Triton's own LLVM and compiler, which
# only Triton loads.
option(APPLEGPU_ENABLE_TRITON "Build the Triton plugin and run the Triton tests" OFF)
if(APPLEGPU_ENABLE_TRITON)
  set(APPLEGPU_TRITON_BUILD_DIR "" CACHE PATH
      "Triton's CMake build folder (deps/triton/build/cmake.<platform>-cpython-<version>)")
  if(NOT APPLEGPU_TRITON_BUILD_DIR)
    file(GLOB _applegpu_triton_caches "${APPLEGPU_SOURCE_DIR}/deps/triton/build/*/CMakeCache.txt")
    if(_applegpu_triton_caches)
      list(GET _applegpu_triton_caches 0 _applegpu_triton_cache)
      get_filename_component(APPLEGPU_TRITON_BUILD_DIR "${_applegpu_triton_cache}" DIRECTORY)
    endif()
  endif()
  if(NOT EXISTS "${APPLEGPU_TRITON_BUILD_DIR}/CMakeCache.txt")
    message(FATAL_ERROR "APPLEGPU_ENABLE_TRITON is ON, but no Triton build was found in "
                        "deps/triton/build/; set APPLEGPU_TRITON_BUILD_DIR, or build without Triton")
  endif()
  # The plugin links our libraries into Triton's process, which only works
  # when both are built with the same LLVM commit.
  load_cache("${APPLEGPU_TRITON_BUILD_DIR}" READ_WITH_PREFIX _applegpu_triton_ LLVM_DIR)
  # The commit an LLVM build was made from, read from VCSRevision.h in the
  # first of `include_dirs` that has it (a build tree lists its source tree
  # first).
  function(applegpu_llvm_revision include_dirs out)
    set(_rev "")
    foreach(_dir IN LISTS include_dirs)
      if(EXISTS "${_dir}/llvm/Support/VCSRevision.h")
        file(STRINGS "${_dir}/llvm/Support/VCSRevision.h" _line REGEX "^#define LLVM_REVISION ")
        string(REGEX REPLACE "^#define LLVM_REVISION R\"\\((.*)\\)\"$" "\\1" _rev "${_line}")
        break()
      endif()
    endforeach()
    set(${out} "${_rev}" PARENT_SCOPE)
  endfunction()
  applegpu_llvm_revision("${LLVM_INCLUDE_DIRS}" _applegpu_llvm_rev)
  applegpu_llvm_revision("${_applegpu_triton_LLVM_DIR}/../../../include" _applegpu_triton_llvm_rev)
  if(NOT _applegpu_llvm_rev STREQUAL _applegpu_triton_llvm_rev)
    message(FATAL_ERROR "Triton support needs this project built with Triton's LLVM "
                        "(${_applegpu_triton_llvm_rev}), but MLIR_DIR is LLVM ${_applegpu_llvm_rev}")
  endif()

  include(ExternalProject)
  set(APPLEGPU_TRITON_PLUGIN
      "${APPLEGPU_BINARY_DIR}/triton-plugin/libAppleTritonPlugin${CMAKE_SHARED_LIBRARY_SUFFIX}")
  ExternalProject_Add(apple-triton-plugin
    SOURCE_DIR "${APPLEGPU_SOURCE_DIR}/triton-plugin"
    BINARY_DIR "${APPLEGPU_BINARY_DIR}/triton-plugin"
    CMAKE_ARGS "-DTRITON_BUILD_DIR=${APPLEGPU_TRITON_BUILD_DIR}"
               "-DAPPLEGPU_SOURCE_DIR=${APPLEGPU_SOURCE_DIR}"
               "-DAPPLEGPU_BINARY_DIR=${APPLEGPU_BINARY_DIR}"
               "-DAPPLEGPU_DIALECT_LIB=$<TARGET_FILE:MLIRAppleGPU>"
               "-DAPPLEGPU_MSL_LIB=$<TARGET_FILE:MLIRAppleGPUTargetMSL>"
               "-DAPPLEGPU_EXPAND_SUBGROUP_REDUCE_LIB=$<TARGET_FILE:MLIRAppleGPUExpandSubgroupReduce>"
    DEPENDS MLIRAppleGPU MLIRAppleGPUTargetMSL MLIRAppleGPUExpandSubgroupReduce
    BUILD_ALWAYS ON
    INSTALL_COMMAND ""
    BUILD_BYPRODUCTS "${APPLEGPU_TRITON_PLUGIN}")
  message(STATUS "Triton build: '${APPLEGPU_TRITON_BUILD_DIR}'")
else()
  message(STATUS "Triton support: off (APPLEGPU_ENABLE_TRITON)")
endif()

if(MLIR_INCLUDE_TESTS)
  add_subdirectory(test)
endif()
add_subdirectory(tools)
