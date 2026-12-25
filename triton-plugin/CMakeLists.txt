# The Apple Triton plugin: a shared library that Triton loads into its own
# process. It is built against Triton's headers and Triton's LLVM, never ours,
# and never linked into applegpu-opt. Every setting that must match Triton
# (source folder, LLVM, compiler, version) is read from Triton's CMake cache.
#
#   cmake -G Ninja -S triton-plugin -B build/triton-plugin \
#       -DTRITON_BUILD_DIR=deps/triton/build/cmake.<platform>-cpython-<version>
#
# The top-level CMakeLists.txt does this when it finds Triton.

cmake_minimum_required(VERSION 3.20)

set(TRITON_BUILD_DIR "" CACHE PATH "Triton's CMake build folder, holding CMakeCache.txt")
# This project's own build, whose libraries the plugin links. They must be
# built with Triton's LLVM (the top-level CMakeLists.txt checks it).
set(APPLEGPU_SOURCE_DIR "" CACHE PATH "applegpu-dialect's source folder")
set(APPLEGPU_BINARY_DIR "" CACHE PATH "applegpu-dialect's build folder")
set(APPLEGPU_DIALECT_LIB "" CACHE FILEPATH "The applegpu dialect library (libMLIRAppleGPU.a)")
set(APPLEGPU_MSL_LIB "" CACHE FILEPATH "The MSL emitter library (libMLIRAppleGPUTargetMSL.a)")
set(APPLEGPU_EXPAND_SUBGROUP_REDUCE_LIB "" CACHE FILEPATH
    "The applegpu-expand-subgroup-reduce pass (libMLIRAppleGPUExpandSubgroupReduce.a)")
foreach(_lib APPLEGPU_DIALECT_LIB APPLEGPU_MSL_LIB APPLEGPU_EXPAND_SUBGROUP_REDUCE_LIB)
  if(NOT EXISTS "${${_lib}}")
    message(FATAL_ERROR "${_lib}='${${_lib}}' does not exist")
  endif()
endforeach()
if(NOT EXISTS "${TRITON_BUILD_DIR}/CMakeCache.txt")
  message(FATAL_ERROR "TRITON_BUILD_DIR='${TRITON_BUILD_DIR}' has no CMakeCache.txt")
endif()
load_cache("${TRITON_BUILD_DIR}" READ_WITH_PREFIX TRITON_
  triton_SOURCE_DIR LLVM_DIR CMAKE_C_COMPILER CMAKE_CXX_COMPILER TRITON_VERSION)

# The same compiler as Triton, so that the C++ ABI matches.
if(NOT CMAKE_C_COMPILER)
  set(CMAKE_C_COMPILER "${TRITON_CMAKE_C_COMPILER}")
endif()
if(NOT CMAKE_CXX_COMPILER)
  set(CMAKE_CXX_COMPILER "${TRITON_CMAKE_CXX_COMPILER}")
endif()

# C is enabled only because LLVM's CMake helpers check linker flags with it.
project(AppleTritonPlugin LANGUAGES C CXX)

find_package(MLIR REQUIRED CONFIG
  PATHS "${TRITON_LLVM_DIR}/../mlir" NO_DEFAULT_PATH)
list(APPEND CMAKE_MODULE_PATH "${MLIR_CMAKE_DIR}" "${LLVM_CMAKE_DIR}")
include(AddLLVM)
include(TableGen)
include(AddMLIR)

set(TRITON_SRC "${TRITON_triton_SOURCE_DIR}")
message(STATUS "Apple Triton plugin for Triton ${TRITON_TRITON_VERSION} (${TRITON_SRC})")

# Triton's settings: C++20, no RTTI or exceptions, assertions on (Triton and
# its LLVM are built with them).
set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_VISIBILITY_PRESET hidden)

include_directories(
  ${CMAKE_CURRENT_SOURCE_DIR}
  ${CMAKE_CURRENT_BINARY_DIR}
  ${TRITON_SRC}/include
  ${TRITON_BUILD_DIR}/include
  ${TRITON_SRC}  # triton/Tools/PluginUtils.h includes python/src/ir.h
  ${APPLEGPU_SOURCE_DIR}/include
  ${APPLEGPU_BINARY_DIR}/include)
include_directories(SYSTEM ${MLIR_INCLUDE_DIRS} ${LLVM_INCLUDE_DIRS})

set(LLVM_TARGET_DEFINITIONS AppleTT.td)
set(MLIR_TABLEGEN_FLAGS -I ${TRITON_SRC}/include)
mlir_tablegen(AppleTTDialect.h.inc -gen-dialect-decls -dialect=apple_tt ${MLIR_TABLEGEN_FLAGS})
mlir_tablegen(AppleTTDialect.cpp.inc -gen-dialect-defs -dialect=apple_tt ${MLIR_TABLEGEN_FLAGS})
mlir_tablegen(AppleTTAttrs.h.inc -gen-attrdef-decls -attrdefs-dialect=apple_tt ${MLIR_TABLEGEN_FLAGS})
mlir_tablegen(AppleTTAttrs.cpp.inc -gen-attrdef-defs -attrdefs-dialect=apple_tt ${MLIR_TABLEGEN_FLAGS})
mlir_tablegen(AppleTTPasses.h.inc -gen-pass-decls -name AppleTT ${MLIR_TABLEGEN_FLAGS})
add_public_tablegen_target(AppleTTIncGen)

add_library(AppleTritonPlugin SHARED
  AppleTTDialect.cpp
  AppleAccelerateMatmul.cpp
  AppleEmitMSL.cpp
  ConvertTritonToAppleGPU.cpp
  Plugin.cpp)
add_dependencies(AppleTritonPlugin AppleTTIncGen)
target_compile_options(AppleTritonPlugin PRIVATE -O2 -fno-exceptions -fno-rtti)
# Builds with the sanitizer flags of the top-level build
# (LLVM_USE_SANITIZER), which it passes here. They are empty without
# sanitizers. The process that loads the plugin must load the sanitizer
# runtime first, because Triton's tools and Python do not link it.
set(APPLEGPU_SANITIZER_FLAGS "" CACHE STRING
    "Compile and link flags of the sanitizers, such as -fsanitize=address")
target_compile_options(AppleTritonPlugin PRIVATE ${APPLEGPU_SANITIZER_FLAGS})
target_link_options(AppleTritonPlugin PRIVATE ${APPLEGPU_SANITIZER_FLAGS})
target_compile_definitions(AppleTritonPlugin PRIVATE
  TRITON_EXT_ENABLED=1
  TRITON_VERSION="${TRITON_TRITON_VERSION}")
# Our libraries are linked in; every Triton, MLIR and LLVM symbol comes from
# the process that loads the plugin (libtriton or triton-opt).
target_link_libraries(AppleTritonPlugin PRIVATE
  "${APPLEGPU_EXPAND_SUBGROUP_REDUCE_LIB}" "${APPLEGPU_MSL_LIB}" "${APPLEGPU_DIALECT_LIB}")
# Except upstream code that Triton does not contain, linked hidden, so that
# the plugin exports no MLIR symbol (symbols.mlir):
# - SubgroupReduceLowering's patterns, in MLIRGPUTransforms;
# - the CFG-to-SCF lift: ControlFlowToSCF, in MLIRControlFlowToSCF, and
#   transformCFGToSCF, in the object CFGToSCF.cpp.o of MLIRTransformUtils.
# The archive's file alone adds only the objects that define what the plugin
# calls. The imported target would also link its dependencies, a second,
# static copy of MLIR. All of MLIRTransformUtils would also add its
# conversion driver, which the plugin calls and Triton contains, as a hidden
# second copy, so that one object is copied into an archive of its own.
# Dead stripping drops the AMD patterns of MLIRGPUTransforms' object, which
# we never use, so the plugin needs no AMD op from the process.
set(_gpu_transforms "$<TARGET_FILE:MLIRGPUTransforms>")
set(_cf_to_scf "$<TARGET_FILE:MLIRControlFlowToSCF>")
set(_cfg_to_scf "${CMAKE_CURRENT_BINARY_DIR}/libCFGToSCF.a")
add_custom_command(OUTPUT "${_cfg_to_scf}"
  COMMAND "${CMAKE_AR}" x "$<TARGET_FILE:MLIRTransformUtils>" CFGToSCF.cpp.o
  COMMAND "${CMAKE_AR}" crs "${_cfg_to_scf}" CFGToSCF.cpp.o
  DEPENDS "$<TARGET_FILE:MLIRTransformUtils>"
  WORKING_DIRECTORY "${CMAKE_CURRENT_BINARY_DIR}"
  VERBATIM)
add_custom_target(CFGToSCFArchive DEPENDS "${_cfg_to_scf}")
add_dependencies(AppleTritonPlugin CFGToSCFArchive)
set_property(TARGET AppleTritonPlugin APPEND PROPERTY LINK_DEPENDS "${_cfg_to_scf}")
if(APPLE)
  target_link_options(AppleTritonPlugin PRIVATE -undefined dynamic_lookup
    "LINKER:-load_hidden,${_gpu_transforms}" "LINKER:-load_hidden,${_cf_to_scf}"
    "LINKER:-load_hidden,${_cfg_to_scf}" "LINKER:-dead_strip")
else()
  target_link_libraries(AppleTritonPlugin PRIVATE
    "${_gpu_transforms}" "${_cf_to_scf}" "${_cfg_to_scf}")
  target_link_options(AppleTritonPlugin PRIVATE
    "LINKER:--exclude-libs,libMLIRGPUTransforms.a:libMLIRControlFlowToSCF.a:libCFGToSCF.a"
    "LINKER:--gc-sections")
endif()
