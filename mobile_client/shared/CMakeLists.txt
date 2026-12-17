# shared/ — the cross-platform C++ FL core (libfedlearn_core).
# The full torch-free core: deterministic RNG/dtype mapping, SHA-256, safetensors + model
# management, the ExecuTorch forward wrapper, the DeComFL client, and the gRPC-free
# FederatedLoop + DataLoader (15-LLD §13 tasks 6-10). It links the ExecuTorch runtime
# (no libtorch/ATen); the gRPC transport is an optional layer on top (OFF by default).

add_library(fedlearn_core STATIC
  src/DtypeMap.cpp
  src/Sha256.cpp
  src/ModelManager.cpp
  src/DeComFLClient.cpp
  src/ExecutorchModel.cpp
  src/Safetensors.cpp
  src/DataLoader.cpp
  src/FederatedLoop.cpp
  src/BatchOrder.cpp
  src/DropoutMasks.cpp
  src/DatasetEvaluation.cpp
)

# First-order (FedAvg/FedProx) on-device training via the ExecuTorch training extension. OFF by
# default so the existing forward-only builds — including the Android arm64 cross-compile — are
# unchanged; enable with -DFEDLEARN_BUILD_TRAINING=ON against an ET build configured with
# EXECUTORCH_BUILD_EXTENSION_TRAINING=ON. It adds TrainableExecutorchModel + the training libs.
option(FEDLEARN_BUILD_TRAINING "First-order training (ET training extension + TrainableExecutorchModel)" OFF)
if(FEDLEARN_BUILD_TRAINING)
  target_sources(fedlearn_core PRIVATE src/TrainableExecutorchModel.cpp src/Qualification.cpp)
  target_compile_definitions(fedlearn_core PUBLIC FEDLEARN_HAS_TRAINING)
endif()

# Resolve the ExecuTorch static libs out of the host/cross-compiled build tree.
# Prefer optimized CPU kernels + cpublas + pthreadpool when ExecuTorch was built with
# EXECUTORCH_BUILD_KERNELS_OPTIMIZED=ON (Android arm64 & Linux parity CI), and fall back cleanly to
# portable_ops_lib + portable_kernels on macOS host / non-optimized builds.
set(_et_core_libs
  executorch
  executorch_core            # runtime_init / register_kernels / dim-order utils live here
  extension_data_loader
  extension_flat_tensor
  extension_tensor
)
# TrainingModule extends extension Module and pulls in the named-data-map (MergedDataMap); the
# training extension itself supplies execute_forward_backward + the optimizer surface.
if(FEDLEARN_BUILD_TRAINING)
  list(APPEND _et_core_libs extension_training extension_module extension_named_data_map)
endif()

set(_et_search_suffixes
  .
  lib
  configurations
  kernels/portable
  kernels/portable/cpu/util
  kernels/optimized
  extension/data_loader
  extension/flat_tensor
  extension/tensor
  extension/threadpool
  extension/training
  extension/module
  extension/named_data_map
  backends/xnnpack/third-party/pthreadpool
  backends/xnnpack/third-party/cpuinfo
)

set(_resolved "")
foreach(_lib IN LISTS _et_core_libs)
  find_library(ET_LIB_${_lib} NAMES ${_lib} lib${_lib}
    PATHS "${ET_BUILD}" PATH_SUFFIXES ${_et_search_suffixes} NO_DEFAULT_PATH REQUIRED)
  list(APPEND _resolved "${ET_LIB_${_lib}}")
endforeach()

# Optional kernel utility & optimized CPU/BLAS/threadpool archives.
foreach(_opt_lib IN ITEMS
    optimized_native_cpu_ops_lib
    optimized_kernels
    cpublas
    eigen_blas
    optimized_portable_kernels
    portable_kernels
    kernels_util_all_deps
    extension_threadpool
    pthreadpool
    cpuinfo
    cpuinfo_internals)
  find_library(ET_LIB_${_opt_lib} NAMES ${_opt_lib} lib${_opt_lib}
    PATHS "${ET_BUILD}" PATH_SUFFIXES ${_et_search_suffixes} NO_DEFAULT_PATH)
endforeach()

if(ET_LIB_optimized_native_cpu_ops_lib AND ET_LIB_optimized_kernels AND ET_LIB_cpublas)
  # Register the merged optimized+portable operator table (never force-load portable_ops_lib too,
  # and never link both optimized_portable_kernels and portable_kernels together).
  set(_et_ops_archive "${ET_LIB_optimized_native_cpu_ops_lib}")
  list(APPEND _resolved "${ET_LIB_optimized_kernels}" "${ET_LIB_cpublas}")
  if(ET_LIB_eigen_blas)
    list(APPEND _resolved "${ET_LIB_eigen_blas}")
  endif()
  if(ET_LIB_optimized_portable_kernels)
    list(APPEND _resolved "${ET_LIB_optimized_portable_kernels}")
  elseif(ET_LIB_portable_kernels)
    list(APPEND _resolved "${ET_LIB_portable_kernels}")
  else()
    message(FATAL_ERROR "fedlearn_core: neither optimized_portable_kernels nor portable_kernels found in ${ET_BUILD}")
  endif()
  message(STATUS "fedlearn_core: linking optimized CPU kernels + cpublas (${_et_ops_archive})")
else()
  find_library(ET_PORTABLE_OPS_LIB NAMES portable_ops_lib libportable_ops_lib
    PATHS "${ET_BUILD}" PATH_SUFFIXES . lib kernels/portable NO_DEFAULT_PATH REQUIRED)
  if(NOT ET_LIB_portable_kernels)
    message(FATAL_ERROR "fedlearn_core: portable_kernels not found in ${ET_BUILD}")
  endif()
  set(_et_ops_archive "${ET_PORTABLE_OPS_LIB}")
  list(APPEND _resolved "${ET_LIB_portable_kernels}")
  message(STATUS "fedlearn_core: linking portable CPU kernels (${_et_ops_archive})")
endif()

if(ET_LIB_kernels_util_all_deps)
  list(APPEND _resolved "${ET_LIB_kernels_util_all_deps}")
endif()

if(ET_LIB_extension_threadpool AND ET_LIB_pthreadpool AND ET_LIB_cpuinfo)
  list(APPEND _resolved "${ET_LIB_extension_threadpool}" "${ET_LIB_pthreadpool}" "${ET_LIB_cpuinfo}")
  if(ET_LIB_cpuinfo_internals)
    list(APPEND _resolved "${ET_LIB_cpuinfo_internals}")
  endif()
  target_compile_definitions(fedlearn_core PUBLIC FEDLEARN_HAS_ET_THREADPOOL ET_USE_THREADPOOL)
  foreach(_tp_inc IN ITEMS
      "${ET_SRC}/backends/xnnpack/third-party/pthreadpool/include"
      "${ET_SRC}/backends/xnnpack/third-party/cpuinfo/include")
    if(EXISTS "${_tp_inc}")
      target_include_directories(fedlearn_core PRIVATE "${_tp_inc}")
    endif()
  endforeach()
endif()

# The chosen ops_lib + libexecutorch register kernels and prim ops via static initializers — whole-archive so
# they survive into the final executable (else the runtime reports "operator not found", error 20).
if(APPLE)
  set(_force_ops "-Wl,-force_load,${_et_ops_archive}" "-Wl,-force_load,${ET_LIB_executorch}")
else()
  set(_force_ops "-Wl,--whole-archive" "${_et_ops_archive}" "${ET_LIB_executorch}" "-Wl,--no-whole-archive")
endif()

get_filename_component(ET_SRC_PARENT "${ET_SRC}" DIRECTORY)
# WARNING (build-invocation contract): TORCH_INCLUDE must point at a dir that exposes ONLY the
# torch/headeronly tree (it supplies the build-generated torch/headeronly/macros/cmake_macros.h that the
# ET headers include). A FULL `torch/include` also carries torch's bundled `google/protobuf/*` headers,
# which — added here as a normal include dir — SHADOW the gRPC-supplied protobuf (which reaches the grpc
# target via find_package as an -isystem include, i.e. lower search priority). That mismatch breaks the
# compile with "unknown type name 'uint8'" from torch's stale protobuf. Pass a headeronly-scoped shim
# (cp the torch/headeronly subtree into an otherwise-empty dir) or a torch whose protobuf can't leak.
target_include_directories(fedlearn_core PUBLIC
  ${CMAKE_CURRENT_SOURCE_DIR}/include
  "${ET_SRC_PARENT}"
  "${ET_SRC}/runtime/core/portable_type/c10"
  "${TORCH_INCLUDE}"            # ordered last: only the missing cmake_macros.h should fall through
)

# GNU ld reads static archives in one left-to-right pass, and extension_module (added with the
# training libs) needs extension_data_loader and extension_flat_tensor, which are listed before it.
# A group makes the linker search these archives until nothing new resolves. Apple's linker does
# not depend on archive order, so its link line is unchanged.
if(APPLE)
  set(_et_link ${_resolved})
else()
  set(_et_link "-Wl,--start-group" ${_resolved} "-Wl,--end-group")
endif()

target_link_libraries(fedlearn_core PUBLIC
  ${_force_ops}
  ${_et_link}
)
target_compile_features(fedlearn_core PUBLIC cxx_std_17)

if(FEDLEARN_BUILD_TESTS)
  enable_testing()
  add_subdirectory(tests)
endif()

# --- Optional gRPC transport layer (15-LLD §13 tasks 9-10): FedLearnClient over gRPC ---
# Requires the buf-generated C++ stubs (run `buf generate` from proto/ -> gen/cpp) plus a
# cross-compiled gRPC C++ runtime + protobuf. NOT needed for the host parity gate above, so it
# is OFF by default. FederatedLoop + DataLoader now live in fedlearn_core (FederatedLoop is
# gRPC-free via IFedLearnClient); this layer only adds the concrete gRPC client.
option(FEDLEARN_BUILD_GRPC "Build the gRPC client transport (needs buf stubs + gRPC runtime)" OFF)
if(FEDLEARN_BUILD_GRPC)
  if(NOT DEFINED GENERATED_PROTO_DIR)
    message(FATAL_ERROR "FEDLEARN_BUILD_GRPC=ON requires -DGENERATED_PROTO_DIR=/path/to/gen/cpp "
                        "(run `buf generate` from the repo proto/ directory first).")
  endif()
  # CONFIG mode (not the FindProtobuf module): protobuf 27+ split UTF-8 validation into a separate
  # utf8_validity target, and the module-mode Protobuf_LIBRARIES only names libprotobuf.a, so the final
  # link is missing utf8_range::IsStructurallyValid. The CONFIG target protobuf::libprotobuf carries the
  # full transitive graph (utf8_validity, utf8_range, abseil). GRPC_DIR is on CMAKE_PREFIX_PATH.
  find_package(protobuf CONFIG REQUIRED)
  find_package(gRPC CONFIG REQUIRED)
  if(ANDROID AND TARGET gRPC::crypto)
    # Isolate BoringSSL's optional weak function from Folly's exported sdallocx
    # function-pointer variable. Rename only the crypto archive's reference: a
    # whole-library --wrap would also rewrite legitimate Folly variable references.
    get_target_property(_crypto_configs gRPC::crypto IMPORTED_CONFIGURATIONS)
    foreach(_config IN LISTS _crypto_configs)
      get_target_property(_crypto_archive gRPC::crypto "IMPORTED_LOCATION_${_config}")
      set(_isolated_crypto "${CMAKE_BINARY_DIR}/libcrypto-${_config}-isolated.a")
      execute_process(
        COMMAND "${CMAKE_OBJCOPY}" --redefine-sym=sdallocx=fedlearn_boringssl_sdallocx
                "${_crypto_archive}" "${_isolated_crypto}"
        RESULT_VARIABLE _crypto_rename_result)
      if(NOT _crypto_rename_result EQUAL 0)
        message(FATAL_ERROR "Could not isolate the BoringSSL allocator symbol")
      endif()
      set_property(DIRECTORY APPEND PROPERTY CMAKE_CONFIGURE_DEPENDS "${_crypto_archive}")
      set_property(TARGET gRPC::crypto PROPERTY "IMPORTED_LOCATION_${_config}" "${_isolated_crypto}")
    endforeach()
  endif()
  file(GLOB FEDLEARN_GENERATED_SRCS "${GENERATED_PROTO_DIR}/fedlearn/v2/*.cc")
  add_library(fedlearn_grpc STATIC
    src/FedLearnClient.cpp
    ${FEDLEARN_GENERATED_SRCS}
  )
  target_include_directories(fedlearn_grpc PUBLIC
    ${CMAKE_CURRENT_SOURCE_DIR}/include
    ${GENERATED_PROTO_DIR}
  )
  target_link_libraries(fedlearn_grpc PUBLIC
    fedlearn_core
    gRPC::grpc++
    protobuf::libprotobuf
  )
  target_compile_features(fedlearn_grpc PUBLIC cxx_std_17)
  target_compile_definitions(fedlearn_grpc PRIVATE
    "$<$<CONFIG:Debug>:FEDLEARN_ALLOW_INSECURE_GRPC=1>")

  if(FEDLEARN_BUILD_TESTS)
    add_executable(fedlearn_grpc_tests tests/grpc_marshal_test.cpp)
    target_link_libraries(fedlearn_grpc_tests PRIVATE fedlearn_grpc GTest::gtest_main)
    include(GoogleTest)
    gtest_discover_tests(fedlearn_grpc_tests)

    # Compile the same transport for a plaintext loopback fixture independently
    # of the production library's Debug-only insecure-transport permission.
    add_executable(fedlearn_grpc_recovery_tests
      tests/grpc_recovery_test.cpp src/FedLearnClient.cpp ${FEDLEARN_GENERATED_SRCS})
    target_include_directories(fedlearn_grpc_recovery_tests PRIVATE ${GENERATED_PROTO_DIR})
    target_link_libraries(fedlearn_grpc_recovery_tests PRIVATE
      fedlearn_core gRPC::grpc++ protobuf::libprotobuf GTest::gtest_main)
    target_compile_definitions(fedlearn_grpc_recovery_tests PRIVATE FEDLEARN_ALLOW_INSECURE_GRPC=1)
    gtest_discover_tests(fedlearn_grpc_recovery_tests)
  endif()
endif()
