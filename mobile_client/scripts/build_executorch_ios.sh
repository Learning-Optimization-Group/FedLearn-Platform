#!/usr/bin/env bash
# build_executorch_ios.sh — cross-compile the ExecuTorch runtime for iOS (device arm64 +
# Apple Silicon simulator arm64) and package ExecuTorch.xcframework for FedLearnCore.podspec.
#
# Pinned to the same ExecuTorch tag as Android and the host parity gate (v1.3.1).
# Produces:
#   .artifacts/executorch-ios-v<ET_VERSION>/ExecuTorch.xcframework
#   .artifacts/executorch-ios-v<ET_VERSION>/torch-headeronly
#
# Optional env vars:
#   ET_VERSION=1.3.1              ExecuTorch release tag (default 1.3.1)
#   IOS_DEPLOYMENT_TARGET=15.1    Minimum iOS version (matches Podfile / Xcode project)
#   FEDLEARN_IOS_TRAINING=0       Set to 1 to also build extension_training (FedAvg backprop)
#   JOBS=<n>                      Parallel cmake build jobs (defaults to sysctl hw.ncpu)
set -euo pipefail

[ "$(uname -s)" = "Darwin" ] || { echo "ERROR: iOS xcframework builds require macOS." >&2; exit 1; }
command -v xcodebuild >/dev/null 2>&1 || { echo "ERROR: Full Xcode is required." >&2; exit 1; }

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ET_PATCH="${SCRIPT_DIR}/patches/executorch-1.3.1-maxpool-backward-zero-init.patch"

ET_VERSION="${ET_VERSION:-1.3.1}"
ET_TAG="${ET_TAG:-v${ET_VERSION}}"
IOS_DEPLOYMENT_TARGET="${IOS_DEPLOYMENT_TARGET:-15.1}"
FEDLEARN_IOS_TRAINING="${FEDLEARN_IOS_TRAINING:-0}"
JOBS="${JOBS:-$(sysctl -n hw.ncpu)}"

OUTPUT_DIR="${OUTPUT_DIR:-${PWD}/.artifacts/executorch-ios-v${ET_VERSION}}"
ET_SRC_DIR="${OUTPUT_DIR}/executorch"
XCFRAMEWORK_OUT="${OUTPUT_DIR}/ExecuTorch.xcframework"
TORCH_SHIM_OUT="${OUTPUT_DIR}/torch-headeronly"

if [[ -d "${XCFRAMEWORK_OUT}" && -f "${TORCH_SHIM_OUT}/torch/headeronly/macros/cmake_macros.h" ]]; then
  echo "ExecuTorch iOS xcframework already built at ${OUTPUT_DIR} (cache hit)"
  echo "FEDLEARN_EXECUTORCH_XCFRAMEWORK=${XCFRAMEWORK_OUT}"
  echo "FEDLEARN_TORCH_HEADERONLY_DIR=${TORCH_SHIM_OUT}"
  exit 0
fi

PYEXE="$(python3 -c 'import sys; print(sys.executable)')"
"$PYEXE" -c 'import importlib.util as u; assert u.find_spec("torch"), "torch not importable by python3 (needed for torch/headeronly/macros/cmake_macros.h)"'

FULL_TORCH_INC="$("$PYEXE" -c 'import torch, os; print(os.path.join(os.path.dirname(torch.__file__), "include"))')"
rm -rf "${TORCH_SHIM_OUT}"
mkdir -p "${TORCH_SHIM_OUT}/torch"
cp -R "${FULL_TORCH_INC}/torch/headeronly" "${TORCH_SHIM_OUT}/torch/headeronly"

if [[ ! -d "${ET_SRC_DIR}/.git" ]]; then
  mkdir -p "${OUTPUT_DIR}"
  git clone --depth 1 --branch "${ET_TAG}" https://github.com/pytorch/executorch "${ET_SRC_DIR}"
fi
cd "${ET_SRC_DIR}"
git submodule sync
git submodule update --init --recursive --depth 1

if git apply --check "$ET_PATCH" 2>/dev/null; then
  git apply "$ET_PATCH"
elif git apply --reverse --check "$ET_PATCH" 2>/dev/null; then
  echo "ExecuTorch patch already applied: $(basename "$ET_PATCH")"
else
  echo "ERROR: $(basename "$ET_PATCH") does not apply to this ExecuTorch source" >&2
  exit 1
fi

TRAINING_FLAG="OFF"
if [[ "${FEDLEARN_IOS_TRAINING}" == "1" ]]; then
  TRAINING_FLAG="ON"
fi

build_slice() {
  local platform="$1"
  local build_dir="$2"
  local merged_lib="$3"

  cmake -S . -B "${build_dir}" \
    -DCMAKE_TOOLCHAIN_FILE="${ET_SRC_DIR}/third-party/ios-cmake/ios.toolchain.cmake" \
    -DPLATFORM="${platform}" \
    -DDEPLOYMENT_TARGET="${IOS_DEPLOYMENT_TARGET}" \
    -DCMAKE_BUILD_TYPE=Release \
    -DPYTHON_EXECUTABLE="${PYEXE}" \
    -DEXECUTORCH_BUILD_EXTENSION_MODULE=ON \
    -DEXECUTORCH_BUILD_EXTENSION_NAMED_DATA_MAP=ON \
    -DEXECUTORCH_BUILD_EXTENSION_TENSOR=ON \
    -DEXECUTORCH_BUILD_EXTENSION_DATA_LOADER=ON \
    -DEXECUTORCH_BUILD_EXTENSION_TRAINING="${TRAINING_FLAG}" \
    -DEXECUTORCH_BUILD_KERNELS_OPTIMIZED=OFF

  cmake --build "${build_dir}" -j"${JOBS}"

  local libs=(
    libexecutorch.a
    libexecutorch_core.a
    libportable_kernels.a
    libportable_ops_lib.a
    libextension_data_loader.a
    libextension_flat_tensor.a
    libextension_tensor.a
  )
  local optional_libs=(
    libkernels_util_all_deps.a
    libextension_threadpool.a
    libpthreadpool.a
    libcpuinfo.a
    libcpuinfo_internals.a
    liboptimized_native_cpu_ops_lib.a
    liboptimized_kernels.a
    libcpublas.a
    libeigen_blas.a
    liboptimized_portable_kernels.a
  )
  if [[ "${FEDLEARN_IOS_TRAINING}" == "1" ]]; then
    libs+=(libextension_training.a libextension_module.a libextension_named_data_map.a)
  fi

  local found=()
  for name in "${libs[@]}"; do
    local match
    match="$(find "${build_dir}" -name "${name}" -print -quit)"
    if [[ -z "${match}" ]]; then
      echo "ERROR: missing ${name} in ${build_dir}" >&2
      exit 1
    fi
    found+=("${match}")
  done
  for name in "${optional_libs[@]}"; do
    local match
    match="$(find "${build_dir}" -name "${name}" -print -quit)"
    if [[ -n "${match}" ]]; then
      found+=("${match}")
    fi
  done

  libtool -static -o "${merged_lib}" "${found[@]}"
}

OS_BUILD="${ET_SRC_DIR}/cmake-out-ios-os64"
SIM_BUILD="${ET_SRC_DIR}/cmake-out-ios-sim"
OS_LIB="${OUTPUT_DIR}/libExecuTorch-os64.a"
SIM_LIB="${OUTPUT_DIR}/libExecuTorch-sim.a"
HEADERS_STAGE="${OUTPUT_DIR}/headers"

build_slice "OS64" "${OS_BUILD}" "${OS_LIB}"
build_slice "SIMULATORARM64" "${SIM_BUILD}" "${SIM_LIB}"

rm -rf "${HEADERS_STAGE}" "${XCFRAMEWORK_OUT}"
mkdir -p "${HEADERS_STAGE}/executorch"
cp -R "${ET_SRC_DIR}/runtime" "${HEADERS_STAGE}/executorch/runtime"
cp -R "${ET_SRC_DIR}/extension" "${HEADERS_STAGE}/executorch/extension"
mkdir -p "${HEADERS_STAGE}/executorch/runtime/core/portable_type"
cp -R "${ET_SRC_DIR}/runtime/core/portable_type/c10" "${HEADERS_STAGE}/c10" 2>/dev/null || true
for hdr in \
  "${ET_SRC_DIR}/backends/xnnpack/third-party/pthreadpool/include/pthreadpool.h" \
  "${ET_SRC_DIR}/backends/xnnpack/third-party/cpuinfo/include/cpuinfo.h"; do
  [[ -f "${hdr}" ]] && cp "${hdr}" "${HEADERS_STAGE}/"
done

xcodebuild -create-xcframework \
  -library "${OS_LIB}" -headers "${HEADERS_STAGE}" \
  -library "${SIM_LIB}" -headers "${HEADERS_STAGE}" \
  -output "${XCFRAMEWORK_OUT}"

echo "Built ExecuTorch ${ET_VERSION} iOS XCFramework -> ${XCFRAMEWORK_OUT}"
echo "FEDLEARN_EXECUTORCH_XCFRAMEWORK=${XCFRAMEWORK_OUT}"
echo "FEDLEARN_TORCH_HEADERONLY_DIR=${TORCH_SHIM_OUT}"
