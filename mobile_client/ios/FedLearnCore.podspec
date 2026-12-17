# FedLearnCore.podspec — compiles the shared C++ federated-learning core (../shared) + gRPC layer +
# the CXX-TurboModule bridge (../bridge/common, ../bridge/ios) into the iOS app target, and links the
# cross-compiled ExecuTorch + gRPC xcframeworks. This is how the native FL core is wired into iOS
# (the analogue of android/app/build.gradle's externalNativeBuild -> android/app/src/main/jni/CMakeLists.txt).
#
# Included only when ENV['FEDLEARN_NATIVE_IOS'] is set (see Podfile). When unset, the JS shell still
# builds cleanly and `import FedLearnCore` is absent (AppDelegate falls back via `#if canImport`).
#
# Required environment variables when FEDLEARN_NATIVE_IOS=1:
#   FEDLEARN_EXECUTORCH_XCFRAMEWORK = /abs/ExecuTorch.xcframework[:...]  (scripts/build_executorch_ios.sh)
#   FEDLEARN_GRPC_XCFRAMEWORKS      = /abs/grpc.xcframework:/abs/...     (iOS gRPC/protobuf/abseil slices)
#   FEDLEARN_PROTO_GEN_DIR          = /abs/proto/gen/cpp                 (`buf generate` from proto/)
# Optional environment variables:
#   FEDLEARN_TORCH_HEADERONLY_DIR   = /abs/torch-headeronly              (supplies cmake_macros.h if separate)
#   FEDLEARN_IOS_TRAINING           = 1                                  (enable first-order TrainableExecutorchModel)
require 'json'

pkg = JSON.parse(File.read(File.join(__dir__, '..', 'package.json')))

et_fw            = (ENV['FEDLEARN_EXECUTORCH_XCFRAMEWORK'] || '').split(':').reject(&:empty?)
proto            = ENV['FEDLEARN_PROTO_GEN_DIR']
grpc_fw          = (ENV['FEDLEARN_GRPC_XCFRAMEWORKS'] || '').split(':').reject(&:empty?)
torch_headeronly = ENV['FEDLEARN_TORCH_HEADERONLY_DIR']
ios_training     = ENV['FEDLEARN_IOS_TRAINING'] == '1'

if et_fw.empty? || proto.nil? || proto.empty? || grpc_fw.empty?
  raise <<~MSG
    [FedLearnCore] native iOS build requires the cross-compiled ExecuTorch + gRPC artifacts. Set, then re-run `pod install`:
      export FEDLEARN_EXECUTORCH_XCFRAMEWORK=/abs/path/ExecuTorch.xcframework
      export FEDLEARN_GRPC_XCFRAMEWORKS=/abs/grpc.xcframework:/abs/absl.xcframework:...
      export FEDLEARN_PROTO_GEN_DIR=/abs/path/proto/gen/cpp
      # Optional if torch/headeronly is not inside the ExecuTorch xcframework headers:
      # export FEDLEARN_TORCH_HEADERONLY_DIR=/abs/path/torch-headeronly
    Build ExecuTorch for iOS with `bash mobile_client/scripts/build_executorch_ios.sh` and generate
    stubs with `(cd proto && buf generate)`. To build the JS app WITHOUT the native core, unset FEDLEARN_NATIVE_IOS.
  MSG
end

header_paths = [
  '"$(PODS_TARGET_SRCROOT)/../shared/include"',
  '"$(PODS_TARGET_SRCROOT)/../bridge/common"',
  %Q("#{proto}"),
]
if torch_headeronly && !torch_headeronly.empty?
  header_paths << %Q("#{torch_headeronly}")
end

preprocessor_defs = ['$(inherited)']
preprocessor_defs << 'FEDLEARN_HAS_TRAINING=1' if ios_training
if ENV['FEDLEARN_IOS_THREADPOOL'] == '1'
  preprocessor_defs << 'FEDLEARN_HAS_ET_THREADPOOL=1'
  preprocessor_defs << 'ET_USE_THREADPOOL=1'
end

Pod::Spec.new do |s|
  s.name             = 'FedLearnCore'
  s.version          = pkg['version'] || '0.0.0'
  s.summary          = 'Native C++ federated-learning core (DeComFL/FedAvg via ExecuTorch) + CXX TurboModule for iOS.'
  s.homepage         = 'https://github.com/anurag2796/FedLearn-Platform'
  s.license          = { :type => 'Proprietary' }
  s.author           = 'FedLearn'
  s.platforms        = { :ios => '15.1' }
  s.source           = { :path => '.' }
  s.requires_arc     = true

  # Paths are relative to this podspec (mobile_client/ios/).
  s.source_files = [
    '../shared/src/**/*.cpp',
    '../shared/include/**/*.h',
    '../bridge/common/**/*.{h,cpp}',
    '../bridge/ios/**/*.{h,mm}',
    "#{proto}/fedlearn/v2/**/*.{cc,h}",
  ]
  unless ios_training
    s.exclude_files = [
      '../shared/src/TrainableExecutorchModel.cpp',
      '../shared/src/Qualification.cpp',
    ]
  end
  # Swift-visible / bridging-header-visible headers.
  s.public_header_files = [
    '../bridge/ios/FedLearnFactoryDelegate.h',
    '../bridge/common/DeviceState.h',
  ]

  s.vendored_frameworks = et_fw + grpc_fw

  s.pod_target_xcconfig = {
    'CLANG_CXX_LANGUAGE_STANDARD'          => 'c++20',
    'CLANG_CXX_LIBRARY'                    => 'libc++',
    'DEFINES_MODULE'                       => 'YES', # so Swift can `import FedLearnCore`
    'GCC_PREPROCESSOR_DEFINITIONS'         => preprocessor_defs.join(' '),
    'HEADER_SEARCH_PATHS'                  => header_paths.join(' '),
    'OTHER_LDFLAGS'                        => '$(inherited) -ObjC',
    # arm64 device + arm64 Apple Silicon simulator only (matches arm64-v8a mobile target).
    'EXCLUDED_ARCHS[sdk=iphonesimulator*]' => 'x86_64',
  }

  # RN runtime the bridge + factory delegate compile against.
  s.dependency 'React-Core'
  s.dependency 'ReactCommon'
  s.dependency 'React-RCTAppDelegate'   # RCTDefaultReactNativeFactoryDelegate base class
end
