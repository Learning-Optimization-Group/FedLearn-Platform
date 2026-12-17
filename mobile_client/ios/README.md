# FedLearn Mobile — iOS Build & Apple Developer Signing Guide

Builds and deploys the React Native 0.80 (`FedLearn`) client on iOS simulators and physical iPhones.

## Prerequisites

- macOS with full **Xcode** (`xcodebuild -version`)
- **Apple Developer account** signed into Xcode (*Xcode → Settings → Accounts*)
- **Node.js 24+** (`node -v`)
- **CocoaPods** (`brew install cocoapods`) and Ruby **`xcodeproj`** gem (`gem install xcodeproj`)

## 1. Install JS dependencies

```bash
cd mobile_client
npm install --legacy-peer-deps
```

## 2. Configure Apple Developer signing (physical iPhone)

Never commit personal Team IDs. Configure signing via one of these methods:

- **Option A — `LocalSigning.xcconfig` (recommended, gitignored):**
  Create `mobile_client/ios/LocalSigning.xcconfig`:
  ```text
  DEVELOPMENT_TEAM = YOUR_TEAM_ID
  // Optional if your Apple Developer account needs a unique bundle identifier:
  // PRODUCT_BUNDLE_IDENTIFIER = com.yourorg.fedlearn.mobile
  ```
- **Option B — Xcode UI:**
  Open `mobile_client/ios/FedLearn.xcworkspace`, select the **FedLearn** target → **Signing & Capabilities**, enable **Automatically manage signing**, and select your Apple Developer Team.
- **Option C — CLI / archive export:**
  Pass `DEVELOPMENT_TEAM=YOUR_TEAM_ID` to `xcodebuild`, or substitute `FEDLEARN_DEVELOPMENT_TEAM` when exporting with `mobile_client/ios/ExportOptions.plist`.

## 3. Build & run the JS app shell (no native FL core)

Without `FEDLEARN_NATIVE_IOS=1`, the app builds cleanly with `ArtifactService` + `DeviceStateSampler` and surfaces projects/models cleanly while gating off on-device training:

```bash
cd mobile_client/ios
RCT_NEW_ARCH_ENABLED=1 pod install
cd ..
npm run ios                       # Simulator
npx react-native run-ios --device # Connected physical iPhone
```

If generating a fresh `.xcodeproj` from the RN template:

```bash
cd mobile_client/ios
./generate_xcodeproj.sh
```

## 4. Build with native ExecuTorch C++ FL core (`MO-14`)

To link the on-device ExecuTorch C++ trainer (`FedLearnCore.podspec`):

1. **Build ExecuTorch iOS XCFramework (`v1.3.1`):**
   ```bash
   cd mobile_client
   bash scripts/build_executorch_ios.sh
   # Optional: set FEDLEARN_IOS_TRAINING=1 to also build extension_training
   ```
2. **Generate C++ protobuf/gRPC stubs:**
   ```bash
   (cd proto && buf generate)
   ```
3. **Install pods with `FEDLEARN_NATIVE_IOS=1`:**
   ```bash
   export FEDLEARN_NATIVE_IOS=1
   export FEDLEARN_EXECUTORCH_XCFRAMEWORK="/abs/path/to/ExecuTorch.xcframework"
   export FEDLEARN_TORCH_HEADERONLY_DIR="/abs/path/to/torch-headeronly"
   export FEDLEARN_GRPC_XCFRAMEWORKS="/abs/grpc.xcframework:/abs/absl.xcframework:..."
   export FEDLEARN_PROTO_GEN_DIR="/abs/path/to/proto/gen/cpp"
   # Optional if ExecuTorch was built with EXECUTORCH_BUILD_EXTENSION_TRAINING=ON:
   # export FEDLEARN_IOS_TRAINING=1

   cd mobile_client/ios
   RCT_NEW_ARCH_ENABLED=1 pod install
   ```
4. **Deploy to a connected iPhone:**
   - Enable **Developer Mode** on the iPhone (*Settings → Privacy & Security → Developer Mode*) and trust the Mac.
   - Build & run from Xcode (`FedLearn.xcworkspace`) or `npx react-native run-ios --device`.
   - On first connection to a LAN coordinator or Metro server in a `Debug` build (`Info-Debug.plist`), accept the iOS **Local Network** prompt (`NSLocalNetworkUsageDescription`). `Release` builds use `Info.plist`, which enforces strict ATS (`NSAllowsLocalNetworking = false`).

## 5. Archiving & exporting an IPA

```bash
cd mobile_client/ios
xcodebuild archive \
  -workspace FedLearn.xcworkspace \
  -scheme FedLearn \
  -configuration Release \
  -destination 'generic/platform=iOS' \
  -archivePath build/FedLearn.xcarchive \
  DEVELOPMENT_TEAM=YOUR_TEAM_ID

FEDLEARN_DEVELOPMENT_TEAM=YOUR_TEAM_ID envsubst < ExportOptions.plist > ExportOptions.local.plist
xcodebuild -exportArchive \
  -archivePath build/FedLearn.xcarchive \
  -exportOptionsPlist ExportOptions.local.plist \
  -exportPath build/ipa
```
