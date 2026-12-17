import UIKit
import React
import React_RCTAppDelegate
import ReactAppDependencyProvider

// When the native FL core pod is installed (FEDLEARN_NATIVE_IOS=1 + ExecuTorch/gRPC xcframeworks),
// `FedLearnCore` is importable and we use its FedLearnFactoryDelegate, which registers the
// `NativeFedLearnCore` C++ TurboModule. Otherwise the app builds with the plain RN delegate and the
// TurboModule is absent (isNativeCoreAvailable() returns false cleanly).
#if canImport(FedLearnCore)
import FedLearnCore
#endif

@main
class AppDelegate: UIResponder, UIApplicationDelegate {
  var reactNativeDelegate: RCTDefaultReactNativeFactoryDelegate?
  var reactNativeFactory: RCTReactNativeFactory?

  func application(
    _ application: UIApplication,
    didFinishLaunchingWithOptions launchOptions: [UIApplication.LaunchOptionsKey: Any]? = nil
  ) -> Bool {
#if canImport(FedLearnCore)
    let delegate: RCTDefaultReactNativeFactoryDelegate = FedLearnFactoryDelegate()
#else
    let delegate: RCTDefaultReactNativeFactoryDelegate = ReactNativeDelegate()
#endif
    let factory = RCTReactNativeFactory(delegate: delegate)
    delegate.dependencyProvider = RCTAppDependencyProvider()

    reactNativeDelegate = delegate
    reactNativeFactory = factory

    // Push iOS thermal/battery into the shared C++ device-state holder while the app runs (task 17;
    // no-op unless the native core is linked — the C entry point is guarded in DeviceState.swift).
    DeviceStateSampler.shared.start()

    return true
  }

  func application(
    _ application: UIApplication,
    configurationForConnecting connectingSceneSession: UISceneSession,
    options: UIScene.ConnectionOptions
  ) -> UISceneConfiguration {
    let cfg = UISceneConfiguration(
      name: "Default Configuration",
      sessionRole: connectingSceneSession.role
    )
    cfg.delegateClass = SceneDelegate.self
    return cfg
  }
}

class SceneDelegate: UIResponder, UIWindowSceneDelegate {
  var window: UIWindow?

  func scene(
    _ scene: UIScene,
    willConnectTo session: UISceneSession,
    options connectionOptions: UIScene.ConnectionOptions
  ) {
    guard let windowScene = scene as? UIWindowScene else { return }
    let window = UIWindow(windowScene: windowScene)
    self.window = window

    if let appDelegate = UIApplication.shared.delegate as? AppDelegate,
       let factory = appDelegate.reactNativeFactory {
      factory.startReactNative(
        withModuleName: "FedLearn",
        in: window,
        launchOptions: nil
      )
    }
  }
}

class ReactNativeDelegate: RCTDefaultReactNativeFactoryDelegate {
  override func sourceURL(for bridge: RCTBridge) -> URL? {
    self.bundleURL()
  }

  override func bundleURL() -> URL? {
#if DEBUG
    RCTBundleURLProvider.sharedSettings().jsBundleURL(forBundleRoot: "index")
#else
    Bundle.main.url(forResource: "main", withExtension: "jsbundle")
#endif
  }
}
