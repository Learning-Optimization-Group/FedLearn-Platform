package com.fedlearn.mobile

import android.app.Application
import com.facebook.react.PackageList
import com.facebook.react.ReactApplication
import com.facebook.react.ReactHost
import com.facebook.react.ReactNativeHost
import com.facebook.react.ReactPackage
import com.facebook.react.defaults.DefaultNewArchitectureEntryPoint.load
import com.facebook.react.defaults.DefaultReactHost.getDefaultReactHost
import com.facebook.react.defaults.DefaultReactNativeHost
import com.facebook.react.soloader.OpenSourceMergedSoMapping
import com.facebook.soloader.SoLoader

// VERIFY-BEFORE-USE: RN 0.80 New Architecture host. The app-defined C++ (CXX) TurboModule
// `NativeFedLearnCore` is surfaced by the cxxModuleProvider in android/app/src/main/jni/OnLoad.cpp; the
// New Arch TurboModule delegate must consult it (the wiring point is RN-version-specific).
class MainApplication : Application(), ReactApplication {

  override val reactNativeHost: ReactNativeHost =
    object : DefaultReactNativeHost(this) {
      override fun getPackages(): List<ReactPackage> =
        PackageList(this).packages.apply {
          add(FlServicePackage()) // exposes start/stop of the training foreground service to JS
        }

      override fun getJSMainModuleName(): String = "index"
      override fun getUseDeveloperSupport(): Boolean = BuildConfig.DEBUG && BuildConfig.FEDLEARN_METRO_ENABLED
      override val isNewArchEnabled: Boolean = true
      override val isHermesEnabled: Boolean = true
    }

  override val reactHost: ReactHost
    get() = getDefaultReactHost(applicationContext, reactNativeHost)

  override fun onCreate() {
    super.onCreate()
    // RN 0.80 merges many small JNI libs (react_featureflagsjni, etc.) into libreactnative.so; the
    // OpenSourceMergedSoMapping tells SoLoader to resolve System.loadLibrary("react_featureflagsjni")
    // and friends to the merged lib. The old SoLoader.init(this, false) can't find them -> the New-Arch
    // load() crashes with UnsatisfiedLinkError at startup.
    SoLoader.init(this, OpenSourceMergedSoMapping)
    // Hand the native FL core its app-private dir (gRPC certs + on-device data) BEFORE any
    // TurboModule lookup constructs FedLearnCoreModule.
    FedLearnNative.setDataDir(filesDir.absolutePath)
    // isNewArchEnabled is a property of the ReactNativeHost, not of this Application; use the generated
    // BuildConfig flag (RN 0.80 template convention) to decide whether to load the New Architecture.
    if (BuildConfig.IS_NEW_ARCHITECTURE_ENABLED) {
      load()
    }
  }
}
