// Typed wrapper over the NativeFedLearnCore TurboModule (bridge/specs/NativeFedLearnCore.ts).
// All app code talks to the native C++ FL core through this module — never the raw TurboModule.
import NativeFedLearnCore, { isNativeCoreAvailable } from '../../bridge/specs/NativeFedLearnCore';

// Re-exported so screens can gate the training entry point without importing the raw spec.
export { isNativeCoreAvailable };

/**
 * True only when the native C++ FL core implements LightSecAgg key agreement, share sealing,
 * and scalar/weight masking on the gRPC upload path. Today no native SecAgg masking exists in
 * FedLearnCoreModule / FederatedLoop / FedLearnClient, so this fails closed and returns false.
 */
export function isNativeSecAggMaskingSupported(): boolean {
  return false;
}

export type {
  Strategy,
  GradEstimateMethod,
  RegisterResult,
  RuntimeCompatibility,
  ServerStatus,
  RoundConfig,
  RoundResult,
  DeviceMetrics,
  ModelInfo,
  InferResult,
  ParamSpec,
  ModelManifest,
  TrainableProbe,
  QualificationReport,
} from '../../bridge/specs/NativeFedLearnCore';

export const nativeCore = NativeFedLearnCore;
export default nativeCore;
