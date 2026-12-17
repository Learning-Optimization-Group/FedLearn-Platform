import { NativeModules } from 'react-native';
import { getToken } from './authStore';
import { captureAuthAdmission, requireCurrentAuthAdmission } from './backendScope';
import { requestOrigin } from './backendOrigin';

// Native artifact delivery (Android Kotlin ArtifactServiceModule / iOS Swift ArtifactService) streams a
// contract/bundle artifact into app-private storage, refusing bytes unless size and SHA-256 match.
// Authentication is request-specific and bound to the captured server; downloads never inherit a shared cookie jar.
interface ArtifactServiceModule {
  fetchArtifact(url: string, sha256: string, byteSize: number, credentialOrigin: string, token: string): Promise<string>;
}

const ArtifactService = NativeModules.ArtifactService as ArtifactServiceModule | undefined;

/** True when the native streaming ArtifactService module is registered on this platform. */
export function isArtifactServiceAvailable(): boolean {
  return ArtifactService != null && typeof ArtifactService.fetchArtifact === 'function';
}

/** Download (or re-use) one contract artifact; resolves to its verified local path. */
export async function fetchArtifact(url: string, sha256: string, byteSize: number): Promise<string> {
  if (!ArtifactService) {
    throw new Error('ArtifactService is not available in this build');
  }
  const admission = captureAuthAdmission();
  const origin = requestOrigin(admission.scope.origin, url);
  if (!origin) throw new Error('The artifact URL has no valid server origin.');
  const token = origin === admission.scope.origin ? await getToken(origin) : null;
  requireCurrentAuthAdmission(admission);
  const absolute = /^https?:\/\//i.test(url) ? url : url.startsWith('//')
    ? (admission.scope.origin.startsWith('https:') ? 'https:' : 'http:') + url : admission.scope.origin + url;
  return ArtifactService.fetchArtifact(absolute, sha256, byteSize, admission.scope.origin, token ?? '');
}
