jest.mock('react-native', () => ({
  NativeModules: {
    ArtifactService: {
      fetchArtifact: jest.fn(),
    },
  },
}));

jest.mock('../lib/authStore', () => ({
  getToken: jest.fn(),
}));

import { NativeModules } from 'react-native';
import { fetchArtifact, isArtifactServiceAvailable } from '../lib/artifactService';
import { getToken } from '../lib/authStore';
import {
  admitCredentialReads,
  beginAuthentication,
  publishBackendOrigin,
} from '../lib/backendScope';

const ORIGIN = 'https://fl.example.invalid';
const FOREIGN_ORIGIN = 'https://cdn.example.invalid';
const SHA = 'a'.repeat(64);

const nativeModules = NativeModules as { ArtifactService?: { fetchArtifact?: jest.Mock } };
const initialService = nativeModules.ArtifactService!;
const initialFetch = initialService.fetchArtifact!;

function loadIsolatedArtifactService(): typeof import('../lib/artifactService') {
  let mod: typeof import('../lib/artifactService') | undefined;
  jest.isolateModules(() => {
    // eslint-disable-next-line @typescript-eslint/no-require-imports
    mod = require('../lib/artifactService');
  });
  return mod as typeof import('../lib/artifactService');
}

describe('artifactService', () => {
  beforeEach(() => {
    jest.clearAllMocks();
    nativeModules.ArtifactService = initialService;
    initialFetch.mockReset().mockResolvedValue('/data/artifacts/' + SHA);
    jest.mocked(getToken).mockResolvedValue('tok-origin');
    publishBackendOrigin(ORIGIN);
    const admission = beginAuthentication();
    admitCredentialReads(admission);
  });

  test('isArtifactServiceAvailable reflects native ArtifactService registration', () => {
    expect(isArtifactServiceAvailable()).toBe(true);
    expect(loadIsolatedArtifactService().isArtifactServiceAvailable()).toBe(true);

    nativeModules.ArtifactService = undefined;
    expect(loadIsolatedArtifactService().isArtifactServiceAvailable()).toBe(false);

    nativeModules.ArtifactService = {};
    expect(loadIsolatedArtifactService().isArtifactServiceAvailable()).toBe(false);
  });

  test('fetchArtifact resolves relative URLs against backend scope and attaches same-origin token', async () => {
    const path = await fetchArtifact(`/api/runs/r1/artifacts/${SHA}`, SHA, 1024);

    expect(path).toBe('/data/artifacts/' + SHA);
    expect(getToken).toHaveBeenCalledWith(ORIGIN);
    expect(initialFetch).toHaveBeenCalledWith(
      `${ORIGIN}/api/runs/r1/artifacts/${SHA}`,
      SHA,
      1024,
      ORIGIN,
      'tok-origin',
    );
  });

  test('fetchArtifact resolves protocol-relative URLs and never sends token to foreign origins', async () => {
    await fetchArtifact('//cdn.example.invalid/artifacts/blob.bin', SHA, 512);

    expect(getToken).not.toHaveBeenCalled();
    expect(initialFetch).toHaveBeenCalledWith(
      `${FOREIGN_ORIGIN}/artifacts/blob.bin`,
      SHA,
      512,
      ORIGIN,
      '',
    );
  });

  test('fetchArtifact rejects when ArtifactService module is missing or URL has no valid origin', async () => {
    await expect(fetchArtifact('relative-without-slash', SHA, 10)).rejects.toThrow(
      /no valid server origin/i,
    );

    nativeModules.ArtifactService = undefined;
    await expect(loadIsolatedArtifactService().fetchArtifact('/api/runs/r1/artifacts/' + SHA, SHA, 10)).rejects.toThrow(
      /ArtifactService is not available/i,
    );
  });
});
