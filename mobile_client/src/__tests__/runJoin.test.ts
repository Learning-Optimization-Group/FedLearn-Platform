import { api } from '../lib/restClient';
import nativeCore from '../lib/nativeCore';
import { getOrCreateClientId } from '../lib/clientId';
import { joinRun } from '../lib/runJoin';

jest.mock('../lib/restClient', () => ({ api: { get: jest.fn(), post: jest.fn() } }));
jest.mock('../lib/nativeCore', () => ({
  __esModule: true,
  default: { registerClient: jest.fn(), setExpectedCaFingerprint: jest.fn().mockResolvedValue(undefined) },
}));
jest.mock('../lib/clientId', () => ({ getOrCreateClientId: jest.fn() }));

const mApi = api as unknown as { get: jest.Mock; post: jest.Mock };
const mCore = nativeCore as unknown as { registerClient: jest.Mock; setExpectedCaFingerprint: jest.Mock };
const mClientId = getOrCreateClientId as jest.Mock;

const MANIFEST = {
  runId: 'r1', projectId: 'p1', recipeKey: 'CNN', strategy: 'DeComFL',
  numRounds: 5, clientsPerRound: 4, partitioningMode: 'SHARDED', seed: 42, torchVersion: '2.9.1',
};

function stubHappyPath() {
  mClientId.mockResolvedValue('device-uuid');
  // GET /api/client/projects/p1 → activeRun; GET /api/runs/r1/status → RUNNING
  mApi.get.mockImplementation((url: string) => {
    if (url === '/api/client/projects/p1') return Promise.resolve({ data: { activeRun: { runId: 'r1', status: 'RUNNING' } } });
    if (url === '/api/runs/r1/status') return Promise.resolve({ data: { status: 'RUNNING', grpcEndpoint: 'host:50001', caFingerprint: null } });
    return Promise.reject(new Error('unexpected GET ' + url));
  });
  // POST /api/runs/r1/enroll
  mApi.post.mockResolvedValue({ data: {
    runId: 'r1', projectId: 'p1', grpcEndpoint: 'host:50001', partitionId: 2, clientKind: 'SHARD',
    caFingerprint: null, connectionToken: 'tok-123', expiresAt: '2026-06-24T00:02:00Z', manifest: MANIFEST,
  }});
  mCore.registerClient.mockResolvedValue({ accepted: true, message: 'ok', assignedRound: 3, serverProtocolVersion: 2 });
}

describe('joinRun (slice 1b connect/enroll/register)', () => {
  beforeEach(() => jest.clearAllMocks());

  test('resolves run, enrolls, registers, returns JoinedRun', async () => {
    stubHappyPath();
    const out = await joinRun({ projectId: 'p1' });
    expect(mApi.get).toHaveBeenCalledWith('/api/client/projects/p1');
    expect(mApi.get).toHaveBeenCalledWith('/api/runs/r1/status');
    // Stage 3 D1: the device's capability report rides along with enrollment (informational only).
    expect(mApi.post).toHaveBeenCalledWith('/api/runs/r1/enroll',
      { capabilityReport: expect.objectContaining({ platform: expect.any(String) }) });
    expect(mCore.registerClient).toHaveBeenCalledWith('host:50001', 'r1', 'device-uuid', 'tok-123', false, '');
    expect(out.runId).toBe('r1');
    expect(out.partitionId).toBe(2);
    expect(out.assignedRound).toBe(3);
    expect(out.grpcEndpoint).toBe('host:50001');
    expect(out.manifest.torchVersion).toBe('2.9.1');
  });

  test('NEVER posts the dead /api/projects/{id}/runs route', async () => {
    stubHappyPath();
    await joinRun({ projectId: 'p1' });
    expect(mApi.post).not.toHaveBeenCalledWith('/api/projects/p1/runs', expect.anything());
  });

  test('throws when the project has no active run', async () => {
    mApi.get.mockResolvedValue({ data: { activeRun: null } });
    await expect(joinRun({ projectId: 'p1' })).rejects.toThrow(/active run/i);
    expect(mApi.post).not.toHaveBeenCalled();
  });

  test('throws when the run is FAILED during polling', async () => {
    mApi.get.mockImplementation((url: string) => {
      if (url === '/api/client/projects/p1') return Promise.resolve({ data: { activeRun: { runId: 'r1', status: 'STARTING' } } });
      if (url === '/api/runs/r1/status') return Promise.resolve({ data: { status: 'FAILED', grpcEndpoint: null } });
      return Promise.reject(new Error('unexpected'));
    });
    await expect(joinRun({ projectId: 'p1' })).rejects.toThrow(/FAILED/);
  });

  test('throws when the server rejects registration', async () => {
    stubHappyPath();
    mCore.registerClient.mockResolvedValue({ accepted: false, message: 'run full', assignedRound: -1, serverProtocolVersion: 2 });
    await expect(joinRun({ projectId: 'p1' })).rejects.toThrow(/run full|rejected/i);
  });

  test('passes useTls=true when explicitly requested', async () => {
    stubHappyPath();
    await joinRun({ projectId: 'p1', useTls: true });
    expect(mCore.registerClient).toHaveBeenCalledWith('host:50001', 'r1', 'device-uuid', 'tok-123', true, '');
  });

  test('reconnect enrolls the pinned run even after the project starts a replacement run', async () => {
    stubHappyPath();
    mApi.get.mockImplementation((url: string) => Promise.resolve({ data:
      url === '/api/runs/r1/status'
        ? { status: 'RUNNING', grpcEndpoint: 'host:50001' }
        : { activeRun: { runId: 'r2', status: 'RUNNING' } },
    }));
    mApi.post.mockResolvedValue({ data: {
      runId: 'r1', projectId: 'p1', grpcEndpoint: 'host:50001', partitionId: 2,
      connectionToken: 'tok-123', manifest: { ...MANIFEST, contractState: 'READY', contractId: 'a'.repeat(64) },
    }});

    const out = await joinRun({ projectId: 'p1', expectedRun: { runId: 'r1', contractId: 'a'.repeat(64) } });

    expect(out.runId).toBe('r1');
    expect(mApi.get).not.toHaveBeenCalledWith('/api/client/projects/p1');
    expect(mApi.post).toHaveBeenCalledWith('/api/runs/r1/enroll', expect.anything());
    expect(mCore.registerClient).toHaveBeenCalledWith('host:50001', 'r1', 'device-uuid', 'tok-123', false, '');
  });

  test.each([
    { contractState: 'READY', contractId: 'b'.repeat(64) },
    { contractState: 'UNAVAILABLE', contractId: 'a'.repeat(64) },
    { contractState: 'READY' },
  ])('refuses a reconnect contract mismatch before native registration: %j', async (contract) => {
    stubHappyPath();
    mApi.post.mockResolvedValue({ data: {
      runId: 'r1', projectId: 'p1', grpcEndpoint: 'host:50001', partitionId: 2,
      connectionToken: 'tok-123', manifest: { ...MANIFEST, ...contract },
    }});

    await expect(joinRun({ projectId: 'p1', expectedRun: { runId: 'r1', contractId: 'a'.repeat(64) } }))
      .rejects.toThrow(/contract/i);
    expect(mCore.registerClient).not.toHaveBeenCalled();
  });

  test.each([
    { runId: 'r2' },
    { projectId: 'p2' },
    { manifest: { ...MANIFEST, runId: 'r2' } },
    { manifest: { ...MANIFEST, projectId: 'p2' } },
  ])('refuses enrollment belonging to another participation before native registration: %j', async (extra) => {
    stubHappyPath();
    mApi.post.mockResolvedValue({ data: {
      runId: 'r1', projectId: 'p1', grpcEndpoint: 'host:50001', partitionId: 2,
      connectionToken: 'tok-123', manifest: MANIFEST, ...extra,
    }});

    await expect(joinRun({ projectId: 'p1' })).rejects.toThrow(/identity/i);
    expect(mCore.registerClient).not.toHaveBeenCalled();
  });

  // MO-16: each join must RE-RESOLVE the project's current active run — never reuse a stale runId. The
  // live phone test failed to join a fresh run because a stale (completed) runId lingered; pin that a
  // second join, after the owner starts a new run, targets the NEW runId end-to-end.
  test('re-resolves the active run on every call — a second join uses the NEW runId, not the stale one', async () => {
    mClientId.mockResolvedValue('device-uuid');
    const grpcById: Record<string, string> = { r1: 'host:1', r2: 'host:2' };
    let active = 'r1';
    mApi.get.mockImplementation((url: string) => {
      if (url === '/api/client/projects/p1') {
        return Promise.resolve({ data: { activeRun: { runId: active, status: 'RUNNING' } } });
      }
      const m = url.match(/^\/api\/runs\/(.+)\/status$/);
      if (m) return Promise.resolve({ data: { status: 'RUNNING', grpcEndpoint: grpcById[m[1] as string], caFingerprint: null } });
      return Promise.reject(new Error('unexpected GET ' + url));
    });
    mApi.post.mockImplementation((url: string) => {
      const rid = (url.match(/^\/api\/runs\/(.+)\/enroll$/) || [])[1] as string;
      return Promise.resolve({ data: {
        runId: rid, projectId: 'p1', grpcEndpoint: grpcById[rid], partitionId: 0, clientKind: 'SHARD',
        caFingerprint: null, connectionToken: 't-' + rid, expiresAt: '', manifest: { ...MANIFEST, runId: rid },
      }});
    });
    mCore.registerClient.mockResolvedValue({ accepted: true, message: 'ok', assignedRound: 0, serverProtocolVersion: 2 });

    const first = await joinRun({ projectId: 'p1' });
    expect(first.runId).toBe('r1');

    active = 'r2'; // owner ends r1 and starts a new run
    const second = await joinRun({ projectId: 'p1' });
    expect(second.runId).toBe('r2'); // re-resolved to the CURRENT run, not the stale r1
    expect(mApi.post).toHaveBeenCalledWith('/api/runs/r2/enroll', expect.anything()); // enrolled the NEW run
  });
});

// Server trust. The backend now tells an enrolling client whether the FL server requires TLS and hands it the server's
// certificate, so the phone can verify a self-signed deployment without anything provisioned on the device.
describe('joinRun — server trust from enrollment', () => {
  beforeEach(() => jest.clearAllMocks());

  const enrollWith = (extra: Record<string, unknown>) =>
    mApi.post.mockResolvedValue({ data: {
      runId: 'r1', projectId: 'p1', grpcEndpoint: 'host:50001', partitionId: 2, clientKind: 'SHARD',
      caFingerprint: 'srv-fp', connectionToken: 'tok-123', expiresAt: '2026-06-24T00:02:00Z', manifest: MANIFEST,
      ...extra,
    }});

  test('dials TLS when the backend says the FL server requires it, pinning caFingerprint before registerClient', async () => {
    stubHappyPath();
    enrollWith({ grpcTls: true, grpcServerCertPem: 'SERVER-PEM', caFingerprint: 'sha256:deadbeef' });
    await joinRun({ projectId: 'p1' });
    expect(mCore.setExpectedCaFingerprint).toHaveBeenCalledWith('sha256:deadbeef');
    expect(mCore.setExpectedCaFingerprint.mock.invocationCallOrder[0]).toBeLessThan(
      mCore.registerClient.mock.invocationCallOrder[0]!,
    );
    expect(mCore.registerClient).toHaveBeenCalledWith('host:50001', 'r1', 'device-uuid', 'tok-123', true, 'SERVER-PEM');
  });

  test('passes empty caFingerprint when TLS is enabled without a fingerprint', async () => {
    stubHappyPath();
    enrollWith({ grpcTls: true, grpcServerCertPem: 'SERVER-PEM', caFingerprint: null });
    await joinRun({ projectId: 'p1' });
    expect(mCore.setExpectedCaFingerprint).toHaveBeenCalledWith('');
    expect(mCore.registerClient).toHaveBeenCalledWith('host:50001', 'r1', 'device-uuid', 'tok-123', true, 'SERVER-PEM');
  });

  test('a plaintext deployment dials plaintext, clears expected caFingerprint, and passes no certificate', async () => {
    stubHappyPath();
    enrollWith({ grpcTls: false, grpcServerCertPem: null, caFingerprint: 'ignored-fp' });
    await joinRun({ projectId: 'p1' });
    expect(mCore.setExpectedCaFingerprint).toHaveBeenCalledWith('');
    expect(mCore.registerClient).toHaveBeenCalledWith('host:50001', 'r1', 'device-uuid', 'tok-123', false, '');
  });

  test('a release build refuses plaintext enrollment before native registration', async () => {
    const descriptor = Object.getOwnPropertyDescriptor(globalThis, '__DEV__');
    Object.defineProperty(globalThis, '__DEV__', {value: false, writable: true, configurable: true});
    try {
      stubHappyPath();
      enrollWith({grpcTls: false, grpcServerCertPem: null});
      await expect(joinRun({projectId: 'p1'})).rejects.toThrow(/TLS.*release|release.*TLS/i);
      expect(mCore.registerClient).not.toHaveBeenCalled();
    } finally {
      if (descriptor) Object.defineProperty(globalThis, '__DEV__', descriptor);
      else Reflect.deleteProperty(globalThis, '__DEV__');
    }
  });

  test('an explicit useTls still wins over the backend', async () => {
    stubHappyPath();
    enrollWith({ grpcTls: true, grpcServerCertPem: 'SERVER-PEM' });
    await joinRun({ projectId: 'p1', useTls: false });
    expect(mCore.registerClient).toHaveBeenCalledWith('host:50001', 'r1', 'device-uuid', 'tok-123', false, 'SERVER-PEM');
  });
});
