import { api } from '../lib/restClient';
import nativeCore from '../lib/nativeCore';
import { fetchArtifact, isArtifactServiceAvailable } from '../lib/artifactService';
import { provisionTrainingBundle, ModelDeliveryUnavailableError, type ContractProgram } from '../lib/modelProvisioning';

jest.mock('../lib/restClient', () => ({ api: { get: jest.fn(), defaults: { baseURL: 'http://127.0.0.1:8082' } } }));
jest.mock('../lib/nativeCore', () => ({
  __esModule: true,
  default: { stageBundleFile: jest.fn() } as {
    stageBundleFile: jest.Mock;
    stageBundleFileChunk?: jest.Mock;
  },
}));
jest.mock('../lib/artifactService', () => ({
  fetchArtifact: jest.fn(),
  isArtifactServiceAvailable: jest.fn(() => false),
}));

const mApi = api as unknown as { get: jest.Mock };
const mCore = nativeCore as unknown as { stageBundleFile: jest.Mock; stageBundleFileChunk?: jest.Mock };
const mFetch = fetchArtifact as unknown as jest.Mock;
const mArtifactAvail = isArtifactServiceAvailable as unknown as jest.Mock;

const LOSS = 'a'.repeat(64);
const INFER = 'b'.repeat(64);
const TRAIN = 'c'.repeat(64);

// The model programs the run's execution contract lists (its portable CPU variant).
const PROGRAMS: ContractProgram[] = [
  { relativePath: 'loss.pte', sha256: LOSS, byteSize: 1000 },
  { relativePath: 'infer.pte', sha256: INFER, byteSize: 2000 },
];

const DTO = {
  runId: 'r1',
  paramLayout: [{ name: 'fc1.weight', shape: [5, 4] }, { name: 'fc1.bias', shape: [5] }],
  totalParamCount: 43,
  lossPteUrl: '/api/runs/r1/files/loss.pte', lossSha256: 'legacy-loss',
  inferPteUrl: '/api/runs/r1/files/infer.pte', inferSha256: 'legacy-infer',
  inputsUrl: '/api/runs/r1/files/inputs.f32', inputsSha256: 'insha', inputShape: [8, 4],
  targetsUrl: '/api/runs/r1/files/targets.i64', targetsSha256: 'tgtsha',
  trainableParamNames: ['base.fc1.weight', 'base.fc1.bias'],
  classNames: ['c0', 'c1', 'c2'],
};

function serve(dto: object = DTO) {
  mApi.get.mockImplementation((url: string) => {
    if (url === '/api/runs/r1/model-bundle') return Promise.resolve({ data: dto });
    if (url.startsWith('/api/runs/r1/files/')) return Promise.resolve({ data: new Uint8Array([1, 2, 3, 4]).buffer });
    return Promise.reject(new Error('unexpected GET ' + url));
  });
  mCore.stageBundleFile.mockImplementation((name: string) => Promise.resolve('/data/files/bundle/' + name));
  mFetch.mockImplementation((_url: string, sha: string) => Promise.resolve('/data/files/artifacts/' + sha));
}

describe('provisionTrainingBundle', () => {
  beforeEach(() => {
    jest.clearAllMocks();
    mArtifactAvail.mockReturnValue(false);
    delete mCore.stageBundleFileChunk;
  });

  test('downloads each program the contract lists by its hash and size, streamed to disk natively', async () => {
    serve();

    const b = await provisionTrainingBundle('r1', PROGRAMS);

    expect(mFetch).toHaveBeenCalledWith(`http://127.0.0.1:8082/api/runs/r1/artifacts/${LOSS}`, LOSS, 1000);
    expect(mFetch).toHaveBeenCalledWith(`http://127.0.0.1:8082/api/runs/r1/artifacts/${INFER}`, INFER, 2000);
    expect(b.lossPtePath).toBe(`/data/files/artifacts/${LOSS}`);
    expect(b.lossSha256).toBe(LOSS);
    expect(b.manifest.inferPtePath).toBe(`/data/files/artifacts/${INFER}`);
    expect(b.manifest.inferSha256).toBe(INFER);
    expect(b.manifest.paramLayout).toEqual(DTO.paramLayout);
    expect(b.manifest.totalParamCount).toBe(43);
    // No program goes through the base64 bridge any more.
    const staged = mCore.stageBundleFile.mock.calls.map((c: unknown[]) => c[0]);
    expect(staged).not.toContain('loss.pte');
    expect(staged).not.toContain('infer.pte');
  });

  test('carries the run\'s class names, in label order, for importing the device\'s own data', async () => {
    serve();

    const b = await provisionTrainingBundle('r1', PROGRAMS);

    expect(b.classNames).toEqual(['c0', 'c1', 'c2']);
  });

  test('fetches no training data for a run on the device\'s own dataset', async () => {
    serve();

    const b = await provisionTrainingBundle('r1', PROGRAMS, { fixtureData: false });

    expect(mCore.stageBundleFile).not.toHaveBeenCalled();
    expect(b.inputsF32Path).toBeUndefined();
    expect(b.targetsI64Path).toBeUndefined();
    expect(b.lossPtePath).toBe(`/data/files/artifacts/${LOSS}`);
  });

  test('stages the on-device data files as before, each verified against its declared hash', async () => {
    serve();

    const b = await provisionTrainingBundle('r1', PROGRAMS);

    expect(mCore.stageBundleFile).toHaveBeenCalledWith('inputs.f32', 'AQIDBA==', 'insha');
    expect(mCore.stageBundleFile).toHaveBeenCalledWith('targets.i64', 'AQIDBA==', 'tgtsha');
    expect(b.inputsF32Path).toBe('/data/files/bundle/inputs.f32');
    expect(b.inputShape).toEqual([8, 4]);
  });

  test('downloads the trainable program when the contract lists one, with the bundle\'s parameter names', async () => {
    serve();

    const b = await provisionTrainingBundle('r1', [...PROGRAMS,
      { relativePath: 'trainable.pte', sha256: TRAIN, byteSize: 3000 }]);

    expect(mFetch).toHaveBeenCalledWith(`http://127.0.0.1:8082/api/runs/r1/artifacts/${TRAIN}`, TRAIN, 3000);
    expect(b.manifest.trainablePtePath).toBe(`/data/files/artifacts/${TRAIN}`);
    expect(b.manifest.trainableSha256).toBe(TRAIN);
    expect(b.manifest.trainableParamNames).toEqual(['base.fc1.weight', 'base.fc1.bias']);
  });

  test('leaves the manifest without a trainable program when the contract lists none', async () => {
    serve();

    const b = await provisionTrainingBundle('r1', PROGRAMS);

    expect(b.manifest.trainablePtePath).toBeUndefined();
  });

  test.each(['loss.pte', 'infer.pte'])('refuses when the contract lists no %s', async (missing) => {
    serve();

    const p = provisionTrainingBundle('r1', PROGRAMS.filter(f => f.relativePath !== missing));

    await expect(p).rejects.toBeInstanceOf(ModelDeliveryUnavailableError);
    await expect(p).rejects.toThrow(missing);
  });

  test('surfaces a failed native download naming the program and its reason', async () => {
    serve();
    mFetch.mockImplementation((_url: string, sha: string) =>
      sha === INFER ? Promise.reject(new Error('ARTIFACT_HASH_MISMATCH')) : Promise.resolve('/p/' + sha));

    const p = provisionTrainingBundle('r1', PROGRAMS);

    await expect(p).rejects.toBeInstanceOf(ModelDeliveryUnavailableError);
    await expect(p).rejects.toThrow(/infer\.pte.*ARTIFACT_HASH_MISMATCH/);
  });

  test('throws ModelDeliveryUnavailableError when no bundle is staged (404)', async () => {
    mApi.get.mockRejectedValue({ response: { status: 404 } });
    await expect(provisionTrainingBundle('r1', PROGRAMS)).rejects.toBeInstanceOf(ModelDeliveryUnavailableError);
  });

  test('refuses to stage fixture data a run on the device\'s own data does not offer', async () => {
    serve({ ...DTO, inputsUrl: null, inputsSha256: null, inputShape: [], targetsUrl: null, targetsSha256: null });
    await expect(provisionTrainingBundle('r1', PROGRAMS)).rejects.toThrow(/no fixture data/);
    expect(mCore.stageBundleFile).not.toHaveBeenCalled();
  });

  test.each(['inputsSha256', 'targetsSha256'] as const)(
    'refuses to stage data when the bundle omits %s', async (missing) => {
      serve({ ...DTO, [missing]: '' });
      await expect(provisionTrainingBundle('r1', PROGRAMS)).rejects.toBeInstanceOf(ModelDeliveryUnavailableError);
    });

  test('streams fixture data via ArtifactService when available and SHA-256 + byte sizes are valid', async () => {
    mArtifactAvail.mockReturnValue(true);
    const inSha = 'D'.repeat(64);
    const tgtSha = 'E'.repeat(64);
    serve({ ...DTO, inputsSha256: inSha, targetsSha256: tgtSha, inputShape: [8, 4] });

    const b = await provisionTrainingBundle('r1', PROGRAMS);

    expect(mFetch).toHaveBeenCalledWith('/api/runs/r1/files/inputs.f32', 'd'.repeat(64), 8 * 4 * 4);
    expect(mFetch).toHaveBeenCalledWith('/api/runs/r1/files/targets.i64', 'e'.repeat(64), 8 * 8);
    expect(mCore.stageBundleFile).not.toHaveBeenCalled();
    expect(b.inputsF32Path).toBe(`/data/files/artifacts/${'d'.repeat(64)}`);
    expect(b.targetsI64Path).toBe(`/data/files/artifacts/${'e'.repeat(64)}`);
  });

  test('stages >48 KiB payloads in bounded 48 KiB chunks via stageBundleFileChunk when ArtifactService is unavailable', async () => {
    const chunkSize = 48 * 1024;
    const inputsBuf = new Uint8Array(chunkSize + 5);
    inputsBuf.fill(0x41);
    const targetsBuf = new Uint8Array([1, 2, 3, 4]);
    const chunkMock = jest.fn().mockImplementation(
      (name: string, _b64: string, idx: number, total: number) =>
        Promise.resolve(idx === total - 1 ? `/data/files/chunked/${name}` : ''),
    );
    mCore.stageBundleFileChunk = chunkMock;

    mApi.get.mockImplementation((url: string) => {
      if (url === '/api/runs/r1/model-bundle') return Promise.resolve({ data: DTO });
      if (url === '/api/runs/r1/files/inputs.f32') return Promise.resolve({ data: inputsBuf.buffer });
      if (url === '/api/runs/r1/files/targets.i64') return Promise.resolve({ data: targetsBuf.buffer });
      return Promise.reject(new Error('unexpected GET ' + url));
    });
    mFetch.mockImplementation((_url: string, sha: string) => Promise.resolve('/data/files/artifacts/' + sha));

    const b = await provisionTrainingBundle('r1', PROGRAMS);

    expect(b.inputsF32Path).toBe('/data/files/chunked/inputs.f32');
    expect(b.targetsI64Path).toBe('/data/files/chunked/targets.i64');
    expect(mCore.stageBundleFile).not.toHaveBeenCalled();

    const inputsCalls = chunkMock.mock.calls.filter((c) => c[0] === 'inputs.f32');
    expect(inputsCalls).toHaveLength(2);
    expect(inputsCalls[0]).toEqual(['inputs.f32', expect.any(String), 0, 2, 'insha']);
    // Intermediate 48 KiB chunk (divisible by 3) emits no base64 '=' padding.
    expect((inputsCalls[0]![1] as string).endsWith('=')).toBe(false);
    expect(inputsCalls[1]).toEqual(['inputs.f32', 'QUFBQUE=', 1, 2, 'insha']);
  });

  test('refuses >48 KiB payloads when neither ArtifactService nor stageBundleFileChunk is available', async () => {
    const oversized = new Uint8Array(48 * 1024 + 1).buffer;
    mApi.get.mockImplementation((url: string) => {
      if (url === '/api/runs/r1/model-bundle') return Promise.resolve({ data: DTO });
      if (url === '/api/runs/r1/files/inputs.f32') return Promise.resolve({ data: oversized });
      if (url === '/api/runs/r1/files/targets.i64') return Promise.resolve({ data: new Uint8Array([1]).buffer });
      return Promise.reject(new Error('unexpected GET ' + url));
    });
    mFetch.mockImplementation((_url: string, sha: string) => Promise.resolve('/data/files/artifacts/' + sha));

    await expect(provisionTrainingBundle('r1', PROGRAMS)).rejects.toThrow(/legacy JSI limit/i);
  });
});
