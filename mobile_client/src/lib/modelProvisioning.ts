// On-device model + training-data provisioning for a run. The model programs (the ExecuTorch .pte graphs) are the
// ones the run's execution contract lists; each is streamed natively to app-private storage and verified against the
// contract's size and SHA-256 (artifactService). The bundle endpoint (GET /api/runs/{runId}/model-bundle) supplies
// the parameter layout and the on-device data files, which are still staged through nativeCore.stageBundleFile
// (sha256-verified before writing, MO-7). Returns the local paths training.ts feeds to loadModel /
// setTrainingDataFromFiles.
import { api } from './restClient';
import nativeCore, { type ModelManifest, type ParamSpec, type TrainableProbe } from './nativeCore';
import { readError } from './errors';
import { fetchArtifact, isArtifactServiceAvailable } from './artifactService';

export interface ModelBundle {
  manifest: ModelManifest; // paramLayout + totalParamCount + inferPtePath/inferSha256
  lossPtePath: string; // forward(flat,x,y) -> loss graph (weights-free .pte)
  lossSha256: string;
  // The run's fixture data; absent for a run that trains the device's own dataset snapshot.
  inputsF32Path?: string; // row-major float32, shape = inputShape
  inputShape?: number[];
  targetsI64Path?: string; // int64 labels
  classNames: string[]; // the run's classes in label order; a device's own dataset is imported against them
  // The trainable program's qualification probe (Stage 3 D2); absent when no trainable program is listed or the
  // bundle carries none.
  trainableProbe?: TrainableProbe;
}

// The backend ModelBundleDto (RunController#modelBundle). File fields are URLs under /api/runs/{id}/files.
interface ModelBundleDto {
  runId: string;
  paramLayout: ParamSpec[];
  totalParamCount: number;
  lossPteUrl: string;
  lossSha256: string;
  inferPteUrl: string;
  inferSha256: string;
  // The run's fixture batch; null (and an empty shape) for a run that trains on each device's own dataset.
  inputsUrl: string | null;
  inputsSha256: string | null;
  inputShape: number[];
  targetsUrl: string | null;
  targetsSha256: string | null;
  // First-order (FedAvg) trainable graph — present only when the backend staged one for this run.
  // Absent => DeComFL-only: the manifest omits trainablePtePath and the native core runs zeroth-order.
  trainablePteUrl?: string | null;
  trainableSha256?: string | null;
  trainableParamNames?: string[] | null;
  classNames?: string[] | null;
  trainableProbe?: TrainableProbe | null;
}

/** Thrown when the model/data bundle can't be fetched/staged (distinguished so the UI can show a precise
 *  message rather than a generic failure). */
export class ModelDeliveryUnavailableError extends Error {
  constructor(message: string) {
    super(message);
    this.name = 'ModelDeliveryUnavailableError';
  }
}

// 48 KiB raw chunk size (divisible by 3 so intermediate base64 chunks never emit '=' padding).
const BOUNDED_STAGE_CHUNK_BYTES = 48 * 1024;
const SHA256_HEX = /^[0-9a-f]{64}$/i;

function computeFixtureByteSizes(shape: number[]): { inputsBytes?: number; targetsBytes?: number } {
  if (!Array.isArray(shape) || shape.length === 0) return {};
  if (!shape.every(d => Number.isSafeInteger(d) && d > 0)) return {};
  const totalElements = shape.reduce((acc, d) => acc * d, 1);
  const inputsBytes = totalElements * 4;
  const targetsBytes = shape[0]! * 8;
  if (!Number.isSafeInteger(inputsBytes) || !Number.isSafeInteger(targetsBytes)) return {};
  return { inputsBytes, targetsBytes };
}

/**
 * Download one bundle binary and stage it into app-private storage; returns its local path.
 * Prefers native streaming via ArtifactService when expected byte size and SHA-256 are known so
 * multi-MB files never allocate in JS or cross JSI; otherwise streams bounded base64 chunks via
 * stageBundleFileChunk (falling back to single-call stageBundleFile only for small <=48 KiB payloads).
 */
async function fetchAndStage(
  url: string | null,
  filename: string,
  expectedSha256: string | null,
  expectedByteSize?: number,
): Promise<string> {
  if (!url) {
    throw new ModelDeliveryUnavailableError(`The model bundle offers no ${filename}; this run has no fixture data.`);
  }
  if (!expectedSha256) {
    throw new ModelDeliveryUnavailableError(
      `The model bundle did not declare a sha256 for ${filename}; refusing to stage an unverifiable file.`,
    );
  }
  if (
    typeof isArtifactServiceAvailable === 'function'
    && isArtifactServiceAvailable()
    && expectedByteSize != null
    && expectedByteSize >= 0
    && SHA256_HEX.test(expectedSha256)
  ) {
    try {
      return await fetchArtifact(url, expectedSha256.toLowerCase(), expectedByteSize);
    } catch (e: unknown) {
      throw new ModelDeliveryUnavailableError(`Could not stage ${filename}: ${readError(e)}`);
    }
  }

  const res = await api.get(url, { responseType: 'arraybuffer' });
  const bytes = new Uint8Array(res.data as ArrayBuffer);
  try {
    if (typeof nativeCore.stageBundleFileChunk === 'function') {
      const totalChunks = Math.max(1, Math.ceil(bytes.byteLength / BOUNDED_STAGE_CHUNK_BYTES));
      let stagedPath = '';
      for (let i = 0; i < totalChunks; i += 1) {
        const start = i * BOUNDED_STAGE_CHUNK_BYTES;
        const end = Math.min(bytes.byteLength, start + BOUNDED_STAGE_CHUNK_BYTES);
        const chunkB64 = uint8SliceToBase64(bytes, start, end);
        stagedPath = await nativeCore.stageBundleFileChunk(filename, chunkB64, i, totalChunks, expectedSha256);
      }
      if (!stagedPath) {
        throw new Error(`chunked staging returned no path for ${filename}`);
      }
      return stagedPath;
    }

    if (bytes.byteLength > BOUNDED_STAGE_CHUNK_BYTES) {
      throw new Error(
        `${filename} (${bytes.byteLength} bytes) exceeds the ${BOUNDED_STAGE_CHUNK_BYTES}-byte legacy JSI limit; `
        + 'streaming ArtifactService or chunked staging is required.',
      );
    }
    const base64 = uint8SliceToBase64(bytes, 0, bytes.byteLength);
    return await nativeCore.stageBundleFile(filename, base64, expectedSha256);
  } catch (e: unknown) {
    // Most commonly a sha256 mismatch (tampered/corrupted download); surface it as the delivery
    // error the UI already knows how to present, keeping the native detail in the message.
    throw new ModelDeliveryUnavailableError(`Could not stage ${filename}: ${readError(e)}`);
  }
}

/**
 * Fetch + stage the model bundle and on-device training partition for a run. Every staged file
 * (loss.pte, infer.pte, inputs.f32, targets.i64) is sha256-verified against the bundle's declared
 * hashes at staging time; loadModel additionally re-verifies the two .pte graphs on load.
 */
/** A model program the run's execution contract lists: its file name, digest and size. */
export interface ContractProgram {
  relativePath: string;
  sha256: string;
  byteSize: number;
}

/**
 * Download one model program the contract lists, streamed natively to app-private storage and verified against the
 * contract's size and digest. Returns its local path.
 */
async function fetchProgram(runId: string, program: ContractProgram): Promise<string> {
  const url = `${api.defaults.baseURL ?? ''}/api/runs/${runId}/artifacts/${program.sha256}`;
  try {
    return await fetchArtifact(url, program.sha256, program.byteSize);
  } catch (e) {
    throw new ModelDeliveryUnavailableError(`Could not download ${program.relativePath}: ${readError(e)}`);
  }
}

/**
 * Provision a run's on-device training bundle. The model programs come from the execution contract, by digest
 * (`programs`, its portable CPU variant): the loss and inference graphs, and the trainable graph when listed. The
 * bundle endpoint still supplies the parameter layout, the trainable parameter names and the on-device data files,
 * which are staged as before until datasets become on-device imports (Stage 3, section B).
 */
export async function provisionTrainingBundle(
  runId: string,
  programs: ContractProgram[],
  options: { fixtureData?: boolean } = {},
): Promise<ModelBundle> {
  const fixtureData = options.fixtureData ?? true;
  const byName = new Map(programs.map(p => [p.relativePath, p]));
  const loss = byName.get('loss.pte');
  const infer = byName.get('infer.pte');
  for (const [name, program] of [['loss.pte', loss], ['infer.pte', infer]] as const) {
    if (!program) {
      throw new ModelDeliveryUnavailableError(`This run's execution contract lists no ${name}.`);
    }
  }
  let dto: ModelBundleDto;
  try {
    const res = await api.get<ModelBundleDto>(`/api/runs/${runId}/model-bundle`);
    dto = res.data;
  } catch (e) {
    throw new ModelDeliveryUnavailableError(`Could not fetch the model bundle: ${readError(e)}`);
  }

  const fixtureSizes = fixtureData ? computeFixtureByteSizes(dto.inputShape) : {};

  // A run on the device's own dataset takes no training data from the server.
  const [lossPtePath, inferPtePath, inputsF32Path, targetsI64Path] = await Promise.all([
    fetchProgram(runId, loss!),
    fetchProgram(runId, infer!),
    fixtureData
      ? fetchAndStage(dto.inputsUrl, 'inputs.f32', dto.inputsSha256, fixtureSizes.inputsBytes)
      : Promise.resolve(undefined),
    fixtureData
      ? fetchAndStage(dto.targetsUrl, 'targets.i64', dto.targetsSha256, fixtureSizes.targetsBytes)
      : Promise.resolve(undefined),
  ]);

  const manifest: ModelManifest = {
    paramLayout: dto.paramLayout,
    totalParamCount: dto.totalParamCount,
    inferPtePath,
    inferSha256: infer!.sha256,
  };

  // First-order runs list a trainable graph; its local path and the canonical trainable-parameter names go to the
  // native core through the manifest. Without one the native core runs zeroth-order (DeComFL).
  const trainable = byName.get('trainable.pte');
  if (trainable) {
    manifest.trainablePtePath = await fetchProgram(runId, trainable);
    manifest.trainableSha256 = trainable.sha256;
    manifest.trainableParamNames = dto.trainableParamNames ?? [];
  }

  return {
    manifest,
    lossPtePath,
    lossSha256: loss!.sha256,
    inputsF32Path,
    inputShape: fixtureData ? dto.inputShape : undefined,
    targetsI64Path,
    classNames: dto.classNames ?? [],
    ...(trainable && dto.trainableProbe ? { trainableProbe: dto.trainableProbe } : {}),
  };
}

// Bounded slice -> base64 (RN Hermes has no btoa/Buffer). Collects 4-char blocks into an array
// to avoid quadratic string concatenation across chunked slices.
const B64 = 'ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/';
function uint8SliceToBase64(bytes: Uint8Array, start: number, end: number): string {
  const at = (j: number) => bytes[j] ?? 0;
  const parts: string[] = [];
  let i = start;
  for (; i + 2 < end; i += 3) {
    const n = (at(i) << 16) | (at(i + 1) << 8) | at(i + 2);
    parts.push(B64[(n >> 18) & 63]! + B64[(n >> 12) & 63]! + B64[(n >> 6) & 63]! + B64[n & 63]!);
  }
  const rem = end - i;
  if (rem === 1) {
    const n = at(i) << 16;
    parts.push(B64[(n >> 18) & 63]! + B64[(n >> 12) & 63]! + '==');
  } else if (rem === 2) {
    const n = (at(i) << 16) | (at(i + 1) << 8);
    parts.push(B64[(n >> 18) & 63]! + B64[(n >> 12) & 63]! + B64[(n >> 6) & 63]! + '=');
  }
  return parts.join('');
}
