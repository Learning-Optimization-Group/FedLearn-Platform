import { collectCapabilityReport } from './capabilityReport';
import { api } from './restClient';
import nativeCore from './nativeCore';
import { getOrCreateClientId } from './clientId';

/** The run manifest the backend serves inline in the enroll response. (Determinism/model-hash
 *  fields arrive with the model-delivery slice — not present today.) */
export interface RunManifest {
  runId: string;
  projectId: string;
  recipeKey: string;
  strategy: string;
  numRounds: number;
  clientsPerRound: number;
  partitioningMode: string;
  seed: number;
  torchVersion: string;
  // MO-4 lift seam: true iff the backend provisioned a first-order-capable bundle (a TRAINABLE .pte
  // with a captured backward graph) for this run, so the on-device path can run true first-order
  // FedAvg (real backprop -> weight-blob upload via SubmitModelUpdateStream) rather than the ZO-scalar
  // path a FedAvg server can't aggregate. Absent/false => the phone refuses a FedAvg run (fail-closed),
  // exactly as before. Set true only once the trainable-.pte bundle + the native firstOrderRound
  // wiring are in place end-to-end.
  firstOrderSupported?: boolean;
  // Secure aggregation (LightSecAgg): the server accepts only masked gradient scalars. The phone cannot mask,
  // so runTrainingLoop refuses such a run. Absent (a backend from before this field) means off.
  secureAggregation?: boolean;
  // Execution contract v1, dual-emitted beside the legacy fields: the state always, the contract and its opaque ID
  // only when READY, the machine-readable reason only when UNAVAILABLE. The phone trains only what a READY
  // contract states (executionContractGate.ts).
  contractState?: string;
  contractId?: string;
  executionContract?: Record<string, unknown>;
  contractUnavailableReason?: string;
}

/** Re-reads a run's manifest, so a client waiting for its execution contract can see it published. */
export async function fetchRunManifest(runId: string): Promise<RunManifest> {
  const res = await api.get<RunManifest>(`/api/runs/${runId}/manifest`);
  return res.data;
}

export interface JoinParams {
  projectId: string;
  /** Reconnect only this already-qualified run and contract; ordinary joins resolve the active run. */
  expectedRun?: { runId: string; contractId: string };
  /** Overrides the backend's grpcTls. Normally omitted, so the join follows what the deployment requires. */
  useTls?: boolean;
}

export class RunJoinRefusedError extends Error {
  constructor(message: string) {
    super(message);
    this.name = 'RunJoinRefusedError';
  }
}

export interface JoinedRun {
  runId: string;
  projectId: string;
  partitionId: number;
  assignedRound: number;
  grpcEndpoint: string;
  manifest: RunManifest;
  message: string;
}

const POLL_INTERVAL_MS = 2000;
const POLL_TIMEOUT_MS = 120_000;

interface ActiveRunResponse { activeRun: { runId: string; status: string } | null }
interface RunStatusResponse { status: string; grpcEndpoint: string | null; caFingerprint: string | null }
interface EnrollResponse {
  runId: string; projectId: string; grpcEndpoint: string; partitionId: number;
  clientKind: string; caFingerprint: string | null; connectionToken: string;
  expiresAt: string; manifest: RunManifest;
  // Server trust: whether the FL server requires TLS, and its certificate to verify it with (null when there is none).
  grpcTls?: boolean; grpcServerCertPem?: string | null;
}

/** The project's active run id, or throw if the owner hasn't started one. */
async function resolveRunId(projectId: string): Promise<string> {
  const res = await api.get<ActiveRunResponse>(`/api/client/projects/${projectId}`);
  const runId = res.data?.activeRun?.runId;
  if (!runId) throw new Error('No active run for this project yet — the owner needs to start one.');
  return runId;
}

/** Poll the run status until RUNNING with a grpc endpoint, or time out. */
async function pollUntilRunning(runId: string): Promise<void> {
  const deadline = Date.now() + POLL_TIMEOUT_MS;
  for (;;) {
    const res = await api.get<RunStatusResponse>(`/api/runs/${runId}/status`);
    const { status, grpcEndpoint } = res.data;
    if (status === 'RUNNING' && grpcEndpoint) return;
    if (status === 'FAILED' || status === 'COMPLETED' || status === 'STOPPED') {
      // MO-16: actionable, not just a status code — the run the owner had running has ended; a new one
      // is a fresh /start away. (resolveRunId gives the analogous message when there is no active run.)
      throw new Error(`The active run has ended (${status}). Ask the owner to start a new one.`);
    }
    if (Date.now() > deadline) throw new Error('Timed out waiting for the run to become ready.');
    await new Promise<void>((r) => setTimeout(r, POLL_INTERVAL_MS));
  }
}

/**
 * Slice 1b — connect the device to the project's active run and register the native FL client.
 * Stops at registerClient (the run-onboarding DoD). Model download + on-device training data
 * (native "task 14") + round execution are the model-delivery / execution slices.
 */
export async function joinRun(p: JoinParams): Promise<JoinedRun> {
  const runId = p.expectedRun?.runId ?? await resolveRunId(p.projectId);
  await pollUntilRunning(runId);

  // Stage 3 D1: report this device's capabilities with the enrollment. Informational only: a report that cannot be
  // collected is left out, and it never decides whether this device may train.
  const capabilityReport = await collectCapabilityReport().catch(() => undefined);
  const { data: enroll } = await api.post<EnrollResponse>(`/api/runs/${runId}/enroll`,
    capabilityReport ? { capabilityReport } : undefined);

  if (enroll.runId !== runId || enroll.projectId !== p.projectId
      || enroll.manifest?.runId !== runId || enroll.manifest.projectId !== p.projectId) {
    throw new RunJoinRefusedError('Enrollment identity differs from the requested run or project. Join again to '
      + 'start a new participation.');
  }
  if (p.expectedRun && (enroll.manifest.contractState !== 'READY'
      || enroll.manifest.contractId !== p.expectedRun.contractId)) {
    throw new RunJoinRefusedError('The reconnect execution contract differs from the qualified contract. Join again '
      + 'to qualify a new participation.');
  }

  const clientId = await getOrCreateClientId();
  const useTls = p.useTls ?? enroll.grpcTls ?? false;
  if (!__DEV__ && !useTls) {
    throw new RunJoinRefusedError('Release training requires TLS from the FL server.');
  }
  const maybeFingerprintSetter = (
    nativeCore as { setExpectedCaFingerprint?: (caFingerprint: string) => Promise<void> }
  ).setExpectedCaFingerprint;
  if (typeof maybeFingerprintSetter === 'function') {
    await maybeFingerprintSetter(useTls ? (enroll.caFingerprint ?? '') : '');
  }
  const reg = await nativeCore.registerClient(
    enroll.grpcEndpoint, runId, clientId, enroll.connectionToken, useTls, enroll.grpcServerCertPem ?? '',
  );
  if (!reg.accepted) {
    throw new Error(reg.message || 'Server rejected the client registration.');
  }

  return {
    runId,
    projectId: enroll.projectId,
    partitionId: enroll.partitionId,
    assignedRound: reg.assignedRound,
    grpcEndpoint: enroll.grpcEndpoint,
    manifest: enroll.manifest,
    message: reg.message,
  };
}
