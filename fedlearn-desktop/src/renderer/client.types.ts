// Shared renderer-side types for the "models I can train" discovery flow.
// Mirror of the main-process ClientProjectService DTOs.

import type { DeviceRequirements } from '../shared/deviceCapabilities.types';

export type { DeviceRequirements };

export interface ClientProject {
  projectId: string;
  name: string;
  modelType: string;
  modelName?: string;
  status: string;
  visibility: string | null;
  requirements?: DeviceRequirements;
}

export interface ProjectConnection {
  projectId: string;
  name: string;
  modelType: string;
  modelName?: string;
  serverAddress: string;
  partitionId: number;
  status: string;
  connectionToken?: string;
  // Active run's aggregation strategy; threaded into the training config so the client picks the
  // matching path (e.g. DeComFL) rather than defaulting to FedAvg.
  strategy?: string;
  // The project's training arm; forwarded to the client as --training-arm so it federates the same
  // parameter subset the server expects (a FROZEN_HEAD server receives head-only updates).
  trainingArm?: string;
  // Server trust: whether the FL server serves TLS, and the certificate + optional SHA-256 fingerprint to verify it with (null when none).
  grpcTls?: boolean;
  grpcServerCertPem?: string | null;
  grpcServerCertFingerprint?: string | null;
  // Execution contract v1: the active run, its contract state and, when READY, the contract as ProtoJSON. The
  // launcher hands a READY contract to the client, which refuses training it would not execute exactly.
  runId?: string | null;
  contractState?: string | null;
  executionContract?: Record<string, unknown> | null;
}
