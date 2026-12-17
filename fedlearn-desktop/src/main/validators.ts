// fedlearn-desktop/src/main/validators.ts
// Pure validation utilities extracted for testability.
// ipc.handlers.ts imports these. Do not import 'electron' or 'electron-log' here.

import * as fs from 'fs';
import * as path from 'path';
import {
  isPlaintextRemoteUrl,
  PLAINTEXT_HTTP_REFUSAL,
  PLAINTEXT_HTTP_WARNING,
} from '../shared/urlSecurity';
// Type-only import — erased at compile time, so this module stays free of the
// electron runtime deps docker.service pulls in. Lets validateHardwareProfile
// narrow to the exact HardwareProfile union the shipped code relies on.
import type { HardwareProfile } from './docker.service';

export const ALLOWED_HARDWARE_PROFILES: ReadonlySet<string> =
  new Set(['discrete', 'jetson', 'cpu', 'mps']);

export const PROJECT_ID_PATTERN = /^(?!-)(?!.*\.\.)[a-zA-Z0-9_-]{1,128}$/;
export const PARTITION_ID_PATTERN = /^[0-9]{1,10}$/;
export const SERVER_ADDRESS_PATTERN = /^(?!-)(?!.*\.\.)[a-zA-Z0-9._:/-]{1,256}$/;
export const MODEL_TYPE_PATTERN = /^(?!-)(?!.*\.\.)[a-zA-Z0-9_.-]{1,128}$/;
export const MODEL_NAME_PATTERN = /^(?!-)(?!.*\.\.)[a-zA-Z0-9_.-]{1,128}$/;
export const STRATEGY_PATTERN = /^(?!-)(?!.*\.\.)[a-zA-Z0-9_.-]{1,64}$/;
export const MAX_DATASET_PATH_LEN = 2048;

export function sanitizeDatasetPath(raw: unknown): string | null {
  // Dataset path is optional — an empty/whitespace value means "use the default
  // dataset baked into the training container", so normalize it to '' rather than
  // rejecting it. (This is the case the previously-diverged inline copy got wrong.)
  if (typeof raw === 'string' && raw.trim() === '') {
    return '';
  }
  if (typeof raw !== 'string' || raw.length === 0 || raw.length > MAX_DATASET_PATH_LEN) {
    return null;
  }
  if (raw.includes('\0')) {
    return null;
  }
  let resolved: string;
  try {
    resolved = fs.realpathSync(path.resolve(raw));
  } catch {
    return null;
  }
  if (resolved.split(path.sep).some((seg) => seg === '..')) {
    return null;
  }
  if (!path.isAbsolute(resolved)) {
    return null;
  }
  let stat: fs.Stats;
  try {
    stat = fs.statSync(resolved);
  } catch {
    return null;
  }
  if (!stat.isDirectory() && !(stat.isFile() && ['.csv', '.zip'].includes(path.extname(resolved).toLowerCase()))) {
    return null;
  }
  return resolved;
}

export function validateHardwareProfile(profile: unknown): profile is HardwareProfile {
  return typeof profile === 'string' && ALLOWED_HARDWARE_PROFILES.has(profile);
}

export function validateProjectId(id: unknown): id is string {
  return typeof id === 'string' && PROJECT_ID_PATTERN.test(id);
}

export function validatePartitionId(id: unknown): id is string {
  return typeof id === 'string' && PARTITION_ID_PATTERN.test(id);
}

export function validateServerAddress(addr: unknown): addr is string {
  return typeof addr === 'string' && SERVER_ADDRESS_PATTERN.test(addr);
}

export function validateModelType(val: unknown): val is string {
  return typeof val === 'string' && MODEL_TYPE_PATTERN.test(val);
}

export function validateModelName(val: unknown): val is string {
  return typeof val === 'string' && MODEL_NAME_PATTERN.test(val);
}

export function validateStrategy(val: unknown): val is string {
  return typeof val === 'string' && STRATEGY_PATTERN.test(val);
}

export function validateStringInput(val: unknown, maxLength: number): val is string {
  return typeof val === 'string' && val.length > 0 && val.length <= maxLength;
}

export const MAX_SERVER_URL_LEN = 512;

export interface ServerUrlEvaluation {
  ok: boolean;
  /** Normalized URL (trailing slashes stripped, /api appended) — present when ok. */
  url?: string;
  /** Persistent transport warning — present when a plaintext override was used. */
  warning?: string;
  /** Rejection reason — present when !ok. */
  error?: string;
  /** Machine-readable rejection cause the renderer keys its UI off. */
  code?: 'INSECURE_HTTP';
}

/**
 * Full decision for auth:set-server-url (DE-13). Validates shape and protocol
 * (as before), then applies the transport policy: plaintext http:// to a
 * non-loopback host is REFUSED unless `allowInsecureHttp` is explicitly set,
 * and even then the acceptance carries a warning for the UI to surface.
 * Loopback http:// and all https:// URLs pass warning-free.
 */
export function evaluateServerUrl(raw: unknown, allowInsecureHttp = false): ServerUrlEvaluation {
  if (typeof raw !== 'string' || raw.length === 0 || raw.length > MAX_SERVER_URL_LEN) {
    return { ok: false, error: 'Invalid server URL' };
  }

  const trimmed = raw.trim();
  if (!/^https?:\/\//i.test(trimmed)) {
    return { ok: false, error: 'URL must start with http:// or https://' };
  }

  const insecure = isPlaintextRemoteUrl(trimmed);
  if (insecure && !allowInsecureHttp) {
    return { ok: false, error: PLAINTEXT_HTTP_REFUSAL, code: 'INSECURE_HTTP' };
  }

  // Normalize: ensure it ends with /api
  let normalized = trimmed.replace(/\/+$/, '');
  if (!normalized.endsWith('/api')) {
    normalized += '/api';
  }

  return insecure
    ? { ok: true, url: normalized, warning: PLAINTEXT_HTTP_WARNING }
    : { ok: true, url: normalized };
}
