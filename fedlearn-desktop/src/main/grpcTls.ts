import { createHash, timingSafeEqual, X509Certificate } from 'crypto';
import * as fs from 'fs';
import * as path from 'path';

// Server trust on the FL boundary. A deployment serves gRPC over TLS with a self-signed certificate
// (deploy/TLS.md), and the backend sends that certificate (and optionally its SHA-256 fingerprint) on
// the connection payload. Main verifies any supplied fingerprint pin and writes the certificate to a
// file the client process can read.

/** Where the certificate is mounted inside the client container. */
export const CONTAINER_ROOT_CERT_PATH = '/run/fedlearn/grpc-root.pem';

const MAX_PEM_LENGTH = 16 * 1024;
const PEM_CERTIFICATE = /^-----BEGIN CERTIFICATE-----\r?\n(?:[A-Za-z0-9+/=]+\r?\n)+-----END CERTIFICATE-----\r?\n?$/;
const SHA256_HEX_64 = /^[0-9a-f]{64}$/;

/**
 * Strips optional colons and whitespace from a hex fingerprint and normalizes to lowercase.
 */
export function normalizeCertFingerprint(val: string): string {
  return val.replace(/[:\s]/g, '').toLowerCase();
}

/**
 * A single PEM certificate of bounded size, or absent. Absent is valid: a plaintext deployment sends none, and so
 * does one whose certificate chains to a public root.
 */
export function isValidServerCertPem(val: unknown): boolean {
  if (val === undefined || val === null) {
    return true;
  }
  return typeof val === 'string' && val.length <= MAX_PEM_LENGTH && PEM_CERTIFICATE.test(val);
}

/**
 * Writes the certificate under `dir`, named by its content hash so the same certificate always lands at the same
 * path, and returns that path. The file holds a public certificate, not a secret.
 */
export function writeServerCertPem(dir: string, pem: string): string {
  const name = `fl-server-${createHash('sha256').update(pem).digest('hex').slice(0, 16)}.pem`;
  const file = path.join(dir, name);
  fs.mkdirSync(dir, { recursive: true });
  fs.writeFileSync(file, pem, { mode: 0o644 });
  return file;
}

export interface ServerTrust {
  grpcTls: boolean;
  grpcServerCertPath?: string;
}

/**
 * Resolves the connection payload's server trust for a launch: validates it (including optional
 * SHA-256 fingerprint pinning against the DER-encoded X.509 certificate), writes the certificate
 * under `certDir`, and returns what the launch config needs. A malformed or mismatched value
 * refuses the start with a clear message instead of dialing TLS with an untrusted certificate.
 */
export function resolveServerTrust(
  payload: {
    grpcTls?: unknown;
    grpcServerCertPem?: unknown;
    grpcServerCertFingerprint?: unknown;
  },
  certDir: string,
): ServerTrust {
  const { grpcTls, grpcServerCertPem, grpcServerCertFingerprint } = payload;
  if (grpcTls !== undefined && grpcTls !== null && typeof grpcTls !== 'boolean') {
    throw new Error('Invalid grpcTls in the connection payload: expected true or false.');
  }
  if (grpcTls !== true) {
    return { grpcTls: false };
  }
  if (
    grpcServerCertFingerprint !== undefined &&
    grpcServerCertFingerprint !== null &&
    typeof grpcServerCertFingerprint !== 'string'
  ) {
    throw new Error(
      'Invalid grpcServerCertFingerprint in the connection payload: expected a 64-hex-char SHA-256 fingerprint.',
    );
  }
  const hasFingerprint =
    typeof grpcServerCertFingerprint === 'string' && grpcServerCertFingerprint.length > 0;
  let expectedFingerprint = '';
  if (hasFingerprint) {
    expectedFingerprint = normalizeCertFingerprint(grpcServerCertFingerprint);
    if (!SHA256_HEX_64.test(expectedFingerprint)) {
      throw new Error(
        'Invalid grpcServerCertFingerprint in the connection payload: expected 64 hexadecimal SHA-256 characters.',
      );
    }
    if (grpcServerCertPem === undefined || grpcServerCertPem === null || grpcServerCertPem === '') {
      throw new Error(
        'Refusing TLS connection: grpcServerCertFingerprint requires grpcServerCertPem in the connection payload.',
      );
    }
  }
  if (grpcServerCertPem === undefined || grpcServerCertPem === null || grpcServerCertPem === '') {
    return { grpcTls: true };
  }
  if (!isValidServerCertPem(grpcServerCertPem)) {
    throw new Error(
      'The FL server certificate in the connection payload is not a valid PEM certificate; refusing to start.',
    );
  }
  if (hasFingerprint) {
    let actualFingerprint: string;
    try {
      const cert = new X509Certificate(grpcServerCertPem as string);
      actualFingerprint = createHash('sha256').update(cert.raw).digest('hex').toLowerCase();
    } catch {
      throw new Error(
        'The FL server certificate in the connection payload could not be parsed as an X.509 certificate; refusing to start.',
      );
    }
    const actualBuf = Buffer.from(actualFingerprint, 'hex');
    const expectedBuf = Buffer.from(expectedFingerprint, 'hex');
    if (actualBuf.length !== expectedBuf.length || !timingSafeEqual(actualBuf, expectedBuf)) {
      throw new Error(
        'Refusing TLS connection: FL server certificate SHA-256 fingerprint mismatch.',
      );
    }
  }
  return { grpcTls: true, grpcServerCertPath: writeServerCertPem(certDir, grpcServerCertPem as string) };
}
