// =============================================================================
// FedLearn Frontend — server / broker origin (FE-9)
// =============================================================================
// Single source of truth for the backend's HTTP origin and the STOMP-over-WS
// broker URL derived from it. Reads runtime injection (`window.__FEDLEARN_CONFIG__`)
// before build-time `VITE_SERVER_ROOT_URL`, supports `"__SAME_ORIGIN__"` / `"/"`,
// and enforces fail-fast HTTPS checks on production builds.

declare global {
    interface Window {
        __FEDLEARN_CONFIG__?: {
            apiUrl?: string;
            serverRootUrl?: string;
        };
    }
}

const PLACEHOLDER_API_HOST = 'REPLACE_WITH_YOUR_API_HOST';
const SAME_ORIGIN_TOKEN = '__SAME_ORIGIN__';

function resolveServerRootUrl(): string {
    const runtimeRoot =
        typeof window !== 'undefined' && typeof window.__FEDLEARN_CONFIG__?.serverRootUrl === 'string'
            ? window.__FEDLEARN_CONFIG__.serverRootUrl.trim()
            : '';
    const envRoot =
        typeof import.meta.env.VITE_SERVER_ROOT_URL === 'string'
            ? import.meta.env.VITE_SERVER_ROOT_URL.trim()
            : '';
    const configuredRoot = runtimeRoot || envRoot;

    if (configuredRoot === SAME_ORIGIN_TOKEN || configuredRoot === '/') {
        if (typeof window !== 'undefined' && window.location?.origin) {
            return window.location.origin.replace(/\/+$/, '');
        }
        return '';
    }

    if (import.meta.env.PROD) {
        if (!configuredRoot) {
            throw new Error(
                'VITE_SERVER_ROOT_URL must be set for production builds. ' +
                'Inject a real https:// origin or "__SAME_ORIGIN__" via window.__FEDLEARN_CONFIG__, ' +
                'a gitignored frontend/.env.local, or a CI-exported env var (see frontend/.env.example).'
            );
        }
        if (configuredRoot.includes(PLACEHOLDER_API_HOST)) {
            throw new Error(
                `VITE_SERVER_ROOT_URL is still the placeholder "${PLACEHOLDER_API_HOST}" from ` +
                '.env.production. Replace it with your real https:// origin or "__SAME_ORIGIN__" via ' +
                'window.__FEDLEARN_CONFIG__, a gitignored frontend/.env.local, or a CI-exported env var ' +
                '(see frontend/.env.example).'
            );
        }
        if (!configuredRoot.startsWith('https://')) {
            throw new Error(
                `VITE_SERVER_ROOT_URL must be an https:// origin or "__SAME_ORIGIN__" in production (got "${configuredRoot}"). ` +
                'The SPA is served over HTTPS, so an http:// WebSocket backend is blocked by the browser as mixed ' +
                'content. Set it via window.__FEDLEARN_CONFIG__, a gitignored frontend/.env.local, or a CI-exported env var ' +
                '(see frontend/.env.example).'
            );
        }
        return configuredRoot.replace(/\/+$/, '');
    }

    const devFallback =
        typeof window !== 'undefined'
            ? `http://${window.location.hostname}:8081`
            : 'http://localhost:8081';
    return (configuredRoot || devFallback).replace(/\/+$/, '');
}

/**
 * The backend's HTTP origin, resolved from `window.__FEDLEARN_CONFIG__.serverRootUrl`
 * or `VITE_SERVER_ROOT_URL` (supporting `"__SAME_ORIGIN__"` / `"/"`).
 * In development, falls back to port 8081 on `window.location.hostname` when unset.
 */
export const SERVER_ROOT_URL: string = resolveServerRootUrl();

/**
 * The STOMP-over-WebSocket broker endpoint, derived from {@link SERVER_ROOT_URL}
 * by swapping the URL scheme (http -> ws, https -> wss) and appending the
 * backend's `/ws-logs` STOMP endpoint. The `JwtHandshakeInterceptor` on the
 * backend authenticates the handshake via the same HttpOnly cookie used for
 * REST calls — nothing token-related is attached here or anywhere upstream.
 */
export const WS_BROKER_URL: string = `${SERVER_ROOT_URL.replace(/^http/, 'ws')}/ws-logs`;
