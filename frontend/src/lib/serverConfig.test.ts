import { describe, it, expect, vi, afterEach } from 'vitest';

async function loadServerConfig(options: {
    prod?: boolean;
    envRoot?: string;
    runtimeConfig?: { serverRootUrl?: string };
    locationOrigin?: string;
    hostname?: string;
}) {
    vi.resetModules();
    vi.stubEnv('PROD', options.prod ?? false);
    vi.stubEnv('VITE_SERVER_ROOT_URL', options.envRoot ?? '');
    if (options.runtimeConfig !== undefined) {
        window.__FEDLEARN_CONFIG__ = options.runtimeConfig;
    } else {
        delete window.__FEDLEARN_CONFIG__;
    }
    if (options.locationOrigin || options.hostname) {
        const parsed = new URL(options.locationOrigin ?? `http://${options.hostname}:5173`);
        vi.stubGlobal('location', {
            ...window.location,
            origin: parsed.origin,
            hostname: options.hostname ?? parsed.hostname,
            protocol: parsed.protocol,
        });
    }
    return import('./serverConfig');
}

describe('serverConfig (FE-9)', () => {
    afterEach(() => {
        delete window.__FEDLEARN_CONFIG__;
        vi.unstubAllGlobals();
        vi.unstubAllEnvs();
        vi.resetModules();
    });

    it('falls back to http://<hostname>:8081 in DEV when unset', async () => {
        const mod = await loadServerConfig({
            prod: false,
            envRoot: '',
            hostname: 'devbox.local',
        });
        expect(mod.SERVER_ROOT_URL).toBe('http://devbox.local:8081');
        expect(mod.WS_BROKER_URL).toBe('ws://devbox.local:8081/ws-logs');
    });

    it('loads cleanly in PROD with a valid https:// origin and derives wss://', async () => {
        const mod = await loadServerConfig({
            prod: true,
            envRoot: 'https://api.example.com/',
        });
        expect(mod.SERVER_ROOT_URL).toBe('https://api.example.com');
        expect(mod.WS_BROKER_URL).toBe('wss://api.example.com/ws-logs');
    });

    it('resolves __SAME_ORIGIN__ via window.location.origin and derives wss:// on HTTPS', async () => {
        const mod = await loadServerConfig({
            prod: true,
            envRoot: '__SAME_ORIGIN__',
            locationOrigin: 'https://portal.example.com',
        });
        expect(mod.SERVER_ROOT_URL).toBe('https://portal.example.com');
        expect(mod.WS_BROKER_URL).toBe('wss://portal.example.com/ws-logs');
    });

    it('resolves "/" via window.location.origin when set in window.__FEDLEARN_CONFIG__', async () => {
        const mod = await loadServerConfig({
            prod: true,
            envRoot: 'https://REPLACE_WITH_YOUR_API_HOST',
            runtimeConfig: { serverRootUrl: '/' },
            locationOrigin: 'https://app.example.com',
        });
        expect(mod.SERVER_ROOT_URL).toBe('https://app.example.com');
        expect(mod.WS_BROKER_URL).toBe('wss://app.example.com/ws-logs');
    });

    it('prefers window.__FEDLEARN_CONFIG__.serverRootUrl over VITE_SERVER_ROOT_URL', async () => {
        const mod = await loadServerConfig({
            prod: true,
            envRoot: 'https://REPLACE_WITH_YOUR_API_HOST',
            runtimeConfig: { serverRootUrl: 'https://runtime-ws.example.com' },
        });
        expect(mod.SERVER_ROOT_URL).toBe('https://runtime-ws.example.com');
        expect(mod.WS_BROKER_URL).toBe('wss://runtime-ws.example.com/ws-logs');
    });

    it('throws in PROD when VITE_SERVER_ROOT_URL is empty', async () => {
        await expect(
            loadServerConfig({ prod: true, envRoot: '' })
        ).rejects.toThrow(/must be set for production/i);
    });

    it('throws in PROD when VITE_SERVER_ROOT_URL is still the placeholder host', async () => {
        await expect(
            loadServerConfig({ prod: true, envRoot: 'https://REPLACE_WITH_YOUR_API_HOST' })
        ).rejects.toThrow(/REPLACE_WITH_YOUR_API_HOST/);
    });

    it('throws in PROD when VITE_SERVER_ROOT_URL is insecure http://', async () => {
        await expect(
            loadServerConfig({ prod: true, envRoot: 'http://api.example.com' })
        ).rejects.toThrow(/https/i);
    });

    it('throws in PROD when window.__FEDLEARN_CONFIG__.serverRootUrl is insecure http://', async () => {
        await expect(
            loadServerConfig({
                prod: true,
                envRoot: 'https://api.example.com',
                runtimeConfig: { serverRootUrl: 'http://insecure.example.com' },
            })
        ).rejects.toThrow(/https/i);
    });
});
