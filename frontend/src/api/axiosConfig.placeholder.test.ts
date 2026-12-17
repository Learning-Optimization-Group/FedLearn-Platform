import { describe, it, expect, vi, afterEach } from 'vitest';

// axiosConfig's production host guard runs at module-load time, reading
// window.__FEDLEARN_CONFIG__.apiUrl and import.meta.env.{PROD, VITE_FEDLEARN_API_URL}.
// To exercise it we stub those values, drop the module from the registry, then
// dynamically re-import so the top-level guard re-evaluates against the stubbed env.
async function loadWithProdEnv(url: string, runtimeConfig?: { apiUrl?: string }) {
    vi.resetModules();
    vi.stubEnv('PROD', true);
    vi.stubEnv('VITE_FEDLEARN_API_URL', url);
    if (runtimeConfig !== undefined) {
        window.__FEDLEARN_CONFIG__ = runtimeConfig;
    } else {
        delete window.__FEDLEARN_CONFIG__;
    }
    return import('./axiosConfig');
}

describe('axiosConfig production host guard (FE-7)', () => {
    afterEach(() => {
        delete window.__FEDLEARN_CONFIG__;
        vi.unstubAllEnvs();
        vi.resetModules();
    });

    it('throws when VITE_FEDLEARN_API_URL is still the placeholder host', async () => {
        await expect(loadWithProdEnv('https://REPLACE_WITH_YOUR_API_HOST/api')).rejects.toThrow(
            /REPLACE_WITH_YOUR_API_HOST/
        );
    });

    it('throws when VITE_FEDLEARN_API_URL is empty in production', async () => {
        await expect(loadWithProdEnv('')).rejects.toThrow(/must be set for production/i);
    });

    it('throws when VITE_FEDLEARN_API_URL is a non-https origin in production', async () => {
        await expect(loadWithProdEnv('http://api.example.com/api')).rejects.toThrow(/https/i);
    });

    it('loads cleanly with a real https:// host', async () => {
        const mod = await loadWithProdEnv('https://api.example.com/api');
        expect(mod.baseURL).toBe('https://api.example.com/api');
    });

    it('loads cleanly with a same-origin relative /api path in production', async () => {
        const mod = await loadWithProdEnv('/api');
        expect(mod.baseURL).toBe('/api');
    });

    it('rejects protocol-relative // URLs in production', async () => {
        await expect(loadWithProdEnv('//evil.example.com/api')).rejects.toThrow(/https/i);
    });

    it('prefers window.__FEDLEARN_CONFIG__.apiUrl over VITE_FEDLEARN_API_URL', async () => {
        const mod = await loadWithProdEnv('https://REPLACE_WITH_YOUR_API_HOST/api', {
            apiUrl: 'https://runtime.example.com/api',
        });
        expect(mod.baseURL).toBe('https://runtime.example.com/api');
    });

    it('supports relative /api from window.__FEDLEARN_CONFIG__.apiUrl in production', async () => {
        const mod = await loadWithProdEnv('https://REPLACE_WITH_YOUR_API_HOST/api', {
            apiUrl: '/api',
        });
        expect(mod.baseURL).toBe('/api');
    });

    it('rejects insecure http:// in window.__FEDLEARN_CONFIG__.apiUrl in production', async () => {
        await expect(
            loadWithProdEnv('https://api.example.com/api', { apiUrl: 'http://insecure.example.com/api' })
        ).rejects.toThrow(/https/i);
    });
});
