// Prebuild sanity check.
//
// The committed `.env.production` ships a placeholder API host, so a naive
// `npm run build` would happily bake a dead origin into the bundle. This script
// runs automatically via the npm `prebuild` hook (before `vite build`) and
// aborts the build if the resolved API/root URL is missing, still the placeholder,
// or invalid for production.
//
// Dependency-free: it reuses Vite's own `loadEnv` (already a devDependency) so
// the values it inspects match EXACTLY what the bundle would inline, including
// Vite's precedence — a real host or same-origin setting injected via a
// gitignored `.env.local` or an exported CI env var makes this pass.
import { loadEnv } from 'vite';

const PLACEHOLDER_API_HOST = 'REPLACE_WITH_YOUR_API_HOST';

const mode = process.argv[2] || 'production';
const env = loadEnv(mode, process.cwd(), 'VITE_');

function isValidApiUrl(value) {
    return value.startsWith('https://') || (value.startsWith('/') && !value.startsWith('//'));
}

function isValidServerRootUrl(value) {
    return value.startsWith('https://') || value === '__SAME_ORIGIN__';
}

const errors = [];

const CHECKED_VARS = [
    {
        name: 'VITE_FEDLEARN_API_URL',
        validate: isValidApiUrl,
        expectation: 'an https:// origin or relative / path (e.g. /api)',
    },
    {
        name: 'VITE_SERVER_ROOT_URL',
        validate: isValidServerRootUrl,
        expectation: 'an https:// origin or "__SAME_ORIGIN__"',
    },
];

for (const { name, validate, expectation } of CHECKED_VARS) {
    const raw = typeof env[name] === 'string' ? env[name].trim() : '';
    if (!raw) {
        if (mode === 'production') {
            errors.push(`  - ${name} is empty or unset (expected ${expectation})`);
        }
        continue;
    }
    if (raw.includes(PLACEHOLDER_API_HOST)) {
        errors.push(`  - ${name} = ${raw} (placeholder "${PLACEHOLDER_API_HOST}" is still present)`);
        continue;
    }
    if (mode === 'production' && !validate(raw)) {
        errors.push(`  - ${name} = ${raw} (must be ${expectation})`);
    }
}

if (errors.length > 0) {
    console.error(
        `\n[prebuild] Refusing to build in "${mode}" mode:\n` +
        errors.join('\n') +
        '\n\nInject valid production origins before building — either:\n' +
        '  - a gitignored frontend/.env.local (highest Vite precedence), or\n' +
        '  - exported VITE_FEDLEARN_API_URL / VITE_SERVER_ROOT_URL in CI.\n' +
        'See frontend/.env.example for the full variable reference.\n'
    );
    process.exit(1);
}
