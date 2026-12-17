/** Short, scannable prefix of a 64-hex content hash. */
export function shortSha(sha: string): string {
    return sha.length > 12 ? sha.slice(0, 12) : sha;
}

/** Format an ISO instant using locale date formatting, falling back cleanly when invalid/missing. */
export function formatDate(
    iso?: string | null,
    options?: Intl.DateTimeFormatOptions,
    fallback?: string,
): string {
    if (!iso) return '—';
    const d = new Date(iso);
    if (Number.isNaN(d.getTime())) return fallback ?? iso;
    return options ? d.toLocaleDateString(undefined, options) : d.toLocaleDateString();
}

/** Format an ISO instant as a locale date + time string, falling back cleanly when invalid/missing. */
export function formatDateTime(iso?: string | null): string {
    if (!iso) return '—';
    const d = new Date(iso);
    if (Number.isNaN(d.getTime())) return iso;
    return d.toLocaleString();
}
