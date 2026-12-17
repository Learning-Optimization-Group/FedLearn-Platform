import { useCallback, useEffect, useRef, useState } from 'react';

/**
 * Copy-to-clipboard state hook with an auto-resetting confirmation flag.
 * Clears pending timers on unmount and consecutive copies.
 */
export function useCopyToClipboard(resetMs = 2000): {
    copied: boolean;
    copy: (value: string) => Promise<boolean>;
} {
    const [copied, setCopied] = useState(false);
    const timerRef = useRef<ReturnType<typeof setTimeout> | null>(null);

    useEffect(() => {
        return () => {
            if (timerRef.current !== null) {
                clearTimeout(timerRef.current);
            }
        };
    }, []);

    const copy = useCallback(
        async (value: string): Promise<boolean> => {
            try {
                await navigator.clipboard.writeText(value);
                setCopied(true);
                if (timerRef.current !== null) {
                    clearTimeout(timerRef.current);
                }
                timerRef.current = setTimeout(() => {
                    setCopied(false);
                    timerRef.current = null;
                }, resetMs);
                return true;
            } catch {
                return false;
            }
        },
        [resetMs],
    );

    return { copied, copy };
}
