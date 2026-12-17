package com.federated.fl_platform_api.security;

import org.springframework.stereotype.Component;

import java.time.Clock;
import java.time.Duration;
import java.time.Instant;
import java.util.ArrayDeque;
import java.util.Comparator;
import java.util.Deque;
import java.util.Map;
import java.util.Optional;
import java.util.PriorityQueue;
import java.util.concurrent.ConcurrentHashMap;
import java.util.concurrent.atomic.AtomicLong;
import java.util.concurrent.atomic.AtomicReference;

/**
 * In-memory sliding-window throttle for failed logins and registration attempts (SE-4).
 * A key locks once it accumulates {@link #MAX_FAILURES} events within {@link #LOCKOUT};
 * a successful login {@link #reset(String)}s it, and old events age out of the window so the
 * lock is temporary. Keys are opaque — the caller uses both a per-username and a per-IP key so
 * neither a single-account brute-force nor a username-spraying source can hammer auth endpoints.
 */
@Component
public class LoginRateLimiter {

    static final int MAX_FAILURES = 5;
    static final Duration LOCKOUT = Duration.ofMinutes(15);

    public static final int MAX_ENTRIES = 50_000;

    private static final class Window {
        final Deque<Instant> timestamps = new ArrayDeque<>();
        Instant lastSeen = Instant.EPOCH;
        long seq;
    }

    private final Clock clock;
    private final int maxEntries;
    private final AtomicLong sequence = new AtomicLong();
    private final Object evictionLock = new Object();
    private final ConcurrentHashMap<String, Window> failures = new ConcurrentHashMap<>();

    public LoginRateLimiter() {
        this(Clock.systemUTC(), MAX_ENTRIES);
    }

    LoginRateLimiter(Clock clock) { // package-private test seam
        this(clock, MAX_ENTRIES);
    }

    LoginRateLimiter(Clock clock, int maxEntries) { // package-private test seam
        if (maxEntries <= 0) {
            throw new IllegalArgumentException("maxEntries must be positive");
        }
        this.clock = clock;
        this.maxEntries = maxEntries;
    }

    /** True if {@code key} has reached the failure threshold within the current window. */
    public boolean isLocked(String key) {
        Instant now = clock.instant();
        Window window = failures.computeIfPresent(key, (k, w) -> {
            synchronized (w) {
                prune(w, now);
                return w.timestamps.isEmpty() ? null : w;
            }
        });
        if (window == null) {
            return false;
        }
        synchronized (window) {
            return window.timestamps.size() >= MAX_FAILURES;
        }
    }

    /**
     * Record an attempt/failure for {@code key}. Evicts expired and, if still full, oldest
     * entries outside {@link ConcurrentHashMap#compute} so the limiter never fails open at
     * capacity and never mutates unrelated map entries inside {@code compute()}.
     */
    public void recordFailure(String key) {
        if (!failures.containsKey(key) && failures.size() >= maxEntries) {
            evictAtCapacity(maxEntries - 1);
        }
        Instant now = clock.instant();
        long seq = sequence.incrementAndGet();
        failures.compute(key, (k, w) -> {
            Window window = (w == null) ? new Window() : w;
            synchronized (window) {
                prune(window, now);
                window.timestamps.addLast(now);
                window.lastSeen = now;
                window.seq = seq;
            }
            return window;
        });
        if (failures.size() > maxEntries) {
            evictAtCapacity(maxEntries);
        }
    }

    /** Remove keys whose lockout window has completely expired. Package-private for testing. */
    void evictExpired() {
        Instant now = clock.instant();
        failures.entrySet().removeIf(entry -> {
            Window window = entry.getValue();
            synchronized (window) {
                prune(window, now);
                return window.timestamps.isEmpty();
            }
        });
    }

    private void evictAtCapacity(int targetSize) {
        synchronized (evictionLock) {
            if (failures.size() <= targetSize) {
                return;
            }
            evictExpired();
            if (failures.size() <= targetSize) {
                return;
            }
            int excess = failures.size() - targetSize;
            int toEvict = maxEntries <= 100
                    ? excess
                    : Math.max(excess, Math.min(256, maxEntries / 200));
            evictOldest(toEvict);
        }
    }

    private void evictOldest(int count) {
        if (count <= 0) {
            return;
        }
        record Candidate(String key, Instant lastSeen, long seq) {
        }
        Comparator<Candidate> cmp = Comparator
                .comparing(Candidate::lastSeen)
                .thenComparingLong(Candidate::seq);
        PriorityQueue<Candidate> oldest = new PriorityQueue<>(count + 1, cmp.reversed());

        for (Map.Entry<String, Window> entry : failures.entrySet()) {
            Window w = entry.getValue();
            Instant lastSeen;
            long seq;
            synchronized (w) {
                lastSeen = w.lastSeen;
                seq = w.seq;
            }
            Candidate candidate = new Candidate(entry.getKey(), lastSeen, seq);
            if (oldest.size() < count) {
                oldest.offer(candidate);
            } else if (cmp.compare(candidate, oldest.peek()) < 0) {
                oldest.poll();
                oldest.offer(candidate);
            }
        }

        for (Candidate victim : oldest) {
            failures.computeIfPresent(victim.key(), (k, w) -> {
                synchronized (w) {
                    return w.seq == victim.seq() ? null : w;
                }
            });
        }
    }

    /** Clear {@code key} — called on a successful login so a good password ends the throttle. */
    public void reset(String key) {
        failures.remove(key);
    }

    /**
     * SE-4: how long until {@code key} unlocks — the earliest a pruned window drops back below
     * {@link #MAX_FAILURES} — or empty if the key is not currently locked. The controller emits this
     * as the {@code Retry-After} header on the 429 so a throttled client backs off for the right
     * delay instead of hammering {@code /api/auth/login}.
     */
    public Optional<Duration> retryAfter(String key) {
        Instant now = clock.instant();
        AtomicReference<Duration> result = new AtomicReference<>(null);
        failures.computeIfPresent(key, (k, window) -> {
            synchronized (window) {
                prune(window, now);
                if (window.timestamps.isEmpty()) {
                    return null;
                }
                if (window.timestamps.size() < MAX_FAILURES) {
                    return window;
                }
                int releaseIdx = window.timestamps.size() - MAX_FAILURES;
                Instant releasing = window.timestamps.peekFirst();
                int i = 0;
                for (Instant t : window.timestamps) {
                    if (i++ == releaseIdx) {
                        releasing = t;
                        break;
                    }
                }
                Duration remaining = Duration.between(now, releasing.plus(LOCKOUT));
                result.set(remaining.isNegative() ? Duration.ZERO : remaining);
                return window;
            }
        });
        return Optional.ofNullable(result.get());
    }

    /** Package-private test seam for verifying bounded map size. */
    int entryCount() {
        return failures.size();
    }

    private static void prune(Window window, Instant now) {
        Instant cutoff = now.minus(LOCKOUT);
        while (!window.timestamps.isEmpty() && window.timestamps.peekFirst().isBefore(cutoff)) {
            window.timestamps.pollFirst();
        }
    }
}
