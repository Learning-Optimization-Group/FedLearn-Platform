package com.federated.fl_platform_api.security;

import org.junit.jupiter.api.BeforeEach;
import org.junit.jupiter.api.Test;

import java.time.Clock;
import java.time.Duration;
import java.time.Instant;
import java.time.ZoneId;
import java.time.ZoneOffset;
import java.util.ArrayList;
import java.util.List;
import java.util.concurrent.CountDownLatch;
import java.util.concurrent.ExecutorService;
import java.util.concurrent.Executors;
import java.util.concurrent.Future;
import java.util.concurrent.TimeUnit;

import static org.assertj.core.api.Assertions.assertThat;

/**
 * SE-4 login throttling: a key (username or IP) locks after {@code MAX_FAILURES} failures within the
 * window, a success resets it, and the lock expires once failures age out. No Spring context — the
 * limiter takes an injectable {@link Clock} so window expiry is testable without sleeping.
 */
class LoginRateLimiterTest {

    /** A clock the test can advance to exercise the sliding window deterministically. */
    static final class MutableClock extends Clock {
        private Instant now;
        MutableClock(Instant start) { this.now = start; }
        void advance(Duration d) { now = now.plus(d); }
        @Override public Instant instant() { return now; }
        @Override public ZoneId getZone() { return ZoneOffset.UTC; }
        @Override public Clock withZone(ZoneId zone) { return this; }
    }

    private MutableClock clock;
    private LoginRateLimiter limiter;

    @BeforeEach
    void setUp() {
        clock = new MutableClock(Instant.parse("2026-01-01T00:00:00Z"));
        limiter = new LoginRateLimiter(clock);
    }

    @Test
    void retryAfter_isEmpty_belowTheThreshold() {
        for (int i = 0; i < LoginRateLimiter.MAX_FAILURES - 1; i++) {
            limiter.recordFailure("u:alice");
        }
        assertThat(limiter.retryAfter("u:alice")).isEmpty();
    }

    @Test
    void retryAfter_reportsFullLockout_whenJustLocked() {
        for (int i = 0; i < LoginRateLimiter.MAX_FAILURES; i++) {
            limiter.recordFailure("u:alice");
        }
        // Just locked, no time has passed: the whole lockout window remains.
        assertThat(limiter.retryAfter("u:alice")).hasValue(LoginRateLimiter.LOCKOUT);
    }

    @Test
    void retryAfter_shrinksAsTheWindowAges() {
        for (int i = 0; i < LoginRateLimiter.MAX_FAILURES; i++) {
            limiter.recordFailure("u:alice");
        }
        clock.advance(Duration.ofMinutes(5));
        // The oldest (releasing) failure is now 5 min old, so 10 min of the 15-min lockout remain.
        assertThat(limiter.retryAfter("u:alice")).hasValue(Duration.ofMinutes(10));
    }

    @Test
    void not_locked_below_the_threshold() {
        for (int i = 0; i < LoginRateLimiter.MAX_FAILURES - 1; i++) {
            limiter.recordFailure("u:alice");
        }
        assertThat(limiter.isLocked("u:alice")).isFalse();
    }

    @Test
    void locks_at_the_failure_threshold_and_keys_are_isolated() {
        for (int i = 0; i < LoginRateLimiter.MAX_FAILURES; i++) {
            limiter.recordFailure("u:alice");
        }
        assertThat(limiter.isLocked("u:alice")).isTrue();
        assertThat(limiter.isLocked("u:bob")).isFalse(); // one account's brute-force does not lock another
    }

    @Test
    void a_successful_login_resets_the_counter() {
        for (int i = 0; i < LoginRateLimiter.MAX_FAILURES; i++) {
            limiter.recordFailure("u:alice");
        }
        limiter.reset("u:alice");
        assertThat(limiter.isLocked("u:alice")).isFalse();
    }

    @Test
    void the_lock_expires_after_the_window() {
        for (int i = 0; i < LoginRateLimiter.MAX_FAILURES; i++) {
            limiter.recordFailure("u:alice");
        }
        assertThat(limiter.isLocked("u:alice")).isTrue();

        clock.advance(LoginRateLimiter.LOCKOUT.plusSeconds(1)); // all failures age out of the window
        assertThat(limiter.isLocked("u:alice")).isFalse();
    }

    @Test
    void recordFailure_atMaxEntries_evictsOldestAndNeverFailsOpen() {
        LoginRateLimiter bounded = new LoginRateLimiter(clock, 3);

        bounded.recordFailure("u:oldest");
        clock.advance(Duration.ofSeconds(1));
        bounded.recordFailure("u:second");
        clock.advance(Duration.ofSeconds(1));
        for (int i = 0; i < LoginRateLimiter.MAX_FAILURES; i++) {
            bounded.recordFailure("u:newest-locked");
        }
        assertThat(bounded.entryCount()).isEqualTo(3);

        // New key arrives while at capacity with zero expired entries: must evict oldest, not fail open.
        clock.advance(Duration.ofSeconds(1));
        for (int i = 0; i < LoginRateLimiter.MAX_FAILURES; i++) {
            bounded.recordFailure("u:victim");
        }

        assertThat(bounded.entryCount()).isLessThanOrEqualTo(3);
        assertThat(bounded.isLocked("u:victim")).isTrue();
        assertThat(bounded.retryAfter("u:victim")).isPresent();
        assertThat(bounded.isLocked("u:oldest")).isFalse();
        assertThat(bounded.isLocked("u:newest-locked")).isTrue();
    }

    @Test
    void recordFailure_atMaxEntries_evictsExpiredEntriesBeforeActiveOnes() {
        LoginRateLimiter bounded = new LoginRateLimiter(clock, 3);

        bounded.recordFailure("u:expired");
        clock.advance(Duration.ofMinutes(10));
        for (int i = 0; i < LoginRateLimiter.MAX_FAILURES; i++) {
            bounded.recordFailure("u:active-1");
            bounded.recordFailure("u:active-2");
        }
        // Advance 6 more minutes: u:expired (16m) has aged out; u:active-1 & u:active-2 (6m) remain locked.
        clock.advance(Duration.ofMinutes(6));

        for (int i = 0; i < LoginRateLimiter.MAX_FAILURES; i++) {
            bounded.recordFailure("u:new-target");
        }

        assertThat(bounded.entryCount()).isLessThanOrEqualTo(3);
        assertThat(bounded.isLocked("u:new-target")).isTrue();
        assertThat(bounded.isLocked("u:active-1")).isTrue();
        assertThat(bounded.isLocked("u:active-2")).isTrue();
    }

    @Test
    void recordFailure_atDefault50kCap_neverFailsOpen() {
        for (int i = 0; i < LoginRateLimiter.MAX_ENTRIES; i++) {
            limiter.recordFailure("ip:spray-" + i);
        }
        assertThat(limiter.entryCount()).isEqualTo(LoginRateLimiter.MAX_ENTRIES);

        for (int i = 0; i < LoginRateLimiter.MAX_FAILURES; i++) {
            limiter.recordFailure("u:target");
        }

        assertThat(limiter.isLocked("u:target")).isTrue();
        assertThat(limiter.entryCount()).isLessThanOrEqualTo(LoginRateLimiter.MAX_ENTRIES);
    }

    @Test
    void concurrentRecordFailureAtCapacity_staysBoundedWithoutException() throws Exception {
        LoginRateLimiter bounded = new LoginRateLimiter(clock, 20);
        int threads = 8;
        ExecutorService pool = Executors.newFixedThreadPool(threads);
        CountDownLatch start = new CountDownLatch(1);
        List<Future<?>> futures = new ArrayList<>();

        for (int t = 0; t < threads; t++) {
            final int tid = t;
            futures.add(pool.submit(() -> {
                start.await();
                for (int i = 0; i < 100; i++) {
                    String key = "u:" + tid + "-" + (i % 15);
                    bounded.recordFailure(key);
                    bounded.isLocked(key);
                    bounded.retryAfter(key);
                }
                return null;
            }));
        }
        start.countDown();
        for (Future<?> f : futures) {
            f.get(10, TimeUnit.SECONDS);
        }
        pool.shutdown();
        assertThat(pool.awaitTermination(5, TimeUnit.SECONDS)).isTrue();
        assertThat(bounded.entryCount()).isLessThanOrEqualTo(20);
    }
}
