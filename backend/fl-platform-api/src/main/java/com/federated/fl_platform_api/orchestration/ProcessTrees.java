package com.federated.fl_platform_api.orchestration;

import java.io.IOException;
import java.io.InputStream;
import java.io.UncheckedIOException;
import java.nio.charset.StandardCharsets;
import java.util.ArrayList;
import java.util.List;
import java.util.concurrent.CompletableFuture;
import java.util.concurrent.ExecutionException;
import java.util.concurrent.Executors;
import java.util.concurrent.ScheduledExecutorService;
import java.util.concurrent.ScheduledFuture;
import java.util.concurrent.atomic.AtomicBoolean;
import java.util.concurrent.TimeUnit;
import java.util.concurrent.TimeoutException;

/**
 * Terminates a spawned script together with everything it started.
 *
 * <p>The backend's scripts are bash wrappers that fork Python rather than exec it ({@code run_fl_server.sh} runs
 * {@code fl_server.py | tee}; the others run {@code "$PYTHON" script.py}). Killing only the wrapper orphans the real
 * work: an FL server keeps its port, a timed-out or stopped job keeps running. So the whole tree is killed. The
 * descendants are captured before anything is killed, because once the wrapper dies its children are re-parented
 * and no longer appear as its descendants.</p>
 */
public final class ProcessTrees {

    private static final ScheduledExecutorService WATCHDOGS = Executors.newSingleThreadScheduledExecutor(r -> {
        Thread t = new Thread(r, "process-watchdog");
        t.setDaemon(true);
        return t;
    });

    private ProcessTrees() {
    }

    /**
     * Kills {@code process}'s tree if it is still running {@code timeoutSeconds} from now. For callers that stream a
     * script's output line by line: killing the tree closes the pipe, so a read loop blocked on a hung script ends.
     * Close it once the process is done to cancel the kill.
     */
    public static Watchdog killAfter(Process process, long timeoutSeconds) {
        AtomicBoolean fired = new AtomicBoolean();
        ScheduledFuture<?> kill = WATCHDOGS.schedule(() -> {
            if (process.isAlive()) {
                fired.set(true);
                destroyForcibly(process);
            }
        }, timeoutSeconds, TimeUnit.SECONDS);
        return new Watchdog(kill, fired);
    }

    /** A pending kill from {@link #killAfter}; {@link #fired()} says whether it went off. */
    public static final class Watchdog implements AutoCloseable {
        private final ScheduledFuture<?> kill;
        private final AtomicBoolean fired;

        private Watchdog(ScheduledFuture<?> kill, AtomicBoolean fired) {
            this.kill = kill;
            this.fired = fired;
        }

        public boolean fired() {
            return fired.get();
        }

        @Override
        public void close() {
            kill.cancel(false);
        }
    }

    /** Forcibly terminate {@code process} and every descendant it has at this moment. */
    public static void destroyForcibly(Process process) {
        process.descendants().toList().forEach(ProcessHandle::destroyForcibly);
        process.destroyForcibly();
    }

    /** Request graceful termination (SIGTERM) for {@code root} and every descendant; returns all signalled handles. */
    public static List<ProcessHandle> destroy(ProcessHandle root) {
        List<ProcessHandle> tree = new ArrayList<>(root.descendants().toList());
        tree.forEach(ProcessHandle::destroy);
        root.destroy();
        tree.add(root);
        return tree;
    }

    /** Forcibly terminate {@code root} and every descendant; returns all the processes it signalled. */
    public static List<ProcessHandle> destroyForcibly(ProcessHandle root) {
        List<ProcessHandle> tree = new ArrayList<>(root.descendants().toList());
        tree.forEach(ProcessHandle::destroyForcibly);
        root.destroyForcibly();
        tree.add(root);
        return tree;
    }

    /**
     * Send graceful {@link ProcessHandle#destroy()} (SIGTERM) to {@code root} and its descendants, wait up to
     * {@code gracefulSeconds} via {@link ProcessHandle#onExit()}, and escalate to {@link ProcessHandle#destroyForcibly()}
     * if any process in the tree remains alive after the grace window.
     */
    public static void destroyGracefullyThenForcibly(ProcessHandle root, long gracefulSeconds, long forceWaitSeconds)
            throws InterruptedException, ExecutionException, TimeoutException {
        List<ProcessHandle> tree = destroy(root);
        try {
            awaitExit(tree, gracefulSeconds);
        } catch (TimeoutException | ExecutionException gracefulTimeout) {
            tree.forEach(ProcessHandle::destroyForcibly);
            List<ProcessHandle> remaining = destroyForcibly(root);
            awaitExit(remaining, forceWaitSeconds);
            return;
        }
        if (tree.stream().anyMatch(ProcessHandle::isAlive)) {
            List<ProcessHandle> remaining = destroyForcibly(root);
            awaitExit(remaining, forceWaitSeconds);
        }
    }

    /**
     * The whole of {@code process}'s stdout, bounded by {@code timeoutSeconds}. Reading stdout to EOF before waiting
     * blocks until every process holding the pipe exits, so a hung script would block forever and a timeout checked
     * afterwards never fires. Here the read runs on its own thread; on timeout the process tree is killed and a
     * {@link TimeoutException} is thrown.
     */
    public static String awaitStdout(Process process, long timeoutSeconds)
            throws IOException, InterruptedException, TimeoutException {
        CompletableFuture<String> stdout = CompletableFuture.supplyAsync(() -> {
            try (InputStream in = process.getInputStream()) {
                return new String(in.readAllBytes(), StandardCharsets.UTF_8);
            } catch (IOException e) {
                throw new UncheckedIOException(e);
            }
        });
        if (!process.waitFor(timeoutSeconds, TimeUnit.SECONDS)) {
            destroyForcibly(process);
            throw new TimeoutException("timed out after " + timeoutSeconds + "s");
        }
        try {
            // The process has exited; a descendant it left behind could still hold the pipe, so bound this too.
            return stdout.get(timeoutSeconds, TimeUnit.SECONDS);
        } catch (ExecutionException e) {
            throw e.getCause() instanceof UncheckedIOException u ? u.getCause() : new IOException(e.getCause());
        } catch (TimeoutException e) {
            destroyForcibly(process);
            throw new TimeoutException("stdout still open " + timeoutSeconds + "s after the process exited");
        }
    }

    /** Wait up to {@code timeoutSeconds} for every process in {@code tree} to exit. */
    public static void awaitExit(List<ProcessHandle> tree, long timeoutSeconds)
            throws InterruptedException, ExecutionException, TimeoutException {
        CompletableFuture.allOf(tree.stream().map(ProcessHandle::onExit).toArray(CompletableFuture[]::new))
                .get(timeoutSeconds, TimeUnit.SECONDS);
    }
}
