package com.federated.fl_platform_api.orchestration;

import com.federated.fl_platform_api.model.RobustAggregationSettings;
import com.federated.fl_platform_api.model.RobustMethod;
import com.federated.fl_platform_api.model.FedOptSettings;

import com.federated.fl_platform_api.exception.ProjectStateException;
import com.federated.fl_platform_api.exception.ServerProcessException;
import com.federated.fl_platform_api.model.Project;
import com.federated.fl_platform_api.model.Run;
import com.federated.fl_platform_api.model.RunIntent;
import com.federated.fl_platform_api.model.TrainingArm;
import com.federated.fl_platform_api.service.WebSocketService;
import jakarta.annotation.PreDestroy;
import org.slf4j.Logger;
import org.slf4j.LoggerFactory;
import org.springframework.beans.factory.annotation.Autowired;
import org.springframework.beans.factory.annotation.Value;
import org.springframework.stereotype.Component;

import java.io.BufferedReader;
import java.io.File;
import java.io.IOException;
import java.io.InputStreamReader;
import java.net.ServerSocket;
import java.nio.file.Path;
import java.util.ArrayList;
import java.util.List;
import java.util.Map;
import java.util.Optional;
import java.util.UUID;
import java.util.concurrent.ConcurrentHashMap;
import java.util.concurrent.TimeUnit;

@Component
public class FlServerManager {

    private static final Logger log = LoggerFactory.getLogger(FlServerManager.class);

    @Value("${ecs.cluster-name:}")
    private String ecsClusterName;

    @Value("${app.internal.api-key:}")
    private String internalApiKey;

    @Value("${app.backend.internal-url:}")
    private String backendInternalUrl;

    // Read at spawn time, not injected as a value: local.server.port is only published once the web server
    // has started, after this bean is built.
    @Autowired(required = false)
    private org.springframework.core.env.Environment environment;

    // SE-1/SE-7: the FL connection-token verify secret handed to the spawned FL server, and whether
    // it enforces client auth. Kept OFF by default — activating locks out clients whose launcher
    // does not yet pass FEDLEARN_CONNECTION_TOKEN.
    @Value("${app.fl.token-secret:}")
    private String flTokenSecret;

    @Value("${app.fl.require-client-auth:false}")
    private boolean requireClientAuth;

    // SE-2: require the FL server to serve TLS (fail closed on plaintext). Default OFF — activating
    // needs server certs provisioned; flipping it without them would refuse to start.
    @Value("${app.fl.require-tls:false}")
    private boolean requireTls;

    @Value("${app.fl.checkpoint-root:data/checkpoints}")
    private String checkpointRootDir = "data/checkpoints";

    public Path getCheckpointDirectory(UUID runId) {
        if (runId == null) {
            throw new IllegalArgumentException("runId is required");
        }
        return Path.of(checkpointRootDir).resolve(runId.toString()).normalize();
    }

    private static boolean isEligibleForRecovery(String strategy, Integer secureAggThreshold, RunIntent intent) {
        if (strategy == null) return false;
        String s = strategy.toLowerCase();
        if (!s.equals("fedavg") && !s.equals("fedprox") && !s.equals("fedopt")) {
            return false;
        }
        if (secureAggThreshold != null) return false;
        if (intent != null && intent.dpEnabled()) return false;
        return true;
    }

    // The per-round deadline the FL server is given (FEDLEARN_ROUND_TIMEOUT_S), recorded in each run's intent.
    // Defaults to the value the server would otherwise inherit from this process's environment.
    @Value("${app.fl.round-timeout-seconds:${FEDLEARN_ROUND_TIMEOUT_S:120}}")
    private double roundTimeoutSeconds = 120;   // the FL server's own default, when not injected

    @Value("${python.script.fl-server.path:../../fl-runtime/run_fl_server.sh}")
    private String flServerWrapperPath;

    @Value("${python.script.fot-server.path:../../fl-runtime/run_fot_server.sh}")
    private String fotServerWrapperPath;

    @Value("${fl.server.port-range.start:50000}")
    private int portRangeStart;

    @Value("${fl.server.port-range.end:50010}")
    private int portRangeEnd;

    @Value("${fl.server.startup-probe-seconds:3}")
    private long startupProbeSeconds;

    @Value("${fl.server.stdout-drain-millis:5000}")
    private long stdoutDrainMillis;

    @Autowired
    private WebSocketService logBroadcaster;

    @Autowired
    private com.federated.fl_platform_api.security.RunTokenRegistry runTokenRegistry;

    // BA-3: used to record the spawned child's PID + start-instant on the active Run so orphans can be
    // reconciled after a backend crash.
    @Autowired
    private com.federated.fl_platform_api.repository.RunRepository runRepository;

    @Autowired(required = false)
    private com.federated.fl_platform_api.repository.DpReleaseLedgerRepository dpReleaseLedgerRepository;

    @Autowired
    private com.federated.fl_platform_api.service.RunService runService;
    @Autowired
    private RunProcessIdentityStore processIdentityStore;

    @Autowired
    private com.federated.fl_platform_api.service.ModelRecipeService modelRecipeService;

    // BA-11: resolve a continued run's initial global weights from the content-addressed registry (the
    // source of truth) rather than the overwritable .npz. Shared with ProjectService's inference path; a
    // separate bean because this class can't depend on ProjectService (circular reference).
    @Autowired
    private com.federated.fl_platform_api.service.RegistryModelResolver registryModelResolver;

    @Autowired
    private com.federated.fl_platform_api.contract.ExecutionContractStore contractStore;

    // DA-8: the FL-server orchestration seam. Raw ProcessBuilder mechanics live behind this runner
    // instead of inline in this JVM orchestration class, so the spawn path is unit-testable with a fake
    // runner and a future managed-task (ECS) runner can be swapped in without changing the orchestration.
    // Defaults to the local-process runner; a Spring bean of type FlServerProcessRunner, if one is
    // defined, overrides it (setProcessRunner). Tests inject a fake via ReflectionTestUtils.
    private FlServerProcessRunner processRunner = new LocalProcessFlServerRunner();

    @Autowired(required = false)
    public void setProcessRunner(FlServerProcessRunner runner) {
        if (runner != null) {
            this.processRunner = runner;
        }
    }

    // BA-3: ProcessHandle (not Process) so a StartupReconciler can re-adopt a child that outlived a
    // backend crash — a restarted JVM can only recover a handle to an orphan, never the original
    // Process object. Freshly-spawned servers are stored via process.toHandle(); the stdout reader
    // still uses the live Process captured at spawn.
    private final Map<UUID, ProcessHandle> runningServers = new ConcurrentHashMap<>();

    // Ports that have been picked by findFreePort() but whose Python child
    // has not yet bound — see findFreePort/releasePort. Without this,
    // concurrent project starts can race: both probes find the same port
    // free, both close their probe socket, and both spawn Python on it.
    record PortReservation(int port, UUID owner) {}

    private final Map<Integer, PortReservation> reservedPorts = new ConcurrentHashMap<>();
    private final Object portReservationLock = new Object();

    // BA-13: the port each running project holds. A reserved port stays reserved for the CHILD'S LIFE,
    // not just the startup probe: releasing on a fixed timer (the old behavior) freed the port while a
    // slow child (torch import + model build routinely > the probe window) had not yet bound, so a
    // concurrent cross-project start could grab the same port and silently cross-wire the two servers.
    // The reservation is released when the child exits (onExit watcher) or is stopped.
    private final Map<UUID, PortReservation> reservedPortByProject = new ConcurrentHashMap<>();

    /**
     * Whether spawned FL servers require a verified client connection token (SE-14). Secure aggregation depends
     * on it, so {@code /start} consults this before accepting a secure run.
     */
    public boolean isClientAuthRequired() {
        return requireClientAuth;
    }

    /**
     * Start the FL server for a project and return the reserved local port.
     *
     * <p>Returns {@link Optional#empty()} only on the managed/ECS path, which is
     * deliberately unimplemented here (see the fail-closed block below). On the
     * local-process path a port is always reserved, so the result is present.</p>
     */
    public Optional<Integer> startServerForProject(Project project, String strategy,
                                                   Integer numRounds, Integer minClients) {
        return startServerForProject(project, strategy, numRounds, minClients, null);
    }

    /** As above, with the Robust aggregation settings to pass to fl_server.py (null = none). */
    public Optional<Integer> startServerForProject(Project project, String strategy, Integer numRounds,
                                                   Integer minClients, RobustAggregationSettings robust) {
        return startServerForProject(project, strategy, numRounds, minClients, robust, null);
    }

    /**
     * As above, plus the secure-aggregation reconstruction threshold: non-null turns secure aggregation on at
     * that threshold, null leaves it off.
     */
    public Optional<Integer> startServerForProject(Project project, String strategy, Integer numRounds,
                                                   Integer minClients, RobustAggregationSettings robust,
                                                   Integer secureAggThreshold) {
        return startServerForProject(project, strategy, numRounds, minClients, robust, secureAggThreshold, null);
    }

    /**
     * As above, plus the round size: a round completes once {@code clientsPerRound} updates arrive and can still
     * finish with {@code minClients} at the deadline. Null, or equal to minClients, keeps the previous behaviour.
     */
    public Optional<Integer> startServerForProject(Project project, String strategy, Integer numRounds,
                                                   Integer minClients, RobustAggregationSettings robust,
                                                   Integer secureAggThreshold, Integer clientsPerRound) {
        RunIntent intent = intentFor(project);
        requireDpPolicySatisfied(project, intent);   // SE-11: gate every start path, before any spawn
        requireDpBudgetAvailable(project, intent);
        requireModelTypeInCatalog(project, strategy);   // SE-10: unknown modelType -> 400 before spawn
        if (!isBlank(ecsClusterName)) {
            // The ECS/Fargate production path is not implemented (OP-14 decision: hardened single-VM
            // is the supported deployed architecture; the managed-task path is OP-12). This is a
            // BACKSTOP — FlOrchestrationModeValidator already fails the boot when ecs.cluster-name is
            // set, so a correctly-booted app never reaches here. If it somehow does: runTask returned
            // no reachable host:port (it handed back 0), the task was never tracked in runningServers,
            // and stop/delete could not terminate it — so it would leak a running, billing task while
            // the project was marked RUNNING on an unreachable port. Fail closed rather than record
            // that bogus state. Unset ecs.cluster-name to use the local-process path.
            // See docs/guides/AWS_AUDIT.md before implementing the managed-task path.
            throw new UnsupportedOperationException(
                    "ECS/Fargate FL-server orchestration is not implemented yet "
                            + "(tasks cannot be tracked or stopped). "
                            + "Unset ecs.cluster-name to run FL servers as local processes.");
        }
        return startLocalServer(project, intent, strategy, numRounds, minClients, robust, secureAggThreshold,
                clientsPerRound);
    }

    public Optional<Integer> resumeServerForProject(Project project, Run run, UUID attemptId, String checkpointDir) {
        UUID projectId = project.getId();
        if (isServerRunning(projectId)) {
            throw new ProjectStateException("FL server is already running for project " + projectId);
        }
        if (hasReservedPort(projectId)) {
            throw new ProjectStateException("Port is already reserved for project " + projectId);
        }

        RunIntent intent = run.getIntent().orElseThrow(() ->
                new IllegalStateException("Run " + run.getId() + " has no recorded intent and cannot be resumed"));
        requireDpPolicySatisfied(project, intent);
        requireDpBudgetAvailable(project, intent);
        requireModelTypeInCatalog(project, run.getStrategy());

        return resumeLocalServer(project, run, intent, attemptId, checkpointDir);
    }

    private Optional<Integer> resumeLocalServer(Project project, Run run, RunIntent intent,
                                                UUID attemptId, String checkpointDir) {
        SpawnedFlProcess process = null;
        int freePort = -1;
        PortReservation reservation = null;
        boolean started = false;
        try {
            reservation = findFreePort();
            freePort = reservation.port();

            String wrapperPath = flServerWrapperPath;
            String absoluteScriptPath = new File(wrapperPath).getAbsolutePath();
            boolean isWindows = System.getProperty("os.name").toLowerCase().contains("win");
            String initModelPath = registryModelResolver.resolveModelPath(project).orElse(null);

            RunLaunchOptions launchOptions = launchOptionsFor(run);
            List<String> command = buildServerCommand(
                    project, intent, run.getStrategy(), run.getNumRounds(), run.getMinClients(), freePort,
                    absoluteScriptPath, isWindows, initModelPath, null, null,
                    run.getClientsPerRound() > run.getMinClients() ? run.getClientsPerRound() : null,
                    "FedOpt".equals(run.getStrategy()) ? run.getFedOpt() : null,
                    "ADFedAdam".equals(run.getStrategy()) ? run.getCenteredClipTau() : null,
                    launchOptions);

            command.add("--resume-from-checkpoint");
            command.add("--checkpoint-directory");
            command.add(checkpointDir);

            String internalRunToken = runTokenRegistry.mint(project.getId(), run.getId());
            String internalTokenHash = runTokenRegistry.hash(internalRunToken);

            processIdentityStore.authorizeLaunch(run.getId(), attemptId, internalTokenHash);
            String runIdArg = run.getId().toString();

            log.debug("Resuming FL server for project {} via script {}", project.getId(), absoluteScriptPath);

            process = processRunner.start(command,
                    env -> {
                        configureChildEnv(env, internalApiKey, effectiveBackendUrl(),
                                flTokenSecret, requireClientAuth, runIdArg, requireTls, internalRunToken);
                        applyRoundTimeout(env, intent);
                    },
                    new File("."));

            runningServers.put(project.getId(), process.toHandle());
            try {
                recordProcessIdentity(run.getId(), attemptId, process.pid(),
                        process.startInstant().orElse(null), freePort, internalTokenHash);
            } catch (RuntimeException e) {
                log.error("Could not record FL-server identity for resumed run {}; terminating child", run.getId(), e);
                process.destroyForcibly();
                runningServers.remove(project.getId());
                throw new ServerProcessException(
                        "Failed to record resumed FL-server process identity for project " + project.getId(), e);
            }

            final StringBuilder startupOutput = new StringBuilder();
            final boolean[] errorOccurred = {false};
            final SpawnedFlProcess readerProcess = process;
            final java.util.concurrent.atomic.AtomicBoolean captureStartup =
                    new java.util.concurrent.atomic.AtomicBoolean(true);

            Thread outputReaderThread = new Thread(() -> {
                try (BufferedReader reader = new BufferedReader(new InputStreamReader(readerProcess.getInputStream()))) {
                    String line;
                    while ((line = reader.readLine()) != null) {
                        log.debug("[FL_SERVER_RESUME {}] {}", project.getId(), line);
                        if (logBroadcaster != null) {
                            logBroadcaster.sendLogs(project.getId(), line);
                        }
                        if (captureStartup.get()) {
                            startupOutput.append(line).append('\n');
                        }
                    }
                } catch (IOException e) {
                    errorOccurred[0] = true;
                    log.warn("Failed reading resumed FL server output for project {}: {}",
                            project.getId(), e.getClass().getSimpleName());
                    if (logBroadcaster != null) {
                        logBroadcaster.sendLogs(project.getId(),
                                "ERROR: " + e.getClass().getSimpleName() + ": " + e.getMessage());
                    }
                }
            }, "fl-server-resume-stdout-" + project.getId());
            outputReaderThread.setDaemon(true);
            outputReaderThread.start();

            boolean exited = process.waitFor(startupProbeSeconds, TimeUnit.SECONDS);
            if (exited && process.exitValue() != 0) {
                outputReaderThread.join(stdoutDrainMillis);
                runningServers.remove(project.getId());
                throw new ServerProcessException(
                        "Resumed FL server exited during startup for project " + project.getId()
                                + " (exit code " + process.exitValue() + ")\nOutput:\n" + startupOutput);
            }
            if (errorOccurred[0]) {
                outputReaderThread.join(stdoutDrainMillis);
                process.destroyForcibly();
                runningServers.remove(project.getId());
                throw new ServerProcessException(
                        "Resumed FL server stdout reader failed for project " + project.getId()
                                + "\nOutput:\n" + startupOutput);
            }

            final ProcessHandle trackedHandle = process.toHandle();
            reservedPortByProject.put(project.getId(), reservation);
            final PortReservation heldReservation = reservation;
            final UUID heldProject = project.getId();
            final UUID heldRun = run.getId();
            final UUID heldAttempt = attemptId;
            trackedHandle.onExit().thenRun(() -> onChildExit(heldProject, heldRun, heldAttempt, trackedHandle, heldReservation));
            captureStartup.set(false);
            started = true;
            log.info("Successfully resumed FL server for project {} on port {}", project.getId(), freePort);
            return Optional.of(freePort);
        } catch (InterruptedException e) {
            Thread.currentThread().interrupt();
            if (process != null) {
                process.destroyForcibly();
                runningServers.remove(project.getId());
            }
            throw new ServerProcessException(
                    "Interrupted while resuming FL server for project " + project.getId(), e);
        } catch (IOException e) {
            throw new ServerProcessException(
                    "Failed to spawn resumed FL server process for project " + project.getId(), e);
        } finally {
            if (!started) {
                releasePort(reservation);
            }
        }
    }

    /**
     * The intent the server is spawned from: the active run's recorded intent (V27). A run without one is refused
     * rather than spawned from the project as it reads now. Without an active run there is nothing recorded, and the
     * intent is captured from the project at spawn.
     */
    RunIntent intentFor(Project project) {
        UUID runId = project.getActiveRunId();
        if (runId != null) {
            Optional<Run> run = runRepository.findById(runId);
            if (run.isPresent()) {
                return run.get().getIntent().orElseThrow(() -> new IllegalStateException(
                        "Run " + runId + " has no recorded intent and cannot be spawned from it"));
            }
        }
        return RunIntent.capture(project, requireTls, requireClientAuth,
                RunIntent.roundTimeoutMs(roundTimeoutSeconds));
    }

    /**
     * Gives the FL server the round timeout its run recorded, replacing any inherited value. A version-1 snapshot
     * recorded none, and its server keeps the setting it inherits.
     */
    static void applyRoundTimeout(Map<String, String> env, RunIntent intent) {
        if (intent.roundTimeoutMs() != null) {
            env.put("FEDLEARN_ROUND_TIMEOUT_S",
                    java.math.BigDecimal.valueOf(intent.roundTimeoutMs(), 3).stripTrailingZeros().toPlainString());
        }
    }

    private Optional<Integer> startLocalServer(Project project, RunIntent intent, String strategy,
                                               Integer numRounds, Integer minClients,
                                               RobustAggregationSettings robust, Integer secureAggThreshold,
                                               Integer clientsPerRound) {
        SpawnedFlProcess process = null;
        int freePort = -1;
        PortReservation reservation = null;
        boolean started = false;   // BA-13: true once the child is tracked + holds its port for its life
        try {
            stopServerForProject(project.getId());

            reservation = findFreePort();
            freePort = reservation.port();
            // Federation over Text (FoT) is a SEPARATE text-federation server spawned through the
            // same seam as the gradient FL server. This is purely ADDITIVE: the FoT branch selects
            // its own wrapper + flag contract, and the gradient (FedAvg/DeComFL) spawn is the
            // else-branch below (unaffected by adding this branch).
            boolean isFoT = "FoT".equalsIgnoreCase(strategy);
            String wrapperPath = isFoT ? fotServerWrapperPath : flServerWrapperPath;
            String absoluteScriptPath = new File(wrapperPath).getAbsolutePath();

            boolean isWindows = System.getProperty("os.name").toLowerCase().contains("win");
            // BA-11: warm-start a continued run from the registry head (FULL_CHECKPOINT) when one exists;
            // null on a first run / LoRA → fl_server.py reads the .npz (--model-path) as before.
            String initModelPath = registryModelResolver.resolveModelPath(project).orElse(null);
            Run activeRun = project.getActiveRunId() != null
                    ? runRepository.findById(project.getActiveRunId()).orElse(null) : null;
            FedOptSettings fedOpt = "FedOpt".equals(strategy) && activeRun != null ? activeRun.getFedOpt() : null;
            Double adFedAdamTau = "ADFedAdam".equals(strategy) && activeRun != null ? activeRun.getCenteredClipTau() : null;
            RunLaunchOptions launchOptions = launchOptionsFor(activeRun);
            List<String> command = buildServerCommand(
                    project, intent, strategy, numRounds, minClients, freePort, absoluteScriptPath, isWindows,
                    initModelPath, robust, secureAggThreshold, clientsPerRound,
                    fedOpt, adFedAdamTau, launchOptions);

            if (isEligibleForRecovery(strategy, secureAggThreshold, intent) && project.getActiveRunId() != null) {
                Path cpDir = getCheckpointDirectory(project.getActiveRunId());
                command.add("--checkpoint-directory");
                command.add(cpDir.toString());
            }

            String treeContractBase64 = null;
            if ("XGBOOST".equals(project.getModelType())) {
                Run run = runRepository.findById(project.getActiveRunId()).orElseThrow();
                var treeContract = com.federated.fl_platform_api.contract.TreeContractFactory.assemble(run,
                        java.nio.file.Path.of(initModelPath != null ? initModelPath : project.getModelPath()));
                var outcome = contractStore.publish(run, treeContract);
                if (outcome != com.federated.fl_platform_api.contract.PublicationOutcome.PUBLISHED) {
                    throw new IllegalStateException("Tree contract was not freshly published");
                }
                treeContractBase64 = java.util.Base64.getEncoder().encodeToString(treeContract.toByteArray());
            }
            final String publishedTreeContract = treeContractBase64;

            // SE-7: mint a random per-run internal token scoped to (projectId, runId) and hand ONLY
            // it to the child — never a secret it could use to forge another project's token. It is
            // evicted when the server stops (stopServerForProject).
            String internalRunToken = runTokenRegistry.mint(project.getId(), project.getActiveRunId());
            // BA-3: persist the token's hash on the run so a re-adopted server's token can be
            // rehydrated after a restart (the plaintext goes only to the child, below).
            String internalTokenHash = runTokenRegistry.hash(internalRunToken);
            // A child may finish quickly and call back before start() returns. Its authorization
            // must already be durable when it can issue its first request.
            UUID activeRunId = project.getActiveRunId();
            UUID attemptId = null;
            if (activeRunId != null) {
                attemptId = runRepository.findById(activeRunId).map(Run::getCurrentAttemptId).orElse(null);
                processIdentityStore.authorizeLaunch(activeRunId, attemptId, internalTokenHash);
            }
            String runIdArg = activeRunId != null ? activeRunId.toString() : null;

            log.debug("Starting FL server for project {} via script {}", project.getId(), absoluteScriptPath);

            // DA-8: delegate the raw process launch to the runner seam. The env customization (SE-1/SE-7
            // secret scrub + per-run token) runs inside the runner as it configures the child env, so
            // the security contract is unchanged — only the ProcessBuilder mechanics moved.
            process = processRunner.start(command,
                    env -> {
                        configureChildEnv(env, internalApiKey, effectiveBackendUrl(),
                                flTokenSecret, requireClientAuth, runIdArg, requireTls, internalRunToken);
                        applyRoundTimeout(env, intent);
                        if (publishedTreeContract != null) {
                            env.put("FEDLEARN_TREE_CONTRACT_B64", publishedTreeContract);
                        }
                    },
                    new File("."));
            runningServers.put(project.getId(), process.toHandle());
            try {
                recordProcessIdentity(project.getActiveRunId(), attemptId, process.pid(),
                        process.startInstant().orElse(null), freePort, internalTokenHash);
            } catch (RuntimeException e) {
                // BA-3: we spawned a child but could not persist its identity — after a crash it would
                // be an unreconcilable orphan holding its port with no PID on record to reap it. Fail
                // closed: kill the child and surface the failure rather than leak silently.
                log.error("Could not record FL-server identity for project {}; terminating the child to "
                        + "avoid an unrecoverable orphan", project.getId(), e);
                process.destroyForcibly();
                runningServers.remove(project.getId());
                // the outer finally releases the reserved port
                throw new ServerProcessException(
                        "Failed to record FL-server process identity for project " + project.getId(), e);
            }

            final StringBuilder startupOutput = new StringBuilder();
            final boolean[] errorOccurred = {false};
            final SpawnedFlProcess readerProcess = process;
            // startupOutput is only ever READ during the startup probe (to surface a crash). The reader
            // thread, however, lives for the child's WHOLE run, so appending unconditionally grows this
            // buffer with every stdout line for the entire federation — a per-run heap leak. Stop
            // capturing into it once the probe resolves (set false on the success path below); live log
            // streaming via sendLogs continues regardless.
            final java.util.concurrent.atomic.AtomicBoolean captureStartup =
                    new java.util.concurrent.atomic.AtomicBoolean(true);

            Thread outputReaderThread = new Thread(() -> {
                try (BufferedReader reader = new BufferedReader(new InputStreamReader(readerProcess.getInputStream()))) {
                    String line;
                    while ((line = reader.readLine()) != null) {
                        log.debug("[FL_SERVER {}] {}", project.getId(), line);
                        if (logBroadcaster != null) {
                            logBroadcaster.sendLogs(project.getId(), line);
                        }
                        if (captureStartup.get()) {
                            startupOutput.append(line).append('\n');
                        }
                    }
                } catch (IOException e) {
                    errorOccurred[0] = true;
                    log.warn("Failed reading FL server output for project {}: {}",
                            project.getId(), e.getClass().getSimpleName());
                    if (logBroadcaster != null) {
                        logBroadcaster.sendLogs(project.getId(),
                                "ERROR: " + e.getClass().getSimpleName() + ": " + e.getMessage());
                    }
                }
            }, "fl-server-stdout-" + project.getId());
            outputReaderThread.setDaemon(true);
            outputReaderThread.start();

            boolean exited = process.waitFor(startupProbeSeconds, TimeUnit.SECONDS);

            // Only a NON-ZERO in-window exit is a startup crash. A ZERO exit is a legitimately fast,
            // fully-successful run: a tiny model with few rounds and one localhost client can finish
            // every round, save the model, POST /finished (-> run COMPLETED), and exit 0 all within the
            // probe window. Throwing on that clean exit drives ProjectService.markFailed and clobbers the
            // COMPLETED the /finished callback already wrote (the fast-run FAILED-clobbers-COMPLETED
            // race). A genuine startup death still exits non-zero -> still throws -> still markFailed on a
            // non-terminal run, so no real failure is masked. On the exit-0 fall-through the child is
            // already gone; its onExit watcher (below) fires at once, releasing the port and clearing
            // tracking, so no phantom RUNNING is left.
            if (exited && process.exitValue() != 0) {
                // Stdout is buffered: give the reader a generous window to
                // drain remaining output before we surface the failure.
                // Truncating here is the difference between "Python crashed"
                // and a usable stack trace.
                outputReaderThread.join(stdoutDrainMillis);
                runningServers.remove(project.getId());
                throw new ServerProcessException(
                        "FL server exited during startup for project " + project.getId()
                                + " (exit code " + process.exitValue() + ")\nOutput:\n" + startupOutput);
            }
            if (errorOccurred[0]) {
                outputReaderThread.join(stdoutDrainMillis);
                process.destroyForcibly();
                runningServers.remove(project.getId());
                throw new ServerProcessException(
                        "FL server stdout reader failed for project " + project.getId()
                                + "\nOutput:\n" + startupOutput);
            }

            // BA-13: startup succeeded and the child is tracked. Hold its port for the child's LIFE
            // (not the probe window) so a concurrent cross-project start cannot grab a port whose child
            // is still binding. Release it when the child exits — this same watcher also evicts the
            // tracking entry, so a mid-run crash frees the port and clears runningServers.
            final ProcessHandle trackedHandle = process.toHandle();
            reservedPortByProject.put(project.getId(), reservation);
            final PortReservation heldReservation = reservation;
            final UUID heldProject = project.getId();
            final UUID heldRun = project.getActiveRunId();
            final UUID heldAttempt = attemptId;
            trackedHandle.onExit().thenRun(() -> onChildExit(heldProject, heldRun, heldAttempt, trackedHandle, heldReservation));
            captureStartup.set(false);   // startup done — stop growing startupOutput for the child's run
            started = true;   // the finally must NOT release the port now; the watcher/stop owns it
            log.info("Started FL server for project {} on port {}", project.getId(), freePort);
            return Optional.of(freePort);
        } catch (InterruptedException e) {
            Thread.currentThread().interrupt();
            if (process != null) {
                process.destroyForcibly();
                runningServers.remove(project.getId());
            }
            throw new ServerProcessException(
                    "Interrupted while starting FL server for project " + project.getId(), e);
        } catch (IOException e) {
            // processRunner.start() is the only IOException source in this try; the local runner throws
            // it from ProcessBuilder.start() before returning a handle, so `process` is still null and
            // there is nothing to tear down here (the finally still releases the reserved port).
            throw new ServerProcessException(
                    "Failed to spawn FL server process for project " + project.getId(), e);
        } finally {
            // BA-13: release the reservation only when the start FAILED (started==false) — the child is
            // dead or was never spawned, so no one holds the port. On SUCCESS the port stays reserved
            // for the child's life (released by the onExit watcher or stopServerForProject); freeing it
            // here on a fixed timer, before a slow child bound, was the cross-project port-collision bug.
            if (!started) {
                releasePort(reservation);
            }
        }
    }

    /**
     * BA-13: a tracked FL-server child exited (natural end, crash, or {@code destroyForcibly}). Release
     * its port and evict its tracking entry — but only if THIS handle/port is still the tracked one, so a
     * restart that already replaced them is not disturbed. Idempotent and safe to run concurrently with
     * {@link #stopServerForProject} (both release/evict the same port/entry).
     */
    private void onChildExit(UUID projectId, UUID runId, UUID attemptId, ProcessHandle handle, PortReservation reservation) {
        boolean unexpectedExit = runningServers.remove(projectId, handle);
        // Both indexes compare the reservation identity: a replacement may hold the same numeric port.
        reservedPortByProject.remove(projectId, reservation);
        if (releasePort(reservation)) {
            log.debug("FL server child for project {} exited; released port {}", projectId, reservation.port());
        }
        // An unrequested exit after the short startup probe is still a failure. The run service's
        // terminal guard preserves COMPLETED when the server already delivered its /finished callback.
        // A deliberate stop removes the tracked handle before killing it, so its onExit is ignored.
        if (unexpectedExit && runId != null) {
            try {
                if (attemptId != null) {
                    runService.markFailed(runId, attemptId, "Child process exited unexpectedly");
                } else {
                    runService.markFailed(runId);
                }
            } catch (RuntimeException e) {
                log.error("Could not reconcile exited FL server for run {}", runId, e);
            }
        }
    }

    // SE-10: identifier-like fields (strategy, model-type, task-type) — a bare token, no separators.
    private static final java.util.regex.Pattern SAFE_TOKEN =
            java.util.regex.Pattern.compile("[A-Za-z0-9_]+");
    // SE-10: content-addressed sha256 digest (lowercase 64-hex).
    private static final java.util.regex.Pattern SAFE_SHA256 =
            java.util.regex.Pattern.compile("[0-9a-f]{64}");
    // SE-10: a model reference (local filename stem or a HuggingFace repo id such as
    // "Qwen/Qwen2.5-0.5B") — alphanumeric start, then the limited set '/._-'. The leading-alnum
    // anchor blocks option injection ('-x'); ".." is rejected separately to block path traversal.
    private static final java.util.regex.Pattern SAFE_MODEL_REF =
            java.util.regex.Pattern.compile("[A-Za-z0-9][A-Za-z0-9._/-]*");

    /**
     * Reject any attacker-influenceable field before it reaches the {@code fl_server} argv (SE-10).
     * {@link ProcessBuilder} with a {@code List} never invokes a shell, so the concrete risks are
     * option injection (a value beginning with {@code -} being read as an argparse flag) and path
     * traversal via {@code --model-path}/{@code --model-name}. We fail closed — the message names the
     * field but never echoes the rejected value, so a poisoned input can't inject into logs either.
     */
    private static void requireSafeToken(String field, String value) {
        if (value == null || !SAFE_TOKEN.matcher(value).matches()) {
            throw new IllegalArgumentException("Illegal " + field + " for FL-server spawn");
        }
    }

    private static void requireSafeModelRef(String field, String value) {
        if (value == null || value.isBlank() || value.contains("..")
                || !SAFE_MODEL_REF.matcher(value).matches()) {
            throw new IllegalArgumentException("Illegal " + field + " for FL-server spawn");
        }
    }

    private static void requireSafePath(String field, String value) {
        if (value == null || value.isBlank() || value.startsWith("-") || value.contains("..")
                || value.chars().anyMatch(c -> c == '\0' || c == '\n' || c == '\r')) {
            throw new IllegalArgumentException("Illegal " + field + " for FL-server spawn");
        }
    }

    private static void requireSafeSha256(String field, String value) {
        if (value == null || !SAFE_SHA256.matcher(value).matches()) {
            throw new IllegalArgumentException("Illegal " + field + " for FL-server spawn");
        }
    }

    private static void requireSafeJsonArg(String field, String value) {
        if (value == null || value.isBlank() || value.startsWith("-")
                || value.chars().anyMatch(c -> c == '\0' || c == '\n' || c == '\r')) {
            throw new IllegalArgumentException("Illegal " + field + " for FL-server spawn");
        }
    }

    /**
     * SE-11 run-start DP policy gate: a {@code regulated} project may not start unless DP is
     * enabled AND its (epsilon, delta, clip-norm) config is complete. Enforced here — the single
     * spawn seam — so no start path can bypass it. Throws {@link ProjectStateException} (→ 409 with
     * the message intact via {@code GlobalExceptionHandler}) because the project's stored config,
     * not this request, is what blocks the start.
     */
    private static void requireDpPolicySatisfied(Project project, RunIntent intent) {
        if (!project.isRegulated()) {
            return;
        }
        if (!intent.dpEnabled()) {
            throw new ProjectStateException(
                    "Cannot start regulated project " + project.getId()
                            + ": differential privacy must be enabled (dpEnabled=true) before a "
                            + "regulated project may train.");
        }
        if (!Project.isCompleteDpConfig(intent.dpTargetEpsilon(), intent.dpDelta(), intent.dpClipNorm())) {
            throw new ProjectStateException(
                    "Cannot start regulated project " + project.getId()
                            + ": incomplete DP config — requires dpTargetEpsilon > 0 (guidance: "
                            + "4-8 for medical/regulated data), dpDelta in (0,1) exclusive, and "
                            + "dpClipNorm > 0 (the per-user contribution bound).");
        }
    }

    private void requireDpBudgetAvailable(Project project, RunIntent intent) {
        if (!intent.dpEnabled() || intent.dpTargetEpsilon() == null) {
            return;
        }
        double priorSpent = Math.max(project.getDpConsumedEpsilon(), ledgerSpentForProject(project.getId()));
        if (priorSpent >= intent.dpTargetEpsilon() - 1e-9) {
            throw new ProjectStateException(
                    "Cannot start DP run for project " + project.getId()
                            + ": cumulative DP privacy budget exhausted (consumed epsilon="
                            + priorSpent + ", target budget=" + intent.dpTargetEpsilon() + ").");
        }
    }

    private double ledgerSpentForProject(UUID projectId) {
        if (dpReleaseLedgerRepository == null || runRepository == null || projectId == null) {
            return 0.0;
        }
        List<Run> runs = runRepository.findByProjectId(projectId);
        if (runs == null || runs.isEmpty()) {
            return 0.0;
        }
        List<UUID> runIds = runs.stream().map(Run::getId).filter(java.util.Objects::nonNull).toList();
        if (runIds.isEmpty()) {
            return 0.0;
        }
        double total = 0.0;
        for (Object[] row : dpReleaseLedgerRepository.maxEpsilonSpentByRunIdIn(runIds)) {
            if (row != null && row.length >= 2 && row[1] instanceof Number eps) {
                total += eps.doubleValue();
            }
        }
        return total;
    }

    /**
     * SE-10: refuse to spawn a gradient FL server whose modelType is not a key in the recipe
     * catalog (recipes.py -- the same source of truth GET /api/model-recipes and the inference
     * paths use). buildServerCommand's char-class allowlist blocks argv option-injection but still
     * lets an unknown-but-clean token (e.g. "FOOBAR") reach a spawn that can only crash at recipe
     * load. Fail fast here.
     *
     * <p>Requires an EXACT-CASE catalog key, not merely a case-insensitive hit. This is a
     * canonical-key CONSISTENCY policy, not crash-prevention: {@code fl_server.py}'s {@code --model-type}
     * argparse uses {@code type=str.upper}, so a lowercase variant is in fact normalized there and would
     * NOT mistrain (an earlier rationale here claiming a case-sensitive downstream mistrain was
     * incorrect -- corrected per an adversarial audit). Requiring the canonical key keeps the persisted
     * modelType and its registry recipeKey identical to the catalog; legit clients always send the exact
     * key from GET /api/model-recipes, so this rejects only hand-crafted non-canonical requests.
     *
     * <p>Throws {@link IllegalArgumentException} (mapped to 400 by GlobalExceptionHandler) because an
     * unknown/non-canonical modelType is invalid input -- distinct from the DP gate's 409, which is a
     * fixable regulated-config conflict. The message names the field + projectId but never echoes the
     * raw value (SE-10 no-reflect convention: the stored modelType is not yet char-class validated
     * here). FoT text-federation carries no model-type on its argv (see buildServerCommand's !isFoT
     * branch), so it is exempt. A catalog LOAD failure surfaces as IllegalStateException from
     * getRecipes() and is handled by GlobalExceptionHandler as 409 (an infra failure is arguably a
     * 5xx, but the key property is only that it is never masked as this 400).
     */
    private void requireModelTypeInCatalog(Project project, String strategy) {
        if ("FoT".equalsIgnoreCase(strategy)) {
            return;
        }
        String modelType = project.getModelType();
        boolean canonicalMatch = modelRecipeService.findByKey(modelType)
                .map(recipe -> recipe.key().equals(modelType))   // exact-case, not just a lenient hit
                .orElse(false);
        if (!canonicalMatch) {
            throw new IllegalArgumentException(
                    "Unknown or non-canonical model type for project " + project.getId()
                            + " -- must be an exact recipe-catalog key; cannot start an FL server.");
        }
    }

    /** Pre-BA-11 arity: no registry-resolved init weights (fl_server.py reads init from --model-path). */
    static List<String> buildServerCommand(Project project, String strategy, Integer numRounds,
                                           Integer minClients, int freePort, String absoluteScriptPath,
                                           boolean isWindows) {
        return buildServerCommand(project, strategy, numRounds, minClients, freePort, absoluteScriptPath,
                isWindows, null);
    }

    /**
     * Build the fl_server (or FoT) launch command. LLM_LORA carries --aggregation FFA_LORA. When
     * {@code initModelPath} is non-null (BA-11: a continued run's registry-resolved initial weights) it is
     * passed as {@code --init-model-path} so fl_server.py reads init from there while still WRITING the
     * run's output to {@code --model-path} (the {@code .npz}); null keeps the pre-BA-11 behavior (init read
     * from {@code --model-path}).
     */
    static List<String> buildServerCommand(Project project, String strategy, Integer numRounds,
                                           Integer minClients, int freePort, String absoluteScriptPath,
                                           boolean isWindows, String initModelPath) {
        return buildServerCommand(project, strategy, numRounds, minClients, freePort, absoluteScriptPath,
                isWindows, initModelPath, null);
    }

    /**
     * As above, plus the Robust aggregation settings. {@code null} emits no robust flags, so the argv of every
     * existing start is unchanged and fl_server.py applies its defaults.
     */
    static List<String> buildServerCommand(Project project, String strategy, Integer numRounds,
                                           Integer minClients, int freePort, String absoluteScriptPath,
                                           boolean isWindows, String initModelPath,
                                           RobustAggregationSettings robust) {
        return buildServerCommand(project, strategy, numRounds, minClients, freePort, absoluteScriptPath,
                isWindows, initModelPath, robust, null);
    }

    /**
     * As above, plus the secure-aggregation threshold. {@code null} emits no secure-aggregation flags, so every
     * other start's argv is unchanged.
     */
    static List<String> buildServerCommand(Project project, String strategy, Integer numRounds,
                                           Integer minClients, int freePort, String absoluteScriptPath,
                                           boolean isWindows, String initModelPath,
                                           RobustAggregationSettings robust, Integer secureAggThreshold) {
        return buildServerCommand(project, strategy, numRounds, minClients, freePort, absoluteScriptPath,
                isWindows, initModelPath, robust, secureAggThreshold, null);
    }

    /**
     * As above, plus the round size. {@code --clients-per-round} is emitted only when it exceeds minClients, so a run
     * whose rounds wait for exactly minClients keeps its argv.
     */
    static List<String> buildServerCommand(Project project, String strategy, Integer numRounds,
                                           Integer minClients, int freePort, String absoluteScriptPath,
                                           boolean isWindows, String initModelPath,
                                           RobustAggregationSettings robust, Integer secureAggThreshold,
                                           Integer clientsPerRound) {
        // The deployment settings in an intent do not reach the argv, so they are irrelevant here.
        return buildServerCommand(project, RunIntent.capture(project, false, false), strategy, numRounds,
                minClients, freePort, absoluteScriptPath, isWindows, initModelPath, robust, secureAggThreshold,
                clientsPerRound);
    }

    /**
     * As above, with the run's recorded intent (V27) supplying the training arm, model name, task type and
     * central-DP settings. The project supplies only its identity, model path and recipe key.
     */
    static List<String> buildServerCommand(Project project, RunIntent intent, String strategy, Integer numRounds,
                                           Integer minClients, int freePort, String absoluteScriptPath,
                                           boolean isWindows, String initModelPath,
                                           RobustAggregationSettings robust, Integer secureAggThreshold,
                                           Integer clientsPerRound) {
        return buildServerCommand(project, intent, strategy, numRounds, minClients, freePort, absoluteScriptPath,
                isWindows, initModelPath, robust, secureAggThreshold, clientsPerRound, null);
    }

    static List<String> buildServerCommand(Project project, RunIntent intent, String strategy, Integer numRounds,
                                           Integer minClients, int freePort, String absoluteScriptPath,
                                           boolean isWindows, String initModelPath,
                                           RobustAggregationSettings robust, Integer secureAggThreshold,
                                           Integer clientsPerRound, FedOptSettings fedOpt) {
        return buildServerCommand(project, intent, strategy, numRounds, minClients, freePort, absoluteScriptPath,
                isWindows, initModelPath, robust, secureAggThreshold, clientsPerRound, fedOpt, null);
    }

    /**
     * Optional DP runtime options and strategy-specific hyperparameters passed to {@code fl_server.py}.
     */
    public record RunLaunchOptions(
            String dpAccountant,
            String dpAdjacency,
            Double dpNoiseMultiplier,
            Double dpSamplingRate,
            boolean dpAllowSampledOptIn,
            boolean strictDpLedger,
            Double proximalMu,
            Double serverLearningRate
    ) {
        public static final RunLaunchOptions NONE =
                new RunLaunchOptions(null, null, null, null, false, false, null, null);
    }

    static RunLaunchOptions launchOptionsFor(Run run) {
        if (run == null) {
            return RunLaunchOptions.NONE;
        }
        return new RunLaunchOptions(
                run.getDpAccountant(),
                run.getDpAdjacency(),
                run.getDpNoiseMultiplier(),
                run.getDpSamplingRate(),
                run.isDpAllowSampledOptIn(),
                run.isStrictDpLedger(),
                run.getProximalMu(),
                run.getServerLearningRate());
    }

    static List<String> buildServerCommand(Project project, RunIntent intent, String strategy, Integer numRounds,
                                           Integer minClients, int freePort, String absoluteScriptPath,
                                           boolean isWindows, String initModelPath,
                                           RobustAggregationSettings robust, Integer secureAggThreshold,
                                           Integer clientsPerRound, FedOptSettings fedOpt,
                                           Double adFedAdamTau) {
        return buildServerCommand(project, intent, strategy, numRounds, minClients, freePort, absoluteScriptPath,
                isWindows, initModelPath, robust, secureAggThreshold, clientsPerRound, fedOpt, adFedAdamTau,
                RunLaunchOptions.NONE);
    }

    static List<String> buildServerCommand(Project project, RunIntent intent, String strategy, Integer numRounds,
                                           Integer minClients, int freePort, String absoluteScriptPath,
                                           boolean isWindows, String initModelPath,
                                           RobustAggregationSettings robust, Integer secureAggThreshold,
                                           Integer clientsPerRound, FedOptSettings fedOpt,
                                           Double adFedAdamTau, RunLaunchOptions options) {
        RunLaunchOptions opts = options == null ? RunLaunchOptions.NONE : options;
        if (fedOpt != null && !"FedOpt".equals(strategy)) {
            throw new IllegalArgumentException("FedOpt settings apply only to FedOpt");
        }
        if (adFedAdamTau != null && !"ADFedAdam".equals(strategy)) {
            throw new IllegalArgumentException("adFedAdamTau applies only to ADFedAdam, not " + strategy);
        }
        if (opts.serverLearningRate() != null) {
            if (!"ADFedAdam".equals(strategy)) {
                throw new IllegalArgumentException("serverLearningRate applies only to ADFedAdam, not " + strategy);
            }
            if (!Double.isFinite(opts.serverLearningRate())
                    || opts.serverLearningRate() <= 0 || opts.serverLearningRate() > 10.0) {
                throw new IllegalArgumentException("serverLearningRate must be in (0, 10]");
            }
        }
        if (opts.proximalMu() != null) {
            if (!"FedProx".equals(strategy)) {
                throw new IllegalArgumentException("proximalMu applies only to FedProx, not " + strategy);
            }
            if (!Double.isFinite(opts.proximalMu()) || opts.proximalMu() < 0) {
                throw new IllegalArgumentException("proximalMu must be >= 0");
            }
        }
        // Robust settings mean something only to the Robust strategy. Anywhere else fl_server.py would ignore
        // them, and the run record would name a rule that never ran.
        if (robust != null && !"Robust".equals(strategy)) {
            throw new IllegalArgumentException(
                    "Robust aggregation settings are valid only for the Robust strategy, not " + strategy);
        }
        // Secure aggregation masks only DeComFL's gradient scalars. On any other strategy fl_server.py would take
        // the flag and mask nothing, and the run record would call the run secure.
        if (secureAggThreshold != null && !"DeComFL".equals(strategy)) {
            throw new IllegalArgumentException(
                    "Secure aggregation is valid only for the DeComFL strategy, not " + strategy);
        }
        boolean isFoT = "FoT".equalsIgnoreCase(strategy);
        if (clientsPerRound != null && minClients != null && clientsPerRound < minClients) {
            throw new IllegalArgumentException("clientsPerRound " + clientsPerRound + " is below minClients "
                    + minClients + ": a round would complete short of the minimum.");
        }
        boolean largerRound = clientsPerRound != null && minClients != null && clientsPerRound > minClients;
        if (largerRound && isFoT) {
            throw new IllegalArgumentException("clientsPerRound does not apply to FoT text-federation runs");
        }
        if (!intent.dpEnabled()
                && (opts.dpAllowSampledOptIn() || opts.dpSamplingRate() != null || opts.dpNoiseMultiplier() != null)) {
            throw new IllegalArgumentException("DP launch options require dpEnabled=true");
        }
        // SE-11: the FoT text-federation server has no DP flag contract; spawning it for a
        // DP-enabled project would silently train without DP. Fail closed.
        if (isFoT && intent.dpEnabled()) {
            throw new IllegalArgumentException(
                    "DP is not supported for FoT text-federation runs; disable dpEnabled or use a "
                            + "gradient strategy.");
        }
        boolean isRobust = "Robust".equals(strategy);
        boolean isStandardDpStrategy = "FedLoRA".equals(strategy) || "FedAvg".equals(strategy);
        // SE-11: central DP is implemented only for FedLoRA, FedAvg, and Robust (trimmed_mean or centered_clip).
        if (!isFoT && intent.dpEnabled() && !isStandardDpStrategy && !isRobust) {
            throw new IllegalArgumentException(
                    "Central DP is implemented only by the FedLoRA and FedAvg strategies (or Robust with "
                            + "trimmed_mean/centered_clip), not " + strategy
                            + "; disable dpEnabled or use FedLoRA, FedAvg, or Robust.");
        }
        if (intent.dpEnabled() && isRobust) {
            if (robust == null
                    || (robust.method() != RobustMethod.TRIMMED_MEAN
                    && robust.method() != RobustMethod.CENTERED_CLIP)) {
                String ruleName = robust == null ? "median" : robust.method().wireName();
                throw new IllegalArgumentException(
                        "Central DP with Robust strategy is supported only for trimmed_mean and centered_clip "
                                + "(not " + ruleName + "); FedLoRA and FedAvg also support Central DP.");
            }
        }
        if (largerRound && intent.dpEnabled() && !opts.dpAllowSampledOptIn()) {
            throw new IllegalArgumentException(
                    "clientsPerRound must equal minClients on a differentially private project");
        }
        Double effectiveSamplingRate = null;
        if (intent.dpEnabled() && opts.dpAllowSampledOptIn()) {
            if (opts.dpSamplingRate() != null) {
                effectiveSamplingRate = opts.dpSamplingRate();
            } else if (largerRound && minClients != null && minClients > 0) {
                effectiveSamplingRate = (double) minClients / (double) clientsPerRound;
            } else {
                throw new IllegalArgumentException(
                        "dpSamplingRate in (0, 1] is required when dpAllowSampledOptIn is enabled");
            }
            if (!Double.isFinite(effectiveSamplingRate)
                    || effectiveSamplingRate <= 0.0 || effectiveSamplingRate > 1.0) {
                throw new IllegalArgumentException("dpSamplingRate must be in (0, 1]");
            }
            if (effectiveSamplingRate < 1.0 && "gdp".equalsIgnoreCase(opts.dpAccountant())) {
                throw new IllegalArgumentException(
                        "GDP accountant requires sampling rate q=1; use rdp with sampled opt-in");
            }
        }
        String normalizedAccountant = normalizeDpAccountant(opts.dpAccountant());
        String normalizedAdjacency = normalizeDpAdjacency(opts.dpAdjacency());
        if (intent.dpEnabled() && isRobust && robust.method() == RobustMethod.TRIMMED_MEAN) {
            if ("add_remove".equals(normalizedAdjacency)) {
                throw new IllegalArgumentException(
                        "Central DP with trimmed_mean requires replace_one adjacency; add_remove is unsupported.");
            }
            double trim = robust.trimRatio() != null ? robust.trimRatio() : RobustMethod.DEFAULT_TRIM_RATIO;
            if (!Double.isFinite(trim) || trim < 0.0 || trim >= 0.5) {
                throw new IllegalArgumentException("trimRatio must be in [0, 0.5) for Robust DP trimmed_mean");
            }
            if (minClients != null) {
                int kept = minClients - 2 * (int) (trim * minClients);
                if (kept <= 0) {
                    throw new IllegalArgumentException(
                            "trimRatio=" + trim + " trims all " + minClients + " clients in the cohort");
                }
            }
        }
        // SE-10: allowlist every project-derived string this branch will place on the argv. Ints
        // (rounds/clients/port) and the server-generated UUID are type-safe and need no check.
        requireSafeToken("strategy", strategy);
        if (!isFoT) {
            requireSafePath("model-path", project.getModelPath());
            if (initModelPath != null) {
                requireSafePath("init-model-path", initModelPath); // SE-10: allowlist the resolved path too
            }
            requireSafeModelRef("model-name", intent.modelName());
            requireSafeToken("model-type", project.getModelType());
            String taskType = intent.taskType();
            if (taskType != null && !taskType.isBlank()) {
                requireSafeToken("task-type", taskType);
            }
            if (project.getBaseRefSha256() != null && !project.getBaseRefSha256().isBlank()) {
                requireSafeSha256("base-ref-sha256", project.getBaseRefSha256());
            }
            if (project.getDerivationSpec() != null && !project.getDerivationSpec().isBlank()) {
                requireSafeJsonArg("derivation-spec", project.getDerivationSpec());
            }
        }
        List<String> command = new ArrayList<>();
        if (!isWindows) {
            command.add("bash");
        }
        command.add(absoluteScriptPath);
        if (isFoT) {
            command.add("--project-id");
            command.add(project.getId().toString());
            command.add("--port");
            command.add(String.valueOf(freePort));
            command.add("--num-rounds");
            command.add(String.valueOf(numRounds));
        } else {
            command.add("--project-id");
            command.add(project.getId().toString());
            command.add("--model-path");
            command.add(project.getModelPath());
            if (initModelPath != null) {
                // BA-11: read initial global weights from the registry head; write still goes to --model-path.
                command.add("--init-model-path");
                command.add(initModelPath);
            }
            command.add("--port");
            command.add(String.valueOf(freePort));
            command.add("--strategy");
            command.add(strategy);
            command.add("--num-rounds");
            command.add(String.valueOf(numRounds));
            command.add("--model-type");
            command.add(project.getModelType());
            command.add("--model-name");
            command.add(intent.modelName());
            command.add("--min-clients");
            command.add(String.valueOf(minClients));
            if (largerRound) {
                // A round completes once clientsPerRound updates arrive and can still finish with minClients at the
                // deadline, which is what lets a run survive a dropout.
                command.add("--clients-per-round");
                command.add(String.valueOf(clientsPerRound.intValue()));
            }
            // P1: pass the project's training arm through to the runtime. Emitted only when it is
            // not FULL, so every existing spawn's argv is byte-identical to before -- fl_server.py
            // and client.py both resolve an omitted arm to FULL.
            TrainingArm arm = intent.trainingArm();
            if (arm != null && arm != TrainingArm.FULL) {
                command.add("--training-arm");
                command.add(arm.name());
            }
            if (project.isInitFromPretrained()) {
                command.add("--init-from-pretrained");
            }
            if (project.getBaseRefSha256() != null && !project.getBaseRefSha256().isBlank()) {
                command.add("--base-ref-sha256");
                command.add(project.getBaseRefSha256());
            }
            if (project.getDerivationSpec() != null && !project.getDerivationSpec().isBlank()) {
                command.add("--derivation-spec");
                command.add(project.getDerivationSpec());
            }
            if ("LLM_LORA".equalsIgnoreCase(project.getModelType())) {
                command.add("--aggregation");
                command.add("FFA_LORA");
                String tt = intent.taskType();
                command.add("--task-type");
                command.add(tt == null || tt.isBlank() ? "SEQ_CLASSIFICATION" : tt);
            }
            if (intent.dpEnabled()) {
                // SE-11: the --dp-* flag names are a pinned contract with fl_server.py's argparse.
                Double epsilon = intent.dpTargetEpsilon();
                Double noiseMultiplier = opts.dpNoiseMultiplier();
                Double delta = intent.dpDelta();
                Double clipNorm = intent.dpClipNorm();
                if (epsilon != null && noiseMultiplier != null) {
                    throw new IllegalArgumentException(
                            "Incomplete or conflicting DP config: specify either dpTargetEpsilon or dpNoiseMultiplier, not both.");
                }
                boolean validBudget = epsilon != null
                        ? Project.isCompleteDpConfig(epsilon, delta, clipNorm)
                        : (noiseMultiplier != null && Double.isFinite(noiseMultiplier) && noiseMultiplier > 0
                                && delta != null && Double.isFinite(delta) && delta > 0 && delta < 1
                                && clipNorm != null && Double.isFinite(clipNorm) && clipNorm > 0);
                if (!validBudget) {
                    throw new IllegalArgumentException(
                            "Incomplete DP config for FL-server spawn: requires dpTargetEpsilon > 0 "
                                    + "(guidance: 4-8) or dpNoiseMultiplier > 0, dpDelta in (0,1), and dpClipNorm > 0.");
                }
                Double effectiveEpsilon = epsilon;
                if (effectiveEpsilon != null && project.getDpConsumedEpsilon() > 0.0) {
                    double remaining = effectiveEpsilon - project.getDpConsumedEpsilon();
                    if (remaining <= 1e-9) {
                        throw new ProjectStateException(
                                "Cumulative DP privacy budget exhausted for project " + project.getId()
                                        + " (consumed=" + project.getDpConsumedEpsilon()
                                        + ", target=" + effectiveEpsilon + ").");
                    }
                    effectiveEpsilon = remaining;
                }
                command.add("--dp-enabled");
                command.add("--dp-clip-norm");
                command.add(String.valueOf(clipNorm.doubleValue()));
                if (effectiveEpsilon != null) {
                    command.add("--dp-target-epsilon");
                    command.add(String.valueOf(effectiveEpsilon.doubleValue()));
                } else {
                    command.add("--dp-noise-multiplier");
                    command.add(String.valueOf(noiseMultiplier.doubleValue()));
                }
                command.add("--dp-delta");
                command.add(String.valueOf(delta.doubleValue()));
                command.add("--dp-rounds");
                command.add(String.valueOf(numRounds));
                if (!opts.dpAllowSampledOptIn() && minClients != null) {
                    command.add("--dp-num-clients");
                    command.add(String.valueOf(minClients));
                }
                String resolvedAccountant = normalizedAccountant != null
                        ? normalizedAccountant
                        : (opts.dpAllowSampledOptIn() && effectiveSamplingRate != null && effectiveSamplingRate < 1.0
                                ? "rdp"
                                : "gdp");
                command.add("--dp-accountant");
                command.add(resolvedAccountant);
                String resolvedAdjacency = normalizedAdjacency != null
                        ? normalizedAdjacency
                        : (isRobust ? "replace_one" : null);
                if (resolvedAdjacency != null) {
                    // Verified against fl-runtime/fl_server.py:803 (--dp-adjacency choices are hyphenated).
                    command.add("--dp-adjacency");
                    command.add(dpAdjacencyWireValue(resolvedAdjacency));
                }
                if (isRobust || opts.strictDpLedger()) {
                    command.add("--strict-dp-ledger");
                }
                if (opts.dpAllowSampledOptIn() && effectiveSamplingRate != null) {
                    command.add("--dp-sampling-rate");
                    command.add(String.valueOf(effectiveSamplingRate.doubleValue()));
                    command.add("--dp-allow-sampled-opt-in");
                }
                if ((arm == TrainingArm.FROZEN_HEAD || arm == TrainingArm.OVA_LP) && initModelPath == null) {
                    command.add("--head-init");
                    command.add("zero");
                }
            }
            if (fedOpt != null) {
                command.addAll(List.of("--fedopt-variant", fedOpt.variant(),
                        "--fedopt-server-learning-rate", fedOpt.serverLearningRate().toString(),
                        "--fedopt-beta1", fedOpt.beta1().toString(),
                        "--fedopt-beta2", fedOpt.beta2().toString(), "--fedopt-tau", fedOpt.tau().toString()));
            }
            if (robust != null) {
                String wire = robust.method().wireName();
                requireSafeToken("robust-method", wire);
                command.add("--robust-method");
                command.add(wire);
                if (robust.byzantineFraction() != null) {
                    command.add("--robust-byzantine-fraction");
                    command.add(String.valueOf(robust.byzantineFraction().doubleValue()));
                }
                if (robust.trimRatio() != null) {
                    command.add("--robust-trim-ratio");
                    command.add(String.valueOf(robust.trimRatio().doubleValue()));
                } else if (intent.dpEnabled() && robust.method() == RobustMethod.TRIMMED_MEAN) {
                    command.add("--robust-trim-ratio");
                    command.add(String.valueOf(RobustMethod.DEFAULT_TRIM_RATIO));
                }
                if (robust.centeredClipTau() != null) {
                    command.add("--centered-clip-tau");
                    command.add(String.valueOf(robust.centeredClipTau().doubleValue()));
                }
            }
            if (adFedAdamTau != null) {
                command.add("--centered-clip-tau");
                command.add(String.valueOf(adFedAdamTau.doubleValue()));
            }
            if (opts.serverLearningRate() != null) {
                command.add("--server-learning-rate");
                command.add(String.valueOf(opts.serverLearningRate().doubleValue()));
            }
            if (opts.proximalMu() != null) {
                command.add("--proximal-mu");
                command.add(String.valueOf(opts.proximalMu().doubleValue()));
            }
            if (secureAggThreshold != null) {
                command.add("--secure-aggregation");
                command.add("--secure-agg-threshold");
                command.add(String.valueOf(secureAggThreshold.intValue()));
            }
        }
        return command;
    }

    private static String normalizeDpAccountant(String raw) {
        if (raw == null || raw.isBlank()) {
            return null;
        }
        String normalized = raw.trim().toLowerCase(java.util.Locale.ROOT);
        if (!"rdp".equals(normalized) && !"gdp".equals(normalized)) {
            throw new IllegalArgumentException("Unsupported dpAccountant (expected 'rdp' or 'gdp')");
        }
        return normalized;
    }

    private static String normalizeDpAdjacency(String raw) {
        if (raw == null || raw.isBlank()) {
            return null;
        }
        String normalized = raw.trim().toLowerCase(java.util.Locale.ROOT).replace('-', '_');
        if (!"replace_one".equals(normalized) && !"add_remove".equals(normalized)) {
            throw new IllegalArgumentException("Unsupported dpAdjacency (expected 'replace_one' or 'add_remove')");
        }
        return normalized;
    }

    private static String dpAdjacencyWireValue(String canonical) {
        return "replace_one".equals(canonical) ? "replace-one" : "add-remove";
    }

    /**
     * SE-17: OS/runtime env keys (exact match) kept when the spawned FL server's environment is
     * rebuilt from an allowlist. These are the interpreter/loader essentials the {@code bash}
     * wrapper + {@code python3} + torch/CUDA need, on POSIX and Windows, plus the three non-{@code
     * FEDLEARN_} vars the server itself reads ({@code MAX_CLIENTS} in server.py; {@code
     * SERVER_HOST}/{@code AWS_HOST} in fl_server.py). None of these is a secret.
     */
    static final java.util.Set<String> CHILD_ENV_ALLOWLIST = java.util.Set.of(
            // POSIX runtime essentials
            "PATH", "HOME", "USER", "LOGNAME", "SHELL", "TERM", "TZ", "PWD", "TMPDIR", "LANG",
            // native-library + virtualenv resolution for torch/CUDA
            "LD_LIBRARY_PATH", "DYLD_LIBRARY_PATH", "VIRTUAL_ENV", "CONDA_PREFIX", "CONDA_DEFAULT_ENV",
            // Windows runtime essentials (run_fl_server.bat + python)
            "SystemRoot", "SystemDrive", "windir", "TEMP", "TMP", "PATHEXT", "ComSpec",
            "USERPROFILE", "APPDATA", "LOCALAPPDATA", "NUMBER_OF_PROCESSORS", "PROCESSOR_ARCHITECTURE",
            // non-FEDLEARN_ vars the FL server legitimately reads
            "MAX_CLIENTS", "SERVER_HOST", "AWS_HOST");

    /**
     * SE-17: env-key prefixes kept for the child — its own {@code FEDLEARN_} config namespace (incl.
     * the SE-2 TLS cert paths the backend inherits and passes through) plus locale/python/cuda
     * tuning. Anything outside the allowlist + these prefixes (the DB password, {@code APP_*}
     * secrets, {@code AWS_ACCESS_KEY_ID}/{@code AWS_SECRET_ACCESS_KEY}, CORS origins) is dropped.
     */
    static final java.util.List<String> CHILD_ENV_ALLOWED_PREFIXES = java.util.List.of(
            "FEDLEARN_", "LC_", "PYTHON", "CUDA", "NVIDIA_");

    private static boolean isAllowedChildEnvKey(String key) {
        if (CHILD_ENV_ALLOWLIST.contains(key)) {
            return true;
        }
        for (String prefix : CHILD_ENV_ALLOWED_PREFIXES) {
            if (key.startsWith(prefix)) {
                return true;
            }
        }
        return false;
    }

    /**
     * Where the spawned FL server sends its /api/internal/** callbacks: the configured internal URL, else this
     * backend on loopback at the port it actually listens on. The FL server is a local child process, so
     * loopback reaches this backend and nothing else; left unset, the child would fall back to :8081 and
     * deliver the run's results -- and its internal token -- to whichever process owns that port. Null when
     * this backend's port is not known (no web server), which keeps the child's own default.
     */
    private String effectiveBackendUrl() {
        if (!isBlank(backendInternalUrl)) {
            return backendInternalUrl;
        }
        String port = environment == null ? null : environment.getProperty("local.server.port");
        if (isBlank(port) || !port.chars().allMatch(Character::isDigit)) {
            return null;
        }
        return "http://localhost:" + port;
    }

    /**
     * Populate the spawned FL server's child environment (SE-1/SE-7/SE-17). The FL server is
     * network-facing (untrusted gRPC clients connect to it) and can load datasets (SE-19), so it
     * must NOT inherit the backend's secrets. Rather than inherit the whole backend environment and
     * subtract one key ("inherit-then-subtract", which leaked the DB password, internal API key,
     * cloud creds, and CORS/JWT secrets), we rebuild the child env from an allowlist (SE-17): keep
     * only OS/runtime essentials + the {@code FEDLEARN_*}/locale/python/cuda namespaces + the few
     * non-{@code FEDLEARN_} vars the server reads, then set the explicit per-run vars below (the
     * child's OWN internal-API key + the connection-token VERIFY secret + enforcement/TLS toggles).
     * The web-auth JWT secret is dropped by the allowlist along with every other backend secret, so
     * a compromise of the FL server cannot forge web/admin sessions (trust-domain isolation).
     * Package-private + static so it is unit-testable without spawning a process.
     */
    /**
     * Strips all environment variables outside {@link #CHILD_ENV_ALLOWLIST} and
     * {@link #CHILD_ENV_ALLOWED_PREFIXES} so child processes never inherit backend
     * secrets (DB credentials, JWT secrets, cloud keys).
     */
    public static void scrubChildEnv(Map<String, String> env) {
        env.keySet().removeIf(key -> !isAllowedChildEnvKey(key));
    }

    static void configureChildEnv(Map<String, String> env, String internalApiKey, String backendUrl,
                                  String flTokenSecret, boolean requireClientAuth, String runId,
                                  boolean requireTls, String internalRunToken) {
        // SE-17: drop every inherited key that is not on the allowlist BEFORE setting the run vars.
        scrubChildEnv(env);
        env.put("FEDLEARN_INTERNAL_API_KEY", internalApiKey == null ? "" : internalApiKey);
        // SE-7: scoped per-run token the child presents on /api/internal/** callbacks, so the backend
        // can bind each call to this run's project (a leaked run token can mutate only its project).
        if (!isBlank(internalRunToken)) {
            env.put("FEDLEARN_INTERNAL_RUN_TOKEN", internalRunToken);
        }
        if (!isBlank(backendUrl)) {
            env.put("FEDLEARN_BACKEND_URL", backendUrl);
        }
        if (!isBlank(flTokenSecret)) {
            env.put("FEDLEARN_FL_TOKEN_SECRET", flTokenSecret);
        }
        env.put("FEDLEARN_REQUIRE_CLIENT_AUTH", requireClientAuth ? "1" : "0");
        // FR-7: bind the server to the run it serves, so a token minted for another run is rejected.
        if (!isBlank(runId)) {
            env.put("FEDLEARN_RUN_ID", runId);
        }
        // SE-2: when the deploy requires TLS, enable it AND fail closed on plaintext. The cert paths
        // (FEDLEARN_GRPC_SERVER_KEY/CERT) are inherited from the backend process env.
        if (requireTls) {
            env.put("FEDLEARN_GRPC_USE_TLS", "1");
            env.put("FEDLEARN_REQUIRE_TLS", "1");
        }
        // The web-auth JWT secret (and every other backend secret) is already gone — the allowlist
        // above dropped it; the FL server verifies tokens with FEDLEARN_FL_TOKEN_SECRET only.
    }

    /**
     * BA-3: record the spawned child's OS identity (PID + start instant) and reserved port on the
     * active {@link com.federated.fl_platform_api.model.Run}, so a startup reconciler can later tell a
     * still-live FL server from a dead — or PID-reused — one after a backend restart. The start
     * instant is the anti-PID-reuse guard: a recycled PID belonging to an unrelated process will not
     * share it.
     *
     * <p>A {@code null} run (e.g. a bare-manager test with no bound run) or a since-deleted run is a
     * no-op. A completed run keeps its cleared identity. A retired token, inactive run or persistence
     * failure PROPAGATES: the caller must fail the spawn closed (kill
     * the child), because a live server whose identity was never recorded is an orphan that can never
     * be reconciled or reaped — exactly the leak this feature exists to prevent.
     *
     * <p>DA-8: takes the identity values ({@code pid}, {@code startInstant}) directly rather than a
     * {@link Process}, so it is decoupled from the process seam — the manager reads them off the
     * {@link SpawnedFlProcess} at the call site.</p>
     */
    void recordProcessIdentity(UUID runId, UUID attemptId, long pid, java.time.Instant startInstant, int port,
                               String internalTokenHash) {
        if (runId == null) {
            return;
        }
        processIdentityStore.recordProcessIdentity(runId, attemptId, pid, startInstant, port, internalTokenHash);
    }

    void recordProcessIdentity(UUID runId, long pid, java.time.Instant startInstant, int port,
                               String internalTokenHash) {
        recordProcessIdentity(runId, null, pid, startInstant, port, internalTokenHash);
    }

    private static final long GRACEFUL_STOP_WAIT_SECONDS = 5L;

    public boolean stopServerForProject(UUID projectId) {
        runTokenRegistry.evictForProject(projectId);   // SE-7: invalidate this run's internal token
        // BA-13: free the port this project's child held (it is reserved for the child's life now, not
        // just the startup probe). Idempotent with the onExit watcher that also fires on destroyForcibly.
        PortReservation reservation = reservedPortByProject.remove(projectId);
        releasePort(reservation);
        ProcessHandle handle = runningServers.remove(projectId);
        if (handle != null && handle.isAlive()) {
            log.info("Stopping FL server for project {} (SIGTERM graceful window {}s)",
                    projectId, GRACEFUL_STOP_WAIT_SECONDS);
            try {
                ProcessTrees.destroyGracefullyThenForcibly(handle, GRACEFUL_STOP_WAIT_SECONDS, stopWaitSeconds());
            } catch (InterruptedException e) {
                log.warn("Interrupted while waiting for FL server {} to terminate", projectId);
                Thread.currentThread().interrupt();
            } catch (java.util.concurrent.ExecutionException | java.util.concurrent.TimeoutException e) {
                log.warn("FL server {} did not terminate within {}s of destroyForcibly: {}",
                        projectId, stopWaitSeconds(), e.getClass().getSimpleName());
            }
            return true;
        }
        log.debug("No running FL server found for project {}", projectId);
        return false;
    }

    /**
     * Stop every spawned FL server when the application context shuts down.
     * Without this, child Python processes survive backend restarts and
     * become orphans on the host (no longer reachable, but still bound to
     * their gRPC ports).
     */
    @PreDestroy
    public void stopAllOnShutdown() {
        if (runningServers.isEmpty()) {
            return;
        }
        log.info("Shutdown: terminating {} running FL server process(es)", runningServers.size());
        runningServers.forEach((id, p) -> {
            try {
                runningServers.remove(id, p);
                if (p.isAlive()) {
                    ProcessTrees.destroyGracefullyThenForcibly(p, GRACEFUL_STOP_WAIT_SECONDS, stopWaitSeconds());
                }
            } catch (InterruptedException e) {
                log.warn("Interrupted while waiting for FL server {} to terminate during shutdown", id);
                Thread.currentThread().interrupt();
            } catch (java.util.concurrent.ExecutionException | java.util.concurrent.TimeoutException e) {
                log.warn("FL server {} did not terminate within {}s during shutdown: {}",
                        id, stopWaitSeconds(), e.getClass().getSimpleName());
            } catch (RuntimeException e) {
                log.warn("Failed to terminate FL server for project {}: {}",
                        id, e.getClass().getSimpleName());
            }
        });
        runningServers.clear();
    }

    public boolean isServerRunning(UUID projectId) {
        ProcessHandle p = runningServers.get(projectId);
        return (p != null && p.isAlive());
    }

    /**
     * BA-3: re-adopt an FL-server child that outlived a backend restart, so it is tracked again and a
     * later {@link #stopServerForProject} can terminate it. The port needs no reservation — a live
     * server holds it at the OS level, so {@link #findFreePort} (which probes an actual bind) won't
     * hand it out. Only the startup reconciler, which has already verified PID + start-instant
     * identity, calls this.
     */
    public boolean isPortReserved(int port) {
        synchronized (portReservationLock) {
            return reservedPorts.containsKey(port);
        }
    }

    public boolean hasReservedPort(UUID projectId) {
        synchronized (portReservationLock) {
            return reservedPortByProject.containsKey(projectId);
        }
    }

    /**
     * BA-3 / PR-2: re-adopt an FL-server child that outlived a backend restart, restoring both its
     * tracking handle and its unique port reservation before an unbound child binds.
     */
    public void adopt(UUID projectId, UUID runId, UUID attemptId, ProcessHandle handle, int port) {
        if (projectId == null) {
            throw new IllegalArgumentException("projectId is required");
        }
        if (handle == null) {
            throw new IllegalArgumentException("ProcessHandle is required");
        }
        if (port <= 0 || port > 65535) {
            throw new IllegalArgumentException("Invalid port: " + port);
        }
        synchronized (portReservationLock) {
            if (runningServers.containsKey(projectId)) {
                throw new IllegalStateException("A server process is already tracked for project " + projectId);
            }
            if (reservedPortByProject.containsKey(projectId)) {
                throw new IllegalStateException("A port is already reserved for project " + projectId);
            }
            if (reservedPorts.containsKey(port)) {
                throw new IllegalStateException("Port " + port + " is already reserved");
            }

            PortReservation reservation = new PortReservation(port, UUID.randomUUID());
            reservedPorts.put(port, reservation);
            reservedPortByProject.put(projectId, reservation);
            runningServers.put(projectId, handle);

            final PortReservation heldReservation = reservation;
            final UUID heldProject = projectId;
            final UUID heldRun = runId;
            final UUID heldAttempt = attemptId;
            handle.onExit().thenRun(() -> onChildExit(heldProject, heldRun, heldAttempt, handle, heldReservation));
            log.info("Re-adopted orphaned FL server for project {} (pid {}, port {}, attempt {})",
                    projectId, handle.pid(), port, attemptId);
        }
    }

    public void adopt(UUID projectId, UUID runId, ProcessHandle handle, int port) {
        adopt(projectId, runId, null, handle, port);
    }

    @Deprecated
    public void adopt(UUID projectId, ProcessHandle handle) {
        ProcessHandle existing = runningServers.putIfAbsent(projectId, handle);
        if (existing != null) {
            log.warn("Skipped re-adopting FL server for project {} (pid {}): a process is already tracked",
                    projectId, handle.pid());
            return;
        }
        log.info("Re-adopted orphaned FL server for project {} (pid {})", projectId, handle.pid());
    }

    /**
     * Reserve a free port in [portRangeStart, portRangeEnd]. The port is
     * tracked in {@link #reservedPorts} so concurrent callers cannot pick
     * the same port between probe-close and Python bind. Callers MUST call
     * {@link #releasePort(PortReservation)} when the owning child exits, is stopped,
     * or fails to start.
     */
    private PortReservation findFreePort() {
        synchronized (portReservationLock) {
            for (int port = portRangeStart; port <= portRangeEnd; port++) {
                if (reservedPorts.containsKey(port)) {
                    continue;
                }
                if (isPortFree(port)) {
                    PortReservation reservation = new PortReservation(port, UUID.randomUUID());
                    reservedPorts.put(port, reservation);
                    return reservation;
                }
            }
            throw new IllegalStateException(
                "No free port in range " + portRangeStart + "–" + portRangeEnd);
        }
    }

    /**
     * Whether an FL server could bind {@code port}. The range sits inside the OS ephemeral range, so an unrelated
     * outgoing connection can hold a local port in it. A default {@code new ServerSocket(port)} sets SO_REUSEADDR and
     * binds beside such a connection, so it alone accepted ports the FL server then failed to bind (EADDRINUSE). A
     * bind of the IPv4 wildcard with SO_REUSEADDR off fails exactly as the server's would, and is checked as well.
     */
    private static boolean isPortFree(int port) {
        try (ServerSocket strict = new ServerSocket()) {
            strict.setReuseAddress(false);
            strict.bind(new java.net.InetSocketAddress("0.0.0.0", port));
        } catch (IOException inUse) {
            return false;
        }
        try (ServerSocket s = new ServerSocket(port)) {
            return true;
        } catch (IOException inUse) {
            return false;
        }
    }

    private boolean releasePort(PortReservation reservation) {
        return reservation != null && reservedPorts.remove(reservation.port(), reservation);
    }

    private long stopWaitSeconds() {
        return Math.max(1L, TimeUnit.MILLISECONDS.toSeconds(stdoutDrainMillis));
    }

    private static boolean isBlank(String s) {
        return s == null || s.trim().isEmpty();
    }
}
