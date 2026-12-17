package com.federated.fl_platform_api.service;

import com.federated.fl_platform_api.contract.ContractState;
import com.federated.fl_platform_api.contract.ContractView;
import com.federated.fl_platform_api.contract.ExecutionContractStore;
import com.google.protobuf.util.JsonFormat;
import com.federated.fl_platform_api.model.RobustAggregationSettings;
import com.federated.fl_platform_api.model.RobustMethod;

import com.federated.fl_platform_api.dto.EnrollmentDto;
import com.federated.fl_platform_api.dto.ModelBundleDto;
import com.federated.fl_platform_api.dto.RunManifestDto;
import com.federated.fl_platform_api.dto.RunStatusDto;
import com.federated.fl_platform_api.exception.ProjectStateException;
import com.federated.fl_platform_api.exception.ResourceNotFoundException;
import com.federated.fl_platform_api.model.*;
import com.federated.fl_platform_api.repository.ProjectMembershipRepository;
import com.federated.fl_platform_api.repository.ProjectRepository;
import com.federated.fl_platform_api.repository.RunEnrollmentRepository;
import com.federated.fl_platform_api.repository.RunRepository;
import com.federated.fl_platform_api.security.ConnectionTokenService;
import com.federated.fl_platform_api.security.FlClientCertificateAuthority;
import com.federated.fl_platform_api.security.FlServerCertificate;
import com.federated.fl_platform_api.security.OrgScope;
import com.fasterxml.jackson.databind.JsonNode;
import com.fasterxml.jackson.databind.ObjectMapper;
import org.springframework.beans.factory.annotation.Autowired;
import org.springframework.beans.factory.annotation.Value;
import org.springframework.core.io.PathResource;
import org.springframework.core.io.Resource;
import org.springframework.stereotype.Service;
import org.springframework.transaction.annotation.Transactional;
import org.springframework.core.env.Environment;
import org.slf4j.Logger;
import org.slf4j.LoggerFactory;
import jakarta.annotation.PostConstruct;
import jakarta.persistence.EntityManager;
import jakarta.persistence.LockModeType;
import jakarta.persistence.PersistenceContext;
import java.util.Arrays;

import java.io.IOException;
import java.nio.file.Files;
import java.nio.file.Path;
import java.security.SecureRandom;
import java.time.Instant;
import java.util.ArrayList;
import java.util.List;
import java.util.Optional;
import java.util.Set;
import java.util.UUID;

@Service
public class RunService {

    @Autowired private RunRepository runRepository;
    @Autowired private RunEnrollmentRepository enrollmentRepository;
    @Autowired(required = false) private com.federated.fl_platform_api.repository.RunExecutionAttemptRepository attemptRepository;
    @Autowired private ProjectRepository projectRepository;
    @Autowired private ProjectMembershipRepository membershipRepository;
    @Autowired private AuthorizationService authz;
    @Autowired private OrgScope orgScope;
    @Autowired private ConnectionTokenService tokenService;
    @Autowired private FlClientCertificateAuthority clientCa;
    @Autowired private FlServerCertificate serverCert;
    @Autowired private ObjectMapper objectMapper;
    @PersistenceContext private EntityManager entityManager;

    private static final Logger log = LoggerFactory.getLogger(RunService.class);

    @Value("${app.fl-server.grpc-host:localhost}")
    private String grpcHost;

    // BA-16: when auto-detecting (dev + default localhost), prefer a Tailscale/CGNAT 100.64.0.0/10 address
    // over a site-local LAN IP. Default true because our cross-network demo devices reach the server via the
    // tailnet; set FL_SERVER_PREFER_CGNAT=false to prefer the LAN IP, or FL_SERVER_GRPC_HOST to pin a host.
    @Value("${app.fl-server.prefer-cgnat:true}")
    private boolean preferCgnat;

    @Autowired private Environment environment;
    @Autowired private ExecutionContractStore contractStore;
    @Autowired private ModelRecipeService modelRecipeService;

    // V27: the effective client-auth setting recorded in each run's intent; the same property the FL-server spawn
    // enforces. TLS comes from serverCert, which reads app.fl.require-tls.
    @Value("${app.fl.require-client-auth:false}")
    private boolean clientAuthRequired;

    // V29: the round timeout recorded in each run's intent and given to its FL server (FEDLEARN_ROUND_TIMEOUT_S).
    @Value("${app.fl.round-timeout-seconds:${FEDLEARN_ROUND_TIMEOUT_S:120}}")
    private double roundTimeoutSeconds = 120;   // the FL server's own default, when not injected

    // OP-15 / BA-16: the host actually ADVERTISED to clients. In dev, a default 'localhost' is upgraded to
    // the detected client-reachable IP (Tailscale/CGNAT-preferred, then site-local LAN) so a remote client
    // (a phone on the tailnet) can reach the FL server; an explicit FL_SERVER_GRPC_HOST and every non-dev
    // profile are used verbatim. Resolved once at startup.
    private String effectiveGrpcHost;

    @PostConstruct
    void resolveGrpcHost() {
        boolean isDev = Arrays.asList(environment.getActiveProfiles()).contains("dev");
        effectiveGrpcHost = FlGrpcHostResolver.resolve(
                grpcHost, isDev, () -> LanAddressDetector.primaryReachableIPv4(preferCgnat));
        if (!effectiveGrpcHost.equals(grpcHost)) {
            log.info("OP-15/BA-16: dev profile — advertising FL gRPC host as {} (detected {} IP) instead of "
                    + "the default '{}' so remote clients (e.g. a phone on the tailnet) can connect; set "
                    + "FL_SERVER_GRPC_HOST to override or FL_SERVER_PREFER_CGNAT=false to prefer the LAN IP.",
                    effectiveGrpcHost, preferCgnat ? "Tailscale/CGNAT-preferred" : "LAN-preferred", grpcHost);
        }
    }

    // Root of the per-run on-device training bundles staged by scripts/stage_model_bundle.py.
    @Value("${app.model-bundle.dir:/var/models}")
    private String modelBundleDir;

    @Value("${feature.model-bundle-delivery.enabled:true}")
    private boolean bundleDeliveryEnabled;

    // The only filenames the bundle file endpoint will serve (blocks path traversal / arbitrary reads).
    private static final Set<String> ALLOWED_BUNDLE_FILES =
            Set.of("loss.pte", "infer.pte", "inputs.f32", "targets.i64", "trainable.pte");
    /** The staged fixture batch, which only a run on the fixture data hands out. */
    private static final Set<String> FIXTURE_DATA_FILES = Set.of("inputs.f32", "targets.i64");

    private static final SecureRandom RANDOM = new SecureRandom();

    // Reads the ProtoJSON the protobuf printer emits into a tree, so it nests in the manifest verbatim.
    private static final ObjectMapper PROTO_JSON = new ObjectMapper();

    public Run createForStart(Project project, String strategy, int numRounds,
                              int minClients, int clientsPerRound) {
        return createForStart(project, strategy, numRounds, minClients, clientsPerRound, null);
    }

    public Run createForStart(Project project, String strategy, int numRounds,
                              int minClients, int clientsPerRound, RobustAggregationSettings robust) {
        return createForStart(project, strategy, numRounds, minClients, clientsPerRound, robust, null);
    }

    /**
     * As above, plus secure aggregation: a non-null {@code secureAggThreshold} records a secure run at that
     * threshold, and null records secure aggregation off.
     */
    public Run createForStart(Project project, String strategy, int numRounds, int minClients,
                              int clientsPerRound, RobustAggregationSettings robust, Integer secureAggThreshold) {
        return createForStart(project, strategy, numRounds, minClients, clientsPerRound, robust, secureAggThreshold,
                TrainingDataSource.FIXTURE);
    }

    /** As above, plus where the run's training data comes from, recorded in its intent (V30). */
    public Run createForStart(Project project, String strategy, int numRounds, int minClients,
                              int clientsPerRound, RobustAggregationSettings robust, Integer secureAggThreshold,
                              TrainingDataSource dataSource) {
        return createForStart(project, strategy, numRounds, minClients, clientsPerRound, robust,
                secureAggThreshold, dataSource, "FedOpt".equals(strategy) ? FedOptSettings.defaults() : null);
    }

    public Run createForStart(Project project, String strategy, int numRounds, int minClients,
                              int clientsPerRound, RobustAggregationSettings robust, Integer secureAggThreshold,
                              TrainingDataSource dataSource, FedOptSettings fedOpt) {
        return createForStart(project, strategy, numRounds, minClients, clientsPerRound, robust,
                secureAggThreshold, dataSource, fedOpt, null);
    }

    public Run createForStart(Project project, String strategy, int numRounds, int minClients,
                              int clientsPerRound, RobustAggregationSettings robust, Integer secureAggThreshold,
                              TrainingDataSource dataSource, FedOptSettings fedOpt, Double adFedAdamTau) {
        return createForStart(project, strategy, numRounds, minClients, clientsPerRound, robust,
                secureAggThreshold, dataSource, fedOpt, adFedAdamTau, null);
    }

    public Run createForStart(Project project, String strategy, int numRounds, int minClients,
                              int clientsPerRound, RobustAggregationSettings robust, Integer secureAggThreshold,
                              TrainingDataSource dataSource, FedOptSettings fedOpt, Double adFedAdamTau,
                              com.federated.fl_platform_api.orchestration.FlServerManager.RunLaunchOptions launchOptions) {
        if (fedOpt != null && !"FedOpt".equals(strategy)) {
            throw new IllegalArgumentException("FedOpt settings apply only to FedOpt");
        }
        if (adFedAdamTau != null && !"ADFedAdam".equals(strategy)) {
            throw new IllegalArgumentException("adFedAdamTau applies only to ADFedAdam");
        }
        Run run = new Run();
        run.setFedOpt("FedOpt".equals(strategy) ? (fedOpt == null ? FedOptSettings.defaults() : fedOpt) : null);
        run.setProjectId(project.getId());
        run.setStrategy(strategy);
        run.setNumRounds(numRounds);
        run.setMinClients(minClients);
        run.setClientsPerRound(clientsPerRound);
        run.setPartitioningMode("XGBOOST".equals(project.getModelType()) ? PartitioningMode.LOCAL : PartitioningMode.SHARDED);
        run.setStatus(RunStatus.STARTING);
        run.setSeed(RANDOM.nextLong());
        run.setRecipeKey(project.getModelType());
        run.setCreatedBy(project.getUser() != null ? project.getUser().getId() : null);
        run.setCreatedAt(Instant.now());
        applyRobustSettings(run, strategy, robust);
        if ("ADFedAdam".equals(strategy) && adFedAdamTau != null) {
            run.setCenteredClipTau(adFedAdamTau);
        }
        if (launchOptions != null) {
            run.setDpAccountant(launchOptions.dpAccountant());
            run.setDpAdjacency(launchOptions.dpAdjacency());
            run.setDpNoiseMultiplier(launchOptions.dpNoiseMultiplier());
            run.setDpSamplingRate(launchOptions.dpSamplingRate());
            run.setDpAllowSampledOptIn(launchOptions.dpAllowSampledOptIn());
            run.setStrictDpLedger(launchOptions.strictDpLedger());
            run.setProximalMu(launchOptions.proximalMu());
            run.setServerLearningRate(launchOptions.serverLearningRate());
        }
        run.setSecureAggregation(secureAggThreshold != null);
        run.setSecureAggThreshold(secureAggThreshold);
        run.setIntent(RunIntent.capture(project, serverCert.tlsRequired(), clientAuthRequired,
                RunIntent.roundTimeoutMs(roundTimeoutSeconds), dataSource));
        UUID attemptId = UUID.randomUUID();
        run.setCurrentAttemptId(attemptId);
        run.setAttemptCount(1);
        Run savedRun = runRepository.save(run);
        if (attemptRepository != null) {
            com.federated.fl_platform_api.model.RunExecutionAttempt attempt =
                    new com.federated.fl_platform_api.model.RunExecutionAttempt(
                            attemptId, savedRun.getId(), 1, RunStatus.STARTING);
            attemptRepository.save(attempt);
        }
        return savedRun;
    }

    /**
     * V24: record which Byzantine-robust rule the run uses. Given settings are stored as sent. A Robust run
     * with none used the server's default rule, so MEDIAN is recorded rather than leaving the rule blank.
     */
    private static void applyRobustSettings(Run run, String strategy, RobustAggregationSettings robust) {
        if (robust != null) {
            run.setRobustMethod(robust.method());
            run.setRobustByzantineFraction(robust.byzantineFraction());
            run.setRobustTrimRatio(robust.trimRatio());
            run.setCenteredClipTau(robust.centeredClipTau());
        } else if ("Robust".equals(strategy)) {
            run.setRobustMethod(RobustMethod.MEDIAN);
        }
    }

    @Transactional
    public void markRunning(UUID runId, UUID attemptId, Integer port) {
        Run run = runRepository.lockById(runId)
                .orElseThrow(() -> ResourceNotFoundException.run(runId));
        // A locking query does not refresh a Run already cached by an outer transaction.
        entityManager.refresh(run, LockModeType.PESSIMISTIC_WRITE);
        if (isTerminal(run.getStatus())) {
            // A fast run can reach a terminal state (its /finished callback wrote COMPLETED) before the
            // start thread's markRunning executes — do not revert a finished run to RUNNING.
            return;
        }
        if (attemptId != null && run.getCurrentAttemptId() != null
                && !attemptId.equals(run.getCurrentAttemptId())) {
            log.warn("Ignored markRunning for stale attempt {} on run {} (current is {})",
                    attemptId, runId, run.getCurrentAttemptId());
            return;
        }
        run.setServerHost(advertisedHost());
        run.setServerPort(port);
        // Server trust: the certificate this run's FL server serves, so status and enrollment can name it.
        if (serverCert.tlsRequired()) {
            serverCert.fingerprint().ifPresent(run::setGrpcCaFingerprint);
        }
        run.setStatus(RunStatus.RUNNING);
        run.setStartedAt(Instant.now());
        runRepository.save(run);

        UUID activeAttemptId = attemptId != null ? attemptId : run.getCurrentAttemptId();
        if (activeAttemptId != null && attemptRepository != null) {
            attemptRepository.findById(activeAttemptId).ifPresent(att -> {
                att.setStatus(RunStatus.RUNNING);
                att.setStartedAt(Instant.now());
                att.setServerPort(port);
                attemptRepository.save(att);
            });
        }
    }

    @Transactional
    public void markRunning(UUID runId, Integer port) {
        markRunning(runId, null, port);
    }

    @Transactional
    public void markFailed(UUID runId) {
        endRun(runId, null, RunStatus.FAILED, null);
    }

    @Transactional
    public void markFailed(UUID runId, UUID attemptId, String reason) {
        endRun(runId, attemptId, RunStatus.FAILED, reason);
    }

    @Transactional
    public void markStopped(UUID runId) {
        endRun(runId, null, RunStatus.STOPPED, null);
    }

    @Transactional
    public void markStopped(UUID runId, UUID attemptId) {
        endRun(runId, attemptId, RunStatus.STOPPED, null);
    }

    @Transactional
    public void markCompleted(UUID runId) {
        endRun(runId, null, RunStatus.COMPLETED, null);
    }

    @Transactional
    public void markCompleted(UUID runId, UUID attemptId) {
        endRun(runId, attemptId, RunStatus.COMPLETED, null);
    }

    private void endRun(UUID runId, UUID attemptId, RunStatus status, String reason) {
        if (runId == null) return;
        Run run = runRepository.lockById(runId).orElse(null);
        if (run == null) return;
        entityManager.refresh(run, LockModeType.PESSIMISTIC_WRITE);
        if (isTerminal(run.getStatus())) {
            // Terminal status is write-once: a completed run must not be flipped to FAILED by the
            // start-probe catch or the reconciler sweep (the FAILED-clobbers-COMPLETED race the
            // StartupReconciler comment flags). The first terminal write wins.
            return;
        }
        if (attemptId != null && run.getCurrentAttemptId() != null
                && !attemptId.equals(run.getCurrentAttemptId())) {
            log.warn("Ignored endRun({}) for stale attempt {} on run {} (current is {})",
                    status, attemptId, runId, run.getCurrentAttemptId());
            return;
        }
        run.setStatus(status);
        run.setServerPort(null);
        run.setServerPid(null);
        run.setProcessStartedAt(null);
        run.setInternalTokenHash(null);
        run.setEndedAt(Instant.now());
        runRepository.save(run);

        UUID activeAttemptId = attemptId != null ? attemptId : run.getCurrentAttemptId();
        if (activeAttemptId != null && attemptRepository != null) {
            attemptRepository.findById(activeAttemptId).ifPresent(att -> {
                att.setStatus(status);
                att.setEndedAt(Instant.now());
                att.setFailureReason(reason);
                attemptRepository.save(att);
            });
        }
    }

    /** COMPLETED / FAILED / STOPPED are terminal — the first terminal write wins and no later eager
     *  writer (a racing markRunning from the start thread, a late markFailed from the start-probe catch
     *  or the reconciler sweep) may revert it. */
    private static boolean isTerminal(RunStatus status) {
        return status == RunStatus.COMPLETED
                || status == RunStatus.FAILED
                || status == RunStatus.STOPPED;
    }

    @Transactional(readOnly = true)
    public RunStatusDto getStatus(UUID runId) {
        Run run = requireParticipantRun(runId);
        RunStatusDto dto = new RunStatusDto();
        dto.setRunId(runId);
        dto.setStatus(run.getStatus().name());
        if (run.getStatus() == RunStatus.RUNNING && run.getServerPort() != null) {
            dto.setGrpcEndpoint(endpoint(run));
            dto.setCaFingerprint(run.getGrpcCaFingerprint());
        }
        return dto;
    }

    @Transactional(readOnly = true)
    public RunManifestDto getManifest(UUID runId) {
        Run run = requireParticipantRun(runId);
        return toManifest(run);
    }

    /** The run's manifest: the legacy fields and, beside them, its execution contract state (Stage 2F). */
    RunManifestDto toManifest(Run run) {
        RunManifestDto m = legacyManifest(run);
        ContractView contract = contractStore.read(run);
        m.setContractState(contract.state().name());
        if (contract.state() == ContractState.READY) {
            m.setContractId(contract.contractId());
            try {
                m.setExecutionContract(PROTO_JSON.readTree(JsonFormat.printer().print(contract.contract())));
            } catch (IOException e) {
                throw new IllegalStateException("could not render the execution contract of run " + run.getId(), e);
            }
        } else if (contract.state() == ContractState.UNAVAILABLE) {
            m.setContractUnavailableReason(contract.unavailableReason().name());
        }
        return m;
    }

    /** The manifest fields old clients read, which a published execution contract must agree with. */
    public RunManifestDto legacyManifest(Run run) {
        RunManifestDto m = new RunManifestDto();
        m.setRunId(run.getId());
        m.setProjectId(run.getProjectId());
        m.setRecipeKey(run.getRecipeKey());
        m.setStrategy(run.getStrategy());
        m.setFedOpt(run.getFedOpt());
        m.setNumRounds(run.getNumRounds());
        m.setClientsPerRound(run.getClientsPerRound());
        m.setPartitioningMode(run.getPartitioningMode().name());
        m.setSeed(run.getSeed());
        m.setTorchVersion(run.getTorchVersion());
        m.setRobustMethod(run.getRobustMethod() == null ? null : run.getRobustMethod().name());
        m.setRobustByzantineFraction(run.getRobustByzantineFraction());
        m.setRobustTrimRatio(run.getRobustTrimRatio());
        m.setCenteredClipTau(run.getCenteredClipTau());
        m.setSecureAggregation(run.isSecureAggregation());
        m.setSecureAggThreshold(run.getSecureAggThreshold());
        m.setFirstOrderSupported(hasStagedTrainableBundle(run.getId()));
        return m;
    }

    /** True iff a trainable .pte was actually staged for this run (the served bundle manifest carries a
     *  non-blank {@code modelManifest.trainablePtePath}). Tying the mobile first-order capability flag to
     *  the artifact's real presence — not the recipe alone — means a run whose trainable export failed or
     *  hasn't staged yet reports false, so the phone fail-closes to DeComFL rather than fetching a 404. */
    private boolean hasStagedTrainableBundle(UUID runId) {
        if (!bundleDeliveryEnabled) {
            return false;
        }
        Path manifestPath = Path.of(modelBundleDir, runId.toString(), "manifest.json");
        if (!Files.isRegularFile(manifestPath)) {
            return false;
        }
        try {
            JsonNode m = objectMapper.readTree(Files.readString(manifestPath));
            return !m.path("modelManifest").path("trainablePtePath").asText("").isBlank();
        } catch (IOException e) {
            return false;
        }
    }

    String endpoint(Run run) {
        String host = run.getServerHost() != null ? run.getServerHost() : advertisedHost();
        return host + ":" + run.getServerPort();
    }

    /** The advertised gRPC host: the OP-15-resolved effective host once startup has run, else the raw
     *  configured host (so Mockito unit tests without @PostConstruct keep their configured value). */
    private String advertisedHost() {
        return effectiveGrpcHost != null ? effectiveGrpcHost : grpcHost;
    }

    @Transactional
    public EnrollmentDto enroll(UUID runId) {
        return enroll(runId, null);
    }

    /**
     * Enroll the caller in the run, recording the device's capability report when it sends one (Stage 3 D1). A
     * re-enrollment without a report keeps the one sent before; the report never affects what the device may train.
     */
    @Transactional
    public EnrollmentDto enroll(UUID runId, com.federated.fl_platform_api.dto.CapabilityReport report) {
        Run run = runRepository.findById(runId)
                .orElseThrow(() -> ResourceNotFoundException.run(runId));
        Project project = projectRepository.findById(run.getProjectId())
                .orElseThrow(() -> ResourceNotFoundException.run(runId));
        if (!authz.isInOrgScope(project.getOrgId())) {
            throw ResourceNotFoundException.run(runId);
        }
        User self = authz.currentUser();
        requireOwnerOrClient(project, self);

        run = runRepository.lockById(runId)
                .orElseThrow(() -> ResourceNotFoundException.run(runId));

        if (run.getStatus() != RunStatus.RUNNING || run.getServerPort() == null) {
            throw new ProjectStateException(
                    "Run is not currently running (status=" + run.getStatus() + ")");
        }

        RunEnrollment enrollment = enrollmentRepository
                .findByIdRunIdAndIdUserId(runId, self.getId())
                .orElse(null);
        if (enrollment == null) {
            int next = enrollmentRepository.maxPartitionIdForRun(runId) + 1;
            if (run.getPartitioningMode() == PartitioningMode.SHARDED
                    && next >= run.getClientsPerRound()) {
                throw new ProjectStateException(
                        "Run is full (K=" + run.getClientsPerRound() + ")");
            }
            ClientKind kind = run.getPartitioningMode() == PartitioningMode.LOCAL
                    ? ClientKind.LOCAL : ClientKind.SHARD;
            enrollment = new RunEnrollment(
                    new RunEnrollmentId(runId, self.getId()), next, kind, Instant.now());
        }
        enrollment.setTokenIssuedAt(Instant.now());
        if (report != null) {
            try {
                enrollment.setCapabilityReport(objectMapper.writeValueAsString(report), Instant.now());
            } catch (com.fasterxml.jackson.core.JsonProcessingException e) {
                throw new IllegalArgumentException("the capability report could not be recorded", e);
            }
        }
        enrollment = enrollmentRepository.save(enrollment);

        String grpcEndpoint = endpoint(run);
        // SE-14: size the token to the whole run (numRounds), not a fixed TTL — otherwise a long run
        // outlives its token and the client is rejected mid-training once require-client-auth is on.
        ConnectionTokenService.Minted minted = tokenService.mint(new ConnectionTokenService.Claims(
                self.getId(), runId, project.getId(), enrollment.getPartitionId(),
                grpcEndpoint, run.getGrpcCaFingerprint(), enrollment.getClientKind().name()),
                tokenService.ttlForRun(run.getNumRounds()));

        EnrollmentDto dto = new EnrollmentDto();
        dto.setRunId(runId);
        dto.setProjectId(project.getId());
        dto.setGrpcEndpoint(grpcEndpoint);
        dto.setPartitionId(enrollment.getPartitionId());
        dto.setClientKind(enrollment.getClientKind().name());
        dto.setCaFingerprint(run.getGrpcCaFingerprint());
        dto.setConnectionToken(minted.token());
        // Server trust: the FL server's certificate, so a client can verify a self-signed server without anyone
        // copying the file to it (deploy/TLS.md). Nothing on a plaintext deployment.
        dto.setGrpcTls(serverCert.tlsRequired());
        if (serverCert.tlsRequired()) {
            serverCert.pem().ifPresent(dto::setGrpcServerCertPem);
        }
        // SE-12: when client-cert issuance is enabled, mint a short-lived per-client mTLS cert bound to THIS
        // identity (CN=userId) + run. Off by default, so enrollment is unchanged until the operator turns it on
        // and points the FL server's FEDLEARN_GRPC_ROOT_CERT at the issuing CA.
        if (clientCa.isEnabled()) {
            FlClientCertificateAuthority.IssuedClientCert issued =
                    clientCa.issueClientCert(String.valueOf(self.getId()), runId);
            dto.setClientCertPem(issued.clientCertPem());
            dto.setClientKeyPem(issued.clientKeyPem());
            dto.setClientCaFingerprint(issued.caFingerprint());
        }
        dto.setExpiresAt(minted.expiresAt());
        dto.setManifest(toManifest(run));
        return dto;
    }

    /** Serve the staged on-device training bundle metadata for a run (P2). Same org-scope +
     *  owner-or-CLIENT gate as status/enroll; file URLs point at {@code /api/runs/{id}/files/...}. */
    @Transactional(readOnly = true)
    public ModelBundleDto getModelBundle(UUID runId) {
        if (!bundleDeliveryEnabled) {
            throw new ProjectStateException("Model bundle delivery is disabled");
        }
        Run run = requireParticipantRun(runId);
        Path manifestPath = Path.of(modelBundleDir, runId.toString(), "manifest.json");
        if (!Files.isRegularFile(manifestPath)) {
            throw new ResourceNotFoundException("No model bundle staged for run " + runId);
        }
        JsonNode m;
        try {
            m = objectMapper.readTree(Files.readString(manifestPath));
        } catch (IOException e) {
            throw new ProjectStateException("Failed to read model bundle for run " + runId);
        }
        JsonNode mm = m.path("modelManifest");
        List<ModelBundleDto.ParamSpec> layout = new ArrayList<>();
        for (JsonNode p : mm.path("paramLayout")) {
            List<Integer> shape = new ArrayList<>();
            p.path("shape").forEach(s -> shape.add(s.asInt()));
            layout.add(new ModelBundleDto.ParamSpec(p.path("name").asText(), shape));
        }
        String base = "/api/runs/" + runId + "/files/";
        // A run on participants' own data has no fixture batch to hand out: each device trains its snapshot.
        boolean fixture = !trainsOnOwnData(run);
        JsonNode ds = m.path("dataset");
        List<Integer> inputShape = new ArrayList<>();
        if (fixture) {
            ds.path("inputShape").forEach(s -> inputShape.add(s.asInt()));
        }
        // First-order trainable graph — present only when the staged bundle carries a trainablePtePath.
        // Absent => null url/sha + empty names, which the mobile client reads as "DeComFL-only".
        String trainablePte = mm.path("trainablePtePath").asText("");
        String trainablePteUrl = trainablePte.isBlank() ? null : base + "trainable.pte";
        String trainableSha256 = trainablePte.isBlank() ? null : mm.path("trainableSha256").asText();
        List<String> trainableParamNames = new ArrayList<>();
        mm.path("trainableParamNames").forEach(n -> trainableParamNames.add(n.asText()));
        return new ModelBundleDto(
                runId, layout, mm.path("totalParamCount").asLong(),
                base + "loss.pte", m.path("lossPte").path("sha256").asText(),
                base + "infer.pte", mm.path("inferSha256").asText(),
                fixture ? base + ds.path("inputsFile").asText("inputs.f32") : null,
                fixture ? ds.path("inputsSha256").asText() : null, inputShape,
                fixture ? base + ds.path("targetsFile").asText("targets.i64") : null,
                fixture ? ds.path("targetsSha256").asText() : null,
                trainablePteUrl, trainableSha256, trainableParamNames, recipeClassNames(run), trainableProbe(mm.path("trainableProbe")));
    }

    /** True when the run's intent trains on each participant's own dataset snapshot rather than the fixture batch. */
    private static boolean trainsOnOwnData(Run run) {
        return run.getIntent().map(RunIntent::dataSource).orElse(null) == TrainingDataSource.LOCAL_SNAPSHOT;
    }

    /** The staged trainable program's qualification probe, or null when the bundle carries none. */
    private static ModelBundleDto.TrainableProbe trainableProbe(JsonNode p) {
        if (p == null || !p.isObject()) {
            return null;
        }
        java.util.List<Integer> inputShape = null;
        if (p.path("inputShape").isArray()) {
            inputShape = new java.util.ArrayList<>();
            for (JsonNode d : p.path("inputShape")) {
                inputShape.add(d.asInt());
            }
        }
        return new ModelBundleDto.TrainableProbe(p.path("rows").asInt(), p.path("width").asInt(),
                p.path("classes").asInt(), p.path("learningRate").asDouble(), p.path("lossStep1").asDouble(),
                p.path("lossStep2").asDouble(), p.path("lossTolerance").asDouble(), p.path("maxProbeMs").asLong(),
                inputShape);
    }

    /** The class names of the run's recipe, in label-index order; empty when the catalog does not know it. */
    private List<String> recipeClassNames(Run run) {
        return projectRepository.findById(run.getProjectId())
                .flatMap(p -> Optional.ofNullable(p.getModelType()))
                .flatMap(modelRecipeService::findByKey)
                .map(r -> r.classes() == null ? List.<String>of() : List.copyOf(r.classes()))
                .orElse(List.of());
    }

    /** Stream one whitelisted bundle binary. Same auth gate; the whitelist + a startsWith check block
     *  path traversal (404 on anything not in {@link #ALLOWED_BUNDLE_FILES} or not present). */
    @Transactional(readOnly = true)
    public Resource getModelFile(UUID runId, String filename) {
        if (!bundleDeliveryEnabled) {
            throw new ProjectStateException("Model bundle delivery is disabled");
        }
        Run run = requireParticipantRun(runId);
        if (!ALLOWED_BUNDLE_FILES.contains(filename)) {
            throw new ResourceNotFoundException("Unknown bundle file: " + filename);
        }
        if (FIXTURE_DATA_FILES.contains(filename) && trainsOnOwnData(run)) {
            throw new ResourceNotFoundException("Run " + runId + " trains on participants' own data, not " + filename);
        }
        Path base;
        Path file;
        try {
            base = Path.of(modelBundleDir, runId.toString()).toRealPath();
            file = base.resolve(filename).toRealPath();
        } catch (IOException e) {
            throw new ResourceNotFoundException("Bundle file not found: " + filename);
        }
        if (!file.startsWith(base) || !Files.isRegularFile(file)) {
            throw new ResourceNotFoundException("Bundle file not found: " + filename);
        }
        return new PathResource(file);
    }

    /** A file a run's execution contract lists, located in the run's staged bundle. */
    public record ContractArtifact(Path file, String sha256, long byteSize) {}

    private static final java.util.regex.Pattern SHA256_HEX = java.util.regex.Pattern.compile("[0-9a-f]{64}");

    /**
     * The staged file the run's READY execution contract lists under {@code sha256} (Stage 3 slice A2). Only files
     * the contract lists are served, and each only by its hash: a phone downloads exactly what the contract binds.
     * The path comes from the contract, must stay inside the run's bundle directory, and the staged file's size must
     * equal the declared size.
     */
    public ContractArtifact getContractArtifact(UUID runId, String sha256) {
        if (!bundleDeliveryEnabled) {
            throw new ProjectStateException("Model bundle delivery is disabled");
        }
        if (sha256 == null || !SHA256_HEX.matcher(sha256).matches()) {
            throw new ResourceNotFoundException("Unknown artifact: not a sha256");
        }
        Run run = requireParticipantRun(runId);
        com.federated.fl_platform_api.contract.ContractView view = contractStore.read(run);
        if (view.state() != com.federated.fl_platform_api.contract.ContractState.READY || view.contract() == null) {
            throw new ResourceNotFoundException("Run " + runId + " has no published execution contract");
        }
        com.fedlearn.contract.v1.ArtifactRef ref = view.contract().getModelTraining().getArtifactsList().stream()
                .flatMap(v -> v.getFilesList().stream())
                .filter(f -> f.getSha256().equals(sha256))
                .findFirst()
                .orElseThrow(() -> new ResourceNotFoundException("The run's contract lists no artifact " + sha256));
        Path base;
        Path file;
        try {
            base = Path.of(modelBundleDir, runId.toString()).toRealPath();
            file = base.resolve(ref.getRelativePath()).toRealPath();
        } catch (IOException e) {
            throw new ResourceNotFoundException("Artifact " + sha256 + " is not staged for run " + runId);
        }
        if (!file.startsWith(base) || !Files.isRegularFile(file)) {
            throw new ResourceNotFoundException("Artifact " + sha256 + " is not staged for run " + runId);
        }
        long size;
        try {
            size = Files.size(file);
        } catch (IOException e) {
            throw new ProjectStateException("Cannot read staged artifact " + sha256);
        }
        if (size != ref.getByteSize()) {
            throw new ProjectStateException("Staged artifact " + sha256 + " is " + size
                    + " bytes; the contract declares " + ref.getByteSize());
        }
        return new ContractArtifact(file, sha256, size);
    }

    /** Loads a run and enforces org-scope + participation (masked to 404 for cross-tenant calls). */
    Run requireParticipantRun(UUID runId) {
        Run run = runRepository.findById(runId)
                .orElseThrow(() -> ResourceNotFoundException.run(runId));
        Project project = projectRepository.findById(run.getProjectId())
                .orElseThrow(() -> ResourceNotFoundException.run(runId));
        if (!authz.isInOrgScope(project.getOrgId())) {
            throw ResourceNotFoundException.run(runId);
        }
        requireOwnerOrClient(project, authz.currentUser());
        return run;
    }

    void requireOwnerOrClient(Project project, User self) {
        if (authz.isPlatformAdmin() || authz.isOwner(project)) {
            return;
        }
        Optional<ProjectMembership> m = membershipRepository
                .findByIdProjectIdAndIdUserId(project.getId(), self.getId());
        if (m.isPresent() && m.get().getRole() == MembershipRole.CLIENT) {
            return;
        }
        throw ResourceNotFoundException.project(project.getId());
    }
}
