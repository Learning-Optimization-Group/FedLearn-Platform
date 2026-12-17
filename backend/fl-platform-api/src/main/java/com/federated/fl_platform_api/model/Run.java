package com.federated.fl_platform_api.model;

import jakarta.persistence.*;
import java.time.Instant;
import java.util.Optional;
import java.util.UUID;

@Entity
@Table(name = "runs")
public class Run {
    @Column(name = "fedopt_variant")
    private String fedoptVariant;
    @Column(name = "fedopt_server_learning_rate")
    private Double fedoptServerLearningRate;
    @Column(name = "fedopt_beta1")
    private Double fedoptBeta1;
    @Column(name = "fedopt_beta2")
    private Double fedoptBeta2;
    @Column(name = "fedopt_tau")
    private Double fedoptTau;

    public FedOptSettings getFedOpt() {
        return fedoptVariant == null ? null : new FedOptSettings(fedoptVariant, fedoptServerLearningRate, fedoptBeta1, fedoptBeta2, fedoptTau);
    }
    public void setFedOpt(FedOptSettings settings) {
        fedoptVariant = settings == null ? null : settings.variant();
        fedoptServerLearningRate = settings == null ? null : settings.serverLearningRate();
        fedoptBeta1 = settings == null ? null : settings.beta1();
        fedoptBeta2 = settings == null ? null : settings.beta2();
        fedoptTau = settings == null ? null : settings.tau();
    }


    @Id
    @GeneratedValue(strategy = GenerationType.AUTO)
    private UUID id;

    @Column(name = "project_id", nullable = false)
    private UUID projectId;

    @Column(nullable = false, length = 32)
    private String strategy;

    @Column(name = "num_rounds", nullable = false)
    private int numRounds;

    @Column(name = "min_clients", nullable = false)
    private int minClients;

    @Column(name = "clients_per_round", nullable = false)
    private int clientsPerRound;

    @Enumerated(EnumType.STRING)
    @Column(name = "partitioning_mode", nullable = false, length = 16)
    private PartitioningMode partitioningMode = PartitioningMode.SHARDED;

    @Enumerated(EnumType.STRING)
    @Column(nullable = false, length = 16)
    private RunStatus status;

    @Column(name = "server_host")
    private String serverHost;

    @Column(name = "server_port")
    private Integer serverPort;

    // BA-3: OS identity of the spawned FL-server child, recorded at spawn so a StartupReconciler can
    // reap orphans after a backend crash. process_started_at guards against PID reuse.
    @Column(name = "server_pid")
    private Long serverPid;

    @Column(name = "process_started_at")
    private Instant processStartedAt;

    // BA-3: SHA-256 hash of this run's per-run internal token, so a re-adopted server's token can be
    // rehydrated into the RunTokenRegistry after a restart (the plaintext lives only in the child).
    @Column(name = "internal_token_hash", length = 64)
    private String internalTokenHash;

    // V36: ID of the currently active or most recent execution attempt.
    @Column(name = "current_attempt_id")
    private UUID currentAttemptId;

    @Column(name = "attempt_count", nullable = false)
    private int attemptCount = 1;

    @Column(name = "grpc_ca_fingerprint", length = 128)
    private String grpcCaFingerprint;

    @Column
    private Long seed;

    @Column(name = "torch_version", length = 32)
    private String torchVersion;

    @Column(name = "recipe_key", nullable = false, length = 64)
    private String recipeKey;

    @Column(name = "created_by")
    private Long createdBy;

    @Column(name = "created_at", nullable = false)
    private Instant createdAt;

    @Column(name = "started_at")
    private Instant startedAt;

    @Column(name = "ended_at")
    private Instant endedAt;

    // V24: which Byzantine-robust rule a Robust run used, and the settings sent to the server. All null for any
    // other strategy, which a CHECK enforces. A Robust run started without settings records MEDIAN, the server
    // default, so the record names the rule that actually ran.
    @Enumerated(EnumType.STRING)
    @Column(name = "robust_method", length = 16)
    private RobustMethod robustMethod;

    @Column(name = "robust_byzantine_fraction")
    private Double robustByzantineFraction;

    @Column(name = "robust_trim_ratio")
    private Double robustTrimRatio;

    @Column(name = "centered_clip_tau")
    private Double centeredClipTau;

    // V25: whether the run masks client gradient scalars with secure aggregation (LightSecAgg), and how many
    // clients' shares rebuild the sum. The manifest carries the flag so a client that cannot mask, such as the
    // phone, refuses the run before training. CHECKs tie the two together and to DeComFL.
    @Column(name = "secure_aggregation", nullable = false)
    private boolean secureAggregation;

    @Column(name = "secure_agg_threshold")
    private Integer secureAggThreshold;

    // V27: the intent the run was started with (see RunIntent). All null on a run that predates the snapshot.
    @Column(name = "intent_version")
    private Short intentVersion;

    @Enumerated(EnumType.STRING)
    @Column(name = "intent_training_arm", length = 32)
    private TrainingArm intentTrainingArm;

    @Column(name = "intent_model_name")
    private String intentModelName;

    @Column(name = "intent_task_type", length = 64)
    private String intentTaskType;

    @Column(name = "intent_dp_enabled")
    private Boolean intentDpEnabled;

    @Column(name = "intent_dp_target_epsilon")
    private Double intentDpTargetEpsilon;

    @Column(name = "intent_dp_delta")
    private Double intentDpDelta;

    @Column(name = "intent_dp_clip_norm")
    private Double intentDpClipNorm;

    @Column(name = "intent_tls_required")
    private Boolean intentTlsRequired;

    @Column(name = "intent_client_auth_required")
    private Boolean intentClientAuthRequired;

    // V29: the round timeout the FL server was given; recorded from intent version 2.
    @Column(name = "intent_round_timeout_ms")
    private Long intentRoundTimeoutMs;

    // V30: where the run's training data comes from; recorded from intent version 3.
    @Enumerated(EnumType.STRING)
    @Column(name = "intent_data_source", length = 16)
    private TrainingDataSource intentDataSource;

    // V38: central-DP runtime options and strategy-specific hyperparameters.
    @Column(name = "dp_accountant", length = 16)
    private String dpAccountant;

    @Column(name = "dp_adjacency", length = 16)
    private String dpAdjacency;

    @Column(name = "dp_noise_multiplier")
    private Double dpNoiseMultiplier;

    @Column(name = "dp_sampling_rate")
    private Double dpSamplingRate;

    @Column(name = "dp_allow_sampled_opt_in", nullable = false)
    private boolean dpAllowSampledOptIn = false;

    @Column(name = "strict_dp_ledger", nullable = false)
    private boolean strictDpLedger = false;

    @Column(name = "proximal_mu")
    private Double proximalMu;

    @Column(name = "server_learning_rate")
    private Double serverLearningRate;

    public UUID getId() { return id; }
    public void setId(UUID id) { this.id = id; }
    public UUID getProjectId() { return projectId; }
    public void setProjectId(UUID projectId) { this.projectId = projectId; }
    public String getStrategy() { return strategy; }
    public void setStrategy(String strategy) { this.strategy = strategy; }
    public int getNumRounds() { return numRounds; }
    public void setNumRounds(int numRounds) { this.numRounds = numRounds; }
    public int getMinClients() { return minClients; }
    public void setMinClients(int minClients) { this.minClients = minClients; }
    public int getClientsPerRound() { return clientsPerRound; }
    public void setClientsPerRound(int clientsPerRound) { this.clientsPerRound = clientsPerRound; }
    public PartitioningMode getPartitioningMode() { return partitioningMode; }
    public void setPartitioningMode(PartitioningMode partitioningMode) { this.partitioningMode = partitioningMode; }
    public RunStatus getStatus() { return status; }
    public void setStatus(RunStatus status) { this.status = status; }
    public String getServerHost() { return serverHost; }
    public void setServerHost(String serverHost) { this.serverHost = serverHost; }
    public Integer getServerPort() { return serverPort; }
    public void setServerPort(Integer serverPort) { this.serverPort = serverPort; }

    public Long getServerPid() { return serverPid; }
    public void setServerPid(Long serverPid) { this.serverPid = serverPid; }

    public Instant getProcessStartedAt() { return processStartedAt; }
    public void setProcessStartedAt(Instant processStartedAt) { this.processStartedAt = processStartedAt; }

    public String getInternalTokenHash() { return internalTokenHash; }
    public void setInternalTokenHash(String internalTokenHash) { this.internalTokenHash = internalTokenHash; }
    public UUID getCurrentAttemptId() { return currentAttemptId; }
    public void setCurrentAttemptId(UUID currentAttemptId) { this.currentAttemptId = currentAttemptId; }
    public int getAttemptCount() { return attemptCount; }
    public void setAttemptCount(int attemptCount) { this.attemptCount = attemptCount; }
    public String getGrpcCaFingerprint() { return grpcCaFingerprint; }
    public void setGrpcCaFingerprint(String grpcCaFingerprint) { this.grpcCaFingerprint = grpcCaFingerprint; }
    public Long getSeed() { return seed; }
    public void setSeed(Long seed) { this.seed = seed; }
    public String getTorchVersion() { return torchVersion; }
    public void setTorchVersion(String torchVersion) { this.torchVersion = torchVersion; }
    public String getRecipeKey() { return recipeKey; }
    public void setRecipeKey(String recipeKey) { this.recipeKey = recipeKey; }
    public Long getCreatedBy() { return createdBy; }
    public void setCreatedBy(Long createdBy) { this.createdBy = createdBy; }
    public Instant getCreatedAt() { return createdAt; }
    public void setCreatedAt(Instant createdAt) { this.createdAt = createdAt; }
    public Instant getStartedAt() { return startedAt; }
    public void setStartedAt(Instant startedAt) { this.startedAt = startedAt; }
    public Instant getEndedAt() { return endedAt; }
    public void setEndedAt(Instant endedAt) { this.endedAt = endedAt; }
    public RobustMethod getRobustMethod() { return robustMethod; }
    public void setRobustMethod(RobustMethod robustMethod) { this.robustMethod = robustMethod; }
    public Double getRobustByzantineFraction() { return robustByzantineFraction; }
    public void setRobustByzantineFraction(Double robustByzantineFraction) { this.robustByzantineFraction = robustByzantineFraction; }
    public Double getRobustTrimRatio() { return robustTrimRatio; }
    public void setRobustTrimRatio(Double robustTrimRatio) { this.robustTrimRatio = robustTrimRatio; }
    public Double getCenteredClipTau() { return centeredClipTau; }
    public void setCenteredClipTau(Double centeredClipTau) { this.centeredClipTau = centeredClipTau; }
    public boolean isSecureAggregation() { return secureAggregation; }
    public void setSecureAggregation(boolean secureAggregation) { this.secureAggregation = secureAggregation; }
    public Integer getSecureAggThreshold() { return secureAggThreshold; }
    public void setSecureAggThreshold(Integer secureAggThreshold) { this.secureAggThreshold = secureAggThreshold; }

    public String getDpAccountant() { return dpAccountant; }
    public void setDpAccountant(String dpAccountant) { this.dpAccountant = dpAccountant; }
    public String getDpAdjacency() { return dpAdjacency; }
    public void setDpAdjacency(String dpAdjacency) { this.dpAdjacency = dpAdjacency; }
    public Double getDpNoiseMultiplier() { return dpNoiseMultiplier; }
    public void setDpNoiseMultiplier(Double dpNoiseMultiplier) { this.dpNoiseMultiplier = dpNoiseMultiplier; }
    public Double getDpSamplingRate() { return dpSamplingRate; }
    public void setDpSamplingRate(Double dpSamplingRate) { this.dpSamplingRate = dpSamplingRate; }
    public boolean isDpAllowSampledOptIn() { return dpAllowSampledOptIn; }
    public void setDpAllowSampledOptIn(boolean dpAllowSampledOptIn) { this.dpAllowSampledOptIn = dpAllowSampledOptIn; }
    public boolean isStrictDpLedger() { return strictDpLedger; }
    public void setStrictDpLedger(boolean strictDpLedger) { this.strictDpLedger = strictDpLedger; }
    public Double getProximalMu() { return proximalMu; }
    public void setProximalMu(Double proximalMu) { this.proximalMu = proximalMu; }
    public Double getServerLearningRate() { return serverLearningRate; }
    public void setServerLearningRate(Double serverLearningRate) { this.serverLearningRate = serverLearningRate; }

    /** The recorded start intent; empty for a run that predates the snapshot. */
    public Optional<RunIntent> getIntent() {
        if (intentVersion == null) {
            return Optional.empty();
        }
        return Optional.of(new RunIntent(intentTrainingArm, intentModelName, intentTaskType,
                Boolean.TRUE.equals(intentDpEnabled), intentDpTargetEpsilon, intentDpDelta, intentDpClipNorm,
                Boolean.TRUE.equals(intentTlsRequired), Boolean.TRUE.equals(intentClientAuthRequired),
                intentRoundTimeoutMs, intentDataSource));
    }

    public void setIntent(RunIntent intent) {
        intentVersion = (short) (intent.dataSource() != null ? RunIntent.VERSION
                : intent.roundTimeoutMs() != null ? RunIntent.VERSION_WITHOUT_DATA_SOURCE
                : RunIntent.VERSION_WITHOUT_ROUND_TIMEOUT);
        intentTrainingArm = intent.trainingArm();
        intentModelName = intent.modelName();
        intentTaskType = intent.taskType();
        intentDpEnabled = intent.dpEnabled();
        intentDpTargetEpsilon = intent.dpTargetEpsilon();
        intentDpDelta = intent.dpDelta();
        intentDpClipNorm = intent.dpClipNorm();
        intentTlsRequired = intent.tlsRequired();
        intentClientAuthRequired = intent.clientAuthRequired();
        intentRoundTimeoutMs = intent.roundTimeoutMs();
        intentDataSource = intent.dataSource();
    }
}
