package com.federated.fl_platform_api.dto;

import com.federated.fl_platform_api.model.RobustMethod;
import com.federated.fl_platform_api.validation.ValueOfEnum;
import jakarta.validation.constraints.DecimalMax;
import jakarta.validation.constraints.DecimalMin;
import jakarta.validation.constraints.Max;
import jakarta.validation.constraints.Min;
import jakarta.validation.constraints.Pattern;

/**
 * Body for POST /api/projects/{id}/start. All fields are optional — the
 * service supplies sensible defaults — but if provided they must satisfy
 * the bounds below. Validation rejects pathological inputs (e.g.
 * numRounds=Integer.MAX_VALUE) before they reach the FL spawn path,
 * where they could exhaust resources or get interpolated into a shell
 * command.
 */
public class StartProject {
    private com.federated.fl_platform_api.model.FedOptSettings fedOpt;
    public com.federated.fl_platform_api.model.FedOptSettings getFedOpt() { return fedOpt; }
    public void setFedOpt(com.federated.fl_platform_api.model.FedOptSettings settings) { fedOpt = settings; }


    /**
     * Gradient strategies mirror those registered in
     * {@code framework/src/fedlearn/server/strategy.py} + {@code decomfl_strategy.py} and spawn
     * the gradient FL server: {@code FedAvg}, {@code DeComFL}, {@code FedOpt} (server-side adaptive,
     * FedAdam by default) and {@code Robust} (Byzantine-robust aggregation; the rule is chosen by {@code robustMethod}, median by default). {@code FoT}
     * (Federation over Text) is a SEPARATE, additive text-federation mode that spawns the standalone
     * {@code fl_fot_server.py} instead. Keep this regex in sync when a strategy/mode is added on the
     * Python side.
     * <p>
     * NOTE: FedLoRA is NOT listed here — it is derived server-side for LLM_LORA runs (see
     * ProjectService.resolveStrategy), never user-submitted. {@code FedProx} IS now listed (FR-32):
     * the production client honors its proximal term ({@code mu*(w - w_global)} in ZOSLClient.train),
     * so it produces a real FedProx run rather than a mislabeled FedAvg.
     */
    @Pattern(
            regexp = "FedAvg|FedProx|FedOpt|ADFedAdam|FedLoRA|DeComFL|Robust|FoT|FedBuff|SCAFFOLD|FedNova|XgbBagging",
            message = "strategy must be one of: FedAvg, FedProx, FedOpt, ADFedAdam, FedLoRA, DeComFL, Robust, FoT, FedBuff, SCAFFOLD, FedNova, XgbBagging"
    )
    private String strategy;

    /**
     * P1: the training arm for this run. Omitted means {@code FULL}, so existing callers are
     * unchanged. Validated against the RECIPE's declared {@code supported_arms} downstream — this
     * pattern only bounds the vocabulary, because whether a given recipe supports FROZEN_HEAD is
     * the recipe catalog's business, not the DTO's.
     */
    @Pattern(
            regexp = "FULL|FROZEN_HEAD|OVA_LP",
            message = "trainingArm must be one of: FULL, FROZEN_HEAD, OVA_LP"
    )
    private String trainingArm;

    /**
     * V30: where this run's training data comes from, as a {@link com.federated.fl_platform_api.model.TrainingDataSource}
     * name. Omitted means {@code FIXTURE}, the recipe's committed data (unchanged behaviour). {@code LOCAL_SNAPSHOT}
     * trains each participant's own dataset imported on its device, and the server then serves no training data.
     */
    @Pattern(regexp = "FIXTURE|LOCAL_SNAPSHOT", message = "dataSource must be one of: FIXTURE, LOCAL_SNAPSHOT")
    private String dataSource;

    @Min(value = 1, message = "numRounds must be at least 1")
    @Max(value = 100, message = "numRounds must be at most 100")
    private Integer numRounds;

    @Min(value = 1, message = "minClients must be at least 1")
    @Max(value = 100, message = "minClients must be at most 100")
    private Integer minClients;

    @Min(value = 1, message = "clientsPerRound must be at least 1")
    @Max(value = 100, message = "clientsPerRound must be at most 100")
    private Integer clientsPerRound;

    /**
     * Robust strategy only: which Byzantine-robust rule to run, as a {@link RobustMethod} name. Omitted means
     * the server default (median). Refused on any other strategy rather than ignored; whether the rule can
     * run at this start's minClients is checked in the service, which knows the resolved values.
     */
    @ValueOfEnum(enumClass = RobustMethod.class)
    private String robustMethod;

    /**
     * Robust only: the operator's estimate of the malicious share. Sizes f for Krum, Multi-Krum and Bulyan
     * and feeds every rule's tolerance guard. The Python aggregator does not range-check it, so this is its
     * only bound.
     */
    @DecimalMin(value = "0.0", message = "byzantineFraction must be at least 0")
    @DecimalMax(value = "0.5", inclusive = false, message = "byzantineFraction must be below 0.5")
    private Double byzantineFraction;

    /** Robust TRIMMED_MEAN only: share trimmed from each end. Mirrors RobustAggregator's [0, 0.5) check. */
    @DecimalMin(value = "0.0", message = "trimRatio must be at least 0")
    @DecimalMax(value = "0.5", inclusive = false, message = "trimRatio must be below 0.5")
    private Double trimRatio;

    /**
     * Robust CENTERED_CLIP only: clipping radius, strictly positive. fl_server.py reads it with
     * {@code or 1.0}, so a 0 that got through would silently become 1.0 instead of failing.
     */
    @DecimalMin(value = "0.0", inclusive = false, message = "centeredClipTau must be greater than 0")
    private Double centeredClipTau;

    /**
     * DeComFL only: mask each client's gradient scalars with secure aggregation, so the server learns only their
     * sum. The service refuses it on any other strategy, where nothing would be masked, and when the FL server
     * does not require client auth.
     */
    private Boolean secureAggregation;

    /**
     * Secure aggregation only: how many clients' shares are needed to rebuild the sum. The floor of 2 mirrors
     * fl_server.py's own minimum; the ceiling of minClients is checked in the service, which knows the resolved
     * value. Omitted means 2.
     */
    @Min(value = 2, message = "secureAggThreshold must be at least 2")
    @Max(value = 100, message = "secureAggThreshold must be at most 100")
    private Integer secureAggThreshold;

    @Pattern(regexp = "rdp|gdp|RDP|GDP", message = "dpAccountant must be 'rdp' or 'gdp'")
    private String dpAccountant;

    @Pattern(
            regexp = "replace_one|add_remove|replace-one|add-remove",
            message = "dpAdjacency must be 'replace_one' or 'add_remove'"
    )
    private String dpAdjacency;

    @DecimalMin(value = "0.0", inclusive = false, message = "dpNoiseMultiplier must be greater than 0")
    private Double dpNoiseMultiplier;

    @DecimalMin(value = "0.0", inclusive = false, message = "dpSamplingRate must be greater than 0")
    @DecimalMax(value = "1.0", message = "dpSamplingRate must be at most 1.0")
    private Double dpSamplingRate;

    private Boolean dpAllowSampledOptIn;

    private Boolean strictDpLedger;

    /** FedProx only: proximal term coefficient mu >= 0. */
    @DecimalMin(value = "0.0", message = "proximalMu must be at least 0")
    private Double proximalMu;

    /** ADFedAdam only: server learning rate in (0, 10]. */
    @DecimalMin(value = "0.0", inclusive = false, message = "serverLearningRate must be greater than 0")
    @DecimalMax(value = "10.0", message = "serverLearningRate must be at most 10")
    private Double serverLearningRate;

    public String getStrategy() {
        return strategy;
    }

    public void setStrategy(String strategy) {
        this.strategy = strategy;
    }

    public Integer getNumRounds() {
        return numRounds;
    }

    public void setNumRounds(Integer numRounds) {
        this.numRounds = numRounds;
    }

    public Integer getMinClients() {
        return minClients;
    }

    public void setMinClients(Integer minClients) {
        this.minClients = minClients;
    }

    public Integer getClientsPerRound() {
        return clientsPerRound;
    }

    public void setClientsPerRound(Integer clientsPerRound) {
        this.clientsPerRound = clientsPerRound;
    }

    @Override
    public String toString() {
        return "StartProject{" +
                "strategy='" + strategy + '\'' +
                ", numRounds=" + numRounds +
                ", minClients=" + minClients +
                ", clientsPerRound=" + clientsPerRound +
                '}';
    }

    public String getTrainingArm() {
        return trainingArm;
    }

    public void setTrainingArm(String trainingArm) {
        this.trainingArm = trainingArm;
    }

    public String getDataSource() {
        return dataSource;
    }

    public void setDataSource(String dataSource) {
        this.dataSource = dataSource;
    }

    public String getRobustMethod() {
        return robustMethod;
    }

    public void setRobustMethod(String robustMethod) {
        this.robustMethod = robustMethod;
    }

    public Double getByzantineFraction() {
        return byzantineFraction;
    }

    public void setByzantineFraction(Double byzantineFraction) {
        this.byzantineFraction = byzantineFraction;
    }

    public Double getTrimRatio() {
        return trimRatio;
    }

    public void setTrimRatio(Double trimRatio) {
        this.trimRatio = trimRatio;
    }

    public Double getCenteredClipTau() {
        return centeredClipTau;
    }

    public void setCenteredClipTau(Double centeredClipTau) {
        this.centeredClipTau = centeredClipTau;
    }

    public Boolean getSecureAggregation() {
        return secureAggregation;
    }

    public void setSecureAggregation(Boolean secureAggregation) {
        this.secureAggregation = secureAggregation;
    }

    public Integer getSecureAggThreshold() {
        return secureAggThreshold;
    }

    public void setSecureAggThreshold(Integer secureAggThreshold) {
        this.secureAggThreshold = secureAggThreshold;
    }

    public String getDpAccountant() {
        return dpAccountant;
    }

    public void setDpAccountant(String dpAccountant) {
        this.dpAccountant = dpAccountant;
    }

    public String getDpAdjacency() {
        return dpAdjacency;
    }

    public void setDpAdjacency(String dpAdjacency) {
        this.dpAdjacency = dpAdjacency;
    }

    public Double getDpNoiseMultiplier() {
        return dpNoiseMultiplier;
    }

    public void setDpNoiseMultiplier(Double dpNoiseMultiplier) {
        this.dpNoiseMultiplier = dpNoiseMultiplier;
    }

    public Double getDpSamplingRate() {
        return dpSamplingRate;
    }

    public void setDpSamplingRate(Double dpSamplingRate) {
        this.dpSamplingRate = dpSamplingRate;
    }

    public Boolean getDpAllowSampledOptIn() {
        return dpAllowSampledOptIn;
    }

    public void setDpAllowSampledOptIn(Boolean dpAllowSampledOptIn) {
        this.dpAllowSampledOptIn = dpAllowSampledOptIn;
    }

    public Boolean getStrictDpLedger() {
        return strictDpLedger;
    }

    public void setStrictDpLedger(Boolean strictDpLedger) {
        this.strictDpLedger = strictDpLedger;
    }

    public Double getProximalMu() {
        return proximalMu;
    }

    public void setProximalMu(Double proximalMu) {
        this.proximalMu = proximalMu;
    }

    public Double getServerLearningRate() {
        return serverLearningRate;
    }

    public void setServerLearningRate(Double serverLearningRate) {
        this.serverLearningRate = serverLearningRate;
    }
}
