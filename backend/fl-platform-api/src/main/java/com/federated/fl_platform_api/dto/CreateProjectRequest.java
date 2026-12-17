package com.federated.fl_platform_api.dto;


import jakarta.validation.constraints.Max;
import jakarta.validation.constraints.Min;
import jakarta.validation.constraints.NotEmpty;
import jakarta.validation.constraints.NotNull;
import jakarta.validation.constraints.Pattern;
import jakarta.validation.constraints.Size;

public class CreateProjectRequest {

    @NotEmpty(message = "Project name cannot be empty")
    @Size(max = 128, message = "Project name cannot exceed 128 characters")
    private String name;

    @NotEmpty(message = "Model type cannot be empty")
    @Size(max = 64, message = "modelType cannot exceed 64 characters")
    @Pattern(regexp = "^[A-Za-z0-9][A-Za-z0-9_-]*$",
            message = "modelType must match [A-Za-z0-9][A-Za-z0-9_-]*")
    private String modelType;

    @Size(max = 128, message = "modelName cannot exceed 128 characters")
    @Pattern(regexp = "^[A-Za-z0-9][A-Za-z0-9._/-]*$",
            message = "modelName must match [A-Za-z0-9][A-Za-z0-9._/-]*")
    private String modelName;

    @Size(max = 64, message = "optimizer cannot exceed 64 characters")
    @Pattern(regexp = "^[A-Za-z][A-Za-z0-9_-]*$",
            message = "optimizer must match [A-Za-z][A-Za-z0-9_-]*")
    private String optimizer;

    @jakarta.validation.constraints.Pattern(regexp = "SEQ_CLASSIFICATION|CAUSAL_LM",
            message = "taskType must be SEQ_CLASSIFICATION or CAUSAL_LM")
    private String taskType;

    public String getTaskType() { return taskType; }
    public void setTaskType(String taskType) { this.taskType = taskType; }

    /**
     * Frozen-head vs full fine-tune. Null means FULL, so a client that predates P1 — or one that
     * simply does not care — keeps exactly its previous behaviour via the entity default.
     *
     * <p>Set at CREATION rather than at start: the arm decides which parameters are federated, so
     * changing it between runs of one project would make those runs' results incomparable while
     * they still share a project identity. That is the product-level form of the cell-overwrite
     * hazard P1-3 closed for benchmark cells.
     */
    @jakarta.validation.constraints.Pattern(
            regexp = "FULL|FROZEN_HEAD|OVA_LP",
            message = "trainingArm must be one of: FULL, FROZEN_HEAD, OVA_LP"
    )
    private String trainingArm;

    public String getTrainingArm() { return trainingArm; }

    public void setTrainingArm(String trainingArm) { this.trainingArm = trainingArm; }

    @NotNull(message = "pretrainEpochs must be provided")
    @Min(value = 0, message = "pretrainEpochs cannot be negative")
    @Max(value = 100, message = "pretrainEpochs cannot exceed 100")
    private Integer pretrainEpochs;


    public String getName() {
        return name;
    }

    public void setName(String name) {
        this.name = name;
    }

    public String getModelType() {
        return modelType;
    }

    public String getModelName() {
        return modelName;
    }

    public String getOptimizer() {
        return optimizer;
    }

    public void setModelType(String modelType) {
        this.modelType = modelType;
    }

    public Integer getPretrainEpochs() {
        return pretrainEpochs;
    }

    public void setPretrainEpochs(Integer pretrainEpochs) {
        this.pretrainEpochs = pretrainEpochs;
    }

    public void setModelName(String modelName) {
        this.modelName = modelName;
    }

    public void setOptimizer(String optimizer) { this.optimizer = optimizer; }

    private DeviceRequirements requirementsOverride;
    public DeviceRequirements getRequirementsOverride() { return requirementsOverride; }
    public void setRequirementsOverride(DeviceRequirements requirementsOverride) { this.requirementsOverride = requirementsOverride; }

    // SE-11: run-level DP policy. If regulated or dpEnabled is true, the three knobs must form a
    // complete config — dpTargetEpsilon > 0 (guidance ~4-8 for medical/regulated data), dpDelta in
    // (0,1) exclusive, dpClipNorm > 0 — enforced cross-field in ProjectService.createProject
    // (single-field bean validation can't express the conditional completeness rule).

    private Boolean regulated;

    private Boolean dpEnabled;

    private Double dpTargetEpsilon;

    private Double dpDelta;

    private Double dpClipNorm;

    public Boolean getRegulated() { return regulated; }
    public void setRegulated(Boolean regulated) { this.regulated = regulated; }

    public Boolean getDpEnabled() { return dpEnabled; }
    public void setDpEnabled(Boolean dpEnabled) { this.dpEnabled = dpEnabled; }

    public Double getDpTargetEpsilon() { return dpTargetEpsilon; }
    public void setDpTargetEpsilon(Double dpTargetEpsilon) { this.dpTargetEpsilon = dpTargetEpsilon; }

    public Double getDpDelta() { return dpDelta; }
    public void setDpDelta(Double dpDelta) { this.dpDelta = dpDelta; }

    public Double getDpClipNorm() { return dpClipNorm; }
    public void setDpClipNorm(Double dpClipNorm) { this.dpClipNorm = dpClipNorm; }

    // DA-14 Ph3.2: optional derivation record. Absent == a from-scratch recipe project (today's
    // behavior); persisted null-safe in ProjectService.createProject.
    private Boolean initFromPretrained;   // derive from a pretrained/frozen base
    @com.fasterxml.jackson.annotation.JsonAlias("baseRefSha256")
    private String baseRef;               // content-addressed BASE_REF sha256 to derive from
    private String derivationSpec;        // JSON: dataset / head / freeze / lora

    public Boolean getInitFromPretrained() { return initFromPretrained; }
    public void setInitFromPretrained(Boolean initFromPretrained) { this.initFromPretrained = initFromPretrained; }

    public String getBaseRef() { return baseRef; }
    public void setBaseRef(String baseRef) { this.baseRef = baseRef; }

    public String getDerivationSpec() { return derivationSpec; }
    public void setDerivationSpec(String derivationSpec) { this.derivationSpec = derivationSpec; }
}
