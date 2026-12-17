package com.federated.fl_platform_api.dto;

import java.util.UUID;

public class ProjectResponseDto {

    private UUID id;
    private String name;
    /**
     * The training arm this project was created with (FULL / FROZEN_HEAD). Exposed so the UI can
     * confirm the choice after creation: an arm that can be selected but never seen again leaves a
     * user unable to verify what they built, and a frozen project looks identical to a full one.
     */
    private String trainingArm;

    public String getTrainingArm() { return trainingArm; }

    public void setTrainingArm(String trainingArm) { this.trainingArm = trainingArm; }

    private String modelType;
    private String modelName;
    private Integer serverPort;
    private String optimizer;
    private String status;
    private UUID activeRunId;
    private String myRelationship;  // "OWNER" | "MEMBER" | "CLIENT" | null
    private String visibility;       // "PUBLIC" | "RESTRICTED" | "PRIVATE"
    // Populated only by the admin all-projects view (null elsewhere): lets the
    // admin see who owns each project and how many participants it has.
    private String ownerUsername;
    private Integer participantCount;

    @com.fasterxml.jackson.annotation.JsonInclude(com.fasterxml.jackson.annotation.JsonInclude.Include.NON_NULL)
    private Boolean regulated;
    @com.fasterxml.jackson.annotation.JsonInclude(com.fasterxml.jackson.annotation.JsonInclude.Include.NON_NULL)
    private Boolean dpEnabled;
    @com.fasterxml.jackson.annotation.JsonInclude(com.fasterxml.jackson.annotation.JsonInclude.Include.NON_NULL)
    private Double dpTargetEpsilon;
    @com.fasterxml.jackson.annotation.JsonInclude(com.fasterxml.jackson.annotation.JsonInclude.Include.NON_NULL)
    private Double dpDelta;
    @com.fasterxml.jackson.annotation.JsonInclude(com.fasterxml.jackson.annotation.JsonInclude.Include.NON_NULL)
    private Double dpClipNorm;
    @com.fasterxml.jackson.annotation.JsonInclude(com.fasterxml.jackson.annotation.JsonInclude.Include.NON_NULL)
    private Boolean initFromPretrained;
    @com.fasterxml.jackson.annotation.JsonInclude(com.fasterxml.jackson.annotation.JsonInclude.Include.NON_NULL)
    private String baseRefSha256;
    @com.fasterxml.jackson.annotation.JsonInclude(com.fasterxml.jackson.annotation.JsonInclude.Include.NON_NULL)
    private String derivationSpec;

    public UUID getId() {
        return id;
    }

    public void setId(UUID id) {
        this.id = id;
    }

    public String getName() {
        return name;
    }

    public void setName(String name) {
        this.name = name;
    }

    public String getModelType() {
        return modelType;
    }

    public void setModelType(String modelType) {
        this.modelType = modelType;
    }

    public String getModelName() {
        return modelName;
    }

    public void setModelName(String modelName) {
        this.modelName = modelName;
    }

    public Integer getServerPort() {
        return serverPort;
    }

    public void setServerPort(Integer serverPort) {
        this.serverPort = serverPort;
    }

    public String getOptimizer() {
        return optimizer;
    }

    public void setOptimizer(String optimizer) {
        this.optimizer = optimizer;
    }

    public String getStatus() {
        return status;
    }

    public void setStatus(String status) {
        this.status = status;
    }

    public UUID getActiveRunId() {
        return activeRunId;
    }

    public void setActiveRunId(UUID activeRunId) {
        this.activeRunId = activeRunId;
    }

    public String getMyRelationship() {
        return myRelationship;
    }

    public void setMyRelationship(String myRelationship) {
        this.myRelationship = myRelationship;
    }

    public String getVisibility() {
        return visibility;
    }

    public void setVisibility(String visibility) {
        this.visibility = visibility;
    }

    public String getOwnerUsername() {
        return ownerUsername;
    }

    public void setOwnerUsername(String ownerUsername) {
        this.ownerUsername = ownerUsername;
    }

    public Integer getParticipantCount() {
        return participantCount;
    }

    public void setParticipantCount(Integer participantCount) {
        this.participantCount = participantCount;
    }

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

    public Boolean getInitFromPretrained() { return initFromPretrained; }
    public void setInitFromPretrained(Boolean initFromPretrained) { this.initFromPretrained = initFromPretrained; }

    public String getBaseRefSha256() { return baseRefSha256; }
    public void setBaseRefSha256(String baseRefSha256) { this.baseRefSha256 = baseRefSha256; }

    public String getDerivationSpec() { return derivationSpec; }
    public void setDerivationSpec(String derivationSpec) { this.derivationSpec = derivationSpec; }
}
