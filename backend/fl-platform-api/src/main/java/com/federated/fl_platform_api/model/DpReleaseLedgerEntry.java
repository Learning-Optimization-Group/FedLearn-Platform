package com.federated.fl_platform_api.model;

import jakarta.persistence.Column;
import jakarta.persistence.Entity;
import jakarta.persistence.GeneratedValue;
import jakarta.persistence.GenerationType;
import jakarta.persistence.Id;
import jakarta.persistence.Table;

import java.time.Instant;
import java.util.UUID;

@Entity
@Table(name = "dp_release_ledger")
public class DpReleaseLedgerEntry {

    @Id
    @GeneratedValue(strategy = GenerationType.AUTO)
    private UUID id;

    @Column(name = "run_id", nullable = false)
    private UUID runId;

    @Column(name = "server_round", nullable = false)
    private int serverRound;

    @Column(name = "accountant", nullable = false, length = 16)
    private String accountant;

    @Column(name = "adjacency", nullable = false, length = 16)
    private String adjacency;

    @Column(name = "epsilon_spent", nullable = false)
    private double epsilonSpent;

    @Column(name = "delta", nullable = false)
    private double delta;

    @Column(name = "noise_multiplier", nullable = false)
    private double noiseMultiplier;

    @Column(name = "clip_norm", nullable = false)
    private double clipNorm;

    @Column(name = "sampling_rate", nullable = false)
    private double samplingRate = 1.0;

    @Column(name = "strict_ledger", nullable = false)
    private boolean strictLedger = true;

    @Column(name = "released_at", nullable = false)
    private Instant releasedAt;

    public UUID getId() { return id; }
    public void setId(UUID id) { this.id = id; }

    public UUID getRunId() { return runId; }
    public void setRunId(UUID runId) { this.runId = runId; }

    public int getServerRound() { return serverRound; }
    public void setServerRound(int serverRound) { this.serverRound = serverRound; }

    public String getAccountant() { return accountant; }
    public void setAccountant(String accountant) { this.accountant = accountant; }

    public String getAdjacency() { return adjacency; }
    public void setAdjacency(String adjacency) { this.adjacency = adjacency; }

    public double getEpsilonSpent() { return epsilonSpent; }
    public void setEpsilonSpent(double epsilonSpent) { this.epsilonSpent = epsilonSpent; }

    public double getDelta() { return delta; }
    public void setDelta(double delta) { this.delta = delta; }

    public double getNoiseMultiplier() { return noiseMultiplier; }
    public void setNoiseMultiplier(double noiseMultiplier) { this.noiseMultiplier = noiseMultiplier; }

    public double getClipNorm() { return clipNorm; }
    public void setClipNorm(double clipNorm) { this.clipNorm = clipNorm; }

    public double getSamplingRate() { return samplingRate; }
    public void setSamplingRate(double samplingRate) { this.samplingRate = samplingRate; }

    public boolean isStrictLedger() { return strictLedger; }
    public void setStrictLedger(boolean strictLedger) { this.strictLedger = strictLedger; }

    public Instant getReleasedAt() { return releasedAt; }
    public void setReleasedAt(Instant releasedAt) { this.releasedAt = releasedAt; }
}
