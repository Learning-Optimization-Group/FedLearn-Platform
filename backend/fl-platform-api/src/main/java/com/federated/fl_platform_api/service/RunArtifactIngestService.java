package com.federated.fl_platform_api.service;

import com.fasterxml.jackson.core.JsonProcessingException;
import com.fasterxml.jackson.databind.DeserializationFeature;
import com.fasterxml.jackson.databind.JsonNode;
import com.fasterxml.jackson.databind.ObjectMapper;
import com.federated.fl_platform_api.model.ArtifactKind;
import com.federated.fl_platform_api.model.DpReleaseLedgerEntry;
import com.federated.fl_platform_api.model.ModelArtifact;
import com.federated.fl_platform_api.model.Project;
import com.federated.fl_platform_api.model.Run;
import com.federated.fl_platform_api.model.RunIntent;
import com.federated.fl_platform_api.repository.DpReleaseLedgerRepository;
import com.federated.fl_platform_api.repository.ModelArtifactRepository;
import com.federated.fl_platform_api.repository.ProjectRepository;
import com.federated.fl_platform_api.security.InternalCallbackAuthorization;
import com.federated.fl_platform_api.security.InternalCallbackContext;
import java.security.MessageDigest;
import java.security.NoSuchAlgorithmException;
import java.time.Instant;
import java.util.HexFormat;
import java.util.List;
import java.util.Objects;
import java.util.UUID;
import org.springframework.beans.factory.annotation.Autowired;
import org.springframework.stereotype.Service;
import org.springframework.transaction.annotation.Transactional;

/** Authenticated per-run model publication with immutable replay and DP trace validation. */
@Service
public class RunArtifactIngestService {
    private final InternalCallbackAuthorization authorization;
    private final ArtifactRegistryService registry;
    private final ModelArtifactRepository artifacts;
    private final ObjectMapper objectMapper;

    @Autowired(required = false)
    private ProjectRepository projects;

    @Autowired(required = false)
    private DpReleaseLedgerRepository dpReleaseLedgerRepository;

    @Autowired(required = false)
    private com.federated.fl_platform_api.repository.RunRepository runRepository;

    public RunArtifactIngestService(InternalCallbackAuthorization authorization, ArtifactRegistryService registry,
                                   ModelArtifactRepository artifacts, ObjectMapper objectMapper) {
        this.authorization = authorization;
        this.registry = registry;
        this.artifacts = artifacts;
        this.objectMapper = objectMapper;
    }

    @Transactional
    public ModelArtifact register(UUID projectId, InternalCallbackContext context, byte[] content, ArtifactKind kind,
                                  String recipeKey, String baseModelRef, String licenseTag, String evalCard) {
        var authorized = authorization.requireActiveRun(projectId, context);
        var project = authorized.project();
        var run = authorized.run();
        if (recipeKey != null && !recipeKey.equals(run.getRecipeKey())) {
            throw new IllegalArgumentException("Artifact recipe must match the recorded run");
        }
        ArtifactKind expectedKind = "LLM_LORA".equals(run.getRecipeKey())
                ? ArtifactKind.LORA_ADAPTER : ArtifactKind.FULL_CHECKPOINT;
        if (kind != expectedKind) {
            throw new IllegalArgumentException("Artifact kind must match the recorded recipe");
        }

        DpTrace verifiedDpTrace = verifyDpTraceIfRequired(project, run, evalCard);

        var existing = artifacts.findByRunIdAndKind(run.getId(), kind);
        if (existing.isPresent()) {
            ModelArtifact previous = existing.get();
            if (!Objects.equals(previous.getProjectId(), projectId)
                    || !Objects.equals(previous.getOrgId(), project.getOrgId())
                    || !Objects.equals(previous.getRecipeKey(), run.getRecipeKey())
                    || !Objects.equals(previous.getBlobSha256(), sha256(content))
                    || !Objects.equals(previous.getBaseModelRef(), baseModelRef)
                    || !Objects.equals(previous.getLicenseTag(), licenseTag)
                    || !sameEvalCard(previous.getEvalCardJson(), evalCard)) {
                throw new IllegalStateException("Artifact replay conflicts with the recorded output");
            }
        }

        ModelArtifact registered = registry.register(project.getOrgId(), projectId, run.getId(), content, kind,
                run.getRecipeKey(), baseModelRef, licenseTag, evalCard);

        if (existing.isEmpty() && verifiedDpTrace != null) {
            recordDpSpend(project, run, verifiedDpTrace);
        }
        return registered;
    }

    private record DpTrace(double accountedEpsilon, double delta, double noiseMultiplier) {}

    private DpTrace verifyDpTraceIfRequired(Project project, Run run, String evalCard) {
        RunIntent intent = run.getIntent().orElse(null);
        boolean dpRequired = (intent != null ? intent.dpEnabled() : project.isDpEnabled()) || project.isRegulated();
        if (!dpRequired) {
            return null;
        }
        if (evalCard == null || evalCard.isBlank()) {
            throw new IllegalArgumentException("DP-enabled run requires an evalCard with a committed dp trace");
        }
        JsonNode root;
        try {
            root = objectMapper.readTree(evalCard);
        } catch (JsonProcessingException e) {
            throw new IllegalArgumentException("DP-enabled run evalCard must be valid JSON", e);
        }
        if (root == null || !root.isObject()) {
            throw new IllegalArgumentException("DP-enabled run evalCard must be a JSON object");
        }
        JsonNode dp = root.get("dp");
        if (dp == null || !dp.isObject() || !dp.path("enabled").asBoolean(false)) {
            throw new IllegalArgumentException("DP-enabled run artifact must report dp.enabled=true");
        }
        JsonNode epsNode = dp.get("accounted_epsilon");
        JsonNode deltaNode = dp.get("delta");
        if (epsNode == null || !epsNode.isNumber() || !Double.isFinite(epsNode.asDouble()) || epsNode.asDouble() <= 0.0
                || deltaNode == null || !deltaNode.isNumber() || !Double.isFinite(deltaNode.asDouble())
                || deltaNode.asDouble() <= 0.0 || deltaNode.asDouble() >= 1.0) {
            throw new IllegalArgumentException(
                    "DP-enabled run artifact requires finite dp.accounted_epsilon > 0 and dp.delta in (0, 1)");
        }
        double accountedEpsilon = epsNode.asDouble();
        double actualDelta = deltaNode.asDouble();

        Double targetEpsilon = intent != null && intent.dpTargetEpsilon() != null
                ? intent.dpTargetEpsilon() : project.getDpTargetEpsilon();
        Double targetDelta = intent != null && intent.dpDelta() != null
                ? intent.dpDelta() : project.getDpDelta();

        if (targetEpsilon != null && accountedEpsilon > targetEpsilon + 1e-9) {
            throw new IllegalArgumentException("Reported dp.accounted_epsilon (" + accountedEpsilon
                    + ") exceeds target dpTargetEpsilon (" + targetEpsilon + ")");
        }
        if (targetDelta != null && actualDelta > targetDelta + 1e-12) {
            throw new IllegalArgumentException("Reported dp.delta (" + actualDelta
                    + ") exceeds target dpDelta (" + targetDelta + ")");
        }
        double noiseMultiplier = dp.path("noise_multiplier").isNumber() ? dp.path("noise_multiplier").asDouble() : 0.0;
        return new DpTrace(accountedEpsilon, actualDelta, noiseMultiplier);
    }

    private void recordDpSpend(Project project, Run run, DpTrace trace) {
        double priorSpent = project.getDpConsumedEpsilon();
        if (dpReleaseLedgerRepository != null && runRepository != null && project.getId() != null) {
            List<UUID> priorRunIds = runRepository.findByProjectId(project.getId()).stream()
                    .map(Run::getId)
                    .filter(id -> id != null && !id.equals(run.getId()))
                    .toList();
            if (!priorRunIds.isEmpty()) {
                double ledgerPrior = 0.0;
                for (Object[] row : dpReleaseLedgerRepository.maxEpsilonSpentByRunIdIn(priorRunIds)) {
                    if (row != null && row.length >= 2 && row[1] instanceof Number eps) {
                        ledgerPrior += eps.doubleValue();
                    }
                }
                priorSpent = Math.max(priorSpent, ledgerPrior);
            }
        }
        Double totalBudget = project.getDpTargetEpsilon();
        if (totalBudget != null && priorSpent + trace.accountedEpsilon() > totalBudget + 1e-6) {
            throw new IllegalArgumentException("Cumulative DP privacy budget exceeded for project "
                    + project.getId() + ": prior=" + priorSpent + ", run=" + trace.accountedEpsilon()
                    + ", budget=" + totalBudget);
        }
        if (projects != null) {
            project.setDpConsumedEpsilon(priorSpent + trace.accountedEpsilon());
            projects.save(project);
        }
        if (dpReleaseLedgerRepository != null && !dpReleaseLedgerRepository.existsByRunId(run.getId())) {
            Double clipNorm = run.getIntent().map(RunIntent::dpClipNorm).orElse(project.getDpClipNorm());
            DpReleaseLedgerEntry entry = new DpReleaseLedgerEntry();
            entry.setRunId(run.getId());
            entry.setServerRound(Math.max(1, run.getNumRounds()));
            entry.setAccountant(run.getDpAccountant() != null ? run.getDpAccountant() : "gdp");
            entry.setAdjacency(run.getDpAdjacency() != null ? run.getDpAdjacency() : "replace_one");
            entry.setEpsilonSpent(trace.accountedEpsilon());
            entry.setDelta(trace.delta());
            entry.setNoiseMultiplier(Math.max(0.0, trace.noiseMultiplier()));
            entry.setClipNorm(clipNorm != null && clipNorm > 0.0 ? clipNorm : 1.0);
            entry.setSamplingRate(run.getDpSamplingRate() != null ? run.getDpSamplingRate() : 1.0);
            entry.setStrictLedger(run.isStrictDpLedger());
            entry.setReleasedAt(Instant.now());
            dpReleaseLedgerRepository.save(entry);
        }
    }

    private boolean sameEvalCard(String first, String second) {
        if (Objects.equals(first, second)) return true;
        if (first == null || second == null) return false;
        try {
            var reader = objectMapper.reader().with(DeserializationFeature.FAIL_ON_TRAILING_TOKENS);
            JsonNode firstJson = reader.readTree(first);
            JsonNode secondJson = reader.readTree(second);
            return firstJson != null && secondJson != null && firstJson.equals(secondJson);
        } catch (JsonProcessingException invalidJson) {
            return false;
        }
    }

    private static String sha256(byte[] content) {
        try {
            return HexFormat.of().formatHex(MessageDigest.getInstance("SHA-256").digest(content));
        } catch (NoSuchAlgorithmException unavailable) {
            throw new IllegalStateException("SHA-256 unavailable", unavailable);
        }
    }
}
