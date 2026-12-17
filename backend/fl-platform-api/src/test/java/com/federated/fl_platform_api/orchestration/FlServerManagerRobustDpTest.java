package com.federated.fl_platform_api.orchestration;

import com.federated.fl_platform_api.exception.ProjectStateException;
import com.federated.fl_platform_api.model.Project;
import com.federated.fl_platform_api.model.RobustAggregationSettings;
import com.federated.fl_platform_api.model.RobustMethod;
import com.federated.fl_platform_api.model.RunIntent;
import com.federated.fl_platform_api.orchestration.FlServerManager.RunLaunchOptions;
import com.federated.fl_platform_api.security.RunTokenRegistry;
import com.federated.fl_platform_api.service.ModelRecipeService;
import com.federated.fl_platform_api.service.RegistryModelResolver;
import com.federated.fl_platform_api.service.WebSocketService;
import org.junit.jupiter.api.Test;
import org.junit.jupiter.params.ParameterizedTest;
import org.junit.jupiter.params.provider.EnumSource;
import org.springframework.test.util.ReflectionTestUtils;

import java.util.List;
import java.util.Optional;
import java.util.UUID;

import static org.assertj.core.api.Assertions.assertThat;
import static org.junit.jupiter.api.Assertions.assertThrows;
import static org.mockito.ArgumentMatchers.any;
import static org.mockito.Mockito.mock;
import static org.mockito.Mockito.when;

/**
 * SE-11 Robust+DP validation, cumulative budget enforcement, and V20/DP CLI emission
 * in {@link FlServerManager}.
 */
class FlServerManagerRobustDpTest {

    private static final String SCRIPT = "/x/run_fl_server.sh";
    private static final String VALID_SHA256 = "0123456789abcdef".repeat(4);

    private static Project dpProject() {
        Project p = new Project();
        p.setId(UUID.randomUUID());
        p.setModelType("CNN");
        p.setModelName("net");
        p.setModelPath("/tmp/model.npz");
        p.setDpEnabled(true);
        p.setDpTargetEpsilon(6.0);
        p.setDpDelta(1e-5);
        p.setDpClipNorm(1.5);
        return p;
    }

    private static String valueAfter(List<String> cmd, String flag) {
        int i = cmd.indexOf(flag);
        assertThat(i).as("%s present in %s", flag, cmd).isNotNegative();
        return cmd.get(i + 1);
    }

    @Test
    void robustDp_allowsTrimmedMeanWithReplaceOneAndEmitsStrictLedgerAndDefaultTrimRatio() {
        Project p = dpProject();
        RobustAggregationSettings robust = new RobustAggregationSettings(RobustMethod.TRIMMED_MEAN, null, null, null);
        RunLaunchOptions opts = new RunLaunchOptions("rdp", "replace_one", null, null, false, false, null, null);

        List<String> cmd = FlServerManager.buildServerCommand(
                p, RunIntent.capture(p, false, false), "Robust", 5, 4, 50000,
                SCRIPT, false, null, robust, null, 4, null, null, opts);

        assertThat(cmd).contains("--dp-enabled", "--strict-dp-ledger");
        assertThat(valueAfter(cmd, "--dp-accountant")).isEqualTo("rdp");
        assertThat(valueAfter(cmd, "--dp-adjacency")).isEqualTo("replace-one");
        assertThat(valueAfter(cmd, "--robust-method")).isEqualTo("trimmed_mean");
        assertThat(valueAfter(cmd, "--robust-trim-ratio")).isEqualTo(String.valueOf(RobustMethod.DEFAULT_TRIM_RATIO));
    }

    @Test
    void robustDp_allowsCenteredClipWithBothAdjacencies() {
        Project p = dpProject();
        RobustAggregationSettings robust = new RobustAggregationSettings(RobustMethod.CENTERED_CLIP, null, null, 2.0);
        RunLaunchOptions opts = new RunLaunchOptions("gdp", "add-remove", null, null, false, false, null, null);

        List<String> cmd = FlServerManager.buildServerCommand(
                p, RunIntent.capture(p, false, false), "Robust", 5, 4, 50000,
                SCRIPT, false, null, robust, null, 4, null, null, opts);

        assertThat(cmd).contains("--dp-enabled", "--strict-dp-ledger");
        assertThat(valueAfter(cmd, "--dp-accountant")).isEqualTo("gdp");
        assertThat(valueAfter(cmd, "--dp-adjacency")).isEqualTo("add-remove");
        assertThat(valueAfter(cmd, "--robust-method")).isEqualTo("centered_clip");
        assertThat(valueAfter(cmd, "--centered-clip-tau")).isEqualTo("2.0");
    }

    @ParameterizedTest
    @EnumSource(value = RobustMethod.class, names = {"MEDIAN", "KRUM", "MULTI_KRUM", "BULYAN"})
    void robustDp_refusesUnsupportedRobustRules(RobustMethod method) {
        Project p = dpProject();
        RobustAggregationSettings robust = new RobustAggregationSettings(method, 0.1, null, null);

        IllegalArgumentException ex = assertThrows(IllegalArgumentException.class, () ->
                FlServerManager.buildServerCommand(
                        p, RunIntent.capture(p, false, false), "Robust", 5, 10, 50000,
                        SCRIPT, false, null, robust, null, 10, null, null, RunLaunchOptions.NONE));
        assertThat(ex.getMessage()).contains("trimmed_mean").contains("centered_clip");
    }

    @Test
    void robustDp_refusesTrimmedMeanWithAddRemoveAdjacency() {
        Project p = dpProject();
        RobustAggregationSettings robust = new RobustAggregationSettings(RobustMethod.TRIMMED_MEAN, null, 0.1, null);
        RunLaunchOptions opts = new RunLaunchOptions("rdp", "add_remove", null, null, false, true, null, null);

        IllegalArgumentException ex = assertThrows(IllegalArgumentException.class, () ->
                FlServerManager.buildServerCommand(
                        p, RunIntent.capture(p, false, false), "Robust", 5, 4, 50000,
                        SCRIPT, false, null, robust, null, 4, null, null, opts));
        assertThat(ex.getMessage()).contains("replace_one");
    }

    @Test
    void robustDp_refusesInvalidOrFullCohortTrimRatio() {
        Project p = dpProject();
        RunLaunchOptions opts = new RunLaunchOptions("rdp", "replace_one", null, null, false, true, null, null);

        RobustAggregationSettings outOfRange = new RobustAggregationSettings(RobustMethod.TRIMMED_MEAN, null, 0.5, null);
        IllegalArgumentException rangeEx = assertThrows(IllegalArgumentException.class, () ->
                FlServerManager.buildServerCommand(
                        p, RunIntent.capture(p, false, false), "Robust", 5, 4, 50000,
                        SCRIPT, false, null, outOfRange, null, 4, null, null, opts));
        assertThat(rangeEx.getMessage()).contains("[0, 0.5)");

        RobustAggregationSettings negative = new RobustAggregationSettings(RobustMethod.TRIMMED_MEAN, null, -0.1, null);
        assertThrows(IllegalArgumentException.class, () ->
                FlServerManager.buildServerCommand(
                        p, RunIntent.capture(p, false, false), "Robust", 5, 4, 50000,
                        SCRIPT, false, null, negative, null, 4, null, null, opts));

        RobustAggregationSettings validTrim = new RobustAggregationSettings(RobustMethod.TRIMMED_MEAN, null, 0.2, null);
        IllegalArgumentException zeroCohortEx = assertThrows(IllegalArgumentException.class, () ->
                FlServerManager.buildServerCommand(
                        p, RunIntent.capture(p, false, false), "Robust", 5, 0, 50000,
                        SCRIPT, false, null, validTrim, null, 0, null, null, opts));
        assertThat(zeroCohortEx.getMessage()).contains("trims all");
    }

    @Test
    void dpSampledOptIn_requiresExplicitFlagAndRefusesGdpWhenSubsampled() {
        Project p = dpProject();

        assertThrows(IllegalArgumentException.class, () ->
                FlServerManager.buildServerCommand(
                        p, RunIntent.capture(p, false, false), "FedAvg", 5, 2, 50000,
                        SCRIPT, false, null, null, null, 4, null, null, RunLaunchOptions.NONE));

        RunLaunchOptions gdpSubsampled = new RunLaunchOptions("gdp", null, null, null, true, false, null, null);
        assertThrows(IllegalArgumentException.class, () ->
                FlServerManager.buildServerCommand(
                        p, RunIntent.capture(p, false, false), "FedAvg", 5, 2, 50000,
                        SCRIPT, false, null, null, null, 4, null, null, gdpSubsampled));

        RunLaunchOptions sampledOptIn = new RunLaunchOptions(null, null, null, null, true, true, null, null);
        List<String> cmd = FlServerManager.buildServerCommand(
                p, RunIntent.capture(p, false, false), "FedAvg", 5, 2, 50000,
                SCRIPT, false, null, null, null, 4, null, null, sampledOptIn);

        assertThat(cmd).contains("--dp-allow-sampled-opt-in", "--strict-dp-ledger");
        assertThat(cmd).doesNotContain("--dp-num-clients");
        assertThat(valueAfter(cmd, "--dp-sampling-rate")).isEqualTo("0.5");
        assertThat(valueAfter(cmd, "--dp-accountant")).isEqualTo("rdp");
    }

    @Test
    void dpNoiseMultiplierMode_andConflictRejection() {
        Project withBoth = dpProject();
        RunLaunchOptions noiseOpts = new RunLaunchOptions("rdp", "replace_one", 1.25, null, false, false, null, null);
        assertThrows(IllegalArgumentException.class, () ->
                FlServerManager.buildServerCommand(
                        withBoth, RunIntent.capture(withBoth, false, false), "FedAvg", 5, 2, 50000,
                        SCRIPT, false, null, null, null, 2, null, null, noiseOpts));

        Project noiseOnly = dpProject();
        noiseOnly.setDpTargetEpsilon(null);
        List<String> cmd = FlServerManager.buildServerCommand(
                noiseOnly, RunIntent.capture(noiseOnly, false, false), "FedAvg", 5, 2, 50000,
                SCRIPT, false, null, null, null, 2, null, null, noiseOpts);

        assertThat(valueAfter(cmd, "--dp-noise-multiplier")).isEqualTo("1.25");
        assertThat(cmd).doesNotContain("--dp-target-epsilon");
    }

    @Test
    void cumulativeDpBudget_subtractsPriorSpendAndBlocksExhaustedBudget() {
        Project partiallySpent = dpProject();
        partiallySpent.setDpTargetEpsilon(6.0);
        partiallySpent.setDpConsumedEpsilon(2.5);

        List<String> cmd = FlServerManager.buildServerCommand(
                partiallySpent, RunIntent.capture(partiallySpent, false, false), "FedAvg", 5, 2, 50000,
                SCRIPT, false, null, null, null, 2, null, null, RunLaunchOptions.NONE);
        assertThat(valueAfter(cmd, "--dp-target-epsilon")).isEqualTo("3.5");

        Project exhausted = dpProject();
        exhausted.setDpTargetEpsilon(6.0);
        exhausted.setDpConsumedEpsilon(6.0);

        assertThrows(ProjectStateException.class, () ->
                FlServerManager.buildServerCommand(
                        exhausted, RunIntent.capture(exhausted, false, false), "FedAvg", 5, 2, 50000,
                        SCRIPT, false, null, null, null, 2, null, null, RunLaunchOptions.NONE));
    }

    @Test
    void startServerForProject_refusesWhenDpBudgetIsExhaustedBeforeSpawn() {
        FlServerManager manager = new FlServerManager();
        WebSocketService ws = mock(WebSocketService.class);
        RunTokenRegistry runTokenRegistry = mock(RunTokenRegistry.class);
        ModelRecipeService recipes = mock(ModelRecipeService.class);
        when(recipes.findByKey(any())).thenReturn(Optional.empty());
        ReflectionTestUtils.setField(manager, "logBroadcaster", ws);
        ReflectionTestUtils.setField(manager, "runTokenRegistry", runTokenRegistry);
        ReflectionTestUtils.setField(manager, "runRepository",
                mock(com.federated.fl_platform_api.repository.RunRepository.class));
        ReflectionTestUtils.setField(manager, "modelRecipeService", recipes);
        ReflectionTestUtils.setField(manager, "registryModelResolver", mock(RegistryModelResolver.class));

        Project p = dpProject();
        p.setDpTargetEpsilon(4.0);
        p.setDpConsumedEpsilon(4.0);

        assertThrows(ProjectStateException.class, () -> manager.startServerForProject(p, "FedAvg", 5, 2));
    }

    @Test
    void v20DerivationAndStrategyHyperparameters_areEmittedAndValidated() {
        Project p = new Project();
        p.setId(UUID.randomUUID());
        p.setModelType("CNN");
        p.setModelName("net");
        p.setModelPath("/tmp/model.npz");
        p.setInitFromPretrained(true);
        p.setBaseRefSha256(VALID_SHA256);
        p.setDerivationSpec("{\"freeze\":\"backbone\"}");

        RunLaunchOptions fedProxOpts = new RunLaunchOptions(null, null, null, null, false, false, 0.05, null);
        List<String> fedProxCmd = FlServerManager.buildServerCommand(
                p, RunIntent.capture(p, false, false), "FedProx", 5, 2, 50000,
                SCRIPT, false, null, null, null, 2, null, null, fedProxOpts);

        assertThat(fedProxCmd).contains("--init-from-pretrained");
        assertThat(valueAfter(fedProxCmd, "--base-ref-sha256")).isEqualTo(VALID_SHA256);
        assertThat(valueAfter(fedProxCmd, "--derivation-spec")).isEqualTo("{\"freeze\":\"backbone\"}");
        assertThat(valueAfter(fedProxCmd, "--proximal-mu")).isEqualTo("0.05");

        RunLaunchOptions adFedAdamOpts = new RunLaunchOptions(null, null, null, null, false, false, null, 0.25);
        List<String> adFedAdamCmd = FlServerManager.buildServerCommand(
                p, RunIntent.capture(p, false, false), "ADFedAdam", 5, 2, 50000,
                SCRIPT, false, null, null, null, 2, null, 0.5, adFedAdamOpts);
        assertThat(valueAfter(adFedAdamCmd, "--server-learning-rate")).isEqualTo("0.25");
        assertThat(valueAfter(adFedAdamCmd, "--centered-clip-tau")).isEqualTo("0.5");

        // Unsafe V20 derivation values fail closed
        Project badSha = new Project();
        badSha.setId(UUID.randomUUID());
        badSha.setModelType("CNN");
        badSha.setModelName("net");
        badSha.setModelPath("/tmp/model.npz");
        badSha.setBaseRefSha256("../bad");
        assertThrows(IllegalArgumentException.class, () ->
                FlServerManager.buildServerCommand(badSha, "FedAvg", 5, 2, 50000, SCRIPT, false));

        Project badSpec = new Project();
        badSpec.setId(UUID.randomUUID());
        badSpec.setModelType("CNN");
        badSpec.setModelName("net");
        badSpec.setModelPath("/tmp/model.npz");
        badSpec.setDerivationSpec("--inject");
        assertThrows(IllegalArgumentException.class, () ->
                FlServerManager.buildServerCommand(badSpec, "FedAvg", 5, 2, 50000, SCRIPT, false));

        // Mismatched strategy hyperparameters fail closed
        assertThrows(IllegalArgumentException.class, () ->
                FlServerManager.buildServerCommand(
                        p, RunIntent.capture(p, false, false), "FedAvg", 5, 2, 50000,
                        SCRIPT, false, null, null, null, 2, null, null, fedProxOpts));
        assertThrows(IllegalArgumentException.class, () ->
                FlServerManager.buildServerCommand(
                        p, RunIntent.capture(p, false, false), "FedAvg", 5, 2, 50000,
                        SCRIPT, false, null, null, null, 2, null, null, adFedAdamOpts));
    }
}
