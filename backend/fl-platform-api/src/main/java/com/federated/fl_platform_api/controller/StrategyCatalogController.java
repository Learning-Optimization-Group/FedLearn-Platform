package com.federated.fl_platform_api.controller;

import com.federated.fl_platform_api.dto.StrategyCapabilityDto;
import org.springframework.http.ResponseEntity;
import org.springframework.web.bind.annotation.GetMapping;
import org.springframework.web.bind.annotation.RequestMapping;
import org.springframework.web.bind.annotation.RestController;

import java.util.List;

/**
 * Exposes the supported aggregation strategy catalog and capability constraints
 * (DP support, Robust-DP allowed rules, secure aggregation, async support, and hyperparameters)
 * so the frontend run-start UI stays aligned with backend and runtime validation.
 */
@RestController
@RequestMapping("/api/strategies")
public class StrategyCatalogController {

    private static final List<String> ALL_ROBUST_METHODS = List.of(
            "MEDIAN", "TRIMMED_MEAN", "KRUM", "MULTI_KRUM", "BULYAN", "CENTERED_CLIP");
    private static final List<String> DP_ROBUST_METHODS = List.of("TRIMMED_MEAN", "CENTERED_CLIP");
    private static final List<String> DP_ACCOUNTANTS = List.of("rdp", "gdp");
    private static final List<String> DP_ADJACENCIES = List.of("replace_one", "add_remove");

    private static final List<StrategyCapabilityDto> CATALOG = List.of(
            new StrategyCapabilityDto(
                    "FedAvg",
                    "Standard — averages everyone's learning (recommended)",
                    "Federated averaging across participating clients; supports Central DP.",
                    true,
                    List.of(),
                    List.of(),
                    DP_ACCOUNTANTS,
                    DP_ADJACENCIES,
                    false,
                    true,
                    false,
                    true,
                    List.of(),
                    List.of()
            ),
            new StrategyCapabilityDto(
                    "FedProx",
                    "Stable — keeps clients close to the shared model on uneven data",
                    "Adds a proximal regularization penalty (mu) on client updates to stabilize non-IID training.",
                    false,
                    List.of(),
                    List.of(),
                    List.of(),
                    List.of(),
                    false,
                    true,
                    false,
                    true,
                    List.of(),
                    List.of("proximalMu")
            ),
            new StrategyCapabilityDto(
                    "FedOpt",
                    "Adaptive — adjusts how the server combines updates",
                    "Server-side adaptive optimization (Adam or Yogi).",
                    false,
                    List.of(),
                    List.of(),
                    List.of(),
                    List.of(),
                    false,
                    true,
                    false,
                    true,
                    List.of(),
                    List.of("fedOpt.variant", "fedOpt.serverLearningRate", "fedOpt.beta1", "fedOpt.beta2", "fedOpt.tau")
            ),
            new StrategyCapabilityDto(
                    "ADFedAdam",
                    "Anchor-Decoupled FedAdam — resolves optimizer drag under clipping",
                    "Decouples clipping center momentum from adaptive server learning rate scaling.",
                    false,
                    List.of(),
                    List.of(),
                    List.of(),
                    List.of(),
                    false,
                    true,
                    false,
                    true,
                    List.of(),
                    List.of("centeredClipTau", "serverLearningRate")
            ),
            new StrategyCapabilityDto(
                    "FedLoRA",
                    "FedLoRA — adapter-only federated fine-tuning (LLM_LORA)",
                    "Automatic strategy for LLM_LORA projects; supports Central DP with frozen A adapters.",
                    true,
                    List.of(),
                    List.of(),
                    DP_ACCOUNTANTS,
                    DP_ADJACENCIES,
                    false,
                    true,
                    false,
                    false,
                    List.of("LLM_LORA"),
                    List.of()
            ),
            new StrategyCapabilityDto(
                    "DeComFL",
                    "Low-bandwidth — sends tiny updates",
                    "Zeroth-order scalar perturbation updates; supports LightSecAgg secure aggregation.",
                    false,
                    List.of(),
                    List.of(),
                    List.of(),
                    List.of(),
                    true,
                    true,
                    false,
                    true,
                    List.of(),
                    List.of("secureAggregation", "secureAggThreshold")
            ),
            new StrategyCapabilityDto(
                    "Robust",
                    "Robust — resists a few bad or noisy clients",
                    "Byzantine-robust aggregation; supports Central DP only with TRIMMED_MEAN or CENTERED_CLIP.",
                    true,
                    ALL_ROBUST_METHODS,
                    DP_ROBUST_METHODS,
                    DP_ACCOUNTANTS,
                    DP_ADJACENCIES,
                    false,
                    true,
                    false,
                    true,
                    List.of(),
                    List.of("robustMethod", "byzantineFraction", "trimRatio", "centeredClipTau")
            ),
            new StrategyCapabilityDto(
                    "FoT",
                    "For text models",
                    "Federation over Text server for prompt/text tasks.",
                    false,
                    List.of(),
                    List.of(),
                    List.of(),
                    List.of(),
                    false,
                    false,
                    false,
                    true,
                    List.of(),
                    List.of()
            ),
            new StrategyCapabilityDto(
                    "FedBuff",
                    "FedBuff — buffered asynchronous federated aggregation",
                    "Collects client updates asynchronously up to a buffer threshold.",
                    false,
                    List.of(),
                    List.of(),
                    List.of(),
                    List.of(),
                    false,
                    true,
                    true,
                    true,
                    List.of(),
                    List.of()
            ),
            new StrategyCapabilityDto(
                    "SCAFFOLD",
                    "SCAFFOLD — variance reduction with control variates",
                    "Uses server and client control variates to mitigate client drift on heterogeneous data.",
                    false,
                    List.of(),
                    List.of(),
                    List.of(),
                    List.of(),
                    false,
                    true,
                    false,
                    true,
                    List.of(),
                    List.of()
            ),
            new StrategyCapabilityDto(
                    "FedNova",
                    "FedNova — normalized averaging for uneven local steps",
                    "Normalizes local updates by local step count to eliminate objective inconsistency.",
                    false,
                    List.of(),
                    List.of(),
                    List.of(),
                    List.of(),
                    false,
                    true,
                    false,
                    true,
                    List.of(),
                    List.of()
            ),
            new StrategyCapabilityDto(
                    "XgbBagging",
                    "XGBoost — combines trees trained by each client",
                    "Automatic tree bagging aggregation for XGBOOST projects on local datasets.",
                    false,
                    List.of(),
                    List.of(),
                    List.of(),
                    List.of(),
                    false,
                    false,
                    false,
                    false,
                    List.of("XGBOOST"),
                    List.of()
            )
    );

    @GetMapping
    public ResponseEntity<List<StrategyCapabilityDto>> listStrategies() {
        return ResponseEntity.ok(CATALOG);
    }
}
