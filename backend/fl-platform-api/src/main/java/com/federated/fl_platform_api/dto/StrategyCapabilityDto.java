package com.federated.fl_platform_api.dto;

import java.util.List;

/**
 * Capability metadata for a federated learning strategy exposed by {@code GET /api/strategies}.
 */
public record StrategyCapabilityDto(
        String key,
        String label,
        String description,
        boolean supportsDP,
        List<String> robustMethods,
        List<String> robustMethodsAllowedForDp,
        List<String> dpAccountants,
        List<String> dpAdjacencies,
        boolean supportsSecAgg,
        boolean supportsClientsPerRound,
        boolean asynchronous,
        boolean userSelectable,
        List<String> requiredModelTypes,
        List<String> hyperparameters
) {
}
