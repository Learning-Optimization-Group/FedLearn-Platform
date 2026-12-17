package com.federated.fl_platform_api.controller;

import org.junit.jupiter.api.Test;
import org.springframework.test.web.servlet.MockMvc;
import org.springframework.test.web.servlet.setup.MockMvcBuilders;

import static org.hamcrest.Matchers.contains;
import static org.hamcrest.Matchers.containsInAnyOrder;
import static org.hamcrest.Matchers.hasItem;
import static org.hamcrest.Matchers.hasSize;
import static org.springframework.test.web.servlet.request.MockMvcRequestBuilders.get;
import static org.springframework.test.web.servlet.result.MockMvcResultMatchers.jsonPath;
import static org.springframework.test.web.servlet.result.MockMvcResultMatchers.status;

/**
 * Standalone MockMvc contract tests for {@code GET /api/strategies}.
 */
class StrategyCatalogControllerTest {

    private final MockMvc mvc =
            MockMvcBuilders.standaloneSetup(new StrategyCatalogController()).build();

    @Test
    void listStrategies_returnsFullCatalogWithExpectedCapabilities() throws Exception {
        mvc.perform(get("/api/strategies"))
                .andExpect(status().isOk())
                .andExpect(jsonPath("$", hasSize(12)))
                .andExpect(jsonPath("$[*].key", contains(
                        "FedAvg", "FedProx", "FedOpt", "ADFedAdam", "FedLoRA",
                        "DeComFL", "Robust", "FoT", "FedBuff", "SCAFFOLD", "FedNova", "XgbBagging")))
                .andExpect(jsonPath("$[?(@.supportsDP == true)].key",
                        containsInAnyOrder("FedAvg", "FedLoRA", "Robust")))
                .andExpect(jsonPath("$[?(@.supportsSecAgg == true)].key", contains("DeComFL")))
                .andExpect(jsonPath("$[?(@.asynchronous == true)].key", contains("FedBuff")))
                .andExpect(jsonPath("$[?(@.userSelectable == false)].key",
                        containsInAnyOrder("FedLoRA", "XgbBagging")));
    }

    @Test
    void listStrategies_exposesRobustDpMethodsAndAccountants() throws Exception {
        mvc.perform(get("/api/strategies"))
                .andExpect(status().isOk())
                .andExpect(jsonPath("$[6].key").value("Robust"))
                .andExpect(jsonPath("$[6].robustMethods",
                        contains("MEDIAN", "TRIMMED_MEAN", "KRUM", "MULTI_KRUM", "BULYAN", "CENTERED_CLIP")))
                .andExpect(jsonPath("$[6].robustMethodsAllowedForDp",
                        contains("TRIMMED_MEAN", "CENTERED_CLIP")))
                .andExpect(jsonPath("$[6].dpAccountants",
                        contains("rdp", "gdp")))
                .andExpect(jsonPath("$[6].dpAdjacencies",
                        contains("replace_one", "add_remove")))
                .andExpect(jsonPath("$[6].hyperparameters",
                        contains("robustMethod", "byzantineFraction", "trimRatio", "centeredClipTau")));
    }

    @Test
    void listStrategies_exposesHyperparametersAndModelTypeConstraints() throws Exception {
        mvc.perform(get("/api/strategies"))
                .andExpect(status().isOk())
                .andExpect(jsonPath("$[1].key").value("FedProx"))
                .andExpect(jsonPath("$[1].hyperparameters", hasItem("proximalMu")))
                .andExpect(jsonPath("$[3].key").value("ADFedAdam"))
                .andExpect(jsonPath("$[3].hyperparameters", contains("centeredClipTau", "serverLearningRate")))
                .andExpect(jsonPath("$[4].key").value("FedLoRA"))
                .andExpect(jsonPath("$[4].requiredModelTypes", contains("LLM_LORA")))
                .andExpect(jsonPath("$[7].key").value("FoT"))
                .andExpect(jsonPath("$[7].supportsClientsPerRound").value(false))
                .andExpect(jsonPath("$[11].key").value("XgbBagging"))
                .andExpect(jsonPath("$[11].requiredModelTypes", contains("XGBOOST")))
                .andExpect(jsonPath("$[11].supportsClientsPerRound").value(false));
    }
}
