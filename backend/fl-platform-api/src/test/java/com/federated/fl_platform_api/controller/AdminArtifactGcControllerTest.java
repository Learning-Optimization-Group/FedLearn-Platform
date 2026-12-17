package com.federated.fl_platform_api.controller;

import com.federated.fl_platform_api.service.AdminService;
import com.federated.fl_platform_api.service.LocalFsArtifactBlobStore;
import com.federated.fl_platform_api.service.OwnerPromotionService;
import com.federated.fl_platform_api.service.ProjectDeletionService;
import org.junit.jupiter.api.Test;
import org.springframework.test.util.ReflectionTestUtils;
import org.springframework.test.web.servlet.MockMvc;
import org.springframework.test.web.servlet.setup.MockMvcBuilders;

import java.util.List;

import static org.hamcrest.Matchers.contains;
import static org.mockito.Mockito.mock;
import static org.mockito.Mockito.verify;
import static org.mockito.Mockito.when;
import static org.springframework.test.web.servlet.request.MockMvcRequestBuilders.post;
import static org.springframework.test.web.servlet.result.MockMvcResultMatchers.jsonPath;
import static org.springframework.test.web.servlet.result.MockMvcResultMatchers.status;

/**
 * Standalone MockMvc tests for {@code POST /api/admin/artifacts/gc}.
 */
class AdminArtifactGcControllerTest {

    private MockMvc mvc(LocalFsArtifactBlobStore blobStore) {
        AdminController controller = new AdminController();
        ReflectionTestUtils.setField(controller, "adminService", mock(AdminService.class));
        ReflectionTestUtils.setField(controller, "ownerPromotionService", mock(OwnerPromotionService.class));
        ReflectionTestUtils.setField(controller, "projectDeletionService", mock(ProjectDeletionService.class));
        ReflectionTestUtils.setField(controller, "artifactBlobStore", blobStore);
        return MockMvcBuilders.standaloneSetup(controller).build();
    }

    @Test
    void purgeOrphanArtifactBlobs_dryRunTrue_forwardsDryRunAndReturnsResult() throws Exception {
        LocalFsArtifactBlobStore blobStore = mock(LocalFsArtifactBlobStore.class);
        String orphanSha = "b".repeat(64);
        when(blobStore.purgeUnreferencedBlobs(true)).thenReturn(
                new LocalFsArtifactBlobStore.GcResult(true, 3, 1, 2048L, 1L, List.of(orphanSha)));

        mvc(blobStore).perform(post("/api/admin/artifacts/gc").param("dryRun", "true"))
                .andExpect(status().isOk())
                .andExpect(jsonPath("$.dryRun").value(true))
                .andExpect(jsonPath("$.scannedBlobs").value(3))
                .andExpect(jsonPath("$.orphanBlobs").value(1))
                .andExpect(jsonPath("$.reclaimedBytes").value(2048))
                .andExpect(jsonPath("$.purgedDbRows").value(1))
                .andExpect(jsonPath("$.purgedSha256s", contains(orphanSha)));

        verify(blobStore).purgeUnreferencedBlobs(true);
    }

    @Test
    void purgeOrphanArtifactBlobs_dryRunFalseAndDefault_deletesOrphans() throws Exception {
        LocalFsArtifactBlobStore blobStore = mock(LocalFsArtifactBlobStore.class);
        String orphanSha = "c".repeat(64);
        when(blobStore.purgeUnreferencedBlobs(false)).thenReturn(
                new LocalFsArtifactBlobStore.GcResult(false, 4, 2, 4096L, 2L, List.of(orphanSha)));

        mvc(blobStore).perform(post("/api/admin/artifacts/gc").param("dryRun", "false"))
                .andExpect(status().isOk())
                .andExpect(jsonPath("$.dryRun").value(false))
                .andExpect(jsonPath("$.orphanBlobs").value(2))
                .andExpect(jsonPath("$.reclaimedBytes").value(4096));

        mvc(blobStore).perform(post("/api/admin/artifacts/gc"))
                .andExpect(status().isOk())
                .andExpect(jsonPath("$.dryRun").value(false));

        verify(blobStore, org.mockito.Mockito.times(2)).purgeUnreferencedBlobs(false);
    }

    @Test
    void purgeOrphanArtifactBlobs_returns503WhenBlobStoreAbsent() throws Exception {
        mvc(null).perform(post("/api/admin/artifacts/gc"))
                .andExpect(status().isServiceUnavailable());
    }
}
