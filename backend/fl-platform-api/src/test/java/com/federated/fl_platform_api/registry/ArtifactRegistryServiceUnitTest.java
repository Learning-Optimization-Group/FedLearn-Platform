package com.federated.fl_platform_api.registry;

import com.fasterxml.jackson.databind.ObjectMapper;
import com.federated.fl_platform_api.model.ArtifactKind;
import com.federated.fl_platform_api.model.ArtifactLineage;
import com.federated.fl_platform_api.model.LineageRelationship;
import com.federated.fl_platform_api.model.ModelArtifact;
import com.federated.fl_platform_api.repository.ArtifactBlobRepository;
import com.federated.fl_platform_api.repository.ArtifactLineageRepository;
import com.federated.fl_platform_api.repository.ModelArtifactRepository;
import com.federated.fl_platform_api.service.ArtifactBlobStore;
import com.federated.fl_platform_api.service.ArtifactRegistryService;
import org.junit.jupiter.api.Test;

import java.nio.charset.StandardCharsets;
import java.time.Instant;
import java.util.List;
import java.util.Optional;
import java.util.UUID;

import static org.assertj.core.api.Assertions.assertThat;
import static org.assertj.core.api.Assertions.assertThatThrownBy;
import static org.mockito.ArgumentMatchers.any;
import static org.mockito.ArgumentMatchers.eq;
import static org.mockito.Mockito.mock;
import static org.mockito.Mockito.never;
import static org.mockito.Mockito.verify;
import static org.mockito.Mockito.when;

class ArtifactRegistryServiceUnitTest {

    @Test
    void register_usesAtomicInsertIfAbsentForBlobMetadataInsteadOfExistsThenSave() {
        ArtifactBlobStore blobStore = mock(ArtifactBlobStore.class);
        ArtifactBlobRepository blobs = mock(ArtifactBlobRepository.class);
        ModelArtifactRepository artifacts = mock(ModelArtifactRepository.class);
        ArtifactLineageRepository lineage = mock(ArtifactLineageRepository.class);

        ArtifactRegistryService service = new ArtifactRegistryService(
                blobStore, blobs, artifacts, lineage, new ObjectMapper());

        byte[] content = "weights-bytes".getBytes(StandardCharsets.UTF_8);
        String sha = "a".repeat(64);
        UUID orgId = UUID.randomUUID();
        UUID projectId = UUID.randomUUID();
        UUID runId = UUID.randomUUID();

        when(artifacts.findByRunIdAndKind(runId, ArtifactKind.FULL_CHECKPOINT)).thenReturn(Optional.empty());
        when(artifacts.findFirstByProjectIdAndKindOrderByCreatedAtDesc(projectId, ArtifactKind.FULL_CHECKPOINT))
                .thenReturn(Optional.empty());
        when(blobStore.put(content)).thenReturn(sha);
        when(blobStore.backendId()).thenReturn("LOCAL_FS");
        when(blobs.insertIfAbsent(eq(sha), eq("LOCAL_FS"), eq((long) content.length), any(Instant.class)))
                .thenReturn(1);
        when(artifacts.save(any(ModelArtifact.class))).thenAnswer(inv -> {
            ModelArtifact a = inv.getArgument(0);
            a.setId(UUID.randomUUID());
            return a;
        });

        ModelArtifact saved = service.register(
                orgId, projectId, runId, content, ArtifactKind.FULL_CHECKPOINT, "CNN", null, null, null);

        assertThat(saved.getBlobSha256()).isEqualTo(sha);
        verify(blobs).insertIfAbsent(eq(sha), eq("LOCAL_FS"), eq((long) content.length), any(Instant.class));
        verify(blobs, never()).existsById(any());
        verify(blobs, never()).save(any());
    }

    @Test
    void register_loraAdapterWithPriorHeadAndDpTrace_createsBaseRefAndLineageEdges() {
        ArtifactBlobStore blobStore = mock(ArtifactBlobStore.class);
        ArtifactBlobRepository blobs = mock(ArtifactBlobRepository.class);
        ModelArtifactRepository artifacts = mock(ModelArtifactRepository.class);
        ArtifactLineageRepository lineage = mock(ArtifactLineageRepository.class);

        ArtifactRegistryService service = new ArtifactRegistryService(
                blobStore, blobs, artifacts, lineage, new ObjectMapper());

        UUID orgId = UUID.randomUUID();
        UUID projectId = UUID.randomUUID();
        UUID runId = UUID.randomUUID();
        UUID priorId = UUID.randomUUID();
        UUID baseId = UUID.randomUUID();

        ModelArtifact prior = new ModelArtifact();
        prior.setId(priorId);
        ModelArtifact baseRef = new ModelArtifact();
        baseRef.setId(baseId);

        byte[] adapterBytes = "lora-weights".getBytes(StandardCharsets.UTF_8);
        String adapterSha = "b".repeat(64);
        String manifestSha = "c".repeat(64);

        when(artifacts.findByRunIdAndKind(runId, ArtifactKind.LORA_ADAPTER)).thenReturn(Optional.empty());
        when(artifacts.findFirstByProjectIdAndKindOrderByCreatedAtDesc(projectId, ArtifactKind.LORA_ADAPTER))
                .thenReturn(Optional.of(prior));
        when(artifacts.findFirstByOrgIdAndBaseModelRefAndKind(orgId, "Qwen/Qwen2.5-0.5B", ArtifactKind.BASE_REF))
                .thenReturn(Optional.empty())
                .thenReturn(Optional.of(baseRef));
        when(blobStore.put(adapterBytes)).thenReturn(adapterSha);
        when(blobStore.put(org.mockito.ArgumentMatchers.argThat(b -> b != adapterBytes))).thenReturn(manifestSha);
        when(blobStore.backendId()).thenReturn("LOCAL_FS");
        when(artifacts.save(any(ModelArtifact.class))).thenAnswer(inv -> {
            ModelArtifact a = inv.getArgument(0);
            a.setId(UUID.randomUUID());
            return a;
        });

        ModelArtifact saved = service.register(
                orgId, projectId, runId, adapterBytes, ArtifactKind.LORA_ADAPTER,
                "LLM_LORA", "Qwen/Qwen2.5-0.5B", "Apache-2.0",
                "{\"dp\":{\"enabled\":true,\"accounted_epsilon\":3.5,\"delta\":1e-5}}");

        assertThat(saved.getBlobSha256()).isEqualTo(adapterSha);
        verify(blobs).insertIfAbsent(eq(adapterSha), eq("LOCAL_FS"), eq((long) adapterBytes.length), any());
        verify(blobs).insertIfAbsent(eq(manifestSha), eq("LOCAL_FS"), any(Long.class), any());
        verify(artifacts).insertBaseRefIfAbsent(any(), eq(orgId), eq(manifestSha),
                eq("Qwen/Qwen2.5-0.5B"), eq("Apache-2.0"), any());
        verify(lineage).save(org.mockito.ArgumentMatchers.argThat(e ->
                e.getRelationship() == LineageRelationship.ADAPTER_OF && e.getParentId().equals(baseId)));
        verify(lineage).save(org.mockito.ArgumentMatchers.argThat(e ->
                e.getRelationship() == LineageRelationship.CONTINUED_FROM && e.getParentId().equals(priorId)));
    }

    @Test
    void register_enforcesValidationIdempotencyAndLineageChain() {
        ArtifactBlobStore blobStore = mock(ArtifactBlobStore.class);
        ArtifactBlobRepository blobs = mock(ArtifactBlobRepository.class);
        ModelArtifactRepository artifacts = mock(ModelArtifactRepository.class);
        ArtifactLineageRepository lineage = mock(ArtifactLineageRepository.class);

        ArtifactRegistryService service = new ArtifactRegistryService(
                blobStore, blobs, artifacts, lineage, new ObjectMapper());

        UUID orgId = UUID.randomUUID();
        UUID runId = UUID.randomUUID();
        byte[] bytes = "x".getBytes(StandardCharsets.UTF_8);

        assertThatThrownBy(() -> service.register(orgId, null, runId, bytes, ArtifactKind.LORA_ADAPTER,
                "LLM_LORA", " ", null, null))
                .isInstanceOf(IllegalArgumentException.class);
        assertThatThrownBy(() -> service.register(orgId, null, runId, bytes, ArtifactKind.FULL_CHECKPOINT,
                "CNN", null, null, "{\"dp\":{\"enabled\":true}}"))
                .isInstanceOf(IllegalArgumentException.class);

        ModelArtifact existing = new ModelArtifact();
        existing.setId(UUID.randomUUID());
        when(artifacts.findByRunIdAndKind(runId, ArtifactKind.FULL_CHECKPOINT)).thenReturn(Optional.of(existing));
        assertThat(service.register(orgId, null, runId, bytes, ArtifactKind.FULL_CHECKPOINT,
                "CNN", null, null, "not-json")).isSameAs(existing);

        UUID rootId = UUID.randomUUID();
        UUID childId = UUID.randomUUID();
        ModelArtifact rootArt = new ModelArtifact();
        rootArt.setId(rootId);
        ModelArtifact childArt = new ModelArtifact();
        childArt.setId(childId);
        when(lineage.findByChildId(childId)).thenReturn(List.of(
                new ArtifactLineage(childId, rootId, LineageRelationship.CONTINUED_FROM, Instant.now())));
        when(lineage.findByChildId(rootId)).thenReturn(List.of());
        when(artifacts.findById(rootId)).thenReturn(Optional.of(rootArt));
        when(artifacts.findById(childId)).thenReturn(Optional.of(childArt));

        assertThat(service.getLineageChain(childId)).containsExactly(rootArt, childArt);
    }
}
