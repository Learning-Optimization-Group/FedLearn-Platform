package com.federated.fl_platform_api.registry;

import com.federated.fl_platform_api.repository.ArtifactBlobRepository;
import com.federated.fl_platform_api.repository.ModelArtifactRepository;
import com.federated.fl_platform_api.service.LocalFsArtifactBlobStore;
import org.junit.jupiter.api.Test;
import org.junit.jupiter.api.io.TempDir;
import org.mockito.ArgumentCaptor;

import java.io.InputStream;
import java.nio.charset.StandardCharsets;
import java.nio.file.Files;
import java.nio.file.Path;
import java.nio.file.attribute.FileTime;
import java.time.Duration;
import java.time.Instant;
import java.util.Set;

import static org.assertj.core.api.Assertions.assertThat;
import static org.assertj.core.api.Assertions.assertThatThrownBy;
import static org.mockito.ArgumentMatchers.any;
import static org.mockito.Mockito.mock;
import static org.mockito.Mockito.never;
import static org.mockito.Mockito.verify;
import static org.mockito.Mockito.when;

class LocalFsArtifactBlobStoreTest {

    private LocalFsArtifactBlobStore store(Path root) {
        return new LocalFsArtifactBlobStore(root.toString());
    }

    private static Path blobPath(Path root, String key) {
        return root.resolve(key.substring(0, 2)).resolve(key.substring(2, 4)).resolve(key);
    }

    @Test
    void put_returns_the_content_sha256_and_get_round_trips(@TempDir Path root) {
        LocalFsArtifactBlobStore s = store(root);
        byte[] content = "hello".getBytes(StandardCharsets.UTF_8);

        String key = s.put(content);

        // sha256("hello") — proves the store keys on the CONTENT's hash, not anything caller-supplied.
        assertThat(key).isEqualTo("2cf24dba5fb0a30e26e83b2ac5b9e29e1b161e5c1fa7425e73043362938b9824");
        assertThat(s.exists(key)).isTrue();
        assertThat(s.get(key)).isEqualTo(content);
    }

    @Test
    void put_is_idempotent_write_once(@TempDir Path root) {
        LocalFsArtifactBlobStore s = store(root);
        byte[] content = "some model bytes".getBytes(StandardCharsets.UTF_8);

        String k1 = s.put(content);
        String k2 = s.put(content); // identical bytes: no exception, same key — this IS dedup

        assertThat(k2).isEqualTo(k1);
        assertThat(s.get(k1)).isEqualTo(content);
    }

    @Test
    void different_content_gets_different_keys(@TempDir Path root) {
        LocalFsArtifactBlobStore s = store(root);
        assertThat(s.put("a".getBytes(StandardCharsets.UTF_8)))
                .isNotEqualTo(s.put("b".getBytes(StandardCharsets.UTF_8)));
    }

    @Test
    void get_unknown_key_throws(@TempDir Path root) {
        LocalFsArtifactBlobStore s = store(root);
        assertThatThrownBy(() -> s.get("0".repeat(64))).isInstanceOf(RuntimeException.class);
    }

    @Test
    void malformed_key_is_rejected(@TempDir Path root) {
        LocalFsArtifactBlobStore s = store(root);
        assertThatThrownBy(() -> s.exists("not-a-hash")).isInstanceOf(IllegalArgumentException.class);
    }

    // BA-11: content-addressing integrity on READ — a corrupted/tampered blob must never be served as
    // the right bytes under the right id.
    @Test
    void get_fails_loud_when_the_stored_blob_is_corrupted_on_disk(@TempDir Path root) throws Exception {
        LocalFsArtifactBlobStore s = store(root);
        byte[] content = "trusted model bytes".getBytes(StandardCharsets.UTF_8);
        String key = s.put(content);

        // Overwrite the on-disk blob at its content-addressed path (bit-rot / swapped file).
        Files.write(blobPath(root, key), "TAMPERED".getBytes(StandardCharsets.UTF_8));

        assertThatThrownBy(() -> s.get(key))
                .isInstanceOf(IllegalStateException.class)
                .hasMessageContaining("integrity check failed");
    }

    @Test
    void verifyAndSize_and_openStream_verifyBytesWithoutTampering(@TempDir Path root) throws Exception {
        LocalFsArtifactBlobStore s = store(root);
        byte[] content = "streaming-model-payload".getBytes(StandardCharsets.UTF_8);
        String key = s.put(content);

        assertThat(s.verifyAndSize(key)).isEqualTo(content.length);
        try (InputStream in = s.openStream(key)) {
            assertThat(in.readAllBytes()).isEqualTo(content);
        }

        Files.write(blobPath(root, key), "CORRUPT".getBytes(StandardCharsets.UTF_8));
        assertThatThrownBy(() -> s.verifyAndSize(key))
                .isInstanceOf(IllegalStateException.class)
                .hasMessageContaining("integrity check failed");
        try (InputStream tampered = s.openStream(key)) {
            assertThatThrownBy(tampered::readAllBytes)
                    .isInstanceOf(IllegalStateException.class)
                    .hasMessageContaining("integrity check failed");
        }
    }

    @Test
    void purgeUnreferencedBlobs_dryRunAndLiveSweep_respectsReferencedSetAndPrunesDirs(@TempDir Path root)
            throws Exception {
        ModelArtifactRepository artifactRepo = mock(ModelArtifactRepository.class);
        ArtifactBlobRepository blobRepo = mock(ArtifactBlobRepository.class);
        LocalFsArtifactBlobStore s = new LocalFsArtifactBlobStore(root.toString(), artifactRepo, blobRepo);

        byte[] keepBytes = "kept-weights".getBytes(StandardCharsets.UTF_8);
        byte[] orphanBytes = "orphan-weights".getBytes(StandardCharsets.UTF_8);
        String keepKey = s.put(keepBytes);
        String orphanKey = s.put(orphanBytes);

        // Backdate orphan mtime past the default 15-minute grace window so it is eligible for GC.
        Instant pastGrace = Instant.now().minus(Duration.ofMinutes(20));
        Files.setLastModifiedTime(blobPath(root, orphanKey), FileTime.from(pastGrace));

        when(artifactRepo.findAllReferencedBlobSha256s()).thenReturn(Set.of(keepKey));
        when(blobRepo.countUnreferencedOlderThan(any(Instant.class))).thenReturn(1L);
        when(blobRepo.deleteUnreferencedOlderThan(any(Instant.class))).thenReturn(1);

        LocalFsArtifactBlobStore.GcResult dry = s.purgeUnreferencedBlobs(true);
        assertThat(dry.dryRun()).isTrue();
        assertThat(dry.scannedBlobs()).isEqualTo(2);
        assertThat(dry.orphanBlobs()).isEqualTo(1);
        assertThat(dry.reclaimedBytes()).isEqualTo(orphanBytes.length);
        assertThat(dry.purgedDbRows()).isEqualTo(1L);
        assertThat(dry.purgedSha256s()).containsExactly(orphanKey);
        assertThat(s.exists(orphanKey)).isTrue();
        verify(blobRepo, never()).deleteUnreferencedOlderThan(any(Instant.class));

        LocalFsArtifactBlobStore.GcResult live = s.purgeUnreferencedBlobs(false);
        assertThat(live.dryRun()).isFalse();
        assertThat(live.orphanBlobs()).isEqualTo(1);
        assertThat(live.purgedDbRows()).isEqualTo(1L);
        assertThat(s.exists(orphanKey)).isFalse();
        assertThat(s.exists(keepKey)).isTrue();
        assertThat(Files.exists(blobPath(root, orphanKey).getParent())).isFalse();

        ArgumentCaptor<Instant> cutoffCaptor = ArgumentCaptor.forClass(Instant.class);
        verify(blobRepo).deleteUnreferencedOlderThan(cutoffCaptor.capture());
        assertThat(cutoffCaptor.getValue()).isBefore(Instant.now().minus(Duration.ofMinutes(14)));
    }

    @Test
    void purgeUnreferencedBlobs_sparesFreshInFlightOrphanInsideGraceWindow(@TempDir Path root) throws Exception {
        ModelArtifactRepository artifactRepo = mock(ModelArtifactRepository.class);
        ArtifactBlobRepository blobRepo = mock(ArtifactBlobRepository.class);
        LocalFsArtifactBlobStore s = new LocalFsArtifactBlobStore(
                root.toString(), artifactRepo, blobRepo, Duration.ofMinutes(15));

        byte[] freshOrphanBytes = "fresh-inflight-weights".getBytes(StandardCharsets.UTF_8);
        byte[] agedOrphanBytes = "aged-orphan-weights".getBytes(StandardCharsets.UTF_8);
        String freshOrphanKey = s.put(freshOrphanBytes);
        String agedOrphanKey = s.put(agedOrphanBytes);

        Files.setLastModifiedTime(
                blobPath(root, agedOrphanKey),
                FileTime.from(Instant.now().minus(Duration.ofMinutes(20))));

        when(artifactRepo.findAllReferencedBlobSha256s()).thenReturn(Set.of());
        when(blobRepo.countUnreferencedOlderThan(any(Instant.class))).thenReturn(1L);
        when(blobRepo.deleteUnreferencedOlderThan(any(Instant.class))).thenReturn(1);

        LocalFsArtifactBlobStore.GcResult dry = s.purgeUnreferencedBlobs(true);
        assertThat(dry.scannedBlobs()).isEqualTo(2);
        assertThat(dry.orphanBlobs()).isEqualTo(1);
        assertThat(dry.purgedSha256s()).containsExactly(agedOrphanKey);

        LocalFsArtifactBlobStore.GcResult live = s.purgeUnreferencedBlobs(false);
        assertThat(live.orphanBlobs()).isEqualTo(1);
        assertThat(live.purgedSha256s()).containsExactly(agedOrphanKey);
        assertThat(s.exists(agedOrphanKey)).isFalse();
        assertThat(s.exists(freshOrphanKey)).isTrue();
        assertThat(Files.exists(blobPath(root, freshOrphanKey).getParent())).isTrue();
    }

    @Test
    void put_dedupHitRefreshesMtime_soAgedOrphanSurvivesGc(@TempDir Path root) throws Exception {
        LocalFsArtifactBlobStore s = new LocalFsArtifactBlobStore(
                root.toString(), null, null, Duration.ofMinutes(15));

        byte[] payload = "reused-checkpoint-bytes".getBytes(StandardCharsets.UTF_8);
        String key = s.put(payload);
        Path target = blobPath(root, key);

        Instant oldTime = Instant.now().minus(Duration.ofMinutes(30));
        Files.setLastModifiedTime(target, FileTime.from(oldTime));

        // Second upload of identical bytes refreshes mtime back to now.
        String dedupKey = s.put(payload);
        assertThat(dedupKey).isEqualTo(key);
        Instant refreshedMtime = Files.getLastModifiedTime(target).toInstant();
        assertThat(refreshedMtime).isAfter(Instant.now().minus(Duration.ofMinutes(1)));

        LocalFsArtifactBlobStore.GcResult gc = s.purgeUnreferencedBlobs(Set.of(), false);
        assertThat(gc.orphanBlobs()).isZero();
        assertThat(s.exists(key)).isTrue();
    }

    @Test
    void purgeUnreferencedBlobs_handlesMissingRootNonHexFilesAndValidation(@TempDir Path root) throws Exception {
        Path nonexistent = root.resolve("missing");
        LocalFsArtifactBlobStore s = store(nonexistent);
        assertThat(s.purgeUnreferencedBlobs(Set.of(), false))
                .isEqualTo(new LocalFsArtifactBlobStore.GcResult(false, 0, 0, 0L, 0L, java.util.List.of()));

        assertThatThrownBy(() -> s.purgeUnreferencedBlobs(false))
                .isInstanceOf(IllegalStateException.class)
                .hasMessageContaining("ModelArtifactRepository is required");

        assertThatThrownBy(() -> new LocalFsArtifactBlobStore(
                root.toString(), null, null, Duration.ofSeconds(-1)))
                .isInstanceOf(IllegalArgumentException.class);

        LocalFsArtifactBlobStore withFiles = store(root);
        Files.writeString(root.resolve(".tmp-leftover.blob"), "tmp");
        LocalFsArtifactBlobStore.GcResult res = withFiles.purgeUnreferencedBlobs(Set.of(), false);
        assertThat(res.scannedBlobs()).isZero();
        assertThat(res.orphanBlobs()).isZero();
    }
}
