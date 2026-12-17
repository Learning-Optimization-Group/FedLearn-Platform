package com.federated.fl_platform_api.repository;

import com.federated.fl_platform_api.model.ArtifactBlob;
import org.springframework.data.jpa.repository.JpaRepository;
import org.springframework.data.jpa.repository.Modifying;
import org.springframework.data.jpa.repository.Query;
import org.springframework.data.repository.query.Param;

import java.time.Instant;

/** Content-addressed blob metadata, keyed by sha256 (the dedup layer). */
public interface ArtifactBlobRepository extends JpaRepository<ArtifactBlob, String> {

    /**
     * Atomically record blob metadata if absent so concurrent identical uploads never fail on the
     * primary-key constraint. Returns rows inserted (1 = inserted, 0 = already present).
     */
    @Modifying(flushAutomatically = true)
    @Query(value = "INSERT INTO artifact_blobs (sha256, backend, size_bytes, created_at) "
            + "VALUES (:sha256, :backend, :sizeBytes, :createdAt) "
            + "ON CONFLICT (sha256) DO NOTHING",
            nativeQuery = true)
    int insertIfAbsent(@Param("sha256") String sha256,
                       @Param("backend") String backend,
                       @Param("sizeBytes") long sizeBytes,
                       @Param("createdAt") Instant createdAt);

    /** Count metadata rows in artifact_blobs with no referencing model_artifacts row. */
    @Query(value = "SELECT COUNT(*) FROM artifact_blobs b "
            + "WHERE NOT EXISTS (SELECT 1 FROM model_artifacts m WHERE m.blob_sha256 = b.sha256)",
            nativeQuery = true)
    long countUnreferencedBlobs();

    /** Delete orphan metadata rows not referenced by any model_artifacts row. */
    @Modifying(flushAutomatically = true, clearAutomatically = true)
    @Query(value = "DELETE FROM artifact_blobs b "
            + "WHERE NOT EXISTS (SELECT 1 FROM model_artifacts m WHERE m.blob_sha256 = b.sha256)",
            nativeQuery = true)
    int deleteUnreferencedBlobs();

    /** Count orphan metadata rows created at or before {@code cutoff}. */
    @Query(value = "SELECT COUNT(*) FROM artifact_blobs b "
            + "WHERE b.created_at <= :cutoff "
            + "AND NOT EXISTS (SELECT 1 FROM model_artifacts m WHERE m.blob_sha256 = b.sha256)",
            nativeQuery = true)
    long countUnreferencedOlderThan(@Param("cutoff") Instant cutoff);

    /** Delete orphan metadata rows created at or before {@code cutoff}. */
    @Modifying(flushAutomatically = true, clearAutomatically = true)
    @Query(value = "DELETE FROM artifact_blobs b "
            + "WHERE b.created_at <= :cutoff "
            + "AND NOT EXISTS (SELECT 1 FROM model_artifacts m WHERE m.blob_sha256 = b.sha256)",
            nativeQuery = true)
    int deleteUnreferencedOlderThan(@Param("cutoff") Instant cutoff);
}
