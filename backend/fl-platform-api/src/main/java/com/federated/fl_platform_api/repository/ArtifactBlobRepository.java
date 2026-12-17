package com.federated.fl_platform_api.repository;

import com.federated.fl_platform_api.model.ArtifactBlob;
import org.springframework.data.jpa.repository.JpaRepository;
import org.springframework.data.jpa.repository.Modifying;
import org.springframework.data.jpa.repository.Query;

/** Content-addressed blob metadata, keyed by sha256 (the dedup layer). */
public interface ArtifactBlobRepository extends JpaRepository<ArtifactBlob, String> {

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
}
