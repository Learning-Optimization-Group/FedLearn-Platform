package com.federated.fl_platform_api.repository;

import com.federated.fl_platform_api.model.DpReleaseLedgerEntry;
import org.springframework.data.jpa.repository.JpaRepository;
import org.springframework.data.jpa.repository.Query;
import org.springframework.data.repository.query.Param;

import java.util.Collection;
import java.util.List;
import java.util.Optional;
import java.util.UUID;

public interface DpReleaseLedgerRepository extends JpaRepository<DpReleaseLedgerEntry, UUID> {
    List<DpReleaseLedgerEntry> findByRunIdOrderByServerRoundAsc(UUID runId);
    Optional<DpReleaseLedgerEntry> findByRunIdAndServerRound(UUID runId, int serverRound);
    boolean existsByRunId(UUID runId);

    @Query("SELECT e.runId, MAX(e.epsilonSpent) FROM DpReleaseLedgerEntry e WHERE e.runId IN :runIds GROUP BY e.runId")
    List<Object[]> maxEpsilonSpentByRunIdIn(@Param("runIds") Collection<UUID> runIds);
}
