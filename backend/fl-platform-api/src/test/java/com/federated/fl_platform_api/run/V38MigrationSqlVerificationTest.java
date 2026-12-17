package com.federated.fl_platform_api.run;

import com.federated.fl_platform_api.model.DpReleaseLedgerEntry;
import com.federated.fl_platform_api.model.Project;
import com.federated.fl_platform_api.model.Run;
import jakarta.persistence.Column;
import jakarta.persistence.Table;
import org.junit.jupiter.api.Test;

import java.io.InputStream;
import java.lang.reflect.Field;
import java.nio.charset.StandardCharsets;
import java.util.Arrays;
import java.util.Set;
import java.util.stream.Collectors;

import static org.assertj.core.api.Assertions.assertThat;

/**
 * Pure SQL sanity and JPA entity-to-DDL parity verification for
 * {@code V38__robust_dp_and_strategy_settings.sql} (executes without Docker).
 */
class V38MigrationSqlVerificationTest {

    private static final String RESOURCE_PATH = "db/migration/V38__robust_dp_and_strategy_settings.sql";

    private String loadSql() throws Exception {
        try (InputStream in = Thread.currentThread().getContextClassLoader().getResourceAsStream(RESOURCE_PATH)) {
            assertThat(in).as("Migration resource %s must exist on classpath", RESOURCE_PATH).isNotNull();
            return new String(in.readAllBytes(), StandardCharsets.UTF_8);
        }
    }

    @Test
    void sqlScript_hasBalancedSyntaxAndRequiredStatements() throws Exception {
        String sql = loadSql();
        assertThat(sql).isNotBlank();

        int depth = 0;
        for (int i = 0; i < sql.length(); i++) {
            char ch = sql.charAt(i);
            if (ch == '(') depth++;
            if (ch == ')') depth--;
            assertThat(depth).as("Unmatched ')' at offset %d", i).isGreaterThanOrEqualTo(0);
        }
        assertThat(depth).as("Unclosed '(' in %s", RESOURCE_PATH).isZero();

        String normalized = sql.replaceAll("\\s+", " ");
        assertThat(normalized)
                .contains("ALTER TABLE runs ADD COLUMN dp_accountant VARCHAR(16);")
                .contains("ALTER TABLE runs ADD COLUMN dp_adjacency VARCHAR(16);")
                .contains("ALTER TABLE runs ADD COLUMN dp_noise_multiplier DOUBLE PRECISION;")
                .contains("ALTER TABLE runs ADD COLUMN dp_sampling_rate DOUBLE PRECISION;")
                .contains("ALTER TABLE runs ADD COLUMN dp_allow_sampled_opt_in BOOLEAN NOT NULL DEFAULT FALSE;")
                .contains("ALTER TABLE runs ADD COLUMN strict_dp_ledger BOOLEAN NOT NULL DEFAULT FALSE;")
                .contains("ALTER TABLE runs ADD COLUMN proximal_mu DOUBLE PRECISION;")
                .contains("ALTER TABLE runs ADD COLUMN server_learning_rate DOUBLE PRECISION;")
                .contains("ALTER TABLE runs DROP CONSTRAINT chk_runs_robust_settings_only_for_robust;")
                .contains("strategy = 'ADFedAdam'")
                .contains("CREATE TABLE dp_release_ledger")
                .contains("REFERENCES runs(id) ON DELETE CASCADE")
                .contains("CONSTRAINT uq_dp_release_ledger_run_round UNIQUE (run_id, server_round)")
                .contains("ALTER TABLE projects ADD COLUMN dp_consumed_epsilon DOUBLE PRECISION NOT NULL DEFAULT 0;")
                .contains("CREATE INDEX idx_dp_release_ledger_run_id ON dp_release_ledger(run_id);");
    }

    @Test
    void sqlScript_declaresAllCheckConstraints() throws Exception {
        String sql = loadSql();
        for (String constraint : Set.of(
                "chk_runs_dp_accountant",
                "chk_runs_dp_adjacency",
                "chk_runs_dp_noise_multiplier",
                "chk_runs_dp_sampling_rate",
                "chk_runs_proximal_mu",
                "chk_runs_server_learning_rate",
                "chk_runs_robust_settings_only_for_robust",
                "chk_dp_release_ledger_accountant",
                "chk_dp_release_ledger_adjacency",
                "chk_dp_release_ledger_eps",
                "chk_dp_release_ledger_delta",
                "chk_dp_release_ledger_z",
                "chk_dp_release_ledger_clip",
                "chk_dp_release_ledger_q",
                "chk_projects_dp_consumed_epsilon")) {
            assertThat(sql).contains(constraint);
        }
    }

    @Test
    void jpaEntities_matchV38ColumnsAndTableName() throws Exception {
        String sql = loadSql();

        Table ledgerTable = DpReleaseLedgerEntry.class.getAnnotation(Table.class);
        assertThat(ledgerTable).isNotNull();
        assertThat(ledgerTable.name()).isEqualTo("dp_release_ledger");

        Set<String> ledgerColumns = Arrays.stream(DpReleaseLedgerEntry.class.getDeclaredFields())
                .map(f -> f.getAnnotation(Column.class))
                .filter(c -> c != null && !c.name().isEmpty())
                .map(Column::name)
                .collect(Collectors.toSet());
        assertThat(ledgerColumns).containsExactlyInAnyOrder(
                "run_id", "server_round", "accountant", "adjacency",
                "epsilon_spent", "delta", "noise_multiplier", "clip_norm",
                "sampling_rate", "strict_ledger", "released_at");
        for (String col : ledgerColumns) {
            assertThat(sql).contains(col);
        }

        for (String runField : Set.of(
                "dpAccountant", "dpAdjacency", "dpNoiseMultiplier", "dpSamplingRate",
                "dpAllowSampledOptIn", "strictDpLedger", "proximalMu", "serverLearningRate")) {
            Field f = Run.class.getDeclaredField(runField);
            Column col = f.getAnnotation(Column.class);
            assertThat(col).isNotNull();
            assertThat(sql).contains("ALTER TABLE runs ADD COLUMN " + col.name());
        }

        Column consumed = Project.class.getDeclaredField("dpConsumedEpsilon").getAnnotation(Column.class);
        assertThat(consumed).isNotNull();
        assertThat(consumed.name()).isEqualTo("dp_consumed_epsilon");
        assertThat(sql).contains("ALTER TABLE projects ADD COLUMN dp_consumed_epsilon");
    }
}
