package com.federated.fl_platform_api.run;

import com.federated.fl_platform_api.exception.ProjectStateException;
import com.federated.fl_platform_api.exception.ResourceNotFoundException;
import com.federated.fl_platform_api.model.*;
import com.federated.fl_platform_api.repository.*;
import com.federated.fl_platform_api.security.ConnectionTokenService;
import com.federated.fl_platform_api.security.FlClientCertificateAuthority;
import com.federated.fl_platform_api.service.AuthorizationService;
import com.federated.fl_platform_api.security.OrgScope;
import com.federated.fl_platform_api.service.RunService;
import org.junit.jupiter.api.BeforeEach;
import org.junit.jupiter.api.Test;
import org.junit.jupiter.api.extension.ExtendWith;
import org.mockito.*;
import org.mockito.junit.jupiter.MockitoExtension;
import org.springframework.security.access.AccessDeniedException;
import org.springframework.test.util.ReflectionTestUtils;

import java.util.UUID;

import static org.junit.jupiter.api.Assertions.*;
import static org.mockito.ArgumentMatchers.any;
import static org.mockito.Mockito.*;

@ExtendWith(MockitoExtension.class)
class RunServiceTest {

    @Mock RunRepository runRepository;
    @Mock RunEnrollmentRepository enrollmentRepository;
    @Mock ProjectRepository projectRepository;
    @Mock ProjectMembershipRepository membershipRepository;
    @Mock AuthorizationService authz;
    @Mock OrgScope orgScope;
    @Mock ConnectionTokenService tokenService;
    @Mock FlClientCertificateAuthority clientCa;
    @Mock com.federated.fl_platform_api.security.FlServerCertificate serverCert;
    @Mock jakarta.persistence.EntityManager entityManager;

    @Mock com.federated.fl_platform_api.contract.ExecutionContractStore contractStore;

    @InjectMocks RunService runService;

    @BeforeEach
    void injectValues() {
        ReflectionTestUtils.setField(runService, "grpcHost", "localhost");
        lenient().when(authz.isInOrgScope(any())).thenReturn(true);
        lenient().when(contractStore.read(any())).thenReturn(contractView(
                com.federated.fl_platform_api.contract.ContractState.LEGACY_ONLY));
    }

    private static com.federated.fl_platform_api.contract.ContractView contractView(
            com.federated.fl_platform_api.contract.ContractState state) {
        return new com.federated.fl_platform_api.contract.ContractView(state, null, null, null, null, null);
    }

    private Project project(UUID id) {
        Project p = new Project();
        p.setId(id);
        p.setModelType("CNN");
        p.setModelName("net");
        return p;
    }

    @Test
    void createForStart_recordsTheIntentFromTheProjectAndTheEffectiveDeploymentSettings() {
        when(runRepository.save(any(Run.class))).thenAnswer(inv -> inv.getArgument(0));
        when(serverCert.tlsRequired()).thenReturn(true);
        ReflectionTestUtils.setField(runService, "clientAuthRequired", true);
        ReflectionTestUtils.setField(runService, "roundTimeoutSeconds", 900.0);
        Project p = project(UUID.randomUUID());

        Run run = runService.createForStart(p, "FedAvg", 5, 2, 2);

        // A run started without naming a data source trains the recipe's fixture (V30).
        assertEquals(java.util.Optional.of(com.federated.fl_platform_api.model.RunIntent.capture(p, true, true, 900_000L,
                        com.federated.fl_platform_api.model.TrainingDataSource.FIXTURE)),
                run.getIntent());
    }

    @Test
    void createForStart_recordsARunOnParticipantsOwnData() {
        when(runRepository.save(any(Run.class))).thenAnswer(inv -> inv.getArgument(0));
        ReflectionTestUtils.setField(runService, "roundTimeoutSeconds", 900.0);

        Run run = runService.createForStart(project(UUID.randomUUID()), "FedAvg", 5, 2, 2, null, null,
                com.federated.fl_platform_api.model.TrainingDataSource.LOCAL_SNAPSHOT);

        assertEquals(com.federated.fl_platform_api.model.TrainingDataSource.LOCAL_SNAPSHOT,
                run.getIntent().orElseThrow().dataSource());
    }

    @Test
    void createForStart_buildsStartingRunWithSeedAndRecipe() {
        UUID pid = UUID.randomUUID();
        Project p = project(pid);
        when(runRepository.save(any(Run.class))).thenAnswer(inv -> {
            Run r = inv.getArgument(0);
            if (r.getId() == null) r.setId(UUID.randomUUID());
            return r;
        });

        Run run = runService.createForStart(p, "FedAvg", 5, 2, 4);

        assertEquals(RunStatus.STARTING, run.getStatus());
        assertEquals(4, run.getClientsPerRound());
        assertEquals("CNN", run.getRecipeKey());
        assertEquals(PartitioningMode.SHARDED, run.getPartitioningMode());
        assertNotNull(run.getSeed());
        assertNotNull(run.getCreatedAt());
    }

    @Test
    void markRunning_setsRunningHostPortAndStartedAt() {
        UUID rid = UUID.randomUUID();
        Run r = new Run();
        r.setId(rid);
        r.setStatus(RunStatus.STARTING);
        when(runRepository.lockById(rid)).thenReturn(java.util.Optional.of(r));
        when(runRepository.save(any(Run.class))).thenAnswer(i -> i.getArgument(0));

        runService.markRunning(rid, 50001);

        assertEquals(RunStatus.RUNNING, r.getStatus());
        assertEquals(50001, r.getServerPort());
        assertNotNull(r.getServerHost());
        assertNotNull(r.getStartedAt());
    }

    @Test
    void markFailed_setsFailedAndEndedAt() {
        UUID rid = UUID.randomUUID();
        Run r = new Run();
        r.setId(rid);
        r.setStatus(RunStatus.STARTING);
        r.setServerPort(50001);
        r.setServerPid(1234L);
        r.setProcessStartedAt(java.time.Instant.parse("2026-09-18T12:00:00Z"));
        r.setInternalTokenHash("old-token-hash");
        when(runRepository.lockById(rid)).thenReturn(java.util.Optional.of(r));
        when(runRepository.save(any(Run.class))).thenAnswer(i -> i.getArgument(0));

        runService.markFailed(rid);

        assertEquals(RunStatus.FAILED, r.getStatus());
        assertNotNull(r.getEndedAt());
        assertNull(r.getServerPort());
        assertNull(r.getServerPid());
        assertNull(r.getProcessStartedAt());
        assertNull(r.getInternalTokenHash());
    }

    @Test
    void markFailed_isNoOpOnAnAlreadyCompletedRun() {
        // Terminal status is write-once. A fast run reaches COMPLETED (its /finished callback fired)
        // and the start-probe catch — or the reconciler sweep — then calls markFailed; the terminal
        // guard must keep it COMPLETED, never revert to FAILED (the FAILED-clobbers-COMPLETED race).
        UUID rid = UUID.randomUUID();
        Run r = new Run();
        r.setId(rid);
        r.setStatus(RunStatus.COMPLETED);
        when(runRepository.lockById(rid)).thenReturn(java.util.Optional.of(r));

        runService.markFailed(rid);

        assertEquals(RunStatus.COMPLETED, r.getStatus(), "a completed run must not be reverted to FAILED");
        verify(runRepository, never()).save(any(Run.class));
    }

    @Test
    void markRunning_isNoOpOnAnAlreadyCompletedRun() {
        // Same race, the other eager writer: a fast run can reach COMPLETED before the start thread's
        // markRunning executes. markRunning must not revert a terminal run to RUNNING.
        UUID rid = UUID.randomUUID();
        Run r = new Run();
        r.setId(rid);
        r.setStatus(RunStatus.COMPLETED);
        when(runRepository.lockById(rid)).thenReturn(java.util.Optional.of(r));

        runService.markRunning(rid, 50001);

        assertEquals(RunStatus.COMPLETED, r.getStatus(), "a completed run must not be reverted to RUNNING");
        verify(runRepository, never()).save(any(Run.class));
    }

    @Test
    void getStatus_runningRunExposesEndpoint() {
        UUID rid = UUID.randomUUID();
        UUID pid = UUID.randomUUID();
        Run r = new Run();
        r.setId(rid); r.setProjectId(pid);
        r.setStatus(RunStatus.RUNNING); r.setServerHost("localhost"); r.setServerPort(50002);
        Project p = project(pid);
        User u = new User(); u.setId(7L);

        when(runRepository.findById(rid)).thenReturn(java.util.Optional.of(r));
        when(projectRepository.findById(pid)).thenReturn(java.util.Optional.of(p));
        when(authz.currentUser()).thenReturn(u);
        when(membershipRepository.findByIdProjectIdAndIdUserId(pid, 7L))
                .thenReturn(java.util.Optional.of(membership(p, u, MembershipRole.CLIENT)));

        var dto = runService.getStatus(rid);
        assertEquals("RUNNING", dto.getStatus());
        assertEquals("localhost:50002", dto.getGrpcEndpoint());
    }

    @Test
    void getStatus_pendingRunHidesEndpoint() {
        UUID rid = UUID.randomUUID();
        UUID pid = UUID.randomUUID();
        Run r = new Run();
        r.setId(rid); r.setProjectId(pid);
        r.setStatus(RunStatus.STARTING);
        Project p = project(pid);
        User u = new User(); u.setId(7L);

        when(runRepository.findById(rid)).thenReturn(java.util.Optional.of(r));
        when(projectRepository.findById(pid)).thenReturn(java.util.Optional.of(p));
        when(authz.currentUser()).thenReturn(u);
        when(membershipRepository.findByIdProjectIdAndIdUserId(pid, 7L))
                .thenReturn(java.util.Optional.of(membership(p, u, MembershipRole.CLIENT)));

        var dto = runService.getStatus(rid);
        assertEquals("STARTING", dto.getStatus());
        assertNull(dto.getGrpcEndpoint());
    }

    @Test
    void getStatus_nonParticipant_throwsNotFound() {
        UUID rid = UUID.randomUUID();
        UUID pid = UUID.randomUUID();
        Run r = new Run();
        r.setId(rid); r.setProjectId(pid);
        r.setStatus(RunStatus.RUNNING);

        // Project owned by user 2, caller is user 7 (stranger)
        Project p = project(pid);
        User owner = new User(); owner.setId(2L);
        p.setUser(owner);

        User stranger = new User(); stranger.setId(7L);

        when(runRepository.findById(rid)).thenReturn(java.util.Optional.of(r));
        when(projectRepository.findById(pid)).thenReturn(java.util.Optional.of(p));
        when(authz.currentUser()).thenReturn(stranger);
        when(membershipRepository.findByIdProjectIdAndIdUserId(pid, 7L))
                .thenReturn(java.util.Optional.empty());

        assertThrows(ResourceNotFoundException.class, () -> runService.getStatus(rid));
    }

    @Test
    void getStatus_memberRoleRejected() {
        UUID rid = UUID.randomUUID();
        UUID pid = UUID.randomUUID();
        Run r = new Run();
        r.setId(rid); r.setProjectId(pid);
        r.setStatus(RunStatus.RUNNING);

        // Project owned by user 2, caller is user 7 with MEMBER (not CLIENT) role
        Project p = project(pid);
        User owner = new User(); owner.setId(2L);
        p.setUser(owner);

        User member = new User(); member.setId(7L);

        when(runRepository.findById(rid)).thenReturn(java.util.Optional.of(r));
        when(projectRepository.findById(pid)).thenReturn(java.util.Optional.of(p));
        when(authz.currentUser()).thenReturn(member);
        when(membershipRepository.findByIdProjectIdAndIdUserId(pid, 7L))
                .thenReturn(java.util.Optional.of(membership(p, member, MembershipRole.MEMBER)));

        assertThrows(ResourceNotFoundException.class, () -> runService.getStatus(rid));
    }

    @Test
    void getStatus_unknownRun_throwsNotFound() {
        UUID rid = UUID.randomUUID();
        when(runRepository.findById(rid)).thenReturn(java.util.Optional.empty());

        assertThrows(ResourceNotFoundException.class, () -> runService.getStatus(rid));
    }

    @Test
    void getManifest_returnsAllFields() {
        UUID rid = UUID.randomUUID();
        UUID pid = UUID.randomUUID();

        Run r = new Run();
        r.setId(rid); r.setProjectId(pid);
        r.setStatus(RunStatus.RUNNING);
        r.setRecipeKey("CNN");
        r.setStrategy("FedAvg");
        r.setNumRounds(10);
        r.setClientsPerRound(4);
        r.setPartitioningMode(PartitioningMode.SHARDED);
        r.setSeed(42L);

        Project p = project(pid);
        User u = new User(); u.setId(7L);

        when(runRepository.findById(rid)).thenReturn(java.util.Optional.of(r));
        when(projectRepository.findById(pid)).thenReturn(java.util.Optional.of(p));
        when(authz.currentUser()).thenReturn(u);
        when(membershipRepository.findByIdProjectIdAndIdUserId(pid, 7L))
                .thenReturn(java.util.Optional.of(membership(p, u, MembershipRole.CLIENT)));

        var dto = runService.getManifest(rid);

        assertEquals("CNN", dto.getRecipeKey());
        assertEquals("FedAvg", dto.getStrategy());
        assertEquals(10, dto.getNumRounds());
        assertEquals(4, dto.getClientsPerRound());
        assertEquals("SHARDED", dto.getPartitioningMode());
        assertEquals(42L, dto.getSeed());
        assertEquals(rid, dto.getRunId());
        assertEquals(pid, dto.getProjectId());
    }

    // ─── execution contract v1 in the manifest ─────────────────────────────────

    private com.federated.fl_platform_api.dto.RunManifestDto manifestWith(
            com.federated.fl_platform_api.contract.ContractView view) {
        UUID rid = UUID.randomUUID();
        UUID pid = UUID.randomUUID();
        Run r = new Run();
        r.setId(rid); r.setProjectId(pid);
        r.setStatus(RunStatus.RUNNING);
        r.setRecipeKey("TINYNET_GOLDEN");
        r.setStrategy("FedAvg");
        r.setNumRounds(3);
        r.setClientsPerRound(4);
        r.setPartitioningMode(PartitioningMode.SHARDED);
        Project p = project(pid);
        User u = new User(); u.setId(7L);
        when(runRepository.findById(rid)).thenReturn(java.util.Optional.of(r));
        when(projectRepository.findById(pid)).thenReturn(java.util.Optional.of(p));
        when(authz.currentUser()).thenReturn(u);
        when(membershipRepository.findByIdProjectIdAndIdUserId(pid, 7L))
                .thenReturn(java.util.Optional.of(membership(p, u, MembershipRole.CLIENT)));
        when(contractStore.read(r)).thenReturn(view);
        return runService.getManifest(rid);
    }

    @Test
    void manifest_carriesAReadyContractAsProtoJsonWithItsId() throws Exception {
        java.nio.file.Path fixtures = java.nio.file.Path.of("..", "..", "framework", "tests", "fixtures",
                "execution_contract_v1");
        byte[] bytes = java.nio.file.Files.readAllBytes(fixtures.resolve("golden_tinynet_fedavg.binpb"));
        var contract = com.fedlearn.contract.v1.ExecutionContract.parseFrom(bytes);

        var dto = manifestWith(new com.federated.fl_platform_api.contract.ContractView(
                com.federated.fl_platform_api.contract.ContractState.READY, contract, bytes, "a".repeat(64),
                null, null));

        assertEquals("READY", dto.getContractState());
        assertEquals("a".repeat(64), dto.getContractId());
        var json = new com.fasterxml.jackson.databind.ObjectMapper();
        assertEquals(json.readTree(java.nio.file.Files.readString(fixtures.resolve("golden_tinynet_fedavg.json"))),
                dto.getExecutionContract());
        assertNull(dto.getContractUnavailableReason());
        assertEquals("TINYNET_GOLDEN", dto.getRecipeKey(), "legacy fields are still emitted");
    }

    @Test
    void manifest_reportsAPendingContractWithoutOne() {
        var dto = manifestWith(contractView(com.federated.fl_platform_api.contract.ContractState.PENDING));
        assertEquals("PENDING", dto.getContractState());
        assertNull(dto.getContractId());
        assertNull(dto.getExecutionContract());
    }

    @Test
    void manifest_reportsWhyNoContractIsAvailableButNotTheServerSideDetail() {
        var dto = manifestWith(new com.federated.fl_platform_api.contract.ContractView(
                com.federated.fl_platform_api.contract.ContractState.UNAVAILABLE, null, null, null,
                com.federated.fl_platform_api.contract.ContractUnavailableReason.STAGING_FAILED,
                "/var/models/run/loss.pte is missing"));
        assertEquals("UNAVAILABLE", dto.getContractState());
        assertEquals("STAGING_FAILED", dto.getContractUnavailableReason());
        assertNull(dto.getExecutionContract());
        assertFalse(new com.fasterxml.jackson.databind.ObjectMapper().valueToTree(dto).toString()
                .contains("/var/models"), "the server-side detail never reaches a client");
    }

    @Test
    void manifest_reportsALegacyRunAsLegacyOnly() {
        var dto = manifestWith(contractView(com.federated.fl_platform_api.contract.ContractState.LEGACY_ONLY));
        assertEquals("LEGACY_ONLY", dto.getContractState());
        assertNull(dto.getExecutionContract());
    }

    // ─── enroll tests ──────────────────────────────────────────────────────────

    private Run runningRun(UUID rid, UUID pid, int k, PartitioningMode mode) {
        Run r = new Run();
        r.setId(rid); r.setProjectId(pid);
        r.setStatus(RunStatus.RUNNING); r.setServerHost("localhost"); r.setServerPort(50005);
        r.setClientsPerRound(k); r.setPartitioningMode(mode);
        r.setStrategy("FedAvg"); r.setNumRounds(5); r.setRecipeKey("CNN");
        lenient().when(runRepository.findById(rid)).thenReturn(java.util.Optional.of(r));
        return r;
    }

    @Test
    void enroll_firstClientGetsPartitionZero() {
        UUID rid = UUID.randomUUID(); UUID pid = UUID.randomUUID();
        Project p = project(pid); User u = new User(); u.setId(7L);
        Run r = runningRun(rid, pid, 4, PartitioningMode.SHARDED);
        when(runRepository.lockById(rid)).thenReturn(java.util.Optional.of(r));
        when(projectRepository.findById(pid)).thenReturn(java.util.Optional.of(p));
        when(authz.currentUser()).thenReturn(u);
        when(membershipRepository.findByIdProjectIdAndIdUserId(pid, 7L))
                .thenReturn(java.util.Optional.of(membership(p, u, MembershipRole.CLIENT)));
        when(enrollmentRepository.findByIdRunIdAndIdUserId(rid, 7L)).thenReturn(java.util.Optional.empty());
        when(enrollmentRepository.maxPartitionIdForRun(rid)).thenReturn(-1);
        when(enrollmentRepository.save(any(RunEnrollment.class))).thenAnswer(i -> i.getArgument(0));
        when(tokenService.mint(any(), anyLong())).thenReturn(
                new ConnectionTokenService.Minted("tok", java.time.Instant.now().plusSeconds(120)));

        var dto = runService.enroll(rid);
        assertEquals(0, dto.getPartitionId());
        assertEquals("localhost:50005", dto.getGrpcEndpoint());
        assertEquals("tok", dto.getConnectionToken());
        assertEquals("SHARD", dto.getClientKind());
        assertNotNull(dto.getManifest());
        // SE-12: cert issuance is OFF by default -> the enrollment carries no client cert/key.
        assertNull(dto.getClientCertPem());
        assertNull(dto.getClientKeyPem());
    }

    @Test
    void enroll_issuesAClientCertBoundToTheUser_whenCertIssuanceEnabled() {
        UUID rid = UUID.randomUUID(); UUID pid = UUID.randomUUID();
        Project p = project(pid); User u = new User(); u.setId(7L);
        Run r = runningRun(rid, pid, 4, PartitioningMode.SHARDED);
        when(runRepository.lockById(rid)).thenReturn(java.util.Optional.of(r));
        when(projectRepository.findById(pid)).thenReturn(java.util.Optional.of(p));
        when(authz.currentUser()).thenReturn(u);
        when(membershipRepository.findByIdProjectIdAndIdUserId(pid, 7L))
                .thenReturn(java.util.Optional.of(membership(p, u, MembershipRole.CLIENT)));
        when(enrollmentRepository.findByIdRunIdAndIdUserId(rid, 7L)).thenReturn(java.util.Optional.empty());
        when(enrollmentRepository.maxPartitionIdForRun(rid)).thenReturn(-1);
        when(enrollmentRepository.save(any(RunEnrollment.class))).thenAnswer(i -> i.getArgument(0));
        when(tokenService.mint(any(), anyLong())).thenReturn(
                new ConnectionTokenService.Minted("tok", java.time.Instant.now().plusSeconds(120)));
        when(clientCa.isEnabled()).thenReturn(true);
        when(clientCa.issueClientCert("7", rid)).thenReturn(new FlClientCertificateAuthority.IssuedClientCert(
                "CERT-PEM", "KEY-PEM", "CA-PEM", "ca-fp-sha256"));

        var dto = runService.enroll(rid);

        // the bundle is delivered with its CA's fingerprint, kept apart from caFingerprint, which describes the
        // FL server the client dials (null here: this run recorded none).
        assertEquals("CERT-PEM", dto.getClientCertPem());
        assertEquals("KEY-PEM", dto.getClientKeyPem());
        assertEquals("ca-fp-sha256", dto.getClientCaFingerprint());
        assertNull(dto.getCaFingerprint());
        // the cert is bound to THIS caller's id, not an attacker-supplied one.
        verify(clientCa).issueClientCert("7", rid);
    }

    // Stage 3 D1: a device's capability report arrives with enrollment and is kept on it, informational only.
    private static com.federated.fl_platform_api.dto.CapabilityReport report(int batteryPct) {
        return new com.federated.fl_platform_api.dto.CapabilityReport("android", "9", 27, java.util.List.of("arm64-v8a"),
                3_000_000_000L, 20_000_000_000L, "vivo 1805", "2.1.0", "7", 3, 2, "NOMINAL", batteryPct);
    }

    private RunEnrollment enrollWith(UUID rid, RunEnrollment existing,
                                     com.federated.fl_platform_api.dto.CapabilityReport report) {
        UUID pid = UUID.randomUUID();
        Project p = project(pid); User u = new User(); u.setId(7L);
        Run r = runningRun(rid, pid, 4, PartitioningMode.SHARDED);
        org.springframework.test.util.ReflectionTestUtils.setField(runService, "objectMapper",
                new com.fasterxml.jackson.databind.ObjectMapper());
        when(runRepository.lockById(rid)).thenReturn(java.util.Optional.of(r));
        when(projectRepository.findById(pid)).thenReturn(java.util.Optional.of(p));
        when(authz.currentUser()).thenReturn(u);
        when(membershipRepository.findByIdProjectIdAndIdUserId(pid, 7L))
                .thenReturn(java.util.Optional.of(membership(p, u, MembershipRole.CLIENT)));
        when(enrollmentRepository.findByIdRunIdAndIdUserId(rid, 7L)).thenReturn(java.util.Optional.ofNullable(existing));
        if (existing == null) {
            when(enrollmentRepository.maxPartitionIdForRun(rid)).thenReturn(-1);
        }
        when(enrollmentRepository.save(any(RunEnrollment.class))).thenAnswer(i -> i.getArgument(0));
        when(tokenService.mint(any(), anyLong())).thenReturn(
                new ConnectionTokenService.Minted("tok", java.time.Instant.now().plusSeconds(120)));
        runService.enroll(rid, report);
        org.mockito.ArgumentCaptor<RunEnrollment> saved = org.mockito.ArgumentCaptor.forClass(RunEnrollment.class);
        verify(enrollmentRepository).save(saved.capture());
        return saved.getValue();
    }

    @Test
    void enroll_recordsTheDevicesCapabilityReportWithItsTime() throws Exception {
        RunEnrollment saved = enrollWith(UUID.randomUUID(), null, report(80));
        var json = new com.fasterxml.jackson.databind.ObjectMapper().readTree(saved.getCapabilityReport());
        assertEquals("android", json.path("platform").asText());
        assertEquals(27, json.path("apiLevel").asInt());
        assertEquals(80, json.path("batteryPct").asInt());
        assertNotNull(saved.getCapabilityReportedAt());
    }

    @Test
    void enroll_withoutAReport_keepsTheOneADeviceSentEarlier() {
        UUID rid = UUID.randomUUID();
        RunEnrollment existing = new RunEnrollment(new RunEnrollmentId(rid, 7L), 1, ClientKind.SHARD,
                java.time.Instant.now());
        existing.setCapabilityReport("{\"platform\":\"android\"}", java.time.Instant.now());
        RunEnrollment saved = enrollWith(rid, existing, null);
        assertEquals("{\"platform\":\"android\"}", saved.getCapabilityReport());
    }

    @Test
    void aCapabilityReportOutsideItsBoundsIsInvalid() {
        var validator = jakarta.validation.Validation.buildDefaultValidatorFactory().getValidator();
        assertTrue(validator.validate(report(80)).isEmpty());
        assertFalse(validator.validate(report(150)).isEmpty());
        var tooManyAbis = new com.federated.fl_platform_api.dto.CapabilityReport("android", "9", 27,
                java.util.Collections.nCopies(20, "x"), 1L, 1L, "m", "v", "b", 3, 2, "NOMINAL", 50);
        assertFalse(validator.validate(tooManyAbis).isEmpty());
        var otherPlatform = new com.federated.fl_platform_api.dto.CapabilityReport("windows", "9", 27, null, 1L, 1L,
                "m", "v", "b", 3, 2, null, null);
        assertFalse(validator.validate(otherPlatform).isEmpty());
    }

    @Test
    void enroll_isIdempotentForSameUser() {
        UUID rid = UUID.randomUUID(); UUID pid = UUID.randomUUID();
        Project p = project(pid); User u = new User(); u.setId(7L);
        Run r = runningRun(rid, pid, 4, PartitioningMode.SHARDED);
        when(runRepository.lockById(rid)).thenReturn(java.util.Optional.of(r));
        when(projectRepository.findById(pid)).thenReturn(java.util.Optional.of(p));
        when(authz.currentUser()).thenReturn(u);
        when(membershipRepository.findByIdProjectIdAndIdUserId(pid, 7L))
                .thenReturn(java.util.Optional.of(membership(p, u, MembershipRole.CLIENT)));
        RunEnrollment existing = new RunEnrollment(new RunEnrollmentId(rid, 7L), 2, ClientKind.SHARD, java.time.Instant.now());
        when(enrollmentRepository.findByIdRunIdAndIdUserId(rid, 7L)).thenReturn(java.util.Optional.of(existing));
        when(enrollmentRepository.save(any(RunEnrollment.class))).thenAnswer(i -> i.getArgument(0));
        when(tokenService.mint(any(), anyLong())).thenReturn(
                new ConnectionTokenService.Minted("tok2", java.time.Instant.now().plusSeconds(120)));

        var dto = runService.enroll(rid);
        assertEquals(2, dto.getPartitionId());            // reuses existing partition
        verify(enrollmentRepository, never()).maxPartitionIdForRun(rid);
    }

    @Test
    void enroll_shardedRejectsWhenFull() {
        UUID rid = UUID.randomUUID(); UUID pid = UUID.randomUUID();
        Project p = project(pid); User u = new User(); u.setId(9L);
        Run r = runningRun(rid, pid, 2, PartitioningMode.SHARDED); // K=2, next would be 2 -> full
        when(runRepository.lockById(rid)).thenReturn(java.util.Optional.of(r));
        when(projectRepository.findById(pid)).thenReturn(java.util.Optional.of(p));
        when(authz.currentUser()).thenReturn(u);
        when(membershipRepository.findByIdProjectIdAndIdUserId(pid, 9L))
                .thenReturn(java.util.Optional.of(membership(p, u, MembershipRole.CLIENT)));
        when(enrollmentRepository.findByIdRunIdAndIdUserId(rid, 9L)).thenReturn(java.util.Optional.empty());
        when(enrollmentRepository.maxPartitionIdForRun(rid)).thenReturn(1); // next = 2 == K

        assertThrows(ProjectStateException.class, () -> runService.enroll(rid));
    }

    @Test
    void enroll_localModeIsUncapped() {
        UUID rid = UUID.randomUUID(); UUID pid = UUID.randomUUID();
        Project p = project(pid); User u = new User(); u.setId(9L);
        Run r = runningRun(rid, pid, 1, PartitioningMode.LOCAL); // K=1 but LOCAL => no cap
        when(runRepository.lockById(rid)).thenReturn(java.util.Optional.of(r));
        when(projectRepository.findById(pid)).thenReturn(java.util.Optional.of(p));
        when(authz.currentUser()).thenReturn(u);
        when(membershipRepository.findByIdProjectIdAndIdUserId(pid, 9L))
                .thenReturn(java.util.Optional.of(membership(p, u, MembershipRole.CLIENT)));
        when(enrollmentRepository.findByIdRunIdAndIdUserId(rid, 9L)).thenReturn(java.util.Optional.empty());
        when(enrollmentRepository.maxPartitionIdForRun(rid)).thenReturn(5);
        when(enrollmentRepository.save(any(RunEnrollment.class))).thenAnswer(i -> i.getArgument(0));
        when(tokenService.mint(any(), anyLong())).thenReturn(
                new ConnectionTokenService.Minted("tok", java.time.Instant.now().plusSeconds(120)));

        var dto = runService.enroll(rid);
        assertEquals(6, dto.getPartitionId());
        assertEquals("LOCAL", dto.getClientKind());
    }

    @Test
    void enroll_rejectsWhenRunNotRunning() {
        UUID rid = UUID.randomUUID(); UUID pid = UUID.randomUUID();
        Project p = project(pid); User u = new User(); u.setId(9L);
        Run r = runningRun(rid, pid, 4, PartitioningMode.SHARDED);
        r.setStatus(RunStatus.STARTING); r.setServerPort(null);
        when(runRepository.lockById(rid)).thenReturn(java.util.Optional.of(r));
        when(projectRepository.findById(pid)).thenReturn(java.util.Optional.of(p));
        when(authz.currentUser()).thenReturn(u);
        when(membershipRepository.findByIdProjectIdAndIdUserId(pid, 9L))
                .thenReturn(java.util.Optional.of(membership(p, u, MembershipRole.CLIENT)));

        assertThrows(ProjectStateException.class, () -> runService.enroll(rid));
    }

    // helper
    private ProjectMembership membership(Project p, User u, MembershipRole role) {
        return new ProjectMembership(p, u, role, JoinedVia.OWNER_ADD, u);
    }

    // ─── Robust aggregation settings on the run record ──────────────────────────────────────────
    // A run must say which Byzantine-robust rule actually ran. "Robust" alone cannot distinguish median
    // from Bulyan, which lets two different experiments share one label (the bug class V22 closed for
    // the training arm).

    @Test
    void fedOptRecordsResolvedDefaultsAndCustomSettings() {
        when(runRepository.save(any(Run.class))).thenAnswer(inv -> inv.getArgument(0));
        var p = project(UUID.randomUUID());
        var defaults = runService.createForStart(p, "FedOpt", 2, 2, 2);
        assertEquals(FedOptSettings.defaults(), defaults.getFedOpt());
        var settings = new FedOptSettings("yogi", .01, .8, .95, .002);
        var custom = runService.createForStart(p, "FedOpt", 2, 2, 2, null, null, TrainingDataSource.LOCAL_SNAPSHOT, settings);
        assertEquals(settings, custom.getFedOpt());
        assertEquals(settings, runService.legacyManifest(custom).getFedOpt());
        assertThrows(IllegalArgumentException.class, () -> runService.createForStart(p, "FedAvg", 2, 2, 2,
                null, null, TrainingDataSource.FIXTURE, settings));
    }

    @Test
    void createForStart_adFedAdam_persistsCenteredClipTau() {
        when(runRepository.save(any(Run.class))).thenAnswer(inv -> inv.getArgument(0));
        var p = project(UUID.randomUUID());
        var run = runService.createForStart(p, "ADFedAdam", 5, 2, 2, null, null,
                TrainingDataSource.FIXTURE, null, 0.5);
        assertEquals(0.5, run.getCenteredClipTau());
        assertThrows(IllegalArgumentException.class, () -> runService.createForStart(p, "FedAvg", 5, 2, 2,
                null, null, TrainingDataSource.FIXTURE, null, 0.5));
    }

    private Run savedRun(String strategy, RobustAggregationSettings robust) {
        when(runRepository.save(any(Run.class))).thenAnswer(inv -> inv.getArgument(0));
        return runService.createForStart(project(UUID.randomUUID()), strategy, 5, 20, 20, robust);
    }

    @Test
    void createForStart_persistsTheRobustSettingsGiven() {
        Run run = savedRun("Robust", new RobustAggregationSettings(RobustMethod.BULYAN, 0.2, null, null));
        assertEquals(RobustMethod.BULYAN, run.getRobustMethod());
        assertEquals(0.2, run.getRobustByzantineFraction());
        assertNull(run.getRobustTrimRatio());
        assertNull(run.getCenteredClipTau());
    }

    @Test
    void createForStart_robustWithoutSettings_recordsTheServerDefaultRule() {
        // No settings means fl_server.py falls back to median; the record says so rather than staying
        // blank, so the manifest names the rule that really ran.
        Run run = savedRun("Robust", null);
        assertEquals(RobustMethod.MEDIAN, run.getRobustMethod());
        assertNull(run.getRobustByzantineFraction());
    }

    @Test
    void createForStart_nonRobust_recordsNoRobustSettings() {
        Run run = savedRun("FedAvg", null);
        assertNull(run.getRobustMethod());
        assertNull(run.getRobustByzantineFraction());
        assertNull(run.getRobustTrimRatio());
        assertNull(run.getCenteredClipTau());
    }

    @Test
    void getManifest_namesTheRobustRuleAndItsSettings() {
        UUID rid = UUID.randomUUID();
        UUID pid = UUID.randomUUID();
        Run r = new Run();
        r.setId(rid); r.setProjectId(pid);
        r.setStatus(RunStatus.RUNNING);
        r.setRecipeKey("CNN");
        r.setStrategy("Robust");
        r.setNumRounds(10);
        r.setClientsPerRound(20);
        r.setPartitioningMode(PartitioningMode.SHARDED);
        r.setRobustMethod(RobustMethod.CENTERED_CLIP);
        r.setCenteredClipTau(1.5);

        Project p = project(pid);
        User u = new User(); u.setId(7L);
        when(runRepository.findById(rid)).thenReturn(java.util.Optional.of(r));
        when(projectRepository.findById(pid)).thenReturn(java.util.Optional.of(p));
        when(authz.currentUser()).thenReturn(u);
        when(membershipRepository.findByIdProjectIdAndIdUserId(pid, 7L))
                .thenReturn(java.util.Optional.of(membership(p, u, MembershipRole.CLIENT)));

        var dto = runService.getManifest(rid);

        assertEquals("Robust", dto.getStrategy());
        assertEquals("CENTERED_CLIP", dto.getRobustMethod());
        assertEquals(1.5, dto.getCenteredClipTau());
        assertNull(dto.getRobustByzantineFraction());
        assertNull(dto.getRobustTrimRatio());
    }

    // ─── Secure aggregation on the run record ───────────────────────────────────────────────────
    // The phone decides from the manifest whether it can take part, so the flag is stored, not inferred.

    @Test
    void createForStart_recordsSecureAggregationAndItsThreshold() {
        when(runRepository.save(any(Run.class))).thenAnswer(inv -> inv.getArgument(0));
        Run run = runService.createForStart(project(UUID.randomUUID()), "DeComFL", 5, 3, 3, null, 2);
        assertTrue(run.isSecureAggregation());
        assertEquals(2, run.getSecureAggThreshold());
    }

    @Test
    void createForStart_withoutAThreshold_recordsSecureAggregationOff() {
        when(runRepository.save(any(Run.class))).thenAnswer(inv -> inv.getArgument(0));
        Run run = runService.createForStart(project(UUID.randomUUID()), "DeComFL", 5, 3, 3, null, null);
        assertFalse(run.isSecureAggregation());
        assertNull(run.getSecureAggThreshold());
    }

    @Test
    void getManifest_saysWhetherTheRunIsSecure() {
        UUID rid = UUID.randomUUID();
        UUID pid = UUID.randomUUID();
        Run r = new Run();
        r.setId(rid); r.setProjectId(pid);
        r.setStatus(RunStatus.RUNNING);
        r.setRecipeKey("CNN");
        r.setStrategy("DeComFL");
        r.setNumRounds(5);
        r.setClientsPerRound(3);
        r.setPartitioningMode(PartitioningMode.SHARDED);
        r.setSecureAggregation(true);
        r.setSecureAggThreshold(3);

        Project p = project(pid);
        User u = new User(); u.setId(7L);
        when(runRepository.findById(rid)).thenReturn(java.util.Optional.of(r));
        when(projectRepository.findById(pid)).thenReturn(java.util.Optional.of(p));
        when(authz.currentUser()).thenReturn(u);
        when(membershipRepository.findByIdProjectIdAndIdUserId(pid, 7L))
                .thenReturn(java.util.Optional.of(membership(p, u, MembershipRole.CLIENT)));

        var dto = runService.getManifest(rid);

        assertTrue(dto.isSecureAggregation());
        assertEquals(3, dto.getSecureAggThreshold());
    }

    // ─── Server trust: the FL server's certificate at enrollment ───────────────────────────────
    // A deployment requires TLS on the FL boundary and self-signs the server certificate, so a client can verify the
    // server only if enrollment hands that certificate over. Nothing did, so a desktop or phone client could not dial
    // TLS without someone copying the file by hand.

    private Run arrangeEnrollment(UUID rid, UUID pid) {
        Project p = project(pid); User u = new User(); u.setId(7L);
        Run r = runningRun(rid, pid, 4, PartitioningMode.SHARDED);
        when(runRepository.lockById(rid)).thenReturn(java.util.Optional.of(r));
        when(projectRepository.findById(pid)).thenReturn(java.util.Optional.of(p));
        when(authz.currentUser()).thenReturn(u);
        when(membershipRepository.findByIdProjectIdAndIdUserId(pid, 7L))
                .thenReturn(java.util.Optional.of(membership(p, u, MembershipRole.CLIENT)));
        when(enrollmentRepository.findByIdRunIdAndIdUserId(rid, 7L)).thenReturn(java.util.Optional.empty());
        when(enrollmentRepository.maxPartitionIdForRun(rid)).thenReturn(-1);
        when(enrollmentRepository.save(any(RunEnrollment.class))).thenAnswer(i -> i.getArgument(0));
        when(tokenService.mint(any(), anyLong())).thenReturn(
                new ConnectionTokenService.Minted("tok", java.time.Instant.now().plusSeconds(120)));
        return r;
    }

    @Test
    void enroll_handsTheClientTheServerCertificate_whenTlsIsRequired() {
        UUID rid = UUID.randomUUID(); UUID pid = UUID.randomUUID();
        Run r = arrangeEnrollment(rid, pid);
        r.setGrpcCaFingerprint("srv-fp");
        when(serverCert.tlsRequired()).thenReturn(true);
        when(serverCert.pem()).thenReturn(java.util.Optional.of("SERVER-PEM"));

        var dto = runService.enroll(rid);

        assertTrue(dto.isGrpcTls());
        assertEquals("SERVER-PEM", dto.getGrpcServerCertPem());
        assertEquals("srv-fp", dto.getCaFingerprint());
    }

    @Test
    void enroll_onAPlaintextDeployment_handsOutNoCertificate() {
        UUID rid = UUID.randomUUID(); UUID pid = UUID.randomUUID();
        arrangeEnrollment(rid, pid);
        when(serverCert.tlsRequired()).thenReturn(false);

        var dto = runService.enroll(rid);

        assertFalse(dto.isGrpcTls());
        assertNull(dto.getGrpcServerCertPem());
    }

    @Test
    void markRunning_recordsTheServerCertificateFingerprint_whenTlsIsRequired() {
        UUID rid = UUID.randomUUID();
        Run r = new Run(); r.setId(rid); r.setStatus(RunStatus.STARTING);
        when(runRepository.lockById(rid)).thenReturn(java.util.Optional.of(r));
        when(serverCert.tlsRequired()).thenReturn(true);
        when(serverCert.fingerprint()).thenReturn(java.util.Optional.of("srv-fp"));

        runService.markRunning(rid, 50001);

        assertEquals("srv-fp", r.getGrpcCaFingerprint());
    }

    @Test
    void markRunning_onAPlaintextDeployment_recordsNoFingerprint() {
        UUID rid = UUID.randomUUID();
        Run r = new Run(); r.setId(rid); r.setStatus(RunStatus.STARTING);
        when(runRepository.lockById(rid)).thenReturn(java.util.Optional.of(r));
        when(serverCert.tlsRequired()).thenReturn(false);

        runService.markRunning(rid, 50001);

        assertNull(r.getGrpcCaFingerprint());
    }

    @Test
    void enroll_outOfOrgScope_returnsNotFoundMaskAndDoesNotAcquireLock() {
        UUID rid = UUID.randomUUID(); UUID pid = UUID.randomUUID();
        Project p = project(pid);
        Run r = runningRun(rid, pid, 4, PartitioningMode.SHARDED);
        when(runRepository.findById(rid)).thenReturn(java.util.Optional.of(r));
        when(projectRepository.findById(pid)).thenReturn(java.util.Optional.of(p));
        when(authz.isInOrgScope(p.getOrgId())).thenReturn(false);

        assertThrows(ResourceNotFoundException.class, () -> runService.enroll(rid));
        verify(runRepository, never()).lockById(rid);
    }

    @Test
    void createForStart_persistsV38LaunchOptions() {
        when(runRepository.save(any(Run.class))).thenAnswer(inv -> inv.getArgument(0));
        var opts = new com.federated.fl_platform_api.orchestration.FlServerManager.RunLaunchOptions(
                "rdp", "replace_one", 1.2, 0.5, true, true, 0.05, null);
        var robust = new RobustAggregationSettings(RobustMethod.TRIMMED_MEAN, null, 0.1, null);

        Run run = runService.createForStart(
                project(UUID.randomUUID()), "Robust", 5, 2, 4,
                robust, null, TrainingDataSource.FIXTURE, null, null, opts);

        assertEquals("rdp", run.getDpAccountant());
        assertEquals("replace_one", run.getDpAdjacency());
        assertEquals(1.2, run.getDpNoiseMultiplier());
        assertEquals(0.5, run.getDpSamplingRate());
        assertTrue(run.isDpAllowSampledOptIn());
        assertTrue(run.isStrictDpLedger());
        assertEquals(0.05, run.getProximalMu());
        assertNull(run.getServerLearningRate());
    }
}
