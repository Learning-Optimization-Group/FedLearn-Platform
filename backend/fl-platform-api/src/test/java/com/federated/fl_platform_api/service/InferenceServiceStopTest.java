package com.federated.fl_platform_api.service;

import com.fasterxml.jackson.databind.JsonNode;
import com.federated.fl_platform_api.model.User;
import org.junit.jupiter.api.Test;
import org.springframework.test.util.ReflectionTestUtils;

import java.util.UUID;

import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertFalse;
import static org.junit.jupiter.api.Assertions.assertTrue;
import static org.mockito.Mockito.mock;
import static org.mockito.Mockito.never;
import static org.mockito.Mockito.verify;
import static org.mockito.Mockito.when;

class InferenceServiceStopTest {

    private InferenceService newService() {
        return new InferenceService(mock(ProjectService.class), mock(WebSocketService.class), 2, 300);
    }

    @Test
    void stopTrackedReturnsFalseWhenNothingRunning() {
        UUID pid = UUID.randomUUID();
        var key = new InferenceService.GenerationKey(1L, "req-missing");
        assertFalse(newService().stopTrackedGeneration(key, pid));
    }

    @Test
    void stopTrackedKillsAndFlagsWhenRunningForMatchingProject() {
        InferenceService svc = newService();
        UUID pid = UUID.randomUUID();
        Process p = mock(Process.class);
        var key = new InferenceService.GenerationKey(42L, "req-1");
        svc.runningGenerations.put(key, new InferenceService.RunningGeneration(p, pid));

        assertTrue(svc.stopTrackedGeneration(key, pid));
        verify(p).destroyForcibly();
        assertTrue(svc.stoppedGenerations.contains(key));
    }

    @Test
    void stopTrackedRejectsMismatchedProjectWithoutKilling() {
        InferenceService svc = newService();
        UUID ownerProject = UUID.randomUUID();
        UUID otherProject = UUID.randomUUID();
        Process p = mock(Process.class);
        var key = new InferenceService.GenerationKey(42L, "req-1");
        svc.runningGenerations.put(key, new InferenceService.RunningGeneration(p, ownerProject));

        assertFalse(svc.stopTrackedGeneration(key, otherProject));
        verify(p, never()).destroyForcibly();
        assertFalse(svc.stoppedGenerations.contains(key));
    }

    @Test
    void stopGeneration_isScopedToCallerUserIdAndProject() {
        InferenceService svc = newService();
        AuthorizationService authz = mock(AuthorizationService.class);
        User alice = new User("alice", "alice@example.com", "h");
        alice.setId(10L);
        when(authz.currentUser()).thenReturn(alice);
        ReflectionTestUtils.setField(svc, "authz", authz);

        UUID pid = UUID.randomUUID();
        UUID otherPid = UUID.randomUUID();
        Process aliceProcess = mock(Process.class);
        Process bobProcess = mock(Process.class);
        Process aliceOtherProjectProcess = mock(Process.class);

        var aliceKey = new InferenceService.GenerationKey(10L, "req-shared");
        var bobKey = new InferenceService.GenerationKey(20L, "req-shared");
        var aliceOtherKey = new InferenceService.GenerationKey(10L, "req-other-proj");

        svc.runningGenerations.put(aliceKey, new InferenceService.RunningGeneration(aliceProcess, pid));
        svc.runningGenerations.put(bobKey, new InferenceService.RunningGeneration(bobProcess, pid));
        svc.runningGenerations.put(aliceOtherKey, new InferenceService.RunningGeneration(aliceOtherProjectProcess, otherPid));

        assertTrue(svc.stopGeneration(pid, "req-shared"));
        verify(aliceProcess).destroyForcibly();
        verify(bobProcess, never()).destroyForcibly();
        verify(aliceOtherProjectProcess, never()).destroyForcibly();
        assertTrue(svc.stoppedGenerations.contains(aliceKey));
        assertFalse(svc.stoppedGenerations.contains(bobKey));
    }

    @Test
    void stopGeneration_withoutRequestId_stopsAllCallerGenerationsForProjectOnly() {
        InferenceService svc = newService();
        AuthorizationService authz = mock(AuthorizationService.class);
        User alice = new User("alice", "alice@example.com", "h");
        alice.setId(10L);
        when(authz.currentUser()).thenReturn(alice);
        ReflectionTestUtils.setField(svc, "authz", authz);

        UUID pid = UUID.randomUUID();
        UUID otherPid = UUID.randomUUID();
        Process p1 = mock(Process.class);
        Process p2 = mock(Process.class);
        Process bobP = mock(Process.class);
        Process otherProjP = mock(Process.class);

        svc.runningGenerations.put(new InferenceService.GenerationKey(10L, "r1"),
                new InferenceService.RunningGeneration(p1, pid));
        svc.runningGenerations.put(new InferenceService.GenerationKey(10L, "r2"),
                new InferenceService.RunningGeneration(p2, pid));
        svc.runningGenerations.put(new InferenceService.GenerationKey(20L, "r3"),
                new InferenceService.RunningGeneration(bobP, pid));
        svc.runningGenerations.put(new InferenceService.GenerationKey(10L, "r4"),
                new InferenceService.RunningGeneration(otherProjP, otherPid));

        assertTrue(svc.stopGeneration(pid, null));
        verify(p1).destroyForcibly();
        verify(p2).destroyForcibly();
        verify(bobP, never()).destroyForcibly();
        verify(otherProjP, never()).destroyForcibly();
    }

    // The generation script is a bash wrapper that forks python; stopping must end the python, not only bash, or the
    // "stopped" generation keeps running and streaming.
    @Test
    @org.junit.jupiter.api.condition.DisabledOnOs(org.junit.jupiter.api.condition.OS.WINDOWS)
    void stopTrackedKillsWhatTheGenerationScriptForked() throws Exception {
        InferenceService svc = newService();
        UUID pid = UUID.randomUUID();
        java.nio.file.Path pidFile = java.nio.file.Files.createTempFile("gen", ".pid");
        java.nio.file.Files.delete(pidFile);
        Process wrapper = com.federated.fl_platform_api.orchestration.ProcessTreesTest.startForkingWrapper(pidFile);
        ProcessHandle child = com.federated.fl_platform_api.orchestration.ProcessTreesTest.forkedChild(pidFile);
        var key = new InferenceService.GenerationKey(1L, "req-fork");
        svc.runningGenerations.put(key, new InferenceService.RunningGeneration(wrapper, pid));

        assertTrue(svc.stopTrackedGeneration(key, pid));

        org.awaitility.Awaitility.await().atMost(10, java.util.concurrent.TimeUnit.SECONDS)
                .untilAsserted(() -> assertFalse(child.isAlive(), "the forked generation process survived stop"));
        java.nio.file.Files.deleteIfExists(pidFile);
    }

    @Test
    void stoppedResultHasStoppedFinishReason() {
        JsonNode n = newService().stoppedResult("LLM_LORA");
        assertTrue(n.path("ok").asBoolean());
        assertEquals("LLM_LORA", n.path("modelType").asText());
        assertEquals("stopped", n.path("finishReason").asText());
        assertEquals("", n.path("generatedText").asText());
        assertEquals(0, n.path("tokenCount").asInt());
    }
}
