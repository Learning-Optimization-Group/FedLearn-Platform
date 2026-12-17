package com.federated.fl_platform_api.service;

import com.fasterxml.jackson.databind.JsonNode;
import com.fasterxml.jackson.databind.ObjectMapper;
import org.junit.jupiter.api.Test;
import org.mockito.ArgumentCaptor;
import org.mockito.InOrder;

import java.util.UUID;

import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertFalse;
import static org.junit.jupiter.api.Assertions.assertTrue;
import static org.mockito.ArgumentMatchers.anyString;
import static org.mockito.ArgumentMatchers.eq;
import static org.mockito.Mockito.inOrder;
import static org.mockito.Mockito.mock;
import static org.mockito.Mockito.never;
import static org.mockito.Mockito.times;
import static org.mockito.Mockito.verify;

class InferenceServiceBroadcastTest {

    private final ObjectMapper mapper = new ObjectMapper();

    @Test
    void broadcastsOnlyTokenLinesInOrderToCallerQueue() throws Exception {
        ProjectService ps = mock(ProjectService.class);
        WebSocketService ws = mock(WebSocketService.class);
        InferenceService svc = new InferenceService(ps, ws, 2, 300);
        UUID pid = UUID.randomUUID();
        String username = "alice";
        String requestId = "req-42";

        assertTrue(svc.broadcastIfToken(username, pid, requestId, "{\"token\":\"He\"}"));
        assertTrue(svc.broadcastIfToken(username, pid, requestId, "{\"token\":\"llo\"}"));
        assertFalse(svc.broadcastIfToken(username, pid, requestId, "[infer] loading model")); // diag line, not JSON
        assertFalse(svc.broadcastIfToken(username, pid, requestId, "{\"ok\":true}"));           // JSON but no "token"

        ArgumentCaptor<String> payloadCaptor = ArgumentCaptor.forClass(String.class);
        InOrder ord = inOrder(ws);
        ord.verify(ws, times(2)).sendUserInferenceToken(eq(username), payloadCaptor.capture());
        verify(ws, times(2)).sendUserInferenceToken(anyString(), anyString());

        JsonNode first = mapper.readTree(payloadCaptor.getAllValues().get(0));
        assertEquals("He", first.path("token").asText());
        assertEquals(pid.toString(), first.path("projectId").asText());
        assertEquals(requestId, first.path("requestId").asText());

        JsonNode second = mapper.readTree(payloadCaptor.getAllValues().get(1));
        assertEquals("llo", second.path("token").asText());
        assertEquals(pid.toString(), second.path("projectId").asText());
        assertEquals(requestId, second.path("requestId").asText());
    }

    @Test
    void skipsUserDeliveryWhenUsernameIsMissingButStillRecognizesTokenLine() {
        ProjectService ps = mock(ProjectService.class);
        WebSocketService ws = mock(WebSocketService.class);
        InferenceService svc = new InferenceService(ps, ws, 2, 300);
        UUID pid = UUID.randomUUID();

        assertTrue(svc.broadcastIfToken(null, pid, "req-1", "{\"token\":\"Hi\"}"));
        assertTrue(svc.broadcastIfToken("   ", pid, "req-1", "{\"token\":\"!\"}"));
        verify(ws, never()).sendUserInferenceToken(anyString(), anyString());
    }
}
