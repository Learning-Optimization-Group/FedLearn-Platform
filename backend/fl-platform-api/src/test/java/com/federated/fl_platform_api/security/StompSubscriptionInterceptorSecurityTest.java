package com.federated.fl_platform_api.security;

import com.federated.fl_platform_api.model.Project;
import com.federated.fl_platform_api.repository.ProjectRepository;
import com.federated.fl_platform_api.service.AuthorizationService;
import org.junit.jupiter.api.Test;
import org.junit.jupiter.params.ParameterizedTest;
import org.junit.jupiter.params.provider.ValueSource;
import org.springframework.messaging.Message;
import org.springframework.messaging.MessageChannel;
import org.springframework.messaging.simp.stomp.StompCommand;
import org.springframework.messaging.simp.stomp.StompHeaderAccessor;
import org.springframework.messaging.support.MessageBuilder;
import org.springframework.security.access.AccessDeniedException;
import org.springframework.security.authentication.UsernamePasswordAuthenticationToken;

import java.util.List;
import java.util.Optional;
import java.util.UUID;

import static org.junit.jupiter.api.Assertions.assertDoesNotThrow;
import static org.junit.jupiter.api.Assertions.assertThrows;
import static org.mockito.ArgumentMatchers.any;
import static org.mockito.Mockito.mock;
import static org.mockito.Mockito.never;
import static org.mockito.Mockito.verify;
import static org.mockito.Mockito.when;

/**
 * Unit tests for {@link StompSubscriptionInterceptor} M5 allowlist, cross-user queue
 * isolation, unsafe pattern/traversal blocking, and client SEND frame rejection.
 */
class StompSubscriptionInterceptorSecurityTest {

    private final AuthorizationService authz = mock(AuthorizationService.class);
    private final ProjectRepository projects = mock(ProjectRepository.class);
    private final StompSubscriptionInterceptor interceptor =
            new StompSubscriptionInterceptor(authz, projects);
    private final MessageChannel channel = mock(MessageChannel.class);

    private Message<byte[]> frame(StompCommand command, String username, String destination) {
        StompHeaderAccessor accessor = StompHeaderAccessor.create(command);
        accessor.setDestination(destination);
        accessor.setSessionId("s-sec");
        if (username != null) {
            accessor.setUser(new UsernamePasswordAuthenticationToken(username, "n/a", List.of()));
        }
        accessor.setLeaveMutable(true);
        return MessageBuilder.createMessage(new byte[0], accessor.getMessageHeaders());
    }

    @ParameterizedTest
    @ValueSource(strings = {
            "/topic/**",
            "/topic/logs/*",
            "/topic/logs/not-a-uuid",
            "/topic/logs/" + "00000000-0000-0000-0000-000000000001" + "/extra",
            "/topic/unknown/00000000-0000-0000-0000-000000000001",
            "/queue/notifications",
            "/user/queue/other",
            "/user/bob/queue/notifications",
            "/user/bob/queue/inference",
            "/app/anything",
            "/topic/logs/{id}",
            "/topic/logs/00000000-0000-0000-0000-000000000001;jsessionid=1",
            "/topic//logs/00000000-0000-0000-0000-000000000001",
            "/topic/../user/queue/notifications"
    })
    void subscribe_rejectsWildcardsDisallowedTopicsCrossUserAndTraversal(String destination) {
        assertThrows(AccessDeniedException.class,
                () -> interceptor.preSend(frame(StompCommand.SUBSCRIBE, "alice", destination), channel));
        verify(authz, never()).requireSubscribable(any());
    }

    @ParameterizedTest
    @ValueSource(strings = {
            "/user/queue/notifications",
            "/user/queue/inference",
            "/user/alice/queue/notifications",
            "/user/alice/queue/inference"
    })
    void subscribe_allowsOwnUserQueues(String destination) {
        assertDoesNotThrow(() ->
                interceptor.preSend(frame(StompCommand.SUBSCRIBE, "alice", destination), channel));
        verify(authz, never()).requireSubscribable(any());
    }

    @Test
    void subscribe_unauthenticatedSession_isRejected() {
        UUID pid = UUID.randomUUID();
        assertThrows(AccessDeniedException.class, () ->
                interceptor.preSend(frame(StompCommand.SUBSCRIBE, null, "/topic/logs/" + pid), channel));
    }

    @Test
    void subscribe_unknownProjectUuid_isRejectedBeforeAuthz() {
        UUID pid = UUID.randomUUID();
        when(projects.findById(pid)).thenReturn(Optional.empty());
        assertThrows(AccessDeniedException.class, () ->
                interceptor.preSend(frame(StompCommand.SUBSCRIBE, "alice", "/topic/inference/" + pid), channel));
        verify(authz, never()).requireSubscribable(any());
    }

    @Test
    void subscribe_validProjectTopic_delegatesToAuthorizationService() {
        UUID pid = UUID.randomUUID();
        Project project = new Project();
        project.setId(pid);
        when(projects.findById(pid)).thenReturn(Optional.of(project));

        assertDoesNotThrow(() ->
                interceptor.preSend(frame(StompCommand.SUBSCRIBE, "alice", "/topic/results/" + pid), channel));
        verify(authz).requireSubscribable(project);
    }

    @ParameterizedTest
    @ValueSource(strings = {
            "/topic/logs/00000000-0000-0000-0000-000000000001",
            "/queue/notifications",
            "/user/bob/queue/inference",
            "/topic/**",
            "/app/../topic/logs/1"
    })
    void send_blocksClientPublishesToBrokerAndUserNamespaces(String destination) {
        assertThrows(AccessDeniedException.class, () ->
                interceptor.preSend(frame(StompCommand.SEND, "alice", destination), channel));
    }

    @Test
    void send_allowsCleanAppDestination() {
        assertDoesNotThrow(() ->
                interceptor.preSend(frame(StompCommand.SEND, "alice", "/app/ping"), channel));
    }
}
