package com.federated.fl_platform_api.security;

import com.federated.fl_platform_api.model.Project;
import com.federated.fl_platform_api.repository.ProjectRepository;
import com.federated.fl_platform_api.service.AuthorizationService;
import org.slf4j.Logger;
import org.slf4j.LoggerFactory;
import org.springframework.lang.NonNull;
import org.springframework.messaging.Message;
import org.springframework.messaging.MessageChannel;
import org.springframework.messaging.simp.stomp.StompCommand;
import org.springframework.messaging.simp.stomp.StompHeaderAccessor;
import org.springframework.messaging.support.ChannelInterceptor;
import org.springframework.messaging.support.MessageHeaderAccessor;
import org.springframework.security.access.AccessDeniedException;
import org.springframework.security.core.Authentication;
import org.springframework.security.core.context.SecurityContext;
import org.springframework.security.core.context.SecurityContextHolder;
import org.springframework.stereotype.Component;

import java.security.Principal;
import java.util.Optional;
import java.util.UUID;
import java.util.regex.Matcher;
import java.util.regex.Pattern;

/**
 * Per-destination authorization for STOMP {@code SUBSCRIBE} and {@code SEND} frames (BA-5).
 *
 * <p>The handshake ({@link JwtHandshakeInterceptor}) and CONNECT
 * ({@link JwtChannelInterceptor}) layers only establish <em>who</em> the caller
 * is. This interceptor rejects client {@code SEND} frames targeting broker/user
 * namespaces ({@code /topic/**}, {@code /queue/**}, {@code /user/**}) so clients
 * cannot spoof server broadcasts or user queues, and strictly allowlists
 * {@code SUBSCRIBE} destinations using exact regex patterns before enforcing
 * org-scope + participant access checks.
 */
@Component
public class StompSubscriptionInterceptor implements ChannelInterceptor {

    private static final Logger log = LoggerFactory.getLogger(StompSubscriptionInterceptor.class);

    private static final Pattern PROJECT_TOPIC_PATTERN = Pattern.compile(
            "^/topic/(logs|status|results|inference)/([0-9a-fA-F]{8}-[0-9a-fA-F]{4}-[0-9a-fA-F]{4}-[0-9a-fA-F]{4}-[0-9a-fA-F]{12})$");
    private static final Pattern USER_QUEUE_SELF_PATTERN = Pattern.compile(
            "^/user/queue/(notifications|inference)$");
    private static final Pattern USER_QUEUE_NAMED_PATTERN = Pattern.compile(
            "^/user/([^/]+)/queue/(notifications|inference)$");
    private static final Pattern FORBIDDEN_SEND_NAMESPACE = Pattern.compile(
            "^/(topic|queue|user)(/.*)?$");

    private final AuthorizationService authorizationService;
    private final ProjectRepository projectRepository;

    public StompSubscriptionInterceptor(AuthorizationService authorizationService,
                                        ProjectRepository projectRepository) {
        this.authorizationService = authorizationService;
        this.projectRepository = projectRepository;
    }

    @Override
    public Message<?> preSend(@NonNull Message<?> message, @NonNull MessageChannel channel) {
        StompHeaderAccessor accessor =
                MessageHeaderAccessor.getAccessor(message, StompHeaderAccessor.class);
        if (accessor == null || accessor.getCommand() == null) {
            return message;
        }

        StompCommand command = accessor.getCommand();
        if (StompCommand.SEND.equals(command)) {
            validateClientSend(accessor.getDestination());
            return message;
        }
        if (!StompCommand.SUBSCRIBE.equals(command)) {
            return message;
        }

        String destination = accessor.getDestination();
        if (hasUnsafePatternOrTraversal(destination)) {
            log.info("STOMP SUBSCRIBE rejected: pattern or malformed destination {}", destination);
            throw new AccessDeniedException("Pattern or malformed subscriptions are not permitted");
        }

        Authentication auth = principalAuthentication(accessor.getUser());
        if (auth == null) {
            throw new AccessDeniedException("Unauthenticated STOMP subscription");
        }

        if (USER_QUEUE_SELF_PATTERN.matcher(destination).matches()) {
            return message;
        }
        Matcher namedQueue = USER_QUEUE_NAMED_PATTERN.matcher(destination);
        if (namedQueue.matches()) {
            String targetUser = namedQueue.group(1);
            if (!targetUser.equals(auth.getName())) {
                log.info("STOMP SUBSCRIBE rejected: cross-user queue destination {}", destination);
                throw new AccessDeniedException("Cannot subscribe to another user's queue");
            }
            return message;
        }

        UUID projectId = projectIdFor(destination);
        if (projectId == null) {
            log.info("STOMP SUBSCRIBE rejected: destination outside allowlist {}", destination);
            throw new AccessDeniedException("Subscription to this destination is not permitted");
        }

        Optional<Project> project = projectRepository.findById(projectId);
        if (project.isEmpty()) {
            log.info("STOMP SUBSCRIBE rejected: unknown project for destination {}", destination);
            throw new AccessDeniedException("You do not have access to this project");
        }

        SecurityContext previous = SecurityContextHolder.getContext();
        try {
            SecurityContext ctx = SecurityContextHolder.createEmptyContext();
            ctx.setAuthentication(auth);
            SecurityContextHolder.setContext(ctx);
            authorizationService.requireSubscribable(project.get());
        } finally {
            SecurityContextHolder.setContext(previous);
        }
        return message;
    }

    private static void validateClientSend(String destination) {
        if (hasUnsafePatternOrTraversal(destination)) {
            log.info("STOMP SEND rejected: malformed or pattern destination {}", destination);
            throw new AccessDeniedException("Invalid STOMP SEND destination");
        }
        String collapsed = destination.replaceAll("/+", "/");
        if (FORBIDDEN_SEND_NAMESPACE.matcher(collapsed).matches()) {
            log.info("STOMP SEND rejected: client publish to broker/user destination {}", destination);
            throw new AccessDeniedException("Client SEND frames to broker or user destinations are not permitted");
        }
    }

    private static boolean hasUnsafePatternOrTraversal(String destination) {
        if (destination == null || destination.isBlank()) {
            return true;
        }
        return destination.indexOf('*') >= 0
                || destination.indexOf('?') >= 0
                || destination.indexOf('{') >= 0
                || destination.indexOf('}') >= 0
                || destination.indexOf(';') >= 0
                || destination.indexOf('\\') >= 0
                || destination.contains("..")
                || destination.contains("//")
                || destination.chars().anyMatch(c -> Character.isWhitespace(c) || c == '\0');
    }

    private static UUID projectIdFor(String destination) {
        Matcher matcher = PROJECT_TOPIC_PATTERN.matcher(destination);
        if (!matcher.matches()) {
            return null;
        }
        try {
            return UUID.fromString(matcher.group(2));
        } catch (IllegalArgumentException ex) {
            throw new AccessDeniedException("Malformed project topic destination");
        }
    }

    private static Authentication principalAuthentication(Principal principal) {
        return principal instanceof Authentication auth ? auth : null;
    }
}
