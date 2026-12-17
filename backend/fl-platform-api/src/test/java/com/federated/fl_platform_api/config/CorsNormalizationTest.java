package com.federated.fl_platform_api.config;

import com.federated.fl_platform_api.security.JwtChannelInterceptor;
import com.federated.fl_platform_api.security.JwtHandshakeInterceptor;
import com.federated.fl_platform_api.security.StompSubscriptionInterceptor;
import org.junit.jupiter.api.Test;
import org.springframework.messaging.simp.config.ChannelRegistration;
import org.springframework.messaging.simp.config.MessageBrokerRegistry;
import org.springframework.mock.web.MockHttpServletRequest;
import org.springframework.security.crypto.password.PasswordEncoder;
import org.springframework.test.util.ReflectionTestUtils;
import org.springframework.web.cors.CorsConfiguration;
import org.springframework.web.cors.CorsConfigurationSource;
import org.springframework.web.socket.config.annotation.StompEndpointRegistry;
import org.springframework.web.socket.config.annotation.StompWebSocketEndpointRegistration;

import java.util.List;

import static org.assertj.core.api.Assertions.assertThat;
import static org.assertj.core.api.Assertions.assertThatThrownBy;
import static org.mockito.ArgumentMatchers.any;
import static org.mockito.Mockito.mock;
import static org.mockito.Mockito.verify;
import static org.mockito.Mockito.when;

class CorsNormalizationTest {

    @Test
    void normalizer_stripsTrailingSlashesOnSchemeHostAndPreservesFileScheme() {
        assertThat(CorsOriginNormalizer.normalizeOrigin(null)).isEmpty();
        assertThat(CorsOriginNormalizer.normalizeOrigin("https://app.example.com/"))
                .isEqualTo("https://app.example.com");
        assertThat(CorsOriginNormalizer.normalizeOrigin("https://app.example.com///"))
                .isEqualTo("https://app.example.com");
        assertThat(CorsOriginNormalizer.normalizeOrigin("http://localhost:5173/"))
                .isEqualTo("http://localhost:5173");
        assertThat(CorsOriginNormalizer.normalizeOrigin("http://localhost:*/"))
                .isEqualTo("http://localhost:*");
        assertThat(CorsOriginNormalizer.normalizeOrigin("http://[::1]:5173/"))
                .isEqualTo("http://[::1]:5173");
        assertThat(CorsOriginNormalizer.normalizeOrigin("file://"))
                .isEqualTo("file://");
        assertThat(CorsOriginNormalizer.normalizeOrigin("file:///"))
                .isEqualTo("file:///");
        assertThat(CorsOriginNormalizer.normalizeOrigin("*"))
                .isEqualTo("*");
        assertThat(CorsOriginNormalizer.normalizeOrigin("https://app.example.com/path/"))
                .isEqualTo("https://app.example.com/path/");
    }

    @Test
    void parseAndNormalize_handlesCsvWhitespaceBlanksAndDeduplicates() {
        List<String> parsed = CorsOriginNormalizer.parseAndNormalize(
                " https://app.example.com/ , , http://localhost:5173/// , https://app.example.com , file:// ");
        assertThat(parsed).containsExactly(
                "https://app.example.com",
                "http://localhost:5173",
                "file://"
        );
        assertThat(CorsOriginNormalizer.parseAndNormalize("  ,  ")).isEmpty();
        assertThat(CorsOriginNormalizer.parseAndNormalize(null)).isEmpty();
    }

    @Test
    void securityConfig_normalizesOriginsAndSetsExposedHeadersAndMaxAge() {
        SecurityConfig config = new SecurityConfig();
        ReflectionTestUtils.setField(config, "allowedOriginsCsv",
                "https://app.example.com/, http://localhost:5173///");

        CorsConfigurationSource source = config.corsConfigurationSource();
        CorsConfiguration cors = source.getCorsConfiguration(new MockHttpServletRequest("GET", "/api/projects"));

        assertThat(cors).isNotNull();
        assertThat(cors.getAllowedOriginPatterns()).containsExactly(
                "https://app.example.com",
                "http://localhost:5173"
        );
        assertThat(cors.getAllowCredentials()).isTrue();
        assertThat(cors.getExposedHeaders()).containsExactly("Retry-After");
        assertThat(cors.getMaxAge()).isEqualTo(3600L);
        assertThat(cors.checkOrigin("https://app.example.com")).isEqualTo("https://app.example.com");
        assertThat(cors.checkOrigin("http://localhost:5173")).isEqualTo("http://localhost:5173");
        assertThat(cors.checkOrigin("https://evil.example.com")).isNull();

        PasswordEncoder encoder = config.passwordEncoder();
        assertThat(encoder.matches("pw", encoder.encode("pw"))).isTrue();
    }

    @Test
    void securityConfig_rejectsBlankOriginsCsv() {
        SecurityConfig config = new SecurityConfig();
        ReflectionTestUtils.setField(config, "allowedOriginsCsv", " , ");

        assertThatThrownBy(config::corsConfigurationSource)
                .isInstanceOf(IllegalStateException.class)
                .hasMessageContaining("CORS_ALLOWED_ORIGINS");
    }

    @Test
    void webSocketConfig_appliesSharedCorsNormalizationToStompEndpoints() {
        JwtHandshakeInterceptor handshake = mock(JwtHandshakeInterceptor.class);
        JwtChannelInterceptor channel = mock(JwtChannelInterceptor.class);
        StompSubscriptionInterceptor sub = mock(StompSubscriptionInterceptor.class);

        WebSocketConfig wsConfig = new WebSocketConfig(
                handshake, channel, sub, "https://app.example.com/, http://localhost:*/ , file://");

        StompEndpointRegistry registry = mock(StompEndpointRegistry.class);
        StompWebSocketEndpointRegistration reg = mock(StompWebSocketEndpointRegistration.class);
        when(registry.addEndpoint("/ws-logs")).thenReturn(reg);
        when(reg.setAllowedOriginPatterns(any(String[].class))).thenReturn(reg);

        wsConfig.registerStompEndpoints(registry);

        verify(reg).setAllowedOriginPatterns(
                "https://app.example.com",
                "http://localhost:*",
                "file://"
        );
        verify(reg).addInterceptors(handshake);

        MessageBrokerRegistry brokerRegistry = mock(MessageBrokerRegistry.class);
        wsConfig.configureMessageBroker(brokerRegistry);
        verify(brokerRegistry).enableSimpleBroker("/topic", "/queue");
        verify(brokerRegistry).setApplicationDestinationPrefixes("/app");
        verify(brokerRegistry).setUserDestinationPrefix("/user");

        ChannelRegistration channelReg = mock(ChannelRegistration.class);
        wsConfig.configureClientInboundChannel(channelReg);
        verify(channelReg).interceptors(channel, sub);
    }

    @Test
    void webSocketConfig_rejectsBlankOriginsCsv() {
        WebSocketConfig wsConfig = new WebSocketConfig(
                mock(JwtHandshakeInterceptor.class),
                mock(JwtChannelInterceptor.class),
                mock(StompSubscriptionInterceptor.class),
                "   ");

        assertThatThrownBy(() -> wsConfig.registerStompEndpoints(mock(StompEndpointRegistry.class)))
                .isInstanceOf(IllegalStateException.class)
                .hasMessageContaining("app.cors.allowed-origins");
    }
}
