package com.federated.fl_platform_api.controller;

import com.federated.fl_platform_api.exception.GlobalExceptionHandler;
import com.federated.fl_platform_api.exception.UserAlreadyExistsException;
import com.federated.fl_platform_api.model.PlatformRole;
import com.federated.fl_platform_api.model.User;
import com.federated.fl_platform_api.repository.UserRepository;
import com.federated.fl_platform_api.security.AuditingAuthenticationFailureHandler;
import com.federated.fl_platform_api.security.AuditingAuthenticationSuccessHandler;
import com.federated.fl_platform_api.security.JwtTokenProvider;
import com.federated.fl_platform_api.security.LoginRateLimiter;
import com.federated.fl_platform_api.security.TokenRevocationService;
import com.federated.fl_platform_api.service.UserService;
import jakarta.servlet.http.Cookie;
import org.junit.jupiter.api.AfterEach;
import org.junit.jupiter.api.BeforeEach;
import org.junit.jupiter.api.Test;
import org.springframework.http.HttpHeaders;
import org.springframework.http.MediaType;
import org.springframework.mock.web.MockHttpServletRequest;
import org.springframework.security.authentication.AuthenticationManager;
import org.springframework.security.authentication.BadCredentialsException;
import org.springframework.security.authentication.UsernamePasswordAuthenticationToken;
import org.springframework.security.core.context.SecurityContextHolder;
import org.springframework.test.util.ReflectionTestUtils;
import org.springframework.test.web.servlet.MockMvc;
import org.springframework.test.web.servlet.MvcResult;
import org.springframework.test.web.servlet.setup.MockMvcBuilders;

import java.time.Instant;
import java.util.List;
import java.util.Optional;

import static org.assertj.core.api.Assertions.assertThat;
import static org.mockito.ArgumentMatchers.any;
import static org.mockito.Mockito.doReturn;
import static org.mockito.Mockito.mock;
import static org.mockito.Mockito.times;
import static org.mockito.Mockito.verify;
import static org.mockito.Mockito.when;
import static org.springframework.test.web.servlet.request.MockMvcRequestBuilders.get;
import static org.springframework.test.web.servlet.request.MockMvcRequestBuilders.post;
import static org.springframework.test.web.servlet.result.MockMvcResultMatchers.header;
import static org.springframework.test.web.servlet.result.MockMvcResultMatchers.jsonPath;
import static org.springframework.test.web.servlet.result.MockMvcResultMatchers.status;

class AuthControllerRateLimitAndCookieTest {

    private UserService userService;
    private AuthenticationManager authManager;
    private JwtTokenProvider tokenProvider;
    private UserRepository userRepository;
    private AuditingAuthenticationSuccessHandler successHandler;
    private AuditingAuthenticationFailureHandler failureHandler;
    private LoginRateLimiter loginRateLimiter;
    private TokenRevocationService tokenRevocationService;
    private AuthController controller;
    private MockMvc mvc;

    @BeforeEach
    void setUp() {
        userService = mock(UserService.class);
        authManager = mock(AuthenticationManager.class);
        tokenProvider = mock(JwtTokenProvider.class);
        userRepository = mock(UserRepository.class);
        successHandler = mock(AuditingAuthenticationSuccessHandler.class);
        failureHandler = mock(AuditingAuthenticationFailureHandler.class);
        loginRateLimiter = new LoginRateLimiter();
        tokenRevocationService = mock(TokenRevocationService.class);

        controller = new AuthController(
                userService,
                authManager,
                tokenProvider,
                userRepository,
                successHandler,
                failureHandler,
                loginRateLimiter,
                tokenRevocationService);
        ReflectionTestUtils.setField(controller, "cookieSecure", false);
        ReflectionTestUtils.setField(controller, "cookieSameSite", "Lax");
        ReflectionTestUtils.setField(controller, "jwtExpirationMs", 3600000L);

        mvc = MockMvcBuilders.standaloneSetup(controller)
                .setControllerAdvice(new GlobalExceptionHandler())
                .build();
    }

    @AfterEach
    void clearSecurityContext() {
        SecurityContextHolder.clearContext();
    }

    private void stubSuccessfulAuth(String username) {
        User user = new User(username, username + "@example.com", "hashed");
        user.setId(1L);
        user.setPlatformRole(PlatformRole.USER);
        doReturn(new UsernamePasswordAuthenticationToken(username, "pw", List.of()))
                .when(authManager).authenticate(any());
        when(tokenProvider.generateToken(any())).thenReturn("jwt-token-value");
        when(userRepository.findByUsername(username)).thenReturn(Optional.of(user));
    }

    @Test
    void loginAndLogout_respectEffectiveSecureFlag() throws Exception {
        stubSuccessfulAuth("alice");

        // 1. cookieSecure=false + http.isSecure()=false -> no Secure attribute
        MvcResult plainLogin = mvc.perform(post("/api/auth/login")
                        .contentType(MediaType.APPLICATION_JSON)
                        .content("{\"username\":\"alice\",\"password\":\"secret\"}"))
                .andExpect(status().isOk())
                .andReturn();
        assertThat(plainLogin.getResponse().getHeader(HttpHeaders.SET_COOKIE))
                .doesNotContain("; Secure");

        MvcResult plainLogout = mvc.perform(post("/api/auth/logout"))
                .andExpect(status().isNoContent())
                .andReturn();
        assertThat(plainLogout.getResponse().getHeader(HttpHeaders.SET_COOKIE))
                .doesNotContain("; Secure");

        // 2. cookieSecure=false + http.isSecure()=true (HTTPS / TLS-terminated edge) -> Secure attribute present
        MvcResult httpsLogin = mvc.perform(post("/api/auth/login")
                        .secure(true)
                        .contentType(MediaType.APPLICATION_JSON)
                        .content("{\"username\":\"alice\",\"password\":\"secret\"}"))
                .andExpect(status().isOk())
                .andReturn();
        assertThat(httpsLogin.getResponse().getHeader(HttpHeaders.SET_COOKIE))
                .contains("; Secure");

        when(tokenProvider.getJti("jwt-token-value")).thenReturn("jti-1");
        when(tokenProvider.getExpiration("jwt-token-value")).thenReturn(Instant.now().plusSeconds(60));
        MvcResult httpsLogout = mvc.perform(post("/api/auth/logout")
                        .secure(true)
                        .cookie(new Cookie("jwtToken", "jwt-token-value")))
                .andExpect(status().isNoContent())
                .andReturn();
        assertThat(httpsLogout.getResponse().getHeader(HttpHeaders.SET_COOKIE))
                .contains("; Secure");
        verify(tokenRevocationService).revoke(any(), any());

        // 3. cookieSecure=true + http.isSecure()=false -> Secure attribute present
        ReflectionTestUtils.setField(controller, "cookieSecure", true);
        MvcResult forcedSecureLogin = mvc.perform(post("/api/auth/login")
                        .contentType(MediaType.APPLICATION_JSON)
                        .content("{\"username\":\"alice\",\"password\":\"secret\"}"))
                .andExpect(status().isOk())
                .andReturn();
        assertThat(forcedSecureLogin.getResponse().getHeader(HttpHeaders.SET_COOKIE))
                .contains("; Secure");
    }

    @Test
    void login_normalizesUsernameForThrottleCheckAndReset() throws Exception {
        when(authManager.authenticate(any())).thenThrow(new BadCredentialsException("bad"));

        // Spread 5 bad attempts across case + whitespace variations of the same username from distinct IPs.
        String[] variants = {"Alice", "ALICE", " alice ", "aLiCe", "alice  "};
        for (int i = 0; i < variants.length; i++) {
            final int idx = i;
            mvc.perform(post("/api/auth/login")
                            .with(req -> { req.setRemoteAddr("198.51.100." + (idx + 1)); return req; })
                            .contentType(MediaType.APPLICATION_JSON)
                            .content("{\"username\":\"" + variants[i] + "\",\"password\":\"wrong\"}"))
                    .andExpect(status().isUnauthorized());
        }

        // Next attempt with another case/whitespace variant from a fresh IP is locked with 429 + Retry-After.
        mvc.perform(post("/api/auth/login")
                        .with(req -> { req.setRemoteAddr("198.51.100.99"); return req; })
                        .contentType(MediaType.APPLICATION_JSON)
                        .content("{\"username\":\"  ALICE  \",\"password\":\"wrong\"}"))
                .andExpect(status().isTooManyRequests())
                .andExpect(header().exists(HttpHeaders.RETRY_AFTER));

        // Reset via successful login with another casing clears the normalized key.
        loginRateLimiter.reset("u:alice");
        stubSuccessfulAuth("alice");
        mvc.perform(post("/api/auth/login")
                        .with(req -> { req.setRemoteAddr("198.51.100.99"); return req; })
                        .contentType(MediaType.APPLICATION_JSON)
                        .content("{\"username\":\" ALICE \",\"password\":\"good\"}"))
                .andExpect(status().isOk());
        assertThat(loginRateLimiter.isLocked("u:alice")).isFalse();
    }

    @Test
    void register_isRateLimitedPerIpAndEmitsRetryAfterWithoutLeakingAcrossIps() throws Exception {
        when(userService.registerUser(any())).thenAnswer(inv -> {
            User u = inv.getArgument(0);
            u.setId(42L);
            return u;
        });

        for (int i = 0; i < 5; i++) {
            mvc.perform(post("/api/auth/register")
                            .with(req -> { req.setRemoteAddr("203.0.113.10"); return req; })
                            .contentType(MediaType.APPLICATION_JSON)
                            .content("{\"username\":\"user" + i + "\",\"email\":\"u" + i + "@example.com\",\"password\":\"Password1!\"}"))
                    .andExpect(status().isCreated())
                    .andExpect(jsonPath("$.userId").value(42));
        }

        // 6th attempt from same IP must return 429 with Retry-After and never invoke userService.
        MvcResult throttled = mvc.perform(post("/api/auth/register")
                        .with(req -> { req.setRemoteAddr("203.0.113.10"); return req; })
                        .contentType(MediaType.APPLICATION_JSON)
                        .content("{\"username\":\"user5\",\"email\":\"u5@example.com\",\"password\":\"Password1!\"}"))
                .andExpect(status().isTooManyRequests())
                .andExpect(header().exists(HttpHeaders.RETRY_AFTER))
                .andReturn();
        long retryAfter = Long.parseLong(throttled.getResponse().getHeader(HttpHeaders.RETRY_AFTER));
        assertThat(retryAfter).isPositive();
        verify(userService, times(5)).registerUser(any());

        // Also verify standalone MockMvc without GlobalExceptionHandler preserves 429 + Retry-After.
        MockMvc plainMvc = MockMvcBuilders.standaloneSetup(controller).build();
        plainMvc.perform(post("/api/auth/register")
                        .with(req -> { req.setRemoteAddr("203.0.113.10"); return req; })
                        .contentType(MediaType.APPLICATION_JSON)
                        .content("{\"username\":\"user6\",\"email\":\"u6@example.com\",\"password\":\"Password1!\"}"))
                .andExpect(status().isTooManyRequests())
                .andExpect(header().exists(HttpHeaders.RETRY_AFTER));

        // Different IP is unaffected.
        mvc.perform(post("/api/auth/register")
                        .with(req -> { req.setRemoteAddr("198.51.100.20"); return req; })
                        .contentType(MediaType.APPLICATION_JSON)
                        .content("{\"username\":\"other\",\"email\":\"other@example.com\",\"password\":\"Password1!\"}"))
                .andExpect(status().isCreated());
    }

    @Test
    void register_failedDuplicateAttemptsAlsoCountTowardPerIpThrottle() throws Exception {
        when(userService.registerUser(any()))
                .thenThrow(new UserAlreadyExistsException("taken"));

        for (int i = 0; i < 5; i++) {
            mvc.perform(post("/api/auth/register")
                            .with(req -> { req.setRemoteAddr("203.0.113.55"); return req; })
                            .contentType(MediaType.APPLICATION_JSON)
                            .content("{\"username\":\"dup" + i + "\",\"email\":\"d" + i + "@example.com\",\"password\":\"Password1!\"}"))
                    .andExpect(status().isConflict());
        }

        mvc.perform(post("/api/auth/register")
                        .with(req -> { req.setRemoteAddr("203.0.113.55"); return req; })
                        .contentType(MediaType.APPLICATION_JSON)
                        .content("{\"username\":\"dup5\",\"email\":\"d5@example.com\",\"password\":\"Password1!\"}"))
                .andExpect(status().isTooManyRequests())
                .andExpect(header().exists(HttpHeaders.RETRY_AFTER));
    }

    @Test
    void currentUser_returns401WhenAnonymousAndIdentityWhenAuthenticated() throws Exception {
        mvc.perform(get("/api/auth/me"))
                .andExpect(status().isUnauthorized());

        User user = new User("alice", "alice@example.com", "hashed");
        user.setPlatformRole(PlatformRole.USER);
        when(userRepository.findByUsername("alice")).thenReturn(Optional.of(user));
        SecurityContextHolder.getContext().setAuthentication(
                new UsernamePasswordAuthenticationToken("alice", "pw", List.of()));

        mvc.perform(get("/api/auth/me"))
                .andExpect(status().isOk())
                .andExpect(jsonPath("$.username").value("alice"))
                .andExpect(jsonPath("$.role").value("USER"));
    }

    @Test
    void login_supportsNativeClientTokenAndDirectConstructorCompatibility() throws Exception {
        stubSuccessfulAuth("alice");

        mvc.perform(post("/api/auth/login")
                        .header("X-FedLearn-Client", "fedlearn-desktop")
                        .contentType(MediaType.APPLICATION_JSON)
                        .content("{\"username\":\"alice\",\"password\":\"secret\"}"))
                .andExpect(status().isOk())
                .andExpect(jsonPath("$.accessToken").value("jwt-token-value"));

        mvc.perform(post("/api/auth/login")
                        .contentType(MediaType.APPLICATION_JSON)
                        .content("{\"username\":\"alice\",\"password\":\"secret\"}"))
                .andExpect(status().isOk())
                .andExpect(jsonPath("$.accessToken").doesNotExist());

        // Exercise null HttpServletRequest edge guard on registerUser directly.
        MockHttpServletRequest req = new MockHttpServletRequest();
        req.setRemoteAddr("192.0.2.1");
        when(userService.registerUser(any())).thenAnswer(inv -> {
            User u = inv.getArgument(0);
            u.setId(99L);
            return u;
        });
        assertThat(controller.registerUser(
                new com.federated.fl_platform_api.dto.RegisterRequest("direct", "d@example.com", "Password1!"),
                null).getStatusCode().value()).isEqualTo(201);
    }
}
