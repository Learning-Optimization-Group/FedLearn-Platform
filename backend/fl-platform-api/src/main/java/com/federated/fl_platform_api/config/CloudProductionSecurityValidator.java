package com.federated.fl_platform_api.config;

import jakarta.annotation.PostConstruct;
import java.util.Arrays;
import java.util.List;
import java.util.Locale;
import java.util.Set;
import org.springframework.core.env.Environment;
import org.springframework.stereotype.Component;

/**
 * Fail-closed boot guard for deployed profiles ({@code production} and {@code ec2demo}).
 *
 * <p>Blocks dangerous debug/inspection surfaces, committed dev/test credentials, insecure cookie
 * settings, and overly broad or non-HTTPS CORS allowlists before the servlet container starts
 * serving traffic. Inactive under {@code dev}, {@code test}, or unprofiled runs.
 */
@Component
public class CloudProductionSecurityValidator {

    private static final Set<String> DANGEROUS_ACTUATOR_ENDPOINTS = Set.of(
            "*", "env", "heapdump", "threaddump", "beans", "mappings", "configprops", "shutdown");

    private static final Set<String> KNOWN_DEV_TEST_SECRETS = Set.of(
            "ZGV2LW9ubHktand0LXNlY3JldC1kby1ub3QtdXNlLWluLXByb2QhIQ==",
            "bXlfc2VjcmV0X2tleV90aGF0X2lzX2F0X2xlYXN0XzMyX2J5dGVzX2xvbmc=",
            "dev-only-internal-key-do-not-use-in-prod",
            "test-internal-key");

    private static final String DEV_JWT_SECRET_PREFIX = "ZGV2LW9ubHk";

    private final Environment environment;

    public CloudProductionSecurityValidator(Environment environment) {
        this.environment = environment;
    }

    @PostConstruct
    void validateOnBoot() {
        check(environment);
    }

    static void check(Environment env) {
        String[] activeProfiles = env.getActiveProfiles();
        boolean isProduction = hasProfile(activeProfiles, "production");
        boolean isEc2demo = hasProfile(activeProfiles, "ec2demo");
        if (!isProduction && !isEc2demo) {
            return;
        }

        DeployedProfileCoactivationValidator.check(activeProfiles);

        if (isTrue(env, "spring.h2.console.enabled")) {
            throw new IllegalStateException(
                    "spring.h2.console.enabled=true is forbidden on deployed profiles");
        }
        if (isTrue(env, "springdoc.swagger-ui.enabled") || isTrue(env, "springdoc.api-docs.enabled")) {
            throw new IllegalStateException(
                    "Swagger/OpenAPI endpoints (springdoc.*) must not be enabled on deployed profiles");
        }

        checkActuatorExposure(env.getProperty("management.endpoints.web.exposure.include"));
        checkHealthDetails(env);
        checkSecretProperty(env, "app.jwt.secret");
        checkSecretProperty(env, "app.fl.token-secret");
        checkSecretProperty(env, "app.internal.api-key");
        checkCookieSecurity(env);
        checkCorsOrigins(env.getProperty("app.cors.allowed-origins"), isProduction);
    }

    private static void checkActuatorExposure(String exposureInclude) {
        if (exposureInclude == null || exposureInclude.isBlank()) {
            return;
        }
        for (String raw : exposureInclude.split(",")) {
            String endpoint = raw.trim().toLowerCase(Locale.ROOT);
            if (endpoint.isEmpty()) {
                continue;
            }
            if (DANGEROUS_ACTUATOR_ENDPOINTS.contains(endpoint)) {
                throw new IllegalStateException(
                        "Actuator web exposure '" + endpoint
                                + "' is forbidden on deployed profiles (allowed: health,loggers)");
            }
        }
    }

    private static void checkHealthDetails(Environment env) {
        for (String key : List.of(
                "management.endpoint.health.show-details",
                "management.endpoint.health.group.liveness.show-details",
                "management.endpoint.health.group.readiness.show-details")) {
            String val = env.getProperty(key);
            if (val != null && "always".equalsIgnoreCase(val.trim())) {
                throw new IllegalStateException(
                        key + "=always is forbidden on deployed profiles; restrict to when-authorized or never");
            }
        }
    }

    private static void checkSecretProperty(Environment env, String propertyName) {
        String value = env.getProperty(propertyName);
        if (value == null) {
            return;
        }
        String trimmed = value.trim();
        if (KNOWN_DEV_TEST_SECRETS.contains(trimmed) || trimmed.startsWith(DEV_JWT_SECRET_PREFIX)) {
            throw new IllegalStateException(
                    propertyName + " is set to a known committed dev/test secret on a deployed profile");
        }
    }

    private static void checkCookieSecurity(Environment env) {
        String sameSite = env.getProperty("app.auth.cookie.same-site");
        boolean secure = isTrue(env, "app.auth.cookie.secure");
        if (sameSite != null && "None".equalsIgnoreCase(sameSite.trim()) && !secure) {
            throw new IllegalStateException(
                    "app.auth.cookie.same-site=None requires app.auth.cookie.secure=true on deployed profiles");
        }
    }

    private static void checkCorsOrigins(String allowedOriginsCsv, boolean isProduction) {
        List<String> origins = CorsOriginNormalizer.parseAndNormalize(allowedOriginsCsv);
        if (origins.isEmpty()) {
            throw new IllegalStateException(
                    "app.cors.allowed-origins must be set to a non-empty allowlist on deployed profiles");
        }
        for (String origin : origins) {
            String lower = origin.toLowerCase(Locale.ROOT);
            if ("*".equals(lower) || lower.startsWith("*:")) {
                throw new IllegalStateException("Wildcard CORS origin '" + origin + "' is forbidden");
            }
            if (lower.startsWith("file:")) {
                throw new IllegalStateException("file:// CORS origin '" + origin + "' is forbidden on deployed profiles");
            }
            int schemeSep = lower.indexOf("://");
            if (schemeSep <= 0) {
                throw new IllegalStateException("Malformed CORS origin '" + origin + "'");
            }
            String scheme = lower.substring(0, schemeSep);
            String authorityAndRest = lower.substring(schemeSep + 3);
            if (scheme.contains("*")) {
                throw new IllegalStateException("Wildcard CORS scheme '" + origin + "' is forbidden");
            }
            String host = extractHost(authorityAndRest);
            if (host.isEmpty() || "*".equals(host) || "**".equals(host) || "*.*".equals(host)) {
                throw new IllegalStateException("Wildcard CORS origin '" + origin + "' is forbidden");
            }
            if (isProduction && !"https".equals(scheme)) {
                throw new IllegalStateException(
                        "Production profile requires https:// CORS origins, got: '" + origin + "'");
            }
        }
    }

    private static String extractHost(String authorityAndRest) {
        int slashIdx = authorityAndRest.indexOf('/');
        String authority = slashIdx >= 0 ? authorityAndRest.substring(0, slashIdx) : authorityAndRest;
        if (authority.startsWith("[")) {
            int closeBracket = authority.indexOf(']');
            return closeBracket >= 0 ? authority.substring(0, closeBracket + 1) : authority;
        }
        int colonIdx = authority.indexOf(':');
        return colonIdx >= 0 ? authority.substring(0, colonIdx) : authority;
    }

    private static boolean hasProfile(String[] activeProfiles, String target) {
        if (activeProfiles == null) {
            return false;
        }
        return Arrays.stream(activeProfiles).anyMatch(target::equals);
    }

    private static boolean isTrue(Environment env, String key) {
        return Boolean.TRUE.equals(env.getProperty(key, Boolean.class, false));
    }
}
