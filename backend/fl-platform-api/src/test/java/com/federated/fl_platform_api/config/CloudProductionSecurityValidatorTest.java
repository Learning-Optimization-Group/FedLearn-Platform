package com.federated.fl_platform_api.config;

import org.junit.jupiter.api.Test;
import org.junit.jupiter.params.ParameterizedTest;
import org.junit.jupiter.params.provider.ValueSource;
import org.springframework.mock.env.MockEnvironment;

import static org.junit.jupiter.api.Assertions.assertDoesNotThrow;
import static org.junit.jupiter.api.Assertions.assertThrows;

class CloudProductionSecurityValidatorTest {

    private static MockEnvironment validProductionEnv() {
        return new MockEnvironment()
                .withProperty("app.jwt.secret", "prod-jwt-secret-that-is-random-and-distinct-123456")
                .withProperty("app.fl.token-secret", "prod-fl-secret-that-is-random-and-distinct-654321")
                .withProperty("app.internal.api-key", "prod-internal-api-key-distinct")
                .withProperty("app.auth.cookie.secure", "true")
                .withProperty("app.auth.cookie.same-site", "Strict")
                .withProperty("app.cors.allowed-origins", "https://app.fedlearn.io/")
                .withProperty("management.endpoints.web.exposure.include", "health,loggers")
                .withProperty("management.endpoint.health.show-details", "when-authorized");
    }

    private static MockEnvironment validEc2demoEnv() {
        MockEnvironment env = validProductionEnv()
                .withProperty("app.auth.cookie.secure", "false")
                .withProperty("app.auth.cookie.same-site", "Lax")
                .withProperty("app.cors.allowed-origins", "http://198.51.100.10:5173,https://demo.fedlearn.io");
        env.setActiveProfiles("ec2demo");
        return env;
    }

    @Test
    void productionValidHardenedConfig_bootsCleanly() {
        MockEnvironment env = validProductionEnv();
        env.setActiveProfiles("production");
        assertDoesNotThrow(() -> new CloudProductionSecurityValidator(env).validateOnBoot());
    }

    @Test
    void ec2demoValidConfigWithHttpCorsAndInsecureCookie_bootsCleanly() {
        MockEnvironment env = validEc2demoEnv();
        assertDoesNotThrow(() -> CloudProductionSecurityValidator.check(env));
    }

    @Test
    void nonDeployedProfiles_areNeverGatedEvenWithPermissiveSettings() {
        for (String[] profiles : new String[][]{{"dev"}, {"test"}, {}}) {
            MockEnvironment env = new MockEnvironment()
                    .withProperty("spring.h2.console.enabled", "true")
                    .withProperty("springdoc.swagger-ui.enabled", "true")
                    .withProperty("springdoc.api-docs.enabled", "true")
                    .withProperty("management.endpoints.web.exposure.include", "*")
                    .withProperty("management.endpoint.health.show-details", "always")
                    .withProperty("app.jwt.secret", "ZGV2LW9ubHktand0LXNlY3JldC1kby1ub3QtdXNlLWluLXByb2QhIQ==")
                    .withProperty("app.internal.api-key", "dev-only-internal-key-do-not-use-in-prod")
                    .withProperty("app.auth.cookie.same-site", "None")
                    .withProperty("app.auth.cookie.secure", "false")
                    .withProperty("app.cors.allowed-origins", "*,file://");
            env.setActiveProfiles(profiles);
            assertDoesNotThrow(() -> CloudProductionSecurityValidator.check(env));
        }
    }

    @Test
    void deployedWithDevOrTestCoactive_failsClosed() {
        MockEnvironment env = validProductionEnv();
        env.setActiveProfiles("production", "dev");
        assertThrows(IllegalStateException.class, () -> CloudProductionSecurityValidator.check(env));

        env.setActiveProfiles("ec2demo", "test");
        assertThrows(IllegalStateException.class, () -> CloudProductionSecurityValidator.check(env));
    }

    @Test
    void h2ConsoleAndSwagger_failClosedOnDeployedProfiles() {
        MockEnvironment h2 = validProductionEnv().withProperty("spring.h2.console.enabled", "true");
        h2.setActiveProfiles("production");
        assertThrows(IllegalStateException.class, () -> CloudProductionSecurityValidator.check(h2));

        MockEnvironment swagger = validEc2demoEnv().withProperty("springdoc.swagger-ui.enabled", "true");
        assertThrows(IllegalStateException.class, () -> CloudProductionSecurityValidator.check(swagger));

        MockEnvironment apiDocs = validProductionEnv().withProperty("springdoc.api-docs.enabled", "true");
        apiDocs.setActiveProfiles("production");
        assertThrows(IllegalStateException.class, () -> CloudProductionSecurityValidator.check(apiDocs));
    }

    @ParameterizedTest
    @ValueSource(strings = {"*", "env", "heapdump", "threaddump", "beans", "mappings", "configprops", "shutdown", "health, env", "HEALTH,HEAPDUMP"})
    void dangerousActuatorExposures_failClosed(String exposure) {
        MockEnvironment env = validProductionEnv()
                .withProperty("management.endpoints.web.exposure.include", exposure);
        env.setActiveProfiles("production");
        assertThrows(IllegalStateException.class, () -> CloudProductionSecurityValidator.check(env));
    }

    @Test
    void allowedActuatorExposures_pass() {
        MockEnvironment env = validProductionEnv()
                .withProperty("management.endpoints.web.exposure.include", "health, loggers");
        env.setActiveProfiles("production");
        assertDoesNotThrow(() -> CloudProductionSecurityValidator.check(env));
    }

    @Test
    void healthShowDetailsAlways_failsClosed() {
        MockEnvironment env = validProductionEnv()
                .withProperty("management.endpoint.health.show-details", "always");
        env.setActiveProfiles("production");
        assertThrows(IllegalStateException.class, () -> CloudProductionSecurityValidator.check(env));

        MockEnvironment probeDetails = validProductionEnv()
                .withProperty("management.endpoint.health.group.readiness.show-details", "ALWAYS");
        probeDetails.setActiveProfiles("production");
        assertThrows(IllegalStateException.class, () -> CloudProductionSecurityValidator.check(probeDetails));
    }

    @Test
    void committedDevAndTestSecrets_failClosed() {
        MockEnvironment devJwt = validProductionEnv()
                .withProperty("app.jwt.secret", "ZGV2LW9ubHktand0LXNlY3JldC1kby1ub3QtdXNlLWluLXByb2QhIQ==");
        devJwt.setActiveProfiles("production");
        assertThrows(IllegalStateException.class, () -> CloudProductionSecurityValidator.check(devJwt));

        MockEnvironment testJwt = validEc2demoEnv()
                .withProperty("app.fl.token-secret", "bXlfc2VjcmV0X2tleV90aGF0X2lzX2F0X2xlYXN0XzMyX2J5dGVzX2xvbmc=");
        assertThrows(IllegalStateException.class, () -> CloudProductionSecurityValidator.check(testJwt));

        MockEnvironment devApi = validProductionEnv()
                .withProperty("app.internal.api-key", "dev-only-internal-key-do-not-use-in-prod");
        devApi.setActiveProfiles("production");
        assertThrows(IllegalStateException.class, () -> CloudProductionSecurityValidator.check(devApi));

        MockEnvironment testApi = validEc2demoEnv()
                .withProperty("app.internal.api-key", "test-internal-key");
        assertThrows(IllegalStateException.class, () -> CloudProductionSecurityValidator.check(testApi));
    }

    @Test
    void sameSiteNoneWithoutSecure_failsClosed_whileWithSecurePasses() {
        MockEnvironment insecureNone = validEc2demoEnv()
                .withProperty("app.auth.cookie.same-site", "None")
                .withProperty("app.auth.cookie.secure", "false");
        assertThrows(IllegalStateException.class, () -> CloudProductionSecurityValidator.check(insecureNone));

        MockEnvironment secureNone = validProductionEnv()
                .withProperty("app.auth.cookie.same-site", "None")
                .withProperty("app.auth.cookie.secure", "true");
        secureNone.setActiveProfiles("production");
        assertDoesNotThrow(() -> CloudProductionSecurityValidator.check(secureNone));
    }

    @ParameterizedTest
    @ValueSource(strings = {"*", "*://*", "https://*", "http://*", "https://*/", "https://*:*", "https://*/foo", "http*://app.example.com", "file://", "file:///", "not-an-origin", ""})
    void wildcardOrFileOrEmptyCorsOrigins_failClosed(String badOrigin) {
        MockEnvironment env = validEc2demoEnv()
                .withProperty("app.cors.allowed-origins", badOrigin);
        assertThrows(IllegalStateException.class, () -> CloudProductionSecurityValidator.check(env));
    }

    @Test
    void productionHandlesIpv6OriginsBlankExposureTokensAndUnsetSecrets() {
        MockEnvironment env = new MockEnvironment()
                .withProperty("app.cors.allowed-origins", "https://[::1]:8443")
                .withProperty("management.endpoints.web.exposure.include", "health,,loggers");
        env.setActiveProfiles("production");
        assertDoesNotThrow(() -> CloudProductionSecurityValidator.check(env));
    }

    @Test
    void productionRequiresHttpsCors_whileEc2demoAllowsHttp() {
        MockEnvironment prodHttp = validProductionEnv()
                .withProperty("app.cors.allowed-origins", "http://app.fedlearn.io");
        prodHttp.setActiveProfiles("production");
        assertThrows(IllegalStateException.class, () -> CloudProductionSecurityValidator.check(prodHttp));

        MockEnvironment ec2Http = validEc2demoEnv()
                .withProperty("app.cors.allowed-origins", "http://app.fedlearn.io");
        assertDoesNotThrow(() -> CloudProductionSecurityValidator.check(ec2Http));
    }
}
