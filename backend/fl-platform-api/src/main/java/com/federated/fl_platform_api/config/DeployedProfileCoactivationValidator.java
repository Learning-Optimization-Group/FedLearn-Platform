package com.federated.fl_platform_api.config;

import jakarta.annotation.PostConstruct;
import java.util.Arrays;
import java.util.List;
import java.util.Set;
import org.springframework.core.env.Environment;
import org.springframework.stereotype.Component;

/**
 * Fails closed at startup when a deployed Spring profile ({@code production} or {@code ec2demo})
 * is co-activated alongside a local convenience profile ({@code dev} or {@code test}).
 */
@Component
public class DeployedProfileCoactivationValidator {

    static final Set<String> DEPLOYED_PROFILES = Set.of("ec2demo", "production");
    static final Set<String> LOCAL_PROFILES = Set.of("dev", "test");

    private final Environment environment;

    public DeployedProfileCoactivationValidator(Environment environment) {
        this.environment = environment;
    }

    @PostConstruct
    void validateOnBoot() {
        check(environment.getActiveProfiles());
    }

    static void check(String[] activeProfiles) {
        if (activeProfiles == null || activeProfiles.length == 0) {
            return;
        }
        List<String> deployed = Arrays.stream(activeProfiles)
                .filter(p -> p != null && DEPLOYED_PROFILES.contains(p))
                .toList();
        List<String> local = Arrays.stream(activeProfiles)
                .filter(p -> p != null && LOCAL_PROFILES.contains(p))
                .toList();
        if (!deployed.isEmpty() && !local.isEmpty()) {
            throw new IllegalStateException(
                    "Deployed profile(s) " + deployed + " must not be co-activated alongside "
                            + "local profile(s) " + local + ". Remove dev/test from active profiles.");
        }
    }
}
