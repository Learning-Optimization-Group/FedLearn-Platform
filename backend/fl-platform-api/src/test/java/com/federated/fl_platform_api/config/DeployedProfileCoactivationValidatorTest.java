package com.federated.fl_platform_api.config;

import org.junit.jupiter.api.Test;
import org.junit.jupiter.params.ParameterizedTest;
import org.junit.jupiter.params.provider.CsvSource;
import org.springframework.mock.env.MockEnvironment;

import static org.junit.jupiter.api.Assertions.assertDoesNotThrow;
import static org.junit.jupiter.api.Assertions.assertThrows;

class DeployedProfileCoactivationValidatorTest {

    @ParameterizedTest
    @CsvSource({
            "production,dev",
            "production,test",
            "ec2demo,dev",
            "ec2demo,test",
            "dev,production",
            "test,ec2demo"
    })
    void deployedWithLocalProfile_failsClosed(String first, String second) {
        assertThrows(IllegalStateException.class,
                () -> DeployedProfileCoactivationValidator.check(new String[]{first, second}));
    }

    @Test
    void singleOrLocalOnlyProfiles_areAllowed() {
        assertDoesNotThrow(() -> DeployedProfileCoactivationValidator.check(new String[]{"production"}));
        assertDoesNotThrow(() -> DeployedProfileCoactivationValidator.check(new String[]{"ec2demo"}));
        assertDoesNotThrow(() -> DeployedProfileCoactivationValidator.check(new String[]{"dev"}));
        assertDoesNotThrow(() -> DeployedProfileCoactivationValidator.check(new String[]{"test"}));
        assertDoesNotThrow(() -> DeployedProfileCoactivationValidator.check(new String[]{"dev", "test"}));
        assertDoesNotThrow(() -> DeployedProfileCoactivationValidator.check(new String[]{}));
        assertDoesNotThrow(() -> DeployedProfileCoactivationValidator.check(null));
        assertDoesNotThrow(() -> DeployedProfileCoactivationValidator.check(new String[]{null, "production"}));
    }

    @Test
    void validateOnBoot_readsEnvironmentActiveProfiles() {
        MockEnvironment bad = new MockEnvironment();
        bad.setActiveProfiles("production", "dev");
        assertThrows(IllegalStateException.class,
                () -> new DeployedProfileCoactivationValidator(bad).validateOnBoot());

        MockEnvironment good = new MockEnvironment();
        good.setActiveProfiles("production");
        assertDoesNotThrow(() -> new DeployedProfileCoactivationValidator(good).validateOnBoot());
    }
}
