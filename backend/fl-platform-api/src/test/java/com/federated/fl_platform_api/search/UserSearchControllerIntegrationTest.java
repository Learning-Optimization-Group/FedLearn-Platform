package com.federated.fl_platform_api.search;

import com.federated.fl_platform_api.model.OrgRole;
import com.federated.fl_platform_api.model.OrganizationMembership;
import com.federated.fl_platform_api.model.User;
import com.federated.fl_platform_api.repository.OrganizationMembershipRepository;
import com.federated.fl_platform_api.repository.UserRepository;
import org.junit.jupiter.api.Test;
import org.springframework.beans.factory.annotation.Autowired;
import org.springframework.boot.test.context.SpringBootTest;
import org.springframework.boot.test.web.client.TestRestTemplate;
import org.springframework.http.*;
import org.springframework.security.crypto.password.PasswordEncoder;
import org.springframework.test.annotation.DirtiesContext;
import org.springframework.test.context.ActiveProfiles;

import java.util.List;
import java.util.Map;
import java.util.UUID;

import static org.junit.jupiter.api.Assertions.*;

@SpringBootTest(webEnvironment = SpringBootTest.WebEnvironment.RANDOM_PORT)
@ActiveProfiles("test")
@DirtiesContext(classMode = DirtiesContext.ClassMode.AFTER_EACH_TEST_METHOD)
class UserSearchControllerIntegrationTest {

    private static final UUID DEFAULT_ORG_ID = UUID.fromString("00000000-0000-0000-0000-000000000001");

    @Autowired TestRestTemplate restTemplate;
    @Autowired UserRepository userRepository;
    @Autowired OrganizationMembershipRepository orgMembershipRepository;
    @Autowired PasswordEncoder passwordEncoder;

    private User createUser(String username) {
        return createUserInOrg(username, DEFAULT_ORG_ID);
    }

    private User createUserInOrg(String username, UUID orgId) {
        User saved = userRepository.save(new User(username, username + "@example.com",
            passwordEncoder.encode("Password1!")));
        if (orgId != null) {
            orgMembershipRepository.save(new OrganizationMembership(orgId, saved.getId(), OrgRole.MEMBER));
        }
        return saved;
    }

    private String loginAs(String username) {
        HttpHeaders h = new HttpHeaders();
        h.setContentType(MediaType.APPLICATION_JSON);
        @SuppressWarnings({"unchecked", "rawtypes"})
        ResponseEntity<Map> resp = restTemplate.exchange(
            "/api/auth/login", HttpMethod.POST,
            new HttpEntity<>(Map.of("username", username, "password", "Password1!"), h),
            Map.class);
        assertEquals(HttpStatus.OK, resp.getStatusCode());
        return resp.getHeaders().getFirst(HttpHeaders.SET_COOKIE).split(";")[0];
    }

    private HttpHeaders headers(String cookie) {
        HttpHeaders h = new HttpHeaders();
        h.add(HttpHeaders.COOKIE, cookie);
        return h;
    }

    @Test
    void search_prefixMatch_caseInsensitive() {
        createUser("alice_srch");
        createUser("ALICE_upper");
        createUser("bob_srch");
        String cookie = loginAs("alice_srch");

        @SuppressWarnings({"unchecked", "rawtypes"})
        ResponseEntity<List> resp = restTemplate.exchange(
            "/api/users/search?q=alice", HttpMethod.GET,
            new HttpEntity<>(headers(cookie)), List.class);
        assertEquals(HttpStatus.OK, resp.getStatusCode());
        assertNotNull(resp.getBody());
        assertEquals(2, resp.getBody().size());
    }

    @Test
    void search_queryTooShort_returnsEmpty() {
        createUser("user_short");
        String cookie = loginAs("user_short");

        @SuppressWarnings({"unchecked", "rawtypes"})
        ResponseEntity<List> resp = restTemplate.exchange(
            "/api/users/search?q=u", HttpMethod.GET,
            new HttpEntity<>(headers(cookie)), List.class);
        assertEquals(HttpStatus.OK, resp.getStatusCode());
        assertNotNull(resp.getBody());
        assertTrue(resp.getBody().isEmpty());
    }

    @Test
    void search_rateLimitExceeded_returns429() {
        createUser("user_rl");
        String cookie = loginAs("user_rl");

        // 30 allowed requests
        for (int i = 0; i < 30; i++) {
            @SuppressWarnings({"unchecked", "rawtypes"})
            ResponseEntity<List> resp = restTemplate.exchange(
                "/api/users/search?q=user", HttpMethod.GET,
                new HttpEntity<>(headers(cookie)), List.class);
            assertEquals(HttpStatus.OK, resp.getStatusCode(),
                "Request " + (i + 1) + " should succeed");
        }

        // 31st must be rejected
        @SuppressWarnings({"unchecked", "rawtypes"})
        ResponseEntity<Map> limited = restTemplate.exchange(
            "/api/users/search?q=user", HttpMethod.GET,
            new HttpEntity<>(headers(cookie)), Map.class);
        assertEquals(HttpStatus.TOO_MANY_REQUESTS, limited.getStatusCode());
    }

    @Test
    void search_scopesResultsToCallersOrgAndEscapesWildcards() {
        createUser("alice_in_org");
        createUserInOrg("alice_other_org", UUID.randomUUID());
        createUser("al_underscore");
        createUser("alXunderscore");
        String cookie = loginAs("alice_in_org");

        @SuppressWarnings({"unchecked", "rawtypes"})
        ResponseEntity<List> orgScoped = restTemplate.exchange(
            "/api/users/search?q=alice", HttpMethod.GET,
            new HttpEntity<>(headers(cookie)), List.class);
        assertEquals(HttpStatus.OK, orgScoped.getStatusCode());
        assertEquals(1, orgScoped.getBody().size());

        @SuppressWarnings({"unchecked", "rawtypes"})
        ResponseEntity<List> wildcardEscaped = restTemplate.exchange(
            "/api/users/search?q=al_", HttpMethod.GET,
            new HttpEntity<>(headers(cookie)), List.class);
        assertEquals(HttpStatus.OK, wildcardEscaped.getStatusCode());
        assertEquals(1, wildcardEscaped.getBody().size());
    }
}
