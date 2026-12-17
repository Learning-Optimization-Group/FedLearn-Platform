package com.federated.fl_platform_api;

import com.federated.fl_platform_api.exception.UserAlreadyExistsException;
import com.federated.fl_platform_api.model.OrgRole;
import com.federated.fl_platform_api.model.Organization;
import com.federated.fl_platform_api.model.OrganizationMembership;
import com.federated.fl_platform_api.model.User;
import com.federated.fl_platform_api.repository.OrganizationMembershipRepository;
import com.federated.fl_platform_api.repository.OrganizationRepository;
import com.federated.fl_platform_api.repository.UserRepository;
import com.federated.fl_platform_api.service.ProjectService;
import com.federated.fl_platform_api.service.UserService;
import org.junit.jupiter.api.Test;
import org.junit.jupiter.api.extension.ExtendWith;
import org.mockito.ArgumentCaptor;
import org.mockito.InjectMocks;
import org.mockito.Mock;
import org.mockito.junit.jupiter.MockitoExtension;
import org.springframework.security.crypto.password.PasswordEncoder;

import java.util.Optional;
import java.util.UUID;

import static org.junit.jupiter.api.Assertions.*;
import static org.mockito.ArgumentMatchers.any;
import static org.mockito.Mockito.*;

@ExtendWith(MockitoExtension.class)
@SuppressWarnings("null")
class UserServiceTest {

    @Mock
    private UserRepository userRepository;

    @Mock
    private PasswordEncoder passwordEncoder;

    @Mock
    private OrganizationMembershipRepository orgMembershipRepository;

    @Mock
    private OrganizationRepository organizationRepository;

    @InjectMocks
    private UserService userService;

    private User buildRequest(String username, String email) {
        User u = new User();
        u.setUsername(username);
        u.setEmail(email);
        u.setPassword("plaintext");
        return u;
    }

    @Test
    void registerUser_withNewCredentials_shouldSaveAndReturnUser() {
        when(userRepository.existsByUsername("alice")).thenReturn(false);
        when(userRepository.existsByEmail("alice@example.com")).thenReturn(false);
        when(passwordEncoder.encode("plaintext")).thenReturn("$hashed$");
        when(organizationRepository.findBySlug("platform")).thenReturn(Optional.empty());
        when(userRepository.save(any())).thenAnswer(inv -> {
            User u = inv.getArgument(0);
            u.setId(42L);
            return u;
        });

        User result = userService.registerUser(buildRequest("alice", "alice@example.com"));

        assertNotNull(result);
        assertEquals("alice", result.getUsername());
        assertEquals("$hashed$", result.getPassword());
        verify(userRepository).save(any());
        ArgumentCaptor<OrganizationMembership> membershipCaptor =
                ArgumentCaptor.forClass(OrganizationMembership.class);
        verify(orgMembershipRepository).save(membershipCaptor.capture());
        assertEquals(ProjectService.DEFAULT_ORG_ID, membershipCaptor.getValue().getOrgId());
        assertEquals(42L, membershipCaptor.getValue().getUserId());
        assertEquals(OrgRole.MEMBER, membershipCaptor.getValue().getOrgRole());
    }

    @Test
    void registerUser_whenBootstrapPlatformOrgExists_shouldEnrollInPlatformOrg() {
        UUID platformOrgId = UUID.randomUUID();
        when(userRepository.existsByUsername("bob")).thenReturn(false);
        when(userRepository.existsByEmail("bob@example.com")).thenReturn(false);
        when(passwordEncoder.encode("plaintext")).thenReturn("$hashed$");
        when(organizationRepository.findBySlug("platform"))
                .thenReturn(Optional.of(new Organization(platformOrgId, "Platform", "platform")));
        when(userRepository.save(any())).thenAnswer(inv -> {
            User u = inv.getArgument(0);
            u.setId(99L);
            return u;
        });

        userService.registerUser(buildRequest("bob", "bob@example.com"));

        ArgumentCaptor<OrganizationMembership> membershipCaptor =
                ArgumentCaptor.forClass(OrganizationMembership.class);
        verify(orgMembershipRepository).save(membershipCaptor.capture());
        assertEquals(platformOrgId, membershipCaptor.getValue().getOrgId());
        assertEquals(99L, membershipCaptor.getValue().getUserId());
        assertEquals(OrgRole.MEMBER, membershipCaptor.getValue().getOrgRole());
    }

    @Test
    void registerUser_withDuplicateUsername_shouldThrowUserAlreadyExistsException() {
        when(userRepository.existsByUsername("alice")).thenReturn(true);

        assertThrows(UserAlreadyExistsException.class,
                () -> userService.registerUser(buildRequest("alice", "other@example.com")));

        verify(userRepository, never()).save(any());
        verify(orgMembershipRepository, never()).save(any());
    }

    @Test
    void registerUser_withDuplicateEmail_shouldThrowUserAlreadyExistsException() {
        when(userRepository.existsByUsername("newuser")).thenReturn(false);
        when(userRepository.existsByEmail("alice@example.com")).thenReturn(true);

        assertThrows(UserAlreadyExistsException.class,
                () -> userService.registerUser(buildRequest("newuser", "alice@example.com")));

        verify(userRepository, never()).save(any());
        verify(orgMembershipRepository, never()).save(any());
    }
}
