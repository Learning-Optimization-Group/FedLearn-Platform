package com.federated.fl_platform_api.service;

import com.federated.fl_platform_api.exception.UserAlreadyExistsException;
import com.federated.fl_platform_api.model.OrgRole;
import com.federated.fl_platform_api.model.Organization;
import com.federated.fl_platform_api.model.OrganizationMembership;
import com.federated.fl_platform_api.model.User;
import com.federated.fl_platform_api.repository.OrganizationMembershipRepository;
import com.federated.fl_platform_api.repository.OrganizationRepository;
import com.federated.fl_platform_api.repository.UserRepository;
import org.springframework.beans.factory.annotation.Autowired;
import org.springframework.beans.factory.annotation.Value;
import org.springframework.security.crypto.password.PasswordEncoder;
import org.springframework.stereotype.Service;
import org.springframework.transaction.annotation.Transactional;

import java.time.Instant;
import java.util.Locale;
import java.util.UUID;

@Service
public class UserService {

    private final UserRepository userRepository;
    private final PasswordEncoder passwordEncoder;
    private final OrganizationMembershipRepository orgMembershipRepository;
    private final OrganizationRepository organizationRepository;

    @Value("${app.bootstrap.platform-org-name:Platform}")
    private String platformOrgName = "Platform";

    @Autowired
    public UserService(UserRepository userRepository,
                       PasswordEncoder passwordEncoder,
                       OrganizationMembershipRepository orgMembershipRepository,
                       OrganizationRepository organizationRepository) {
        this.userRepository = userRepository;
        this.passwordEncoder = passwordEncoder;
        this.orgMembershipRepository = orgMembershipRepository;
        this.organizationRepository = organizationRepository;
    }

    @Transactional
    public User registerUser(User userRequest) {
        if (userRepository.existsByUsername(userRequest.getUsername())) {
            throw new UserAlreadyExistsException(
                    "Username " + userRequest.getUsername() + " is already taken.");
        }
        if (userRepository.existsByEmail(userRequest.getEmail())) {
            throw new UserAlreadyExistsException(
                    "Email " + userRequest.getEmail() + " is already registered.");
        }

        User newUser = new User();
        newUser.setUsername(userRequest.getUsername());
        newUser.setEmail(userRequest.getEmail());
        newUser.setPassword(passwordEncoder.encode(userRequest.getPassword()));

        Instant now = Instant.now();
        newUser.setCreatedAt(now);
        newUser.setUpdatedAt(now);

        User saved = userRepository.save(newUser);
        if (saved.getId() != null) {
            UUID targetOrgId = resolveRegistrationOrgId();
            orgMembershipRepository.save(new OrganizationMembership(
                    targetOrgId, saved.getId(), OrgRole.MEMBER));
        }
        return saved;
    }

    private UUID resolveRegistrationOrgId() {
        String name = (platformOrgName == null || platformOrgName.isBlank()) ? "Platform" : platformOrgName;
        String slug = name.trim().toLowerCase(Locale.ROOT)
                .replaceAll("[^a-z0-9]+", "-")
                .replaceAll("^-+|-+$", "");
        if (slug.isEmpty()) {
            slug = "platform";
        }
        return organizationRepository.findBySlug(slug)
                .map(Organization::getId)
                .orElse(ProjectService.DEFAULT_ORG_ID);
    }
}
