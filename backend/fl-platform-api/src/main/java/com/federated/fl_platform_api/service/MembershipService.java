package com.federated.fl_platform_api.service;

import com.federated.fl_platform_api.audit.Auditable;
import com.federated.fl_platform_api.dto.MembershipDto;
import com.federated.fl_platform_api.dto.NotificationDto;
import com.federated.fl_platform_api.exception.ResourceNotFoundException;
import com.federated.fl_platform_api.model.*;
import com.federated.fl_platform_api.repository.OrganizationMembershipRepository;
import com.federated.fl_platform_api.repository.ProjectMembershipRepository;
import com.federated.fl_platform_api.repository.ProjectRepository;
import com.federated.fl_platform_api.repository.UserRepository;
import org.springframework.beans.factory.annotation.Autowired;
import org.springframework.http.HttpStatus;
import org.springframework.stereotype.Service;
import org.springframework.transaction.annotation.Transactional;
import org.springframework.web.server.ResponseStatusException;

import java.util.List;
import java.util.UUID;
import java.util.stream.Collectors;

@Service
public class MembershipService {

    @Autowired private ProjectRepository projectRepository;
    @Autowired private ProjectMembershipRepository membershipRepository;
    @Autowired private UserRepository userRepository;
    @Autowired private OrganizationMembershipRepository orgMembershipRepository;
    @Autowired private AuthorizationService authz;
    @Autowired private NotificationService notifications;

    public List<MembershipDto> list(UUID projectId, MembershipRole filterRole) {
        Project project = projectRepository.findById(projectId)
            .orElseThrow(() -> ResourceNotFoundException.project(projectId));
        if (!authz.isInOrgScope(project.getOrgId()) || !canManageMembers(project)) {
            throw ResourceNotFoundException.project(projectId);
        }

        List<ProjectMembership> rows = (filterRole == null)
            ? membershipRepository.findByIdProjectId(projectId)
            : membershipRepository.findByIdProjectIdAndRole(projectId, filterRole);

        // Hide OWNER_SELF rows from API consumers (internal use only).
        return rows.stream()
            .filter(m -> m.getRole() != MembershipRole.OWNER)
            .map(this::toDto)
            .collect(Collectors.toList());
    }

    @Transactional
    @Auditable(action = AuditAction.PROJECT_MEMBER_ADDED, targetIdParam = "projectId", targetType = "PROJECT")
    public MembershipDto add(UUID projectId, String username, MembershipRole role) {
        if (role == MembershipRole.OWNER) {
            throw new ResponseStatusException(HttpStatus.BAD_REQUEST,
                "OWNER memberships are not user-creatable");
        }
        Project project = projectRepository.findById(projectId)
            .orElseThrow(() -> ResourceNotFoundException.project(projectId));
        if (!authz.isInOrgScope(project.getOrgId()) || !canAssignRole(project, role)) {
            throw ResourceNotFoundException.project(projectId);
        }

        User target = userRepository.findByUsername(username)
            .orElseThrow(() -> ResourceNotFoundException.forEntity("User", username));

        if (!belongsToProjectOrg(target, project)) {
            throw ResourceNotFoundException.forEntity("User", username);
        }

        if (project.getUser() != null && target.getId().equals(project.getUser().getId())) {
            throw new ResponseStatusException(HttpStatus.CONFLICT,
                "Owner is implicitly a participant; do not create a membership row for them");
        }
        if (membershipRepository.findByIdProjectIdAndIdUserId(projectId, target.getId()).isPresent()) {
            throw new ResponseStatusException(HttpStatus.CONFLICT,
                "User is already a member of this project");
        }

        User addedBy = authz.currentUser();
        ProjectMembership m = new ProjectMembership(
            project, target, role, JoinedVia.OWNER_ADD, addedBy);
        ProjectMembership saved = membershipRepository.save(m);

        notifyMembershipChanged(NotificationDto.Type.MEMBERSHIP_ADDED,
            project, addedBy, target, role);
        return toDto(saved);
    }

    @Transactional
    @Auditable(action = AuditAction.PROJECT_MEMBER_REMOVED, targetIdParam = "projectId", targetType = "PROJECT")
    public void remove(UUID projectId, Long userId) {
        Project project = projectRepository.findById(projectId)
            .orElseThrow(() -> ResourceNotFoundException.project(projectId));
        if (!authz.isInOrgScope(project.getOrgId()) || !canManageMembers(project)) {
            throw ResourceNotFoundException.project(projectId);
        }

        ProjectMembership existing = membershipRepository
            .findByIdProjectIdAndIdUserId(projectId, userId)
            .orElseThrow(() -> ResourceNotFoundException.forEntity("Membership", userId));

        if (!canAssignRole(project, existing.getRole())) {
            throw ResourceNotFoundException.project(projectId);
        }

        membershipRepository.deleteByIdProjectIdAndIdUserId(projectId, userId);

        User actor = authz.currentUser();
        notifyMembershipChanged(NotificationDto.Type.MEMBERSHIP_REMOVED,
            project, actor, existing.getUser(), existing.getRole());
    }

    private void notifyMembershipChanged(NotificationDto.Type type,
                                          Project project, User actor, User subject,
                                          MembershipRole role) {
        NotificationDto n = new NotificationDto();
        n.setType(type);
        n.setProjectId(project.getId());
        n.setProjectName(project.getName());
        n.setActorId(actor.getId());
        n.setActorUsername(actor.getUsername());
        n.setSubjectId(subject.getId());
        n.setSubjectUsername(subject.getUsername());
        n.setRole(role.name());
        notifications.notifyUser(subject.getId(), n);
    }

    private boolean canManageMembers(Project project) {
        return authz.isPlatformAdmin()
                || authz.isOwner(project)
                || authz.hasMembership(project, MembershipRole.MEMBER);
    }

    private boolean canAssignRole(Project project, MembershipRole role) {
        return authz.isPlatformAdmin()
                || authz.isOwner(project)
                || (role == MembershipRole.CLIENT && authz.hasMembership(project, MembershipRole.MEMBER));
    }

    private boolean belongsToProjectOrg(User target, Project project) {
        if (project.getOrgId() == null) {
            return false;
        }
        List<OrganizationMembership> memberships = orgMembershipRepository.findByUserId(target.getId());
        if (memberships.isEmpty()) {
            return ProjectService.DEFAULT_ORG_ID.equals(project.getOrgId());
        }
        return memberships.stream()
                .anyMatch(m -> project.getOrgId().equals(m.getOrgId()));
    }

    private MembershipDto toDto(ProjectMembership m) {
        MembershipDto d = new MembershipDto();
        d.setProjectId(m.getId().getProjectId());
        d.setUserId(m.getId().getUserId());
        d.setUsername(m.getUser() != null ? m.getUser().getUsername() : null);
        d.setRole(m.getRole().name());
        d.setPartitionId(m.getPartitionId());
        d.setJoinedVia(m.getJoinedVia() != null ? m.getJoinedVia().name() : null);
        d.setAddedAt(m.getAddedAt());
        return d;
    }
}
