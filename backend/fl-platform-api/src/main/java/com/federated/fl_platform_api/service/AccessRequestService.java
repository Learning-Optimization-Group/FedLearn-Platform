package com.federated.fl_platform_api.service;

import com.federated.fl_platform_api.dto.*;
import com.federated.fl_platform_api.email.EmailMessage;
import com.federated.fl_platform_api.email.EmailService;
import com.federated.fl_platform_api.exception.ResourceNotFoundException;
import com.federated.fl_platform_api.model.*;
import com.federated.fl_platform_api.repository.*;
import org.slf4j.Logger;
import org.slf4j.LoggerFactory;
import org.springframework.beans.factory.annotation.Autowired;
import org.springframework.http.HttpStatus;
import org.springframework.stereotype.Service;
import org.springframework.transaction.annotation.Transactional;
import org.springframework.web.server.ResponseStatusException;
import org.springframework.web.util.HtmlUtils;

import java.time.Instant;
import java.util.List;
import java.util.Map;
import java.util.Optional;
import java.util.UUID;
import java.util.stream.Collectors;

@Service
public class AccessRequestService {

    private static final Logger log = LoggerFactory.getLogger(AccessRequestService.class);

    @Autowired private ProjectRepository projectRepository;
    @Autowired private ProjectAccessRequestRepository requestRepository;
    @Autowired private ProjectMembershipRepository membershipRepository;
    @Autowired private AuthorizationService authz;
    @Autowired private NotificationService notifications;
    @Autowired(required = false) private EmailService emailService;

    @Transactional
    public DecideAccessRequestResponse submit(UUID projectId, String message) {
        Project project = projectRepository.findById(projectId)
            .orElseThrow(() -> ResourceNotFoundException.project(projectId));
        if (!authz.isInOrgScope(project.getOrgId())) {
            throw ResourceNotFoundException.project(projectId);
        }

        User caller = authz.currentUser();

        if (project.getUser() != null && caller.getId().equals(project.getUser().getId())) {
            throw new ResponseStatusException(HttpStatus.BAD_REQUEST,
                "Owner cannot request access to their own project");
        }
        Optional<ProjectMembership> existing =
            membershipRepository.findByIdProjectIdAndIdUserId(projectId, caller.getId());
        if (existing.isPresent()
                && (existing.get().getRole() == MembershipRole.MEMBER
                 || existing.get().getRole() == MembershipRole.CLIENT)) {
            throw new ResponseStatusException(HttpStatus.CONFLICT,
                "Caller is already a participant in this project");
        }

        DecideAccessRequestResponse response = new DecideAccessRequestResponse();

        if (project.getVisibility() == ProjectVisibility.PUBLIC) {
            ProjectMembership m = new ProjectMembership(
                project, caller, MembershipRole.CLIENT, JoinedVia.PUBLIC_JOIN, caller);
            membershipRepository.save(m);
            response.setMembership(toMembershipDto(m));
            return response;
        }

        if (project.getVisibility() == ProjectVisibility.PRIVATE) {
            // Invite-only AND hidden: a non-participant may not learn a PRIVATE project even exists. A
            // distinct 403 here would be an existence oracle (404 for a missing id vs 403 for a real
            // private one), so return the SAME 404 as a nonexistent project — the owner adds participants
            // directly via MembershipController. (The owner / existing-participant branches above already
            // returned before this point, so only outsiders reach here.)
            throw ResourceNotFoundException.project(projectId);
        }

        // RESTRICTED: upsert a PENDING request the owner must approve. @PrePersist
        // won't fire on UPDATE, so we explicitly reset the lifecycle fields here.
        ProjectAccessRequest req = requestRepository
            .findByProjectIdAndUserId(projectId, caller.getId())
            .orElseGet(() -> new ProjectAccessRequest(project, caller, message));
        req.setMessage(message);
        req.setStatus(AccessRequestStatus.PENDING);
        req.setRequestedAt(Instant.now());
        req.setDecidedAt(null);
        req.setDecidedBy(null);
        ProjectAccessRequest saved = requestRepository.save(req);

        NotificationDto n = baseNotification(NotificationDto.Type.ACCESS_REQUEST_CREATED,
            project, caller, caller);
        Long ownerId = project.getUser() != null ? project.getUser().getId() : null;
        notifications.notifyOwnerAndMembers(project.getId(), ownerId, n);
        notifyOwnerOfRequestEmail(project, caller);

        response.setRequest(toDto(saved));
        return response;
    }

    public List<AccessRequestDto> listForProject(UUID projectId, AccessRequestStatus filter) {
        Project project = projectRepository.findById(projectId)
            .orElseThrow(() -> ResourceNotFoundException.project(projectId));
        if (!authz.isInOrgScope(project.getOrgId()) || !canManageRequests(project)) {
            throw ResourceNotFoundException.project(projectId);
        }

        List<ProjectAccessRequest> rows = (filter != null)
            ? requestRepository.findByProjectIdAndStatus(projectId, filter)
            : requestRepository.findByProjectId(projectId);
        return rows.stream().map(this::toDto).collect(Collectors.toList());
    }

    @Transactional
    public AccessRequestDto decide(UUID projectId, Long requestId, AccessRequestStatus decision) {
        if (decision != AccessRequestStatus.APPROVED && decision != AccessRequestStatus.DENIED) {
            throw new ResponseStatusException(HttpStatus.BAD_REQUEST,
                "decision must be APPROVED or DENIED");
        }
        Project project = projectRepository.findById(projectId)
            .orElseThrow(() -> ResourceNotFoundException.project(projectId));
        if (!authz.isInOrgScope(project.getOrgId()) || !canManageRequests(project)) {
            throw ResourceNotFoundException.project(projectId);
        }

        ProjectAccessRequest req = requestRepository.findById(requestId)
            .orElseThrow(() -> ResourceNotFoundException.forEntity("AccessRequest", requestId));
        if (!req.getProject().getId().equals(projectId)) {
            throw ResourceNotFoundException.forEntity("AccessRequest", requestId);
        }
        if (req.getStatus() != AccessRequestStatus.PENDING) {
            throw new ResponseStatusException(HttpStatus.CONFLICT,
                "Request has already been decided");
        }

        User actor = authz.currentUser();
        req.setStatus(decision);
        req.setDecidedAt(Instant.now());
        req.setDecidedBy(actor);
        ProjectAccessRequest saved = requestRepository.save(req);

        if (decision == AccessRequestStatus.APPROVED) {
            ProjectMembership m = new ProjectMembership(
                project, req.getUser(), MembershipRole.CLIENT,
                JoinedVia.REQUEST_APPROVED, actor);
            membershipRepository.save(m);
        }

        NotificationDto n = baseNotification(NotificationDto.Type.ACCESS_REQUEST_DECIDED,
            project, actor, req.getUser());
        n.setDecision(decision.name());
        notifications.notifyUser(req.getUser().getId(), n);
        notifyRequesterDecisionEmail(project, req.getUser(), decision);

        return toDto(saved);
    }

    private void notifyOwnerOfRequestEmail(Project project, User requester) {
        if (emailService == null || project.getUser() == null) {
            return;
        }
        String projectName = project.getName() == null ? "your project" : project.getName();
        String requesterName = requester.getUsername() == null ? "A user" : requester.getUsername();
        sendEmailSafely(
                project.getUser().getEmail(),
                "FedLearn: Access request for " + projectName,
                "<p><strong>" + HtmlUtils.htmlEscape(requesterName)
                        + "</strong> requested access to join project <strong>"
                        + HtmlUtils.htmlEscape(projectName) + "</strong>.</p>",
                requesterName + " requested access to join project " + projectName + ".",
                "access-request-created");
    }

    private void notifyRequesterDecisionEmail(Project project, User requester, AccessRequestStatus decision) {
        if (emailService == null || requester == null) {
            return;
        }
        boolean approved = decision == AccessRequestStatus.APPROVED;
        String username = requester.getUsername() == null ? "there" : requester.getUsername();
        String projectName = project.getName() == null ? "the project" : project.getName();
        String safeUser = HtmlUtils.htmlEscape(username);
        String safeProject = HtmlUtils.htmlEscape(projectName);
        String subject = approved
                ? "FedLearn: Access approved for " + projectName
                : "FedLearn: Access denied for " + projectName;
        String html = approved
                ? "<p>Hi " + safeUser + ",</p><p>Your access request for project <strong>" + safeProject
                        + "</strong> was approved. You can now participate as a client.</p>"
                : "<p>Hi " + safeUser + ",</p><p>Your access request for project <strong>" + safeProject
                        + "</strong> was denied.</p>";
        String text = approved
                ? "Hi " + username + ",\n\nYour access request for project " + projectName
                        + " was approved. You can now participate as a client."
                : "Hi " + username + ",\n\nYour access request for project " + projectName + " was denied.";
        sendEmailSafely(requester.getEmail(), subject, html, text, "access-request-decided");
    }

    private void sendEmailSafely(String to, String subject, String htmlBody, String textBody, String category) {
        if (emailService == null || to == null || to.isBlank()) {
            return;
        }
        try {
            emailService.send(new EmailMessage(
                    to.trim(),
                    subject,
                    htmlBody,
                    textBody,
                    Map.of("X-FedLearn-Category", category)));
        } catch (RuntimeException e) {
            log.warn("Failed to deliver {} email to {}: {}", category, to, e.getMessage());
        }
    }

    private NotificationDto baseNotification(NotificationDto.Type type,
                                              Project project, User actor, User subject) {
        NotificationDto n = new NotificationDto();
        n.setType(type);
        n.setProjectId(project.getId());
        n.setProjectName(project.getName());
        n.setActorId(actor.getId());
        n.setActorUsername(actor.getUsername());
        n.setSubjectId(subject.getId());
        n.setSubjectUsername(subject.getUsername());
        return n;
    }

    private boolean canManageRequests(Project project) {
        return authz.isPlatformAdmin()
                || authz.isOwner(project)
                || authz.hasMembership(project, MembershipRole.MEMBER);
    }

    private AccessRequestDto toDto(ProjectAccessRequest r) {
        AccessRequestDto d = new AccessRequestDto();
        d.setId(r.getId());
        d.setProjectId(r.getProject().getId());
        d.setProjectName(r.getProject().getName());
        d.setUserId(r.getUser().getId());
        d.setUsername(r.getUser().getUsername());
        d.setStatus(r.getStatus().name());
        d.setMessage(r.getMessage());
        d.setRequestedAt(r.getRequestedAt());
        d.setDecidedAt(r.getDecidedAt());
        d.setDecidedByUsername(r.getDecidedBy() != null ? r.getDecidedBy().getUsername() : null);
        return d;
    }

    private MembershipDto toMembershipDto(ProjectMembership m) {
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
