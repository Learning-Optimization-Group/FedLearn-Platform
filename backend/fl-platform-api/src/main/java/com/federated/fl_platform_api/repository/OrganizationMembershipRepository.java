package com.federated.fl_platform_api.repository;

import com.federated.fl_platform_api.model.OrganizationMembership;
import com.federated.fl_platform_api.model.OrganizationMembershipId;
import org.springframework.data.jpa.repository.JpaRepository;

import java.util.List;

public interface OrganizationMembershipRepository
        extends JpaRepository<OrganizationMembership, OrganizationMembershipId> {

    List<OrganizationMembership> findByUserId(Long userId);
}
