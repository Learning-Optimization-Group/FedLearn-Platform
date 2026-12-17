package com.federated.fl_platform_api.controller;

import com.federated.fl_platform_api.audit.Auditable;
import com.federated.fl_platform_api.dto.RegisterRequest;
import com.federated.fl_platform_api.exception.ResourceNotFoundException;
import com.federated.fl_platform_api.model.AuditAction;
import com.federated.fl_platform_api.model.User;
import com.federated.fl_platform_api.repository.UserRepository;
import com.federated.fl_platform_api.service.UserService;
import jakarta.validation.Valid;
import org.springframework.beans.factory.annotation.Autowired;
import org.springframework.http.HttpStatus;
import org.springframework.http.ResponseEntity;
import org.springframework.security.access.prepost.PreAuthorize;
import org.springframework.web.bind.annotation.*;

import java.util.List;
import java.util.Map;

@RestController
@RequestMapping("/api/users")
public class UserController {

    private final UserService userService;
    private final UserRepository userRepository;

    @Autowired
    public UserController(UserService userService, UserRepository userRepository) {
        this.userService = userService;
        this.userRepository = userRepository;
    }

    @GetMapping
    @PreAuthorize("hasRole('PLATFORM_ADMIN')")
    public ResponseEntity<List<User>> getAllUsers() {
        // Admin-only: previously this leaked the entire user table (id, email,
        // timestamps) to any authenticated user, allowing trivial enumeration.
        // Bootstrap the first admin with:
        //   UPDATE users SET platform_role = 'PLATFORM_ADMIN' WHERE username = '<you>';
        return ResponseEntity.ok(userRepository.findAll());
    }

    @PostMapping
    @PreAuthorize("hasRole('PLATFORM_ADMIN')")
    @Auditable(action = AuditAction.USER_REGISTERED, targetType = "USER")
    public ResponseEntity<User> createUser(@Valid @RequestBody RegisterRequest request) {
        // UserAlreadyExistsException → 409 via GlobalExceptionHandler.
        User newUser = new User();
        newUser.setUsername(request.getUsername());
        newUser.setEmail(request.getEmail());
        newUser.setPassword(request.getPassword());

        User savedUser = userService.registerUser(newUser);
        return ResponseEntity.status(HttpStatus.CREATED).body(savedUser);
    }

    @DeleteMapping("/{id}")
    @PreAuthorize("hasRole('PLATFORM_ADMIN')")
    @SuppressWarnings("null")
    public ResponseEntity<Map<String, String>> deleteUser(
            @PathVariable Long id,
            org.springframework.security.core.Authentication auth) {
        User target = userRepository.findById(id)
                .orElseThrow(() -> ResourceNotFoundException.forEntity("User", id));
        if (auth != null && target.getUsername() != null && target.getUsername().equals(auth.getName())) {
            throw new org.springframework.web.server.ResponseStatusException(
                    HttpStatus.CONFLICT, "Administrators cannot delete their own account");
        }
        if (target.getPlatformRole() == com.federated.fl_platform_api.model.PlatformRole.PLATFORM_ADMIN) {
            long adminCount = userRepository.findAll().stream()
                    .filter(u -> u.getPlatformRole() == com.federated.fl_platform_api.model.PlatformRole.PLATFORM_ADMIN)
                    .count();
            if (adminCount <= 1) {
                throw new org.springframework.web.server.ResponseStatusException(
                        HttpStatus.CONFLICT, "Cannot delete the last platform administrator");
            }
        }
        userRepository.deleteById(id);
        return ResponseEntity.ok(Map.of("message", "User deleted successfully"));
    }
}
