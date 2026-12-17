package com.federated.fl_platform_api.config;

import java.util.Arrays;
import java.util.List;
import java.util.regex.Matcher;
import java.util.regex.Pattern;

/**
 * Shared parser and trailing-slash normalizer for {@code app.cors.allowed-origins}.
 *
 * <p>Operators frequently paste origin URLs with a trailing slash (e.g. {@code https://app.example.com/}).
 * Spring's CORS matcher expects bare {@code scheme://host[:port]} origins, while {@code file://} (used by
 * local Electron/desktop shells) must keep its double slash intact.
 */
final class CorsOriginNormalizer {

    private static final Pattern SCHEME_HOST_TRAILING_SLASHES =
            Pattern.compile("^([a-zA-Z][a-zA-Z0-9+.-]*://[^/]+)/+$");

    private CorsOriginNormalizer() {
    }

    static List<String> parseAndNormalize(String allowedOriginsCsv) {
        if (allowedOriginsCsv == null || allowedOriginsCsv.isBlank()) {
            return List.of();
        }
        return Arrays.stream(allowedOriginsCsv.split(","))
                .map(String::trim)
                .filter(s -> !s.isEmpty())
                .map(CorsOriginNormalizer::normalizeOrigin)
                .distinct()
                .toList();
    }

    static String normalizeOrigin(String rawOrigin) {
        if (rawOrigin == null) {
            return "";
        }
        String trimmed = rawOrigin.trim();
        if (trimmed.isEmpty() || "file://".equals(trimmed)) {
            return trimmed;
        }
        Matcher matcher = SCHEME_HOST_TRAILING_SLASHES.matcher(trimmed);
        if (matcher.matches()) {
            return matcher.group(1);
        }
        return trimmed;
    }
}
