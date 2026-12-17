package com.federated.fl_platform_api.service;

import com.federated.fl_platform_api.repository.ArtifactBlobRepository;
import com.federated.fl_platform_api.repository.ModelArtifactRepository;
import org.slf4j.Logger;
import org.slf4j.LoggerFactory;
import org.springframework.beans.factory.annotation.Autowired;
import org.springframework.beans.factory.annotation.Value;
import org.springframework.stereotype.Service;
import org.springframework.transaction.annotation.Transactional;

import java.io.BufferedInputStream;
import java.io.FilterInputStream;
import java.io.IOException;
import java.io.InputStream;
import java.io.UncheckedIOException;
import java.nio.file.FileAlreadyExistsException;
import java.nio.file.Files;
import java.nio.file.Path;
import java.nio.file.StandardCopyOption;
import java.nio.file.attribute.FileTime;
import java.security.DigestInputStream;
import java.security.MessageDigest;
import java.security.NoSuchAlgorithmException;
import java.time.Clock;
import java.time.Duration;
import java.time.Instant;
import java.util.ArrayList;
import java.util.Comparator;
import java.util.List;
import java.util.Set;
import java.util.concurrent.locks.ReentrantLock;
import java.util.stream.Stream;

/**
 * Local-filesystem {@link ArtifactBlobStore}. Blobs live under a two-level sha256 fan-out
 * ({@code root/ab/cd/abcd...}) and are written atomically (temp file + atomic rename) so a crash
 * can never leave a partial blob at a content-addressed path. Writes are content-verified by
 * construction (the key is the hash of the bytes) and idempotent (an existing key refreshes its
 * modification time and returns the key).
 */
@Service
public class LocalFsArtifactBlobStore implements ArtifactBlobStore {

    private static final Logger log = LoggerFactory.getLogger(LocalFsArtifactBlobStore.class);
    static final Duration DEFAULT_GC_GRACE_PERIOD = Duration.ofMinutes(15);

    /** Outcome of an orphan-blob garbage-collection pass. */
    public record GcResult(
            boolean dryRun,
            int scannedBlobs,
            int orphanBlobs,
            long reclaimedBytes,
            long purgedDbRows,
            List<String> purgedSha256s
    ) {
    }

    private final Path root;
    private final ModelArtifactRepository artifactRepository;
    private final ArtifactBlobRepository blobRepository;
    private final Duration gcGracePeriod;
    private final Clock clock;
    private final ReentrantLock gcWriteLock = new ReentrantLock();

    public LocalFsArtifactBlobStore(String root) {
        this(root, null, null, DEFAULT_GC_GRACE_PERIOD, Clock.systemUTC());
    }

    public LocalFsArtifactBlobStore(
            String root,
            ModelArtifactRepository artifactRepository,
            ArtifactBlobRepository blobRepository) {
        this(root, artifactRepository, blobRepository, DEFAULT_GC_GRACE_PERIOD, Clock.systemUTC());
    }

    @Autowired
    public LocalFsArtifactBlobStore(
            @Value("${app.artifact-store.root:artifact-store}") String root,
            @Autowired(required = false) ModelArtifactRepository artifactRepository,
            @Autowired(required = false) ArtifactBlobRepository blobRepository,
            @Value("${app.artifact-store.gc-grace-period:PT15M}") Duration gcGracePeriod) {
        this(root, artifactRepository, blobRepository, gcGracePeriod, Clock.systemUTC());
    }

    LocalFsArtifactBlobStore(
            String root,
            ModelArtifactRepository artifactRepository,
            ArtifactBlobRepository blobRepository,
            Duration gcGracePeriod,
            Clock clock) {
        Duration effectiveGrace = gcGracePeriod == null ? DEFAULT_GC_GRACE_PERIOD : gcGracePeriod;
        if (effectiveGrace.isNegative()) {
            throw new IllegalArgumentException("app.artifact-store.gc-grace-period must not be negative");
        }
        this.root = Path.of(root);
        this.artifactRepository = artifactRepository;
        this.blobRepository = blobRepository;
        this.gcGracePeriod = effectiveGrace;
        this.clock = clock == null ? Clock.systemUTC() : clock;
    }

    @Override
    public String backendId() {
        return "LOCAL_FS";
    }

    @Override
    public String put(byte[] content) {
        String key = sha256Hex(content);
        Path target = pathFor(key);
        gcWriteLock.lock();
        try {
            if (Files.exists(target)) {
                // Refresh mtime on dedup hit so a concurrent or imminent GC pass treats an in-flight
                // registration as fresh and spares it during the grace window.
                refreshMtime(target);
                return key; // idempotent write-once: identical content already stored
            }
            Files.createDirectories(target.getParent());
            Path tmp = Files.createTempFile(target.getParent(), ".tmp-", ".blob");
            try {
                Files.write(tmp, content);
                Files.move(tmp, target, StandardCopyOption.ATOMIC_MOVE);
            } catch (FileAlreadyExistsException raceLost) {
                Files.deleteIfExists(tmp); // a concurrent writer won; identical bytes are already there
                refreshMtime(target);
            } catch (IOException e) {
                Files.deleteIfExists(tmp);
                throw e;
            }
            return key;
        } catch (IOException e) {
            throw new UncheckedIOException("blob put failed for " + key, e);
        } finally {
            gcWriteLock.unlock();
        }
    }

    private void refreshMtime(Path target) throws IOException {
        Files.setLastModifiedTime(target, FileTime.from(clock.instant()));
    }

    @Override
    public byte[] get(String sha256) {
        try (InputStream in = openStream(sha256)) {
            return in.readAllBytes();
        } catch (IOException e) {
            throw new UncheckedIOException("blob get failed for " + sha256, e);
        }
    }

    @Override
    public long verifyAndSize(String sha256) {
        String key = normalize(sha256);
        Path target = pathFor(key);
        try {
            MessageDigest md = sha256Digest();
            long total = 0L;
            byte[] buffer = new byte[64 * 1024];
            try (InputStream in = new BufferedInputStream(Files.newInputStream(target), buffer.length)) {
                int read;
                while ((read = in.read(buffer)) != -1) {
                    md.update(buffer, 0, read);
                    total += read;
                }
            }
            String actual = toHex(md.digest());
            if (!actual.equals(key)) {
                throw new IllegalStateException(
                        "blob integrity check failed for " + key + ": on-disk content hashes to " + actual);
            }
            return total;
        } catch (IOException e) {
            throw new UncheckedIOException("blob verify failed for " + sha256, e);
        }
    }

    @Override
    public InputStream openStream(String sha256) throws IOException {
        String key = normalize(sha256);
        Path target = pathFor(key);
        MessageDigest digest = sha256Digest();
        InputStream raw = new BufferedInputStream(Files.newInputStream(target), 64 * 1024);
        DigestInputStream dis = new DigestInputStream(raw, digest);
        return new VerifyingDigestInputStream(dis, digest, key);
    }

    private static MessageDigest sha256Digest() {
        try {
            return MessageDigest.getInstance("SHA-256");
        } catch (NoSuchAlgorithmException e) {
            throw new IllegalStateException("SHA-256 unavailable", e);
        }
    }

    private static String toHex(byte[] digest) {
        StringBuilder sb = new StringBuilder(64);
        for (byte b : digest) {
            sb.append(Character.forDigit((b >> 4) & 0xF, 16));
            sb.append(Character.forDigit(b & 0xF, 16));
        }
        return sb.toString();
    }

    private static final class VerifyingDigestInputStream extends FilterInputStream {
        private final MessageDigest digest;
        private final String expectedKey;
        private boolean verified;

        VerifyingDigestInputStream(DigestInputStream in, MessageDigest digest, String expectedKey) {
            super(in);
            this.digest = digest;
            this.expectedKey = expectedKey;
        }

        @Override
        public int read() throws IOException {
            int b = in.read();
            if (b == -1) {
                verifyOnce();
            }
            return b;
        }

        @Override
        public int read(byte[] b, int off, int len) throws IOException {
            int n = in.read(b, off, len);
            if (n == -1) {
                verifyOnce();
            }
            return n;
        }

        private void verifyOnce() {
            if (verified) {
                return;
            }
            verified = true;
            String actual = toHex(digest.digest());
            if (!actual.equals(expectedKey)) {
                throw new IllegalStateException(
                        "blob integrity check failed for " + expectedKey + ": on-disk content hashes to " + actual);
            }
        }
    }

    @Override
    public boolean exists(String sha256) {
        return Files.exists(pathFor(normalize(sha256)));
    }

    /**
     * BA-11 Chunk C: scan the local blob root and {@code artifact_blobs} for content hashes not referenced
     * by any {@code model_artifacts} row and older than {@code gcGracePeriod}. In dry-run mode nothing is
     * deleted; otherwise eligible orphan files, empty fan-out directories, and unreferenced DB rows are removed.
     */
    @Transactional
    public GcResult purgeUnreferencedBlobs(boolean dryRun) {
        if (artifactRepository == null) {
            throw new IllegalStateException("ModelArtifactRepository is required to resolve referenced blobs");
        }
        gcWriteLock.lock();
        try {
            Instant cutoff = clock.instant().minus(gcGracePeriod);
            Set<String> referenced = artifactRepository.findAllReferencedBlobSha256s();
            GcResult diskResult = purgeUnreferencedBlobs(referenced, dryRun, cutoff);
            long dbRows = 0L;
            if (blobRepository != null) {
                dbRows = dryRun
                        ? blobRepository.countUnreferencedOlderThan(cutoff)
                        : blobRepository.deleteUnreferencedOlderThan(cutoff);
            }
            log.info("BA-11 GC (dryRun={}, cutoff={}): scanned={}, orphans={}, reclaimedBytes={}, dbRows={}",
                    dryRun, cutoff, diskResult.scannedBlobs(), diskResult.orphanBlobs(), diskResult.reclaimedBytes(), dbRows);
            return new GcResult(
                    dryRun,
                    diskResult.scannedBlobs(),
                    diskResult.orphanBlobs(),
                    diskResult.reclaimedBytes(),
                    dbRows,
                    diskResult.purgedSha256s());
        } finally {
            gcWriteLock.unlock();
        }
    }

    /**
     * Scan the local blob store against an explicit set of referenced sha256 keys using the configured
     * {@code gcGracePeriod} cutoff.
     */
    public GcResult purgeUnreferencedBlobs(Set<String> referencedSha256s, boolean dryRun) {
        return purgeUnreferencedBlobs(referencedSha256s, dryRun, clock.instant().minus(gcGracePeriod));
    }

    /**
     * Scan the local blob store against an explicit set of referenced sha256 keys and age cutoff
     * (only unreferenced blobs with {@code mtime <= cutoff} are eligible for collection).
     */
    public GcResult purgeUnreferencedBlobs(Set<String> referencedSha256s, boolean dryRun, Instant cutoff) {
        Set<String> referenced = referencedSha256s == null ? Set.of() : referencedSha256s;
        int scanned = 0;
        int orphans = 0;
        long reclaimed = 0L;
        List<String> purgedKeys = new ArrayList<>();
        gcWriteLock.lock();
        try {
            if (!Files.exists(root)) {
                return new GcResult(dryRun, 0, 0, 0L, 0L, List.of());
            }
            List<Path> toDelete = new ArrayList<>();
            try (Stream<Path> walk = Files.walk(root)) {
                List<Path> files = walk.filter(Files::isRegularFile).sorted().toList();
                for (Path file : files) {
                    String name = file.getFileName().toString();
                    if (!name.matches("[0-9a-f]{64}")) {
                        continue;
                    }
                    scanned++;
                    if (!referenced.contains(name)) {
                        Instant mtime = Files.getLastModifiedTime(file).toInstant();
                        if (cutoff == null || !mtime.isAfter(cutoff)) {
                            orphans++;
                            reclaimed += Files.size(file);
                            purgedKeys.add(name);
                            toDelete.add(file);
                        }
                    }
                }
            } catch (IOException e) {
                throw new UncheckedIOException("artifact blob GC walk failed under " + root, e);
            }
            if (!dryRun) {
                for (Path file : toDelete) {
                    try {
                        Files.deleteIfExists(file);
                    } catch (IOException e) {
                        throw new UncheckedIOException("failed to delete orphan blob " + file, e);
                    }
                }
                pruneEmptyFanoutDirs();
            }
            return new GcResult(dryRun, scanned, orphans, reclaimed, 0L, List.copyOf(purgedKeys));
        } finally {
            gcWriteLock.unlock();
        }
    }

    private void pruneEmptyFanoutDirs() {
        if (!gcWriteLock.isHeldByCurrentThread()) {
            throw new IllegalStateException("pruneEmptyFanoutDirs must be called while holding gcWriteLock");
        }
        try (Stream<Path> walk = Files.walk(root)) {
            List<Path> dirs = walk
                    .filter(Files::isDirectory)
                    .filter(p -> !p.equals(root))
                    .sorted(Comparator.reverseOrder())
                    .toList();
            for (Path dir : dirs) {
                try (Stream<Path> children = Files.list(dir)) {
                    if (children.findFirst().isEmpty()) {
                        Files.deleteIfExists(dir);
                    }
                }
            }
        } catch (IOException e) {
            log.warn("Best-effort fan-out directory cleanup failed under {}: {}", root, e.getMessage());
        }
    }

    private Path pathFor(String key) {
        // key is validated 64-hex, so the two 2-char segments are safe (no path traversal).
        return root.resolve(key.substring(0, 2)).resolve(key.substring(2, 4)).resolve(key);
    }

    private static String normalize(String hex) {
        String h = hex == null ? "" : hex.toLowerCase();
        if (!h.matches("[0-9a-f]{64}")) {
            throw new IllegalArgumentException("not a sha256 hex key: " + hex);
        }
        return h;
    }

    static String sha256Hex(byte[] content) {
        return toHex(sha256Digest().digest(content));
    }
}
