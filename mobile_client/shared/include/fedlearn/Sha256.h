#pragma once
//
// Sha256.h — dependency-free FIPS 180-4 SHA-256 (Secure Hash Algorithm 256-bit).
//
// Used by ModelManager to verify a model file's hash before loading the model file (the
// untrusted-input rule, 15-LLD §13 task 6 / E8). Self-contained so the mobile core needs
// no OpenSSL dependency. Correctness is pinned by sha256_test.cpp (NIST known-answer).
//
#include <array>
#include <cstddef>
#include <cstdint>
#include <string>

namespace fedlearn {

// Incremental FIPS 180-4 SHA-256 hasher for bounded-memory file and chunk verification.
class Sha256Hasher {
 public:
  Sha256Hasher();
  void update(const uint8_t* data, size_t len);
  void update(const std::string& s) {
    update(reinterpret_cast<const uint8_t*>(s.data()), s.size());
  }
  std::string hexDigest() const;

 private:
  std::array<uint32_t, 8> state_{};
  std::array<uint8_t, 64> block_{};
  size_t blockLen_ = 0;
  uint64_t totalBytes_ = 0;
};

class Sha256 {
 public:
  // Lowercase hex digest of the given bytes.
  static std::string hexDigest(const uint8_t* data, size_t len);
  static std::string hexDigest(const std::string& s) {
    return hexDigest(reinterpret_cast<const uint8_t*>(s.data()), s.size());
  }
  // Lowercase hex digest of a file's contents (streamed in fixed chunks).
  static std::string hexDigestFile(const std::string& path);
};

}  // namespace fedlearn
