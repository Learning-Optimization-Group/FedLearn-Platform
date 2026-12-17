#pragma once
//
// TlsTrust.h — which certificates a mobile client's TLS channel trusts and presents.
//
// The platform hands a phone the FL server's certificate at enrollment (EnrollmentDto.grpcServerCertPem). This header
// holds ONLY the pure decision — which root certificates verify the server, and whether to present a client keypair —
// so it is unit-testable in the gRPC-free host suite; FedLearnClient::makeChannel copies the result into
// grpc::SslCredentialsOptions.
//
// This header must stay dependency-light (std only): no grpcpp, no proto, no libtorch.
//
#include <cctype>
#include <functional>
#include <stdexcept>
#include <string>

#include "fedlearn/Sha256.h"

namespace fedlearn {

// Plaintext is an explicit development-build capability, not a fallback from failed TLS.
inline void requireTlsTransport(bool useTls, bool allowInsecure) {
  if (!useTls && !allowInsecure) {
    throw std::runtime_error("FedLearnClient: release transport requires TLS");
  }
}

// Reads a certificate or key file; throws std::runtime_error when the file cannot be read.
using FileReader = std::function<std::string(const std::string& path)>;

struct TlsMaterial {
  std::string rootCertsPem;        // empty = gRPC's default roots
  std::string clientCertChainPem;  // empty together with clientKeyPem = no client identity (server-only TLS)
  std::string clientKeyPem;
};

// Server trust: the certificate handed out at enrollment, else a pinned file, else gRPC's default roots. Client identity
// (mTLS) is optional, but a keypair is both halves or neither.
inline TlsMaterial resolveTlsMaterial(const std::string& caCertPem, const std::string& caCertPath,
                                      const std::string& clientCertPath, const std::string& clientKeyPath,
                                      const FileReader& readFile) {
  TlsMaterial tls;
  if (!caCertPem.empty()) {
    tls.rootCertsPem = caCertPem;
  } else if (!caCertPath.empty()) {
    tls.rootCertsPem = readFile(caCertPath);
  }
  if (clientCertPath.empty() != clientKeyPath.empty()) {
    throw std::runtime_error("FedLearnClient: clientCertPath and clientKeyPath must be set together");
  }
  if (!clientCertPath.empty()) {
    tls.clientKeyPem = readFile(clientKeyPath);
    tls.clientCertChainPem = readFile(clientCertPath);
  }
  return tls;
}

namespace detail {

inline std::string normalizeHexFingerprint(const std::string& fp) {
  std::string out;
  out.reserve(fp.size());
  for (unsigned char c : fp) {
    if (c == ':' || std::isspace(c)) continue;
    if (!std::isxdigit(c)) {
      throw std::runtime_error("FedLearnClient: invalid character in expected CA fingerprint");
    }
    out.push_back(static_cast<char>(std::tolower(c)));
  }
  if (out.size() != 64) {
    throw std::runtime_error("FedLearnClient: expected 64-hex SHA-256 CA fingerprint");
  }
  return out;
}

inline std::string decodePemBase64(const std::string& b64) {
  auto sextet = [](unsigned char c) -> int {
    if (c >= 'A' && c <= 'Z') return c - 'A';
    if (c >= 'a' && c <= 'z') return c - 'a' + 26;
    if (c >= '0' && c <= '9') return c - '0' + 52;
    if (c == '+') return 62;
    if (c == '/') return 63;
    return -1;
  };
  std::string der;
  der.reserve((b64.size() * 3) / 4);
  int val = 0;
  int bits = 0;
  for (unsigned char c : b64) {
    if (std::isspace(c) || c == '=') continue;
    const int s = sextet(c);
    if (s < 0) {
      throw std::runtime_error("FedLearnClient: malformed base64 in server certificate PEM");
    }
    val = (val << 6) | s;
    bits += 6;
    if (bits >= 8) {
      bits -= 8;
      der.push_back(static_cast<char>((val >> bits) & 0xFF));
    }
  }
  return der;
}

}  // namespace detail

// Fail closed unless at least one X.509 certificate in rootCertsPem has DER SHA-256 matching expectedFingerprint.
inline void verifyCaFingerprint(const std::string& rootCertsPem, const std::string& expectedFingerprint) {
  if (expectedFingerprint.empty()) return;
  if (rootCertsPem.empty()) {
    throw std::runtime_error("FedLearnClient: caFingerprint requires caCertPem or caCertPath");
  }
  const std::string expected = detail::normalizeHexFingerprint(expectedFingerprint);

  static constexpr char kBegin[] = "-----BEGIN CERTIFICATE-----";
  static constexpr char kEnd[] = "-----END CERTIFICATE-----";
  size_t pos = 0;
  bool foundCert = false;
  while (true) {
    const size_t begin = rootCertsPem.find(kBegin, pos);
    if (begin == std::string::npos) break;
    const size_t bodyStart = begin + sizeof(kBegin) - 1;
    const size_t end = rootCertsPem.find(kEnd, bodyStart);
    if (end == std::string::npos) {
      throw std::runtime_error("FedLearnClient: truncated CERTIFICATE block in PEM");
    }
    foundCert = true;
    const std::string der = detail::decodePemBase64(rootCertsPem.substr(bodyStart, end - bodyStart));
    const std::string actual = Sha256::hexDigest(der);
    unsigned diff = 0;
    for (size_t i = 0; i < expected.size(); ++i) {
      diff |= static_cast<unsigned>(actual[i]) ^ static_cast<unsigned>(expected[i]);
    }
    if (diff == 0) {
      return;
    }
    pos = end + sizeof(kEnd) - 1;
  }
  if (!foundCert) {
    throw std::runtime_error("FedLearnClient: no PEM certificate found to verify caFingerprint");
  }
  throw std::runtime_error("FedLearnClient: server certificate SHA-256 fingerprint mismatch");
}

}  // namespace fedlearn
