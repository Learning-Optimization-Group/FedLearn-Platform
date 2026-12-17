#include "fedlearn/Sha256.h"

#include <array>
#include <cstring>
#include <fstream>
#include <stdexcept>
#include <vector>

// Standard FIPS 180-4 SHA-256. Verified against NIST known-answer vectors in sha256_test.cpp.

namespace fedlearn {
namespace {

inline uint32_t rotr(uint32_t x, uint32_t n) { return (x >> n) | (x << (32 - n)); }

const uint32_t K[64] = {
    0x428a2f98, 0x71374491, 0xb5c0fbcf, 0xe9b5dba5, 0x3956c25b, 0x59f111f1, 0x923f82a4, 0xab1c5ed5,
    0xd807aa98, 0x12835b01, 0x243185be, 0x550c7dc3, 0x72be5d74, 0x80deb1fe, 0x9bdc06a7, 0xc19bf174,
    0xe49b69c1, 0xefbe4786, 0x0fc19dc6, 0x240ca1cc, 0x2de92c6f, 0x4a7484aa, 0x5cb0a9dc, 0x76f988da,
    0x983e5152, 0xa831c66d, 0xb00327c8, 0xbf597fc7, 0xc6e00bf3, 0xd5a79147, 0x06ca6351, 0x14292967,
    0x27b70a85, 0x2e1b2138, 0x4d2c6dfc, 0x53380d13, 0x650a7354, 0x766a0abb, 0x81c2c92e, 0x92722c85,
    0xa2bfe8a1, 0xa81a664b, 0xc24b8b70, 0xc76c51a3, 0xd192e819, 0xd6990624, 0xf40e3585, 0x106aa070,
    0x19a4c116, 0x1e376c08, 0x2748774c, 0x34b0bcb5, 0x391c0cb3, 0x4ed8aa4a, 0x5b9cca4f, 0x682e6ff3,
    0x748f82ee, 0x78a5636f, 0x84c87814, 0x8cc70208, 0x90befffa, 0xa4506ceb, 0xbef9a3f7, 0xc67178f2};

void processBlock(const uint8_t* p, uint32_t h[8]) {
  uint32_t w[64];
  for (int i = 0; i < 16; ++i) {
    w[i] = (uint32_t(p[i * 4]) << 24) | (uint32_t(p[i * 4 + 1]) << 16) |
           (uint32_t(p[i * 4 + 2]) << 8) | uint32_t(p[i * 4 + 3]);
  }
  for (int i = 16; i < 64; ++i) {
    uint32_t s0 = rotr(w[i - 15], 7) ^ rotr(w[i - 15], 18) ^ (w[i - 15] >> 3);
    uint32_t s1 = rotr(w[i - 2], 17) ^ rotr(w[i - 2], 19) ^ (w[i - 2] >> 10);
    w[i] = w[i - 16] + s0 + w[i - 7] + s1;
  }
  uint32_t a = h[0], b = h[1], c = h[2], d = h[3], e = h[4], f = h[5], g = h[6], hh = h[7];
  for (int i = 0; i < 64; ++i) {
    uint32_t S1 = rotr(e, 6) ^ rotr(e, 11) ^ rotr(e, 25);
    uint32_t ch = (e & f) ^ (~e & g);
    uint32_t t1 = hh + S1 + ch + K[i] + w[i];
    uint32_t S0 = rotr(a, 2) ^ rotr(a, 13) ^ rotr(a, 22);
    uint32_t maj = (a & b) ^ (a & c) ^ (b & c);
    uint32_t t2 = S0 + maj;
    hh = g; g = f; f = e; e = d + t1; d = c; c = b; b = a; a = t1 + t2;
  }
  h[0] += a; h[1] += b; h[2] += c; h[3] += d; h[4] += e; h[5] += f; h[6] += g; h[7] += hh;
}

std::string toHex(const uint32_t h[8]) {
  static const char* hex = "0123456789abcdef";
  std::string out;
  out.reserve(64);
  for (int i = 0; i < 8; ++i) {
    for (int s = 28; s >= 0; s -= 4) {
      out.push_back(hex[(h[i] >> s) & 0xf]);
    }
  }
  return out;
}

}  // namespace

Sha256Hasher::Sha256Hasher()
    : state_{0x6a09e667u, 0xbb67ae85u, 0x3c6ef372u, 0xa54ff53au,
             0x510e527fu, 0x9b05688cu, 0x1f83d9abu, 0x5be0cd19u} {}

void Sha256Hasher::update(const uint8_t* data, size_t len) {
  if (len == 0 || data == nullptr) return;
  totalBytes_ += static_cast<uint64_t>(len);
  size_t offset = 0;

  if (blockLen_ > 0) {
    const size_t need = 64 - blockLen_;
    const size_t take = len < need ? len : need;
    std::memcpy(block_.data() + blockLen_, data, take);
    blockLen_ += take;
    offset += take;
    if (blockLen_ == 64) {
      processBlock(block_.data(), state_.data());
      blockLen_ = 0;
    }
  }

  while (offset + 64 <= len) {
    processBlock(data + offset, state_.data());
    offset += 64;
  }

  const size_t rem = len - offset;
  if (rem > 0) {
    std::memcpy(block_.data(), data + offset, rem);
    blockLen_ = rem;
  }
}

std::string Sha256Hasher::hexDigest() const {
  std::array<uint32_t, 8> h = state_;
  std::vector<uint8_t> tail(block_.data(), block_.data() + blockLen_);
  const uint64_t bitLen = totalBytes_ * 8;
  tail.push_back(0x80);
  while (tail.size() % 64 != 56) tail.push_back(0x00);
  for (int s = 56; s >= 0; s -= 8) tail.push_back(static_cast<uint8_t>((bitLen >> s) & 0xff));
  for (size_t i = 0; i < tail.size(); i += 64) processBlock(tail.data() + i, h.data());
  return toHex(h.data());
}

std::string Sha256::hexDigest(const uint8_t* data, size_t len) {
  Sha256Hasher hasher;
  hasher.update(data, len);
  return hasher.hexDigest();
}

std::string Sha256::hexDigestFile(const std::string& path) {
  std::ifstream f(path, std::ios::binary);
  if (!f.good()) throw std::runtime_error("Sha256: cannot read file: " + path);
  Sha256Hasher hasher;
  std::array<char, 65536> buf{};
  while (f.read(buf.data(), static_cast<std::streamsize>(buf.size())) || f.gcount() > 0) {
    hasher.update(reinterpret_cast<const uint8_t*>(buf.data()), static_cast<size_t>(f.gcount()));
    if (f.eof()) break;
  }
  return hasher.hexDigest();
}

}  // namespace fedlearn
