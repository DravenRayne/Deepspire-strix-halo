// SPDX-License-Identifier: Apache-2.0
//
// Link helpers for the standalone EXL3 CPU test build in CI:
//   * FIPS 180-4 SHA-256 C ABI backed by OpenSSL (the full Gufo build links
//     its Rust sha256 implementation instead).
//   * A fail-closed JSON parse stub: the model-backed safetensors check in
//     exl3_format_test is skipped when the Mia source pack is absent (as in
//     CI); run the full BUILD_TESTS build for real-model CPU checks.
#include <gufo/ext/json.hpp>
#include <openssl/evp.h>

#include <cstddef>
#include <cstdint>
#include <cstring>
#include <stdexcept>

#include "gufo/crypto.h"

struct GufoSha256 {
  EVP_MD_CTX* ctx = nullptr;
  bool finished = false;
};

namespace gufo::json {

Value parse(std::string_view) {
  throw std::runtime_error(
      "standalone EXL3 CPU test build has no JSON parser; use the full "
      "BUILD_TESTS build for model-backed checks");
}

}  // namespace gufo::json

extern "C" {

GufoSha256* gufo_sha256_new(void) {
  auto* state = new GufoSha256();
  state->ctx = EVP_MD_CTX_new();
  if (!state->ctx || EVP_DigestInit_ex(state->ctx, EVP_sha256(), nullptr) != 1) {
    EVP_MD_CTX_free(state->ctx);
    delete state;
    return nullptr;
  }
  return state;
}

GufoSha256* gufo_sha256_clone(const GufoSha256* state) {
  if (!state) return nullptr;
  auto* copy = new GufoSha256();
  copy->ctx = EVP_MD_CTX_new();
  if (!copy->ctx || EVP_MD_CTX_copy_ex(copy->ctx, state->ctx) != 1) {
    EVP_MD_CTX_free(copy->ctx);
    delete copy;
    return nullptr;
  }
  copy->finished = state->finished;
  return copy;
}

int gufo_sha256_update(GufoSha256* state, const uint8_t* bytes, size_t len) {
  if (!state || state->finished || (!bytes && len != 0)) return 1;
  return EVP_DigestUpdate(state->ctx, bytes, len) == 1 ? 0 : 1;
}

int gufo_sha256_finish(GufoSha256* state, uint8_t* out) {
  if (!state || !out || state->finished) return 1;
  unsigned int size = 0;
  if (EVP_DigestFinal_ex(state->ctx, out, &size) != 1 || size != 32) return 1;
  state->finished = true;
  return 0;
}

void gufo_sha256_free(GufoSha256* state) {
  if (!state) return;
  EVP_MD_CTX_free(state->ctx);
  delete state;
}

}  // extern "C"
