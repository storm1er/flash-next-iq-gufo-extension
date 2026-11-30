// IQ-format contract shared by the weight source (binding + upload), the
// Stages overrides that run those tensors, and the Q6_K draft-head copy.
//
// A bound tensor whose GGML encoding core cannot run carries `format_state`
// pointing at an `IqFormat` owned by the weight source for the model's
// lifetime (a `std::deque`, so records stay put as more are appended). Its
// device copy is the untouched GGML bytes, stored as `kI32`: no core kernel
// reads that type, so only this extension's stages see it.
#pragma once

#include <cstddef>
#include <cstdint>

#include "ggml_q2_0.hpp"

namespace gufo::models::flash_next_iq {

using core::GgmlType;

/// Storage geometry of the formats this extension decodes. Unknown types get
/// a zero block, which the bind-time validation rejects.
struct Format {
  std::uint32_t block;
  std::uint32_t bytes;
};

[[nodiscard]] inline Format FormatOf(GgmlType type) noexcept {
  // GGML Q2_0 (type 42) is not a core GgmlType enumerator.
  if (type == kGgmlQ2_0) {
    return {kQ2_0BlockElements, kQ2_0BlockBytes};
  }
  switch (type) {
    case GgmlType::kF32:
      return {1, 4};
    case GgmlType::kF16:
    case GgmlType::kBF16:
      return {1, 2};
    case GgmlType::kQ8_0:
      return {32, 34};
    case GgmlType::kQ5_0:
      return {32, 22};
    case GgmlType::kQ5_1:
      return {32, 24};
    case GgmlType::kIQ4_NL:
      return {32, 18};
    case GgmlType::kIQ3_S:
      return {256, 110};
    case GgmlType::kIQ2_S:
      return {256, 82};
    case GgmlType::kIQ3_XXS:
      return {256, 98};
    case GgmlType::kIQ4_XS:
      return {256, 136};
    case GgmlType::kQ4_K:
      return {256, 144};
    case GgmlType::kQ5_K:
      return {256, 176};
    case GgmlType::kQ6_K:
      return {256, 210};
    default:
      return {0, 0};
  }
}

/// Encoded bytes of one `cols`-wide row, or zero for an unsupported type.
[[nodiscard]] inline std::size_t RowBytesOf(GgmlType type,
                                            std::uint64_t cols) noexcept {
  const Format f = FormatOf(type);
  if (f.block == 0 || cols % f.block != 0) {
    return 0;
  }
  return static_cast<std::size_t>(cols / f.block) * f.bytes;
}

/// `format_state` payload.
struct IqFormat {
  /// The GGML encoding of the uploaded bytes.
  GgmlType type;
};

}  // namespace gufo::models::flash_next_iq
