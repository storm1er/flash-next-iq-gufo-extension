#include "stages.hpp"

#include <algorithm>
#include <cstdint>
#include <cstring>
#include <string>
#include <utility>

#include <hip/hip_fp16.h>
#include <hip/hip_runtime.h>

#include <gufo/ext/families/qwen/models/flash_next/primitives.hpp>
#include <gufo/ext/families/qwen/models/flash_next/stages.hpp>

#include "iq_format.hpp"
#include "kernels/rocm/kernels.hpp"
#include "kernels/rocm/mmq/fniq_mmq.h"

namespace gufo::models::flash_next_iq {
namespace {

namespace fn = ::gufo::ext::qwen::flash_next;
namespace rk = rocm;

using fn::Phase;
using fn::StageContext;

constexpr std::uint32_t kVecBatch = 8;

[[nodiscard]] bool MatrixRows(Phase phase, std::uint32_t rows) {
  return phase == Phase::kPrompt || rows > kVecBatch;
}

[[nodiscard]] bool ExpertMatrixRows(Phase phase, std::uint32_t rows) {
  return phase == Phase::kPrompt || rows > 4 * kVecBatch;
}

[[nodiscard]] bool WidePrefill(Phase phase, std::uint32_t rows) {
  return phase == Phase::kPrompt && rows > kVecBatch;
}

/// The GGML encoding of an uploaded tensor: the recorded IQ format for
/// stage-run tensors, the raw type for native GGUF ones (a layer's down
/// experts are Q8_0 while its gate/up are IQ3_S in the 2026-10 UD release;
/// the mmq entries handle both).
[[nodiscard]] GgmlType FormatOfState(const fn::Tensor& w) {
  const auto* format = static_cast<const IqFormat*>(w.format_state());
  return format != nullptr ? format->type : w.type();
}

[[nodiscard]] bool HasState(const fn::Tensor& w) {
  return w.format_state() != nullptr;
}

[[nodiscard]] constexpr rk::WeightType WT(GgmlType type) {
  return static_cast<rk::WeightType>(static_cast<std::uint32_t>(type));
}

/// Column-tile width for the routed expert GEMMs: the tile at or above twice
/// the mean bucket, so most experts fit one tile with little padding.
[[nodiscard]] int RoutedTileCols(std::uint32_t n_tokens, std::uint32_t n_used,
                                 std::uint32_t n_experts) {
  const std::uint32_t mean =
      std::max<std::uint32_t>(1, n_tokens * n_used / std::max(n_experts, 1u));
  for (int cols = 16; cols < 80; cols += 16) {
    if (static_cast<std::uint32_t>(cols) >= 2 * mean) {
      return cols;
    }
  }
  return 80;
}

constexpr std::uint32_t kRoutedTileRowsNarrow = 16;
constexpr std::uint32_t kRoutedTileRowsWide = 48;

[[nodiscard]] std::uint32_t RoutedTileRows(std::size_t slots,
                                           std::uint32_t n_experts) {
  return slots >= static_cast<std::size_t>(16) * n_experts ? kRoutedTileRowsWide
                                                           : kRoutedTileRowsNarrow;
}

class IqStages final : public fn::Stages {
public:
  [[nodiscard]] std::size_t ScratchBytes(
      const fn::Limits& limits) const override {
    return Q8Bytes(limits);
  }

  bool Attach(const fn::Attachment& attachment, std::string* error) override {
    (void)attachment;
    (void)error;
    // The GGML-derived MMQ tier keeps a per-device scratch arena.
    if (fniq_mmq_init(0) != 0 && error != nullptr) {
      *error = "IQ quantized GEMM tier initialization failed";
      return false;
    }
    return true;
  }

  /// Q6_K/Q4_K/Q5_0 trunk projections and the Q6_K logits head.
  bool Linear(const StageContext& ctx, const fn::Tensor& w,
              const fn::LinearInput& in, float* out) override {
    if (!HasState(w)) {
      return ctx.defaults.Linear(ctx, w, in, out);
    }
    if (in.ids != nullptr || in.slots != 1) {
      if (ctx.error != nullptr) {
        *ctx.error = "IQ projections are dense";
      }
      return false;
    }
    const GgmlType type = FormatOfState(w);
    if (!Dense(ctx, type, w.data(), in.x, out, in.rows, w.rows(), w.cols())) {
      if (ctx.error != nullptr) {
        *ctx.error = "IQ projection failed";
      }
      return false;
    }
    return true;
  }

  bool MoeFfn(const StageContext& ctx, const fn::MoeRouting& routing,
              const float* x, float* out) override {
    const fn::Tensor gate_w = ctx.layer.tensor(fn::TensorId::kFfnGateExps);
    const fn::Tensor up_w = ctx.layer.tensor(fn::TensorId::kFfnUpExps);
    const fn::Tensor down_w = ctx.layer.tensor(fn::TensorId::kFfnDownExps);
    const fn::Tensor shexp_gate = ctx.layer.tensor(fn::TensorId::kShexpGate);
    const fn::Tensor shexp_up = ctx.layer.tensor(fn::TensorId::kShexpUp);
    const fn::Tensor shexp_down = ctx.layer.tensor(fn::TensorId::kShexpDown);
    const bool routed_iq =
        HasState(gate_w) || HasState(up_w) || HasState(down_w);
    const bool shexp_iq = HasState(shexp_gate) || HasState(shexp_up) ||
                          HasState(shexp_down);
    if (!routed_iq && !shexp_iq) {
      return ctx.defaults.MoeFfn(ctx, routing, x, out);
    }

    const std::uint32_t n_tokens = ctx.n_tokens;
    const std::uint32_t used = routing.used;
    fn::MoeScratch s = routing.scratch;

    // Shared expert: the runtime's own route when it can read the weights;
    // ours otherwise (the Q6_K shared experts of the 2026-11 releases). The
    // runtime only ever sets `overlap` for Q8_0 shared experts.
    if (!shexp_iq) {
      if (!ctx.defaults.SharedExpert(ctx, routing, x, routing.overlap)) {
        return false;
      }
    } else if (!SharedExpertRows(ctx, shexp_gate, shexp_up, shexp_down, x,
                                 n_tokens, s)) {
      return false;
    }

    if (!routed_iq) {
      // Native routed experts (the runtime reads them itself): its own
      // tile maps and epilogue, over the shared-expert rows staged above.
      return ctx.defaults.RoutedExperts(ctx, routing, x, out);
    }

    const bool wide = ExpertMatrixRows(ctx.phase, n_tokens);
    if (wide && !ctx.defaults.WaitCounts(ctx)) {
      return false;
    }

    const GgmlType gate_format = FormatOfState(gate_w);
    const GgmlType down_format = FormatOfState(down_w);
    const bool wmma = wide && WmmaExperts(gate_format, down_format,
                                          gate_w, up_w, n_tokens);
    const bool paired_wide =
        WidePrefill(ctx.phase, n_tokens) &&
        (gate_format == GgmlType::kQ4_K || gate_format == GgmlType::kQ5_K);
    if (wide && !RouteHints(ctx, routing, paired_wide)) {
      return false;
    }

    if (wmma) {
      if (!WmmaRoute(ctx, routing, x, gate_w, up_w, down_w, paired_wide)) {
        return false;
      }
    } else {
      if (!GatedExperts(ctx, gate_w, up_w, x, s.gate, n_tokens, used,
                        routing.ids, s)) {
        return false;
      }
      // The down projection sees one (token, slot) row per expert id.
      if (!Experts(ctx, down_w, s.gate, routing.ids, s.down,
                   n_tokens * used, 1, n_tokens)) {
        return false;
      }
    }

    if (!ctx.defaults.JoinSide(ctx)) {
      return false;
    }
    // The WMMA route leaves F16 down rows; the vector routes leave F32.
    ctx.defaults.MoeEpilogue(ctx, routing, out, /*half_down=*/wmma);
    return true;
  }

private:
  /// Per-call staging for the decode-width vector GEMMs: eight rows of the
  /// widest projection (`hidden`) in Q8_1 layout.
  [[nodiscard]] static std::size_t Q8Bytes(const fn::Limits& limits) {
    std::uint64_t hidden = 2560;
    if (!limits.layers.empty()) {
      const auto cols =
          limits.layers[0].tensor(fn::TensorId::kRouter).cols();
      if (cols != 0) {
        hidden = cols;
      }
    }
    return static_cast<std::size_t>(
        fniq_mmq_q8_1_bytes(static_cast<int>(kVecBatch),
                            static_cast<int>(hidden)));
  }

  /// out[t][m] = W[m][k] . x[t][k] for the stage-run dense formats: decode
  /// and verification rows keep the single-row GEMV arithmetic in batches of
  /// eight, wide prefill runs Q6_K on the F16 matrix cores and every other
  /// shape and format on the tiled MMQ GEMM.
  bool Dense(const StageContext& ctx, GgmlType type, const void* w,
             const float* x, float* out, std::uint32_t n_tokens,
             std::uint64_t m, std::uint64_t k) {
    const std::uint32_t rows = n_tokens;
    if (WidePrefill(ctx.phase, rows)) {
      if (type == GgmlType::kQ6_K && k % 256 == 0) {
        const auto* x_half =
            static_cast<const __half*>(ctx.defaults.HalfRows(ctx, x,
                                                             uint32_t(k)));
        if (x_half != nullptr &&
            rk::DenseF16Gemm(w, x_half, out, rows, m, k, ctx.stream, 0,
                             WT(type))) {
          return true;
        }
      }
      if (type == GgmlType::kQ8_0) {
        // Q8_0 projections (a Q6_K shared expert's Q8_0 down): the Q8_0
        // entries keep their own quantization and reduction.
        if (fniq_mmq_q8_0_dense(w, x, out, static_cast<int>(m),
                                static_cast<int>(rows), static_cast<int>(k),
                                ctx.stream) == 0) {
          return true;
        }
        if (ctx.error != nullptr) {
          *ctx.error = "dense Q8_0 GEMM failed";
        }
        return false;
      }
      if (fniq_mmq_dense(static_cast<int>(type), w, x, out,
                         static_cast<int>(m), static_cast<int>(rows),
                         static_cast<int>(k), ctx.stream) == 0) {
        return true;
      }
      if (ctx.error != nullptr) {
        *ctx.error = "dense quantized GEMM failed";
      }
      return false;
    }
    char* x_q8 = static_cast<char*>(ctx.scratch);
    for (std::uint32_t r0 = 0; r0 < rows; r0 += kVecBatch) {
      const std::uint32_t chunk = std::min(kVecBatch, rows - r0);
      const float* src = x + static_cast<std::size_t>(r0) * k;
      if (fniq_mmq_quantize_q8_1(src, x_q8, static_cast<int>(chunk),
                                 static_cast<int>(k), ctx.stream) != 0) {
        if (ctx.error != nullptr) {
          *ctx.error = "activation quantization failed";
        }
        return false;
      }
      const int rc =
          type == GgmlType::kQ8_0
              ? fniq_mmq_q8_0_dense_vec_preq(
                    w, nullptr, x_q8,
                    out + static_cast<std::size_t>(r0) * m, static_cast<int>(m),
                    static_cast<int>(chunk), static_cast<int>(k), ctx.stream)
              : fniq_mmq_dense_vec_preq(
                    static_cast<int>(type), w, x_q8,
                    out + static_cast<std::size_t>(r0) * m, static_cast<int>(m),
                    static_cast<int>(chunk), static_cast<int>(k), ctx.stream);
      if (rc != 0) {
        if (ctx.error != nullptr) {
          *ctx.error = "dense quantized GEMV failed";
        }
        return false;
      }
    }
    return true;
  }

  /// The Q6_K shared expert: gate, up and SwiGLU into `s.shared_up` /
  /// `s.shared_gate` staging, down into `s.shared_out` (the layouts the
  /// default Moe epilogue reads).
  bool SharedExpertRows(const StageContext& ctx, const fn::Tensor& gate_w,
                        const fn::Tensor& up_w, const fn::Tensor& down_w,
                        const float* x, std::uint32_t n_tokens,
                        fn::MoeScratch& s) {
    const auto shared_ff = static_cast<std::size_t>(up_w.rows());
    if (!Dense(ctx, FormatOfState(gate_w), gate_w.data(), x, s.shared_up,
               n_tokens, up_w.rows(), up_w.cols()) ||
        !Dense(ctx, FormatOfState(up_w), up_w.data(), x, s.shared_gate,
               n_tokens, up_w.rows(), up_w.cols())) {
      return false;
    }
    rk::Swiglu(s.shared_up, s.shared_gate,
              static_cast<std::size_t>(n_tokens) * shared_ff, ctx.stream);
    return Dense(ctx, FormatOfState(down_w), down_w.data(), s.shared_up,
                 s.shared_out, n_tokens, down_w.rows(), down_w.cols());
  }

  /// One routed projection. Narrow passes take the vector entries; wide
  /// ones the tiled MMQ raw-ID kernels (the WMMA route is chosen by the
  /// caller when the formats fit its tile map).
  bool Experts(const StageContext& ctx, const fn::Tensor& w, const float* x,
               const std::int32_t* ids, float* out, std::uint32_t n_rows,
               std::uint32_t n_used, std::uint32_t n_tokens) {
    const int M = static_cast<int>(w.rows());
    const int K = static_cast<int>(w.cols());
    const int E = static_cast<int>(w.experts());
    const int T = static_cast<int>(n_rows);
    const int U = static_cast<int>(n_used);
    const GgmlType type = FormatOfState(w);
    // The vector entries loop over column chunks, so the decode-time down
    // projection (top-k rows, one expert each) stays on them as well.
    // Verification keeps the same quantization and reduction as single-token
    // decoding even when top-k expansion produces more than 32 slot rows.
    const bool tiled =
        (ctx.phase == Phase::kPrompt || n_rows > 4 * kVecBatch) &&
        MatrixRows(ctx.phase, n_tokens);
    int rc = -1;
    if (!tiled) {
      rc = fniq_mmq_moe_vec(static_cast<int>(type), w.data(), x, ids, out, M, K,
                            T, E, U, ctx.stream);
      return rc == 0;
    }
    // Tiled MMQ keeps the launch grid inside the real largest bucket, which
    // RouteHints configured for this pass.
    switch (type) {
      case GgmlType::kQ4_K:
        rc = fniq_mmq_q4_K_moe_raw(w.data(), x, ids, out, M, K, T, E, U,
                                   ctx.stream);
        break;
      case GgmlType::kQ5_K:
        rc = fniq_mmq_q5_K_moe_raw(w.data(), x, ids, out, M, K, T, E, U,
                                   ctx.stream);
        break;
      case GgmlType::kQ5_1:
        rc = fniq_mmq_q5_1_moe_raw(w.data(), x, ids, out, M, K, T, E, U,
                                   ctx.stream);
        break;
      case GgmlType::kQ8_0:
        rc = fniq_mmq_q8_0_moe_raw(w.data(), x, ids, out, M, K, T, E, U,
                                   ctx.stream);
        break;
      case GgmlType::kIQ3_S:
        rc = fniq_mmq_iq3_s_moe_raw(w.data(), x, ids, out, M, K, T, E, U,
                                    ctx.stream);
        break;
      case GgmlType::kIQ4_NL:
        rc = fniq_mmq_iq4_nl_moe_raw(w.data(), x, ids, out, M, K, T, E, U,
                                     ctx.stream);
        break;
      case GgmlType::kIQ4_XS:
        rc = fniq_mmq_iq4_xs_moe_raw(w.data(), x, ids, out, M, K, T, E, U,
                                     ctx.stream);
        break;
      case GgmlType::kIQ3_XXS:
        rc = fniq_mmq_iq3_xxs_moe_raw(w.data(), x, ids, out, M, K, T, E, U,
                                      ctx.stream);
        break;
      case GgmlType::kIQ2_S:
        rc = fniq_mmq_iq2_s_moe_raw(w.data(), x, ids, out, M, K, T, E, U,
                                    ctx.stream);
        break;
      case GgmlType::kQ5_0:
        rc = fniq_mmq_q5_0_moe_raw(w.data(), x, ids, out, M, K, T, E, U,
                                   ctx.stream);
        break;
      case kGgmlQ2_0:
        rc = fniq_mmq_q2_0_moe_raw(w.data(), x, ids, out, M, K, T, E, U,
                                   ctx.stream);
        break;
      default:
        break;
    }
    return rc == 0;
  }

  /// Gate/up with fused SwiGLU at decode widths, and the separate
  /// projections (with their SwiGLU) otherwise.
  bool GatedExperts(const StageContext& ctx, const fn::Tensor& a,
                    const fn::Tensor& b, const float* x, float* out,
                    std::uint32_t n_tokens, std::uint32_t n_used,
                    const std::int32_t* ids, fn::MoeScratch& s) {
    const bool same_shape = a.type() == b.type() && a.rows() == b.rows() &&
                            a.cols() == b.cols() && a.experts() == b.experts();
    const GgmlType type = FormatOfState(a);
    const auto ffn = static_cast<std::size_t>(a.rows());
    const bool gated_vec =
        !MatrixRows(ctx.phase, n_tokens) && n_used <= 32 && same_shape &&
        (type == GgmlType::kQ4_K || type == GgmlType::kQ5_K ||
         type == GgmlType::kQ8_0 || type == GgmlType::kIQ3_S ||
         type == GgmlType::kIQ4_NL || type == GgmlType::kIQ4_XS ||
         type == GgmlType::kIQ3_XXS || type == GgmlType::kIQ2_S);
    if (gated_vec) {
      if (fniq_mmq_moe_gated_vec(
              static_cast<int>(type), a.data(), b.data(), x, ids, out,
              static_cast<int>(a.rows()), static_cast<int>(a.cols()),
              static_cast<int>(n_tokens), static_cast<int>(a.experts()),
              static_cast<int>(n_used), ctx.stream) != 0) {
        if (ctx.error != nullptr) {
          *ctx.error = "gated expert vector projection failed";
        }
        return false;
      }
      return true;
    }
    if (!Experts(ctx, a, x, ids, out, n_tokens, n_used, n_tokens) ||
        !Experts(ctx, b, x, ids, s.up, n_tokens, n_used, n_tokens)) {
      return false;
    }
    rk::Swiglu(out, s.up,
               static_cast<std::size_t>(n_tokens) * n_used * ffn, ctx.stream);
    return true;
  }

  /// Formats the compacted F16 expert GEMMs accept (the same table as 0.2).
  [[nodiscard]] static bool WmmaExperts(GgmlType gate_format,
                                        GgmlType down_format,
                                        const fn::Tensor& gate_w,
                                        const fn::Tensor& up_w,
                                        std::uint32_t n_tokens) {
    const auto hidden = gate_w.cols();
    const auto ffn = gate_w.rows();
    const bool gate_ok = gate_format == GgmlType::kQ4_K ||
                         gate_format == GgmlType::kQ5_K ||
                         gate_format == GgmlType::kIQ3_S ||
                         gate_format == GgmlType::kIQ4_XS ||
                         gate_format == GgmlType::kIQ3_XXS ||
                         gate_format == GgmlType::kIQ2_S;
    const bool down_ok = down_format == GgmlType::kQ5_1 ||
                         down_format == GgmlType::kQ8_0 ||
                         down_format == GgmlType::kIQ4_NL ||
                         down_format == GgmlType::kQ5_0 ||
                         down_format == kGgmlQ2_0;
    (void)n_tokens;
    return gate_ok && up_w.type() == gate_w.type() && down_ok &&
           hidden % 256 == 0 && ffn % 64 == 0;
  }

  /// Builds the (expert, row tile) launch maps from the awaited host counts
  /// and uploads them, then fits the tiled MMQ grid to the largest bucket.
  bool RouteHints(const StageContext& ctx, const fn::MoeRouting& routing,
                  bool paired_wide) {
    const std::uint32_t n_tokens = ctx.n_tokens;
    const std::uint32_t experts = routing.num_experts;
    const std::uint32_t used = routing.used;
    const std::uint32_t* counts = routing.host_counts;
    if (counts == nullptr) {
      if (ctx.error != nullptr) {
        *ctx.error = "expert counts were not published";
      }
      return false;
    }
    std::int32_t* tiles = routing.host_tiles;
    const std::size_t capacity = routing.host_tiles_capacity;
    std::size_t n_tiles = 0;
    std::uint32_t max_rows = 0;
    for (std::uint32_t e = 0; e < experts; ++e) {
      max_rows = std::max(max_rows, counts[e]);
    }
    const auto tile_rows =
        RoutedTileRows(static_cast<std::size_t>(n_tokens) * used, experts);
    const auto append = [&](std::uint32_t height) -> bool {
      for (std::uint32_t e = 0; e < experts; ++e) {
        for (std::uint32_t j = 0; j < (counts[e] + height - 1) / height;
             ++j) {
          if (n_tiles >= capacity) {
            return false;
          }
          tiles[n_tiles++] = static_cast<std::int32_t>(e | (j << 16));
        }
      }
      return true;
    };
    hints_tile_rows_ = tile_rows;
    if (WidePrefill(ctx.phase, n_tokens)) {
      if (paired_wide) {
        // Paired gate/up and down share one map of 128-token tiles.
        if (!append(128)) {
          return TileOverflow(ctx);
        }
        hints_wide_tiles_ = static_cast<std::uint32_t>(n_tiles);
        hints_n_tiles_ = hints_wide_tiles_;
        hints_wide_offset_ = 0;
      } else {
        // IQ formats have no paired kernel: the dual gate/up projection
        // runs on the 16/48-row map at offset 0, and the down pass reads
        // the 128-row map that follows it in the same upload.
        if (!append(tile_rows)) {
          return TileOverflow(ctx);
        }
        hints_n_tiles_ = static_cast<std::uint32_t>(n_tiles);
        hints_wide_offset_ = hints_n_tiles_;
        if (!append(128)) {
          return TileOverflow(ctx);
        }
        hints_wide_tiles_ =
            static_cast<std::uint32_t>(n_tiles - hints_wide_offset_);
      }
    } else {
      if (!append(tile_rows)) {
        return TileOverflow(ctx);
      }
      hints_n_tiles_ = static_cast<std::uint32_t>(n_tiles);
      hints_wide_tiles_ = 0;
      hints_wide_offset_ = 0;
    }
    fniq_mmq_set_routed_max_expert_rows(
        static_cast<int>(std::max<std::uint32_t>(1, max_rows)));
    fniq_mmq_set_routed_tile_cols(fniq_mmq_routed_tile_cols_for_counts(
        counts, static_cast<int>(experts)));
    if (n_tiles != 0 &&
        hipMemcpyAsync(routing.scratch.routed_tiles, tiles,
                       n_tiles * sizeof(std::int32_t), hipMemcpyHostToDevice,
                       ctx.stream) != hipSuccess) {
      if (ctx.error != nullptr) {
        *ctx.error = "routed tile map upload failed";
      }
      return false;
    }
    return true;
  }

  static bool TileOverflow(const StageContext& ctx) {
    if (ctx.error != nullptr) {
      *ctx.error = "routed tile map exceeds the staged capacity";
    }
    return false;
  }

  /// Tiled batches on the F16 matrix cores: assignments compacted by expert
  /// into 16-row padded buckets, token rows narrowed to F16 once, then one
  /// GEMM per (expert, row tile).
  bool WmmaRoute(const StageContext& ctx, const fn::MoeRouting& routing,
                 const float* x, const fn::Tensor& gate_w,
                 const fn::Tensor& up_w, const fn::Tensor& down_w,
                 bool paired_wide) {
    const std::uint32_t n_tokens = ctx.n_tokens;
    const std::uint32_t used = routing.used;
    const std::uint32_t experts = routing.num_experts;
    fn::MoeScratch s = routing.scratch;  // Pointers only: same staging.
    const auto hidden = static_cast<std::size_t>(gate_w.cols());
    const auto ffn = static_cast<std::size_t>(gate_w.rows());

    rk::RoutedCompact(routing.ids, s.expert_counts, s.routed_bounds,
                      s.routed_cursors, s.rows_token, s.rows_slot, n_tokens,
                      used, experts, ctx.stream);
    const auto* x_half =
        static_cast<const __half*>(ctx.defaults.HalfRows(ctx, x,
                                                         uint32_t(hidden)));
    if (x_half == nullptr) {
      if (ctx.error != nullptr) {
        *ctx.error = "activation narrowing failed";
      }
      return false;
    }
    auto* up_half = reinterpret_cast<__half*>(s.up);
    const GgmlType gate_format = FormatOfState(gate_w);
    const GgmlType down_format = FormatOfState(down_w);
    std::int32_t* tiles = s.routed_tiles;
    const bool gated_ok =
        paired_wide
            ? rk::RoutedGatedF16Gemm(gate_w.data(), up_w.data(), WT(gate_format),
                                     x_half, tiles, hints_wide_tiles_,
                                     s.routed_bounds, s.rows_token, s.rows_slot,
                                     up_half, ffn, hidden, ctx.stream)
            : (rk::RoutedF16Gemm(gate_w.data(), WT(gate_format), x_half, tiles,
                                 hints_n_tiles_, hints_tile_rows_,
                                 s.routed_bounds, s.rows_token, s.rows_slot,
                                 nullptr, s.gate, nullptr, ffn, hidden,
                                 ctx.stream) &&
               rk::RoutedF16Gemm(up_w.data(), WT(gate_format), x_half, tiles,
                                 hints_n_tiles_, hints_tile_rows_,
                                 s.routed_bounds, s.rows_token, s.rows_slot,
                                 s.gate, nullptr, up_half, ffn, hidden,
                                 ctx.stream));
    if (!gated_ok) {
      if (ctx.error != nullptr) {
        *ctx.error = "routed F16 gate/up GEMM failed";
      }
      return false;
    }
    // The down projection reads the gate/up map's 128-token tiles: each
    // wave decodes its rows' weights once for up to 128 tokens. Its rows
    // are F16 too: the epilogue reads half the bytes of the largest routed
    // intermediate.
    const bool wide_down = hints_wide_tiles_ != 0;
    if (!rk::RoutedF16Gemm(
            down_w.data(), WT(down_format), up_half,
            wide_down ? tiles + hints_wide_offset_ : tiles,
            wide_down ? hints_wide_tiles_ : hints_n_tiles_,
            wide_down ? 128 : hints_tile_rows_, s.routed_bounds, s.rows_slot,
            s.rows_slot, nullptr, nullptr,
            reinterpret_cast<__half*>(s.down), hidden, ffn, ctx.stream)) {
      if (ctx.error != nullptr) {
        *ctx.error = "routed F16 down GEMM failed";
      }
      return false;
    }
    return true;
  }

  /// Per-pass tile-map geometry, produced by RouteHints and consumed by the
  /// gate/up/down launches of the same pass.
  std::uint32_t hints_tile_rows_ = kRoutedTileRowsNarrow;
  std::uint32_t hints_n_tiles_ = 0;
  std::uint32_t hints_wide_tiles_ = 0;
  std::uint32_t hints_wide_offset_ = 0;
};

}  // namespace

std::unique_ptr<gufo::ext::qwen::flash_next::Stages> CreateIqStages() {
  return std::make_unique<IqStages>();
}

}  // namespace gufo::models::flash_next_iq
