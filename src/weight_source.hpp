#pragma once

#include <memory>

#include <gufo/ext/families/qwen/models/flash_next/weight_source.hpp>

namespace gufo::models::flash_next_iq {

/// A weight source for the Unsloth Dynamic checkpoints: the GGUF tensors the
/// Flash-Next runtime cannot run (IQ-family and narrow-bit routed experts,
/// the Q6_K trunk projections and logits head) are bound with `format_state`
/// and uploaded as raw GGML bytes for `CreateIqStages()`; everything else
/// keeps the GGUF default kernels. The IQ4_XS token embedding cannot carry
/// `format_state` (embeddings are not a stage projection), so it is expanded
/// to F32 in host memory at bind time.
[[nodiscard]] std::unique_ptr<gufo::ext::qwen::flash_next::WeightSource>
CreateIqWeightSource();

}  // namespace gufo::models::flash_next_iq
