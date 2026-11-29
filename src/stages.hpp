#pragma once

#include <memory>

#include <gufo/ext/families/qwen/models/flash_next/stages.hpp>

namespace gufo::models::flash_next_iq {

/// Stages for the Unsloth Dynamic encodings: `Linear` runs the Q6_K/Q4_K/
/// Q5_0 trunk projections and the Q6_K logits head (vector GEMV per decode
/// row group, F16 matrix cores for wide prefill), and `MoeFfn` runs the
/// IQ-family routed experts and shared experts (vector paths at decode
/// widths, compacted F16 WMMA tiles at prefill widths). Every tensor the
/// Flash-Next runtime can run itself falls through to its defaults.
[[nodiscard]] std::unique_ptr<gufo::ext::qwen::flash_next::Stages>
CreateIqStages();

}  // namespace gufo::models::flash_next_iq
