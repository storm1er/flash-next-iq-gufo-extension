#include <memory>
#include <string>

#include <gufo/ext/families/qwen/models/flash_next/runner.hpp>
#include <gufo/ext/generated/flash_next_iq_constants.hpp>
#include <gufo/ext/registry.hpp>
#include <gufo/ext/text.hpp>

#include "probe.hpp"
#include "stages.hpp"
#include "weight_source.hpp"

namespace gufo::models::flash_next_iq {
namespace {

std::shared_ptr<gufo::ext::TextModelRunner> CreateRunner(
    const gufo::ext::TextRunnerOptions& options, std::string* error) {
  return gufo::models::qwen38_flash_next::CreateQwenFlashNextTextRunner(
      options, CreateIqStages(), CreateIqWeightSource(), error);
}

}  // namespace
}  // namespace gufo::models::flash_next_iq

void flash_next_iq_provider_register(gufo::ext::Registry& registry) {
  registry.AddProvider(gufo::ext::generated::extension_flash_next_iq::
                           kProvider_flash_next_iq);
#if defined(ENGINE_ENABLE_HIP)
  registry.AddTextProvider({
      .id = "flash-next-iq",
      .probe = &gufo::models::flash_next_iq::ProbeFlashNext,
      .probe_gguf = &gufo::models::flash_next_iq::ProbeFlashNextGguf,
      .create = &gufo::models::flash_next_iq::CreateRunner,
      .sampling_defaults =
          &gufo::models::flash_next_iq::FlashNextSamplingDefaults,
      // The UD 3.1 UD-IQ4_XS keeps two layers' down experts in GGML Q2_0,
      // which core does not size: the weight source binds and decodes it
      // itself.
      .accepts_unsized_tensors = true,
      .speculative_defaults = {{.backend = "mtp",
                                .max_draft_tokens = 7,
                                .min_draft_tokens = 1}},
  });
#endif
}
