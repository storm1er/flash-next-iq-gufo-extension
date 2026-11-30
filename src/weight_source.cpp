#include "weight_source.hpp"

#include <algorithm>
#include <cstring>
#include <deque>
#include <filesystem>
#include <string>
#include <thread>
#include <utility>
#include <vector>

#include <hip/hip_fp16.h>
#include <hip/hip_runtime.h>

#include <gufo/ext/experimental/ggml_dequant.hpp>
#include <gufo/ext/families/qwen/models/flash_next/config.hpp>
#include <gufo/ext/families/qwen/models/flash_next/ngram.hpp>
#include <gufo/ext/families/qwen/models/flash_next/weights.hpp>
#include <gufo/ext/families/qwen/text/tokenizer.hpp>
#include <gufo/ext/gguf_identity.hpp>
#include <gufo/ext/sha256.hpp>

#include "iq_format.hpp"
#include "kernels/rocm/kernels.hpp"

namespace gufo::models::flash_next_iq {
namespace {

namespace fn = ::gufo::ext::qwen::flash_next;
namespace fnm = ::gufo::models::qwen38_flash_next;
using core::GgmlType;
using fn::Config;
using fn::ModelWeights;
using fn::MtpWeights;
using fn::TensorRef;
using fnm::HcMixer;
using fnm::LayerWeights;

/// Bump when a kernel or route change alters the arithmetic of a pass: disk
/// and RAM snapshots written by other revisions then miss instead of
/// restoring state these kernels would not have produced.
constexpr const char* kArithmeticRevision = "flash_next_iq/arith-1";

/// Formats a stage can run through this extension's kernels as `format_state`
/// tensors: the Q6_K/Q4_K/Q5_0 trunk projections and logits head, and every
/// IQ-family or narrow-bit routed-expert format.
constexpr GgmlType kIqDense[] = {GgmlType::kQ6_K, GgmlType::kQ4_K,
                                 GgmlType::kQ5_0};
constexpr GgmlType kIqExperts[] = {
    GgmlType::kIQ3_S,   GgmlType::kIQ4_XS, GgmlType::kIQ4_NL,
    GgmlType::kIQ3_XXS, GgmlType::kIQ2_S,  GgmlType::kQ5_0,
    kGgmlQ2_0};

[[nodiscard]] bool Holds(const GgmlType* set, std::size_t n, GgmlType t) {
  return std::any_of(set, set + n, [&](GgmlType s) { return s == t; });
}

struct Binder {
  const core::GgufReader& reader;
  std::string* error;
  std::deque<IqFormat>& formats;
  bool ok{true};

  void Fail(const std::string& message) {
    if (ok && error != nullptr) {
      *error = message;
    }
    ok = false;
  }

  /// Binds `name` with the exact shape. `types` run on the runtime's own
  /// kernels; `iq` types additionally carry a `format_state` record so this
  /// extension's stages and upload take them over.
  TensorRef Get(const std::string& name, std::uint64_t cols,
                std::uint64_t rows, std::uint64_t experts,
                std::initializer_list<GgmlType> types,
                std::span<const GgmlType> iq = {}, bool required = true) {
    TensorRef t;
    const auto* info = reader.FindTensor(name);
    if (info == nullptr) {
      if (required) {
        Fail("missing tensor " + name);
      }
      return t;
    }
    const auto& d = info->dimensions;
    const std::uint64_t got_cols = d.size() > 0 ? d[0] : 1;
    const std::uint64_t got_rows = d.size() > 1 ? d[1] : 1;
    const std::uint64_t got_experts = d.size() > 2 ? d[2] : 1;
    if (got_cols != cols || got_rows != rows || got_experts != experts ||
        d.size() > 3) {
      Fail("tensor " + name + " has shape [" + std::to_string(got_cols) + ", " +
           std::to_string(got_rows) + ", " + std::to_string(got_experts) +
           "], expected [" + std::to_string(cols) + ", " +
           std::to_string(rows) + ", " + std::to_string(experts) + "]");
      return t;
    }
    bool accepted = false;
    for (auto type : types) {
      accepted = accepted || info->type == type;
    }
    const bool iq_tensor =
        !accepted && Holds(iq.data(), iq.size(), info->type);
    const std::size_t row_bytes = RowBytesOf(info->type, cols);
    if ((!accepted && !iq_tensor) || row_bytes == 0) {
      Fail("tensor " + name + " has unsupported format " +
           std::string(core::ToString(info->type)));
      return t;
    }
    t.data = info->data;
    t.type = info->type;
    t.cols = cols;
    t.rows = rows;
    t.experts = experts;
    t.name = info->name;
    // Locate the shard so the upload can address the payload directly, and
    // so a payload running past its shard is caught here rather than as a
    // fault later. The row geometry is this table's, not core's: types core
    // cannot size (Q2_0) are still validated against the bytes the file
    // reserves for them.
    const auto regions = reader.GetMappedRegions();
    const auto address = reinterpret_cast<std::uintptr_t>(info->data);
    const std::size_t bytes = row_bytes * static_cast<std::size_t>(rows) *
                              static_cast<std::size_t>(experts);
    bool inside = false;
    for (std::uint32_t i = 0; i < regions.size(); ++i) {
      const auto base = reinterpret_cast<std::uintptr_t>(regions[i].data);
      if (address >= base && address < base + regions[i].size) {
        t.shard = i;
        t.file_offset = address - base;
        inside = bytes <= regions[i].size - t.file_offset;
        break;
      }
    }
    if (!inside || (!info->sized && bytes > info->size_bytes)) {
      Fail("tensor " + name + " is truncated");
      return TensorRef{};
    }
    if (iq_tensor) {
      formats.push_back(IqFormat{info->type});
      t.format_state = &formats.back();
      // The runtime only gates tensors by their raw GGML type (Q6_K never
      // reaches an upload, unsized types never a GGUF kernel). The stages
      // read the real encoding from `format_state`; the uploaded device
      // tensor is kI32 either way.
      t.type = GgmlType::kI32;
    }
    return t;
  }

  HcMixer Mixer(const std::string& prefix, const Config& c, bool with_inject) {
    HcMixer m;
    const std::uint64_t hc_dim = c.HcDim();
    m.norm = Get(prefix + "_norm.weight", hc_dim, 1, 1, {GgmlType::kF32});
    m.down =
        Get(prefix + "_down.weight", hc_dim, c.hc_low_rank, 1,
            {GgmlType::kQ8_0, GgmlType::kBF16, GgmlType::kF16, GgmlType::kF32});
    m.up =
        Get(prefix + "_up.weight", c.hc_low_rank, hc_dim, 1,
            {GgmlType::kQ8_0, GgmlType::kBF16, GgmlType::kF16, GgmlType::kF32});
    if (with_inject) {
      m.inject = Get(prefix + "_inject.weight", hc_dim, c.hc_count, 1,
                     {GgmlType::kF32, GgmlType::kQ8_0, GgmlType::kBF16});
    }
    return m;
  }

  LayerWeights Layer(const Config& c, std::uint32_t il, bool linear, bool ple,
                     bool nextn) {
    LayerWeights l;
    l.linear = linear;
    const std::string p = "blk." + std::to_string(il) + ".";
    const std::uint64_t hidden = c.hidden_size;
    const std::uint64_t hc_dim = c.HcDim();
    const auto dense = {GgmlType::kQ8_0, GgmlType::kBF16, GgmlType::kF16,
                        GgmlType::kF32};
    const auto experts = {GgmlType::kQ4_K, GgmlType::kQ5_K, GgmlType::kQ6_K,
                          GgmlType::kQ5_1, GgmlType::kQ8_0};
    const std::span<const GgmlType> iq_dense(kIqDense);
    const std::span<const GgmlType> iq_experts(kIqExperts);

    l.hc_attn = Mixer(p + "hc_attn", c, true);
    l.hc_ffn = Mixer(p + "hc_ffn", c, true);

    if (linear) {
      l.ssm_qkv =
          Get(p + "attn_qkv.weight", hidden, c.SsmConvChannels(), 1, dense,
              iq_dense);
      l.ssm_gate =
          Get(p + "attn_gate.weight", hidden, c.SsmValueDim(), 1, dense,
              iq_dense);
      l.ssm_conv1d = Get(p + "ssm_conv1d.weight", c.ssm_conv_kernel,
                         c.SsmConvChannels(), 1, {GgmlType::kF32});
      l.ssm_alpha = Get(p + "ssm_alpha.weight", hidden, c.ssm_num_v_heads, 1,
                        {GgmlType::kF32, GgmlType::kBF16, GgmlType::kQ8_0});
      l.ssm_beta = Get(p + "ssm_beta.weight", hidden, c.ssm_num_v_heads, 1,
                       {GgmlType::kF32, GgmlType::kBF16, GgmlType::kQ8_0});
      l.ssm_dt =
          Get(p + "ssm_dt.bias", c.ssm_num_v_heads, 1, 1, {GgmlType::kF32});
      l.ssm_a = Get(p + "ssm_a", c.ssm_num_v_heads, 1, 1, {GgmlType::kF32});
      l.ssm_norm =
          Get(p + "ssm_norm.weight", c.ssm_head_dim, 1, 1, {GgmlType::kF32});
      l.ssm_out = Get(p + "ssm_out.weight", c.SsmValueDim(), hidden, 1, dense,
                      iq_dense);
    } else {
      l.attn_q =
          Get(p + "attn_q.weight", hidden, 2 * c.AttentionQDim(), 1, dense,
              iq_dense);
      l.attn_k = Get(p + "attn_k.weight", hidden, c.AttentionKvDim(), 1, dense,
                     iq_dense);
      l.attn_v = Get(p + "attn_v.weight", hidden, c.AttentionKvDim(), 1, dense,
                     iq_dense);
      l.attn_out = Get(p + "attn_output.weight", c.AttentionQDim(), hidden, 1,
                       dense, iq_dense);
      l.attn_q_norm =
          Get(p + "attn_q_norm.weight", c.head_dim, 1, 1, {GgmlType::kF32});
      l.attn_k_norm =
          Get(p + "attn_k_norm.weight", c.head_dim, 1, 1, {GgmlType::kF32});
      l.indexer_q = Get(p + "indexer.q_proj.weight", hidden,
                        c.indexer_heads * c.indexer_head_dim, 1, dense,
                        iq_dense);
      l.indexer_k = Get(p + "indexer.k_proj.weight", hidden, c.indexer_head_dim,
                        1, dense, iq_dense);
      l.indexer_q_norm = Get(p + "indexer.q_norm.weight", c.indexer_head_dim,
                             1, 1, {GgmlType::kF32});
      l.indexer_k_norm = Get(p + "indexer.k_norm.weight", c.indexer_head_dim,
                             1, 1, {GgmlType::kF32});
    }

    if (ple) {
      const std::uint64_t ple_dim = c.PleEmbeddingDim();
      l.ple_key = Get(p + "ple_key.weight", ple_dim, hc_dim, 1, dense);
      l.ple_value = Get(p + "ple_value.weight", ple_dim, hidden, 1, dense);
      l.ple_norm_key =
          Get(p + "ple_norm_key.weight", hc_dim, 1, 1, {GgmlType::kF32});
      l.ple_norm_query =
          Get(p + "ple_norm_query.weight", hc_dim, 1, 1, {GgmlType::kF32});
      l.ple_norm_conv =
          Get(p + "ple_norm_conv.weight", hc_dim, 1, 1, {GgmlType::kF32});
      l.ple_conv1d = Get(p + "ple_conv1d.weight", c.ple_conv_kernel, hc_dim, 1,
                         {GgmlType::kF32});
    }

    l.router = Get(p + "ffn_gate_inp.weight", hidden, c.num_experts, 1,
                   {GgmlType::kF32});
    l.ffn_gate_exps = Get(p + "ffn_gate_exps.weight", hidden, c.expert_ff,
                          c.num_experts, experts, iq_experts);
    l.ffn_up_exps = Get(p + "ffn_up_exps.weight", hidden, c.expert_ff,
                        c.num_experts, experts, iq_experts);
    l.ffn_down_exps = Get(p + "ffn_down_exps.weight", c.expert_ff, hidden,
                          c.num_experts, experts, iq_experts);
    l.shexp_gate_inp =
        Get(p + "ffn_gate_inp_shexp.weight", hidden, 1, 1, {GgmlType::kF32});
    l.shexp_gate = Get(p + "ffn_gate_shexp.weight", hidden,
                       c.shared_expert_ff, 1, dense, iq_dense);
    l.shexp_up = Get(p + "ffn_up_shexp.weight", hidden, c.shared_expert_ff, 1,
                     dense, iq_dense);
    l.shexp_down = Get(p + "ffn_down_shexp.weight", c.shared_expert_ff, hidden,
                       1, dense, iq_dense);

    if (nextn) {
      l.nextn_enorm =
          Get(p + "nextn.enorm.weight", hidden, 1, 1, {GgmlType::kF32});
      l.nextn_hnorm =
          Get(p + "nextn.hnorm.weight", hc_dim, 1, 1, {GgmlType::kF32});
      l.nextn_eh_proj =
          Get(p + "nextn.eh_proj.weight", 2 * hidden, hidden, 1, dense);
      l.nextn_head = Mixer(p + "nextn.hc_head", c, false);
    }
    return l;
  }
};

/// A source for the Unsloth Dynamic checkpoints. See weight_source.hpp.
class IqWeightSource final : public fn::WeightSource {
public:
  IqWeightSource() = default;
  IqWeightSource(const IqWeightSource&) = delete;
  IqWeightSource& operator=(const IqWeightSource&) = delete;
  ~IqWeightSource() override {
    if (draft_head_ != nullptr) {
      (void)hipFree(draft_head_);
    }
  }

  [[nodiscard]] bool Probe(const std::string& model_path) const override {
    std::error_code ec;
    return std::filesystem::is_regular_file(model_path, ec);
  }

  bool Open(const std::string& model_path, const std::string& mtp_path,
            std::string* error) override {
    // The UD 3.1 keeps two layers' down experts in GGML Q2_0, which core
    // leaves unsized: open with the same allowance the provider probes with.
    reader_ = core::GgufReader::OpenFile(
        model_path, error, {.allow_unsized_tensors = true});
    if (!reader_) {
      return false;
    }
    if (!mtp_path.empty()) {
      mtp_reader_ = core::GgufReader::OpenFile(
          mtp_path, error, {.allow_unsized_tensors = true});
      if (!mtp_reader_) {
        return false;
      }
    }
    return true;
  }

  bool BindTrunk(ModelWeights* weights, std::string* error) override {
    const auto config = Config::FromGguf(*reader_, true, error);
    if (!config.has_value()) {
      return false;
    }
    Binder b{*reader_, error, formats_};
    ModelWeights w;
    w.config = *config;
    const Config& c = w.config;

    // The vocabulary is the embedding row count; no metadata key carries it.
    const auto* embd = reader_->FindTensor("token_embd.weight");
    if (embd == nullptr || embd->dimensions.size() != 2) {
      if (error != nullptr) {
        *error = "missing token_embd.weight";
      }
      return false;
    }
    w.config.vocab_size = static_cast<std::uint32_t>(embd->dimensions[1]);

    // The 2026-11 UD release ships the token embedding IQ4_XS; embeddings
    // are not a stage projection, so the rows are expanded to F32 once, in
    // host memory, and uploaded as a host-shard F32 matrix (the same values
    // the 0.2 extension decoded row by row).
    if (embd->type == GgmlType::kIQ4_XS) {
      const std::uint64_t cols = c.hidden_size;
      const std::uint64_t rows = c.vocab_size;
      const std::size_t row_bytes = RowBytesOf(GgmlType::kIQ4_XS, cols);
      if (row_bytes == 0 ||
          !PayloadFits(*reader_, embd->data, row_bytes * rows)) {
        if (error != nullptr) {
          *error = "token_embd.weight IQ4_XS payload is truncated";
        }
        return false;
      }
      auto host = std::make_unique<std::vector<float>>(
          static_cast<std::size_t>(rows) * cols);
      const auto* src = static_cast<const std::byte*>(embd->data);
      float* dst = host->data();
      std::vector<std::thread> workers;
      const unsigned lanes = std::max(1u, std::thread::hardware_concurrency());
      const std::uint64_t chunk = (rows + lanes - 1) / lanes;
      for (unsigned lane = 0; lane * chunk < rows; ++lane) {
        const std::uint64_t first = lane * chunk;
        const std::uint64_t last = std::min(rows, first + chunk);
        workers.emplace_back([src, dst, row_bytes, cols, first, last] {
          for (std::uint64_t r = first; r < last; ++r) {
            gufo::quant::DequantizeIQ4_XS(src + r * row_bytes, dst + r * cols,
                                          cols);
          }
        });
      }
      for (auto& worker : workers) {
        worker.join();
      }
      w.token_embd.data = dst;
      w.token_embd.type = GgmlType::kF32;
      w.token_embd.cols = cols;
      w.token_embd.rows = rows;
      w.token_embd.experts = 1;
      w.token_embd.name = embd->name;
      w.token_embd.shard = fnm::kHostShard;
      host_payloads_.push_back(std::move(host));
    } else {
      w.token_embd =
          b.Get("token_embd.weight", c.hidden_size, c.vocab_size, 1,
                {GgmlType::kQ8_0, GgmlType::kBF16, GgmlType::kF16,
                 GgmlType::kF32});
    }
    w.output = b.Get("output.weight", c.hidden_size, c.vocab_size, 1,
                     {GgmlType::kQ8_0, GgmlType::kBF16, GgmlType::kF16,
                      GgmlType::kF32},
                     std::span<const GgmlType>(kIqDense), false);
    if (w.output.empty()) {
      w.output = w.token_embd;
    }
    w.hc_head = b.Mixer("output_hc", c, false);
    if (c.ple_layer >= 0) {
      // The converter may pad the table beyond the hashed range, so take the
      // row count from the file and only check that it covers every head.
      const auto* info = reader_->FindTensor("per_layer_token_embd.weight");
      const std::uint64_t rows =
          info != nullptr && info->dimensions.size() == 2 ? info->dimensions[1]
                                                          : 0;
      if (rows < c.ple_rows) {
        b.Fail("per_layer_token_embd.weight is missing or too short");
      } else {
        w.ple_table =
            b.Get("per_layer_token_embd.weight", c.ple_head_dim, rows, 1,
                  {GgmlType::kIQ4_NL, GgmlType::kQ8_0, GgmlType::kBF16});
      }
    }
    w.layers.reserve(c.num_layers);
    for (std::uint32_t il = 0; il < c.num_layers; ++il) {
      w.layers.push_back(
          b.Layer(c, il, c.IsLinearLayer(il), c.IsPleLayer(il), false));
    }
    if (!b.ok) {
      return false;
    }
    *weights = std::move(w);
    return true;
  }

  bool BindMtp(const Config& trunk, MtpWeights* mtp,
               std::string* error) override {
    if (!mtp_reader_) {
      return false;
    }
    // The Flash-Next drafters this extension ships (Q8_0) are pure GGUF;
    // their tensors run entirely on the runtime's default kernels.
    auto bound = MtpWeights::Bind(*mtp_reader_, trunk, error);
    if (!bound) {
      return false;
    }
    *mtp = std::move(*bound);
    return true;
  }

  std::unique_ptr<tokenization::QwenTokenizer> Tokenizer(
      const Config& config, std::string* error) override {
    (void)config;
    return tokenization::QwenTokenizer::CreateFromGguf(*reader_, error);
  }

  std::unique_ptr<fn::NgramTable> Ngram(const ModelWeights& weights,
                                        std::string* error) override {
    const auto& t = weights.ple_table;
    return fn::NgramTable::Open(
        reader_->GetMappedRegions()[t.shard].file_descriptor, t.file_offset,
        t.rows, weights.config.ple_head_dim, t.type, error);
  }

  [[nodiscard]] std::span<const core::GgufMappedRegion> Regions(
      bool mtp) const override {
    if (mtp) {
      return mtp_reader_ ? mtp_reader_->GetMappedRegions()
                         : std::span<const core::GgufMappedRegion>{};
    }
    return reader_->GetMappedRegions();
  }

  /// Raw GGML bytes, allocated as one contiguous payload per tensor: the
  /// stage kernels read the quantized blocks exactly as GGUF stores them.
  fn::Tensor Upload(const TensorRef& tensor, const fn::UploadHint& hint,
                    fn::UploadContext& upload) override {
    (void)hint;
    const auto* format =
        static_cast<const IqFormat*>(tensor.format_state);
    if (format == nullptr) {
      upload.Fail("the IQ weight source cannot upload this tensor format");
      return {};
    }
    const std::size_t bytes =
        RowBytesOf(format->type, tensor.cols) * static_cast<std::size_t>(
                                                     tensor.rows) *
        static_cast<std::size_t>(tensor.experts);
    if (bytes == 0) {
      upload.Fail("IQ tensor has an unsupported row geometry");
      return {};
    }
    void* device = nullptr;
    if (!upload.Allocate(&device, bytes)) {
      return {};
    }
    if (!upload.Measuring() &&
        !upload.CopyFromRegion(tensor.shard, tensor.file_offset, bytes,
                               device)) {
      return {};
    }
    return fn::Tensor(device, GgmlType::kI32, tensor.cols, tensor.rows,
                      tensor.experts, format);
  }

  /// The Q6_K logits head as Q8_0 rows: draft tables copy head rows, which
  /// the Q6_K layout cannot address. The rows equal the head the trunk
  /// logits come from, so draft and trunk logits stay consistent.
  bool DraftHead(const fn::Tensor& output, fn::Tensor* head,
                 std::string* error) override {
    if (output.format_state() == nullptr) {
      *head = {};
      return true;
    }
    const std::size_t q8_bytes = static_cast<std::size_t>(output.rows()) *
                                 ((output.cols() + 31) / 32) * 34;
    void* q8 = nullptr;
    if (hipMalloc(&q8, q8_bytes) != hipSuccess) {
      if (error != nullptr) {
        *error = "allocating the Q8_0 draft head failed";
      }
      return false;
    }
    if (!rocm::Q6KToQ8_0(output.data(), q8, output.rows(), output.cols(),
                         nullptr) ||
        hipDeviceSynchronize() != hipSuccess) {
      (void)hipFree(q8);
      if (error != nullptr) {
        *error = "Q6_K draft-head expansion failed";
      }
      return false;
    }
    draft_head_ = q8;  // The source outlives the device model and executor.
    *head = fn::Tensor(q8, GgmlType::kQ8_0, output.cols(), output.rows());
    return true;
  }

  [[nodiscard]] std::uint32_t NativeContextLength(
      const std::string& model_path) const override {
    // Same key Config::FromGguf reads; the runner checks the equality. The
    // reader must tolerate core-unsized tensors (UD 3.1's Q2_0 experts).
    auto reader = core::GgufReader::OpenFile(
        model_path, nullptr, {.allow_unsized_tensors = true});
    if (reader == nullptr) {
      return 0;
    }
    return reader->GetMetadataUint32("qwen4exp.context_length").value_or(0);
  }

  [[nodiscard]] std::string Identity() const override {
    // The GGUF's full-content hash (core caches the digest per file, so
    // later launches reuse it), salted with this extension's arithmetic
    // revision: a snapshot restores only into the kernels that wrote it.
    if (!reader_) {
      return {};
    }
    try {
      const std::string seed =
          core::GgufIdentityHex(*reader_) + ":" + kArithmeticRevision;
      return crypto::Sha256Hex(
          {reinterpret_cast<const std::uint8_t*>(seed.data()), seed.size()});
    } catch (const std::exception&) {
      return {};
    }
  }

  [[nodiscard]] std::string ModelName() const override {
    return std::string(reader_->GetMetadataString("general.name")
                           .value_or("Qwen3.8-Flash-Next"));
  }

private:
  [[nodiscard]] static bool PayloadFits(const core::GgufReader& reader,
                                        const void* data, std::size_t bytes) {
    const auto address = reinterpret_cast<std::uintptr_t>(data);
    for (const auto& region : reader.GetMappedRegions()) {
      const auto base = reinterpret_cast<std::uintptr_t>(region.data);
      if (address >= base && address < base + region.size) {
        return bytes <= region.size - (address - base);
      }
    }
    return false;
  }

  std::unique_ptr<core::GgufReader> reader_;
  std::unique_ptr<core::GgufReader> mtp_reader_;
  /// `format_state` records; a deque never moves existing elements, so the
  /// pointers bound into the descriptors stay valid.
  std::deque<IqFormat> formats_;
  /// Host-shard payloads (the expanded IQ4_XS token embedding).
  std::vector<std::unique_ptr<std::vector<float>>> host_payloads_;
  /// The Q8_0 draft head from DraftHead(), freed with the source.
  void* draft_head_ = nullptr;
};

}  // namespace

std::unique_ptr<gufo::ext::qwen::flash_next::WeightSource>
CreateIqWeightSource() {
  return std::make_unique<IqWeightSource>();
}

}  // namespace gufo::models::flash_next_iq
