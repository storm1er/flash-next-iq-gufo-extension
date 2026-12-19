{
  description = "Qwen3.8 Flash-Next IQ-quant community source extension for Gufo";
  # Pinned to the Gufo release this extension is built and tested against
  # (v0.43.0, extension API 0.3.111); update the pin after the checks in README.md.
  inputs.gufo.url = "github:gufo-org/gufo/b4ffa663343bc76d565d554a91a4985e8fe005e7";
  outputs = { self, gufo }: {
    packages.x86_64-linux.default =
      gufo.packages.x86_64-linux.default.override {
        extensions = [ self ];
      };
  };
}
