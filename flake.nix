{
  description = "Qwen3.8 Flash-Next IQ-quant community source extension for Gufo";
  # Pinned to the Gufo release this extension is built and tested against
  # (v0.38.1, extension API 0.3.58); update the pin after the checks in README.md.
  inputs.gufo.url = "github:gufo-org/gufo/512920a9d4ea7146b1ef498c976cca7a38a57836";
  outputs = { self, gufo }: {
    packages.x86_64-linux.default =
      gufo.packages.x86_64-linux.default.override {
        extensions = [ self ];
      };
  };
}
