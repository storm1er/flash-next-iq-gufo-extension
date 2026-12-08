{
  description = "Qwen3.8 Flash-Next IQ-quant community source extension for Gufo";
  # Pinned to the Gufo release this extension is built and tested against
  # (v0.40.0, extension API 0.3.x); update the pin after the checks in README.md.
  inputs.gufo.url = "github:gufo-org/gufo/37f2000f4a46aea9a63e481c1fa26c7b014d4f21";
  outputs = { self, gufo }: {
    packages.x86_64-linux.default =
      gufo.packages.x86_64-linux.default.override {
        extensions = [ self ];
      };
  };
}
