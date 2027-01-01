compile_error!(
    "this build compiles the card runtime, which lives in the senlib-rs checkout beside this \
     tree: build with `cargo card`, or add `--config patches/senlib.toml` (docs/BUILD.md, \
     \"Building spyre for a card\")"
);
