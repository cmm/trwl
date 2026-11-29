# What

trwl, a coding agent session history search tool.

# General

- The product is an executable, not an externally-consumed
  library. The only externally-consumed interface is the CLI, so any
  backward-compatibility considerations are relevant for the CLI
  contract alone. Do not create shims, bridges, wrapper options, or
  legacy forwarding layers for anything else.
- Keep the code base well-typed (one common anti-pattern is using raw
  string values in place of enums).

# Development checks

- Use Cargo for local Rust verification, including final verification before
  integration: `cargo check`, `cargo test`, and
  `cargo clippy --all-targets -- -D warnings`, as appropriate to the change.
  Reuse the local target directory. Use `direnv exec . <command>` when a local
  `.envrc` supplies the devshell but the command does not inherit it.
- Run CLI regression checks directly against a Cargo-built binary; see
  `tests/README.md` for the harness and runtime requirements.
- Do not run Nix package or regression builds as routine development or final
  verification. Reserve them for checking Nix packaging behavior or an explicit
  user request. CI runs the Nix regression build. Local Nix builds do not reuse
  Cargo's local target directory; changed sources cause a fresh package build,
  including its dependencies.

# Tests

- Do not add tests reflexively, every test must have a clearly-defined
  purpose.
- Only add tests for behavior that can conceivably regress (i.e. get
  accidentally broken by changes made in places other than its textual
  source(s) of truth).
- Prefer e2e behavioral checks to unit tests -- unit tests are mostly
  worthless in a well-typed Rust code base.
- Check behavioral contracts, not code.
