<!-- openrabbit:review-template v1 -->
# Review rules for RESMP-DEV/metal-marlin

## What matters

- RESMP-DEV/metal-marlin is the source of truth for high-performance LLM inference on Apple Silicon using Metal, with a Trellis inference stack, Metal shaders, optional native extensions, and a large benchmark corpus.
- Check `benchmarks/`, the Trellis stack (`TrellisForCausalLM`, `TrellisMLAttention`, `TrellisGenerator`), `kernels/`, `shaders/`, and the serving code before implementing anything new.
- GLM-4.7-Flash uses the tokenizer from `metal_marlin.trellis_config.GLM4_TOKENIZER_ID`; `THUDM/glm-4-9b-chat` has the wrong vocabulary size, and Trellis config, tokenizer, and serving behavior stay aligned.
- Metal claims need the real device path rather than an MPS or CPU fallback.
- Public Python APIs carry type hints; new filenames are snake_case and test filenames match the affected feature.

## Blocking

- A change that adds a kernel, shader, or serving path that duplicates an existing implementation under `benchmarks/`, `trellis/`, `kernels/`, `shaders/`, or the serving code instead of extending it.
- A change that points GLM-4.7-Flash at `THUDM/glm-4-9b-chat` or any tokenizer other than `metal_marlin.trellis_config.GLM4_TOKENIZER_ID`.
- A change that adds a public Python API without type hints.
- A change that claims a performance win measured outside the existing benchmark drivers.
- A change to kernels, quantization, or serving flows that lands without a test under `tests/`.

## Accepted

- Do not flag the absent C++ extension: `AGENTS.md` builds it only when needed and `CONTRIBUTING.md` calls it optional.
- Do not flag ad hoc probes under `developer_tests/`: `AGENTS.md` lists that directory for diagnostics and performance probes.
- Do not flag a Linux run that only compiles, lints, and type-checks: `CLAUDE.md` says kernels, shaders, and the MMFP4/Trellis pipeline cannot execute there.

## Severity calibration

- **critical:** Credible data loss or corruption, credential exposure, remote code execution, or silently invalid model results that would be promoted.
- **high:** A reproducible correctness, validation, compatibility, or security defect with a reachable changed-code path.
- **medium:** A real gap that does not break the contract: a missing test or a missing co-change.
- **low:** Clarity and maintainability with no behavioral defect.

## Verification

- `uv run pytest tests/ -v -m smoke` passes on the change, with its exit code in the PR body.
- `uv run ruff check .` and `uv run pyright metal_marlin/` report no errors.
- A kernel or quantization change also runs the relevant script under `tests/validation/`.
