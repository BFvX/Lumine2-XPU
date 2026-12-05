# Contributing to Lumine 2

We welcome focused, well-tested pull requests. To keep the core inference engine and game client maintainable and fast, please follow these rules:

1. **Keep PRs Small and Focused:** Changes to core `server/` or `client/` directories should generally stay under **~500 lines** and address one clear concern. Large GUIs, desktop launchers, control panels, or alternative runtimes should live in independent community repositories (we are happy to link them in `README.md`).
2. **Disclose AI Assistance & Verify on Real Hardware:** If a PR uses significant AI-assisted generation, disclose it in the PR description. You must run end-to-end verification on the target OS/GPU hardware—including Windows regression checks for cross-platform `client/` changes and latency/VRAM measurements for `server/` changes. Do not submit untested blind cross-platform code.
3. **Zero Performance Regression (`server/`):** PRs touching `server/` must not regress default NVIDIA (SM90/SM120) hot-path latency, alter default CUDA Graph capture behavior, introduce post-warmup Triton JIT compilations (`STRICT_NO_POST_WARMUP_JIT=1`), or add unchunked/unbounded fallback paths. If you change `server/sash/config.py`, regenerate `server/docs/CONFIGURATION*.md` (`python -m sash.config`) and pass `test_config.py`.
4. **License:** All contributions must be original work submitted under this repository's [Apache License 2.0](LICENSE).
