# Releasing Deepwave

Releasing Deepwave is automated by `.github/workflows/publish.yml` via PyPI
Trusted Publishers (OIDC) and automatic GitHub Release creation (which triggers
Zenodo DOI minting).

## One-time account setup

1. On PyPI, configure Trusted Publisher for owner `ar4`, repository `deepwave`,
   workflow `publish.yml`, environment `pypi`.
2. In GitHub Settings → Environments, create environment `pypi` requiring
   maintainer approval (allowing self-approval if there is a sole maintainer).

## Cutting a release

1. Update the version and release notes on `master`:
   - `src/deepwave/_version.py` (`__version__ = "X.Y.Z"`)
   - `CITATION.cff` (`version: X.Y.Z`)
   - `CHANGELOG.md` (add a `## [X.Y.Z]` section)
   - `README.md` (BibTeX version)
2. Ensure `CI` (`ci.yml`) is green on `master` (lint, mypy, dialect, ASCII-locale
   tests, Sphinx `-W`, and CPU smoke examples).
3. Tag and push:

   ```bash
   git tag -a vX.Y.Z -m "Deepwave X.Y.Z"
   git push origin vX.Y.Z
   ```

4. `.github/workflows/publish.yml` automatically:
   - Verifies that the tag matches `src/deepwave/_version.py` and `CITATION.cff`
     and that NVCC fatbin compression is not enabled.
   - Builds the sdist and wheels for Linux (`manylinux_2_28` with runtime
     AVX2/AVX-512 dispatch + uncompressed CUDA 12.4 fatbin), Windows (x86-64 +
     CUDA 12.4), and macOS (Apple Silicon) via `pypa/cibuildwheel`.
   - Enforces the `< 25 MiB` wheel-size gate, runs `twine check`, and tests each
     built wheel (`platform_wheel_smoke.py` + ABI/parity/ops/viscoelastic suites).
   - Pauses at the `pypi` environment for one-click maintainer approval, then
     publishes to PyPI via OIDC Trusted Publisher.
   - Automatically creates the GitHub Release attaching the sdist, wheels, and
     `SHA256SUMS.txt` (which triggers Zenodo archival automatically).

5. Download the rendered `docs-html` artifact from `CI` and deploy it to
   `https://ausargeo.com/deepwave`.
