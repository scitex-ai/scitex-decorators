# Changelog

All notable changes to `scitex-decorators` are documented here.

The format follows [Keep a Changelog](https://keepachangelog.com/en/1.1.0/);
versions follow [Semantic Versioning](https://semver.org/).

## [0.2.0] - 2026-12-31

- Install optional PyTorch, pandas, xarray, and disk-cache support with
  `scitex-decorators[all]`. The separate extras have been retired.
- Use NumPy conversion and batching without PyTorch. Batched results join
  across short final batches, and PyTorch conversion checks GPU compatibility.
- Async disk caches separate results by function and recompute results after
  source changes. Existing async cache entries are rebuilt on demand.
  Functions created from the same closure source and name can still share a
  cache; pass captured values as arguments to distinguish those calls.
- `timeout` propagates child exceptions, handles large results, and reports
  when a child exits without returning a result.
- The proposed move of `deprecated` to `scitex-compat` is deferred because it
  would require PyMuPDF at runtime.

## [0.1.12] — 2026-05-25

- fix(tests): guard auto-order integration tests against umbrella import
- fix(ci): repair tests + quality + docs workflows
- ci(codecov): disable PR comments to reduce email noise
- ci(docs): make sphinx_html commit-back step non-fatal
- fix(workflows): resync release pipeline and standardize to scitex-dev canonical set
- Build and release pipeline overhaul

## [0.1.9]

- Initial CHANGELOG entry — see git log for prior history.
