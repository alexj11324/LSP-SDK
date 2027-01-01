# LSP SDK

Open-source runtime and developer SDK for Latent Space Programming (LSP).

> Build new AI capabilities without training new models.

**Status:** MVP planning; implementation and real GPU validation are pending.

## MVP scope

- Open, versioned model adapter and capability contracts.
- Local Python runtime, checked latent intervention primitives, CLI and capability export/import.
- Image and video adapters with real GPU tests, reproducible benchmarks and model-weight verification.
- Python client for invoking validated hosted capabilities; the local runtime does not require a cloud account.

The SDK is the source of truth for the shared runtime and capability schemas. The Agent and the end-user Studio are developed in [LSP-Studio](https://github.com/alexj11324/LSP-Studio), and consume the versioned SDK rather than reimplementing it.

## Development plan

- [Full product and technical MVP plan (v0.1)](docs/MVP_PLAN.md)
- [Canonical platform plan in LSP-Studio](https://github.com/alexj11324/LSP-Studio/blob/main/docs/MVP_PLAN.md)

Both repositories share the same MVP plan and cross-repository release gates. Start with real model and intervention validation before expanding the product UI.

## License

Apache-2.0; see [LICENSE](LICENSE). Third-party models, weights, datasets and dependencies retain their own licenses.
