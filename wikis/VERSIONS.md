# FedLearn-Platform — Component Versions

**This file is the single source of truth for the release version of each
deployable unit.** Nothing else in the repo is — a version quoted in a README,
a wiki page or a design doc is a copy, and this table wins when they disagree.
Update the relevant row whenever a component ships a tagged release. Versions
follow [Semantic Versioning](https://semver.org).

## Current versions

Verified against the package files on 2026-12-17.

| Component | Version | Package file |
|-----------|---------|--------------|
| **backend** (Spring Boot API) | `1.4.1-beta` | `backend/fl-platform-api/build.gradle` (`version = '1.4.1-beta'`) |
| **framework** (Python FL library) | `0.1.0` | `framework/setup.py` (`version='0.1.0'`) |
| **frontend** (React web app) | `1.4.1-beta` | `frontend/package.json` |
| **desktop** (Electron app) | `3.2.0-beta` | `fedlearn-desktop/package.json` |
| **mobile** (React Native app) | `2.1.0` | `mobile_client/package.json` |
| **client-docker** (container) | — | `client-docker/Dockerfile` (tag mirrors the framework version it bundles) |

`fl-runtime/` is the seventh deployable unit and carries **no version string of
its own**: it ships inside the same artifacts as the framework (`client-docker`
and the desktop PyInstaller bundle both package `framework/` **and** `fl-runtime/`).

## Versioning policy

- **backend / frontend**: versioned **together, as a pair**; they share the same
  REST API contract and are always deployed together.
- **framework**: versioned **independently**; bumped when the gRPC contract,
  aggregation strategies, or public Python API changes.
- **desktop / mobile**: versioned **independently** of everything else and of
  each other, aligned with platform store cadences.
- **client-docker**: **not independently versioned**; the Docker tag mirrors the
  framework version it bundles.

## How to bump a version

1. Update the version string in the package file listed above.
2. Update the table in this file so package metadata and this registry never diverge.
3. Tag the commit with the per-unit release prefix: `git tag <component>-v<version>`
   (e.g. `desktop-v3.2.0-beta`, `mobile-v2.1.0`). The prefix scopes the CI
   release workflow (`release-desktop.yml` / `release-mobile.yml`).

Not every shipped change is a release. Substantial platform cycles that landed
with **no** version bump are recorded below as capability history.

## Release history

### 2026-12-17 — 5-Track Benchmark Suite, Async/Non-IID Adapters & SPA/TLS Ops — no version bump

| Component | Version | Notes |
|-----------|---------|-------|
| **framework** | `0.1.0` (unchanged) | Added the 5-track reproducible benchmark suite (`framework/benchmarks/suite/runner.py`, `track1_medical_flamby.py`..`track5_edge_specialty.py`, `report_builder.py` -> `docs/artifacts/fedlearn-parallel-master-plan.html`) with `--smoke`/`--full` modes, structured `meta` provenance, and defensive adapter hooks for `FedBuff`/`SCAFFOLD`/`FedNova`, `DPARC`/`BandMF`/`PLDAccountant`/`AdaptivePrivacyFilter`, `WillowSecAgg`/`HiSoStrategy`/`VerifiableDeComFL`, `FLoRAStrategy`/`FedSVDStrategy`, and `tree`/`SIFU`/`InRunShapley` |
| **fl-runtime** | — (unchanged) | `RECIPE_METADATA` active catalog stands at **9** recipes (`PNEUMONIA_CNN`, `CNN`, `CIFAR_RESNET18`, `MLP`, `TRANSFORMER`, `LLM_LORA`, `TINYNET_GOLDEN`, `NIH_PNEUMONIA_CNN`, `XGBOOST`) |
| **deploy / ops** | — (unchanged) | Updated `deploy/nginx/fedlearn.conf` to serve built `frontend/dist/` SPA directly (immutable `/assets/` caching, no-cache `/index.html`, `/api/` & `/ws-logs` proxy to `127.0.0.1:8081`); added executable `deploy/scripts/verify_tls_checklist.sh` covering all 4 edge/gRPC checks in `deploy/TLS.md` |
| **design / UI** | unchanged | **Ledger** (`design/tokens.json` -> `design/build-tokens.mjs`) remains the single active design system across web, desktop, mobile, and generated HTML reports |

### 2026-08-12 → 2026-08-13 — no version bump

| Component | Version | Notes |
|-----------|---------|-------|
| — | unchanged | `flwr` / `flwr-datasets` dropped repo-wide (`65048b6`), clearing the SE-22 `cryptography<45.0.0` cap and `protobuf<5.0.0`; the CIFAR-10 IID shard lives natively in `fl-runtime/recipes.py` and was verified byte-identical per partition before the swap |
| — | unchanged | In-process simulator (`d4e91f3`): `framework/src/fedlearn/simulation/` drives the production `FLCoordinator` and strategies by direct call — no gRPC, no port pool — measured to 5,000 clients |
| — | unchanged | Training arms become a first-class, persisted project property: `FULL` / `FROZEN_HEAD` (`V22`) and then `OVA_LP` (`V23`, `886749d`). `CIFAR_RESNET18` joins the recipe catalog as the first pretrained-backbone recipe |

### 2026-07-17 — Ledger design system — no version bump

| Component | Version | Notes |
|-----------|---------|-------|
| frontend | `1.4.1-beta` (unchanged) | `2c50672` replaced prior Ember tokens with **Ledger** in `design/tokens.json` and regenerated every per-platform output; `fdd8a79` restyled the representative frontend views onto Ledger |
| desktop | `3.2.0-beta` (unchanged) | Renderer `tokens.css` regenerated from `design/tokens.json` |
| mobile | `2.1.0` (unchanged) | `src/theme/tokens.generated.ts` + `global.css` regenerated in place from `design/tokens.json` |

Ledger (*navy structural ink on quiet paper surfaces*, light-first: canvas
`#F6F3EE`, surface `#FFFFFF`, ink `#191A1C`, muted `#6B6760`, accent `#1C314D`,
hover `#14243A`; navy-dark `#0B1622` / `#4F8AC9`; Hanken Grotesk + JetBrains
Mono with `'calt' 1, 'tnum' 1`) superseded Ember (2026-06-10) and Instrument
(2026-06-09). `design/tokens.json` is the single source of truth enforced in CI
by `design/build-tokens.mjs`.

### 2026-06-16

| Component | Version | Notes |
|-----------|---------|-------|
| desktop | `3.2.0-beta` | Model Playground — interactive "Use a model" inference (image + vector), reached over validated IPC with the JWT kept in the keychain |

Backend and web also gained the inference feature (`/api/inference` and `/playground`) and stay `1.4.1-beta`.

### 2026-06-10

| Component | Version | Notes |
|-----------|---------|-------|
| desktop | `3.1.0-beta` | Legacy Ember design-system rollout (later superseded by Ledger) |
| mobile | `2.1.0` | Legacy Ember theme + brand fonts (later regenerated onto Ledger); buildable iOS/Android app projects with native FL-core wiring |

Repository root was reorganized (`diagrams`/`VERSIONS` into `wikis/`, `renovate.json` into `.github/`).

### 2026-06-09

| Component | Version | Notes |
|-----------|---------|-------|
| backend | `1.4.1-beta` | FoT server scripts; project lifecycle fixes |
| framework | `0.1.0` | FoT module (gRPC contract, agent, distiller); DeComFL correctness fixes |
| frontend | `1.4.1-beta` | Legacy Instrument design system (superseded); UI primitives |
| desktop | `3.0.4-beta` | Instrument tokens (superseded); emoji -> lucide icon migration |
| mobile | `2.0.0` | Instrument design system (superseded); `useThemeTokens` hook |
