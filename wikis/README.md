# FedLearn Platform — Master Wiki

> **Repository:** `FedLearn-Platform`  
> **Last Updated:** 2026-12-17

This is the top-level technical wiki for the **FedLearn Platform** — a privacy-preserving, distributed machine learning system enabling federated learning across heterogeneous hardware.

> **Pure custom FL engine (`flwr` removed repo-wide):** All gRPC contracts (`proto/`), server orchestration, strategies, and native dataset shards (`fl-runtime/recipes.py`) are 100% self-contained with zero Flower dependency, keeping `cryptography==46.0.7` and `protobuf==5.29.5` unblocked (`fl-runtime/tests/test_requirements_security_floors.py`).
>
> **Ledger Design System (`design/tokens.json`):** Web, desktop, mobile, and generated HTML reports use the **Ledger** palette — navy structural ink (`#1C314D`, hover `#14243A`) on quiet paper surfaces (`#F6F3EE` canvas, `#FFFFFF` cards, `#191A1C` ink, `#6B6760` muted) with **Hanken Grotesk** for sans/display and **JetBrains Mono** for code/metrics (`'calt' 1, 'tnum' 1`), light-first (with navy-dark `#0B1622` / `#4F8AC9` tokens wired). `design/build-tokens.mjs` generates per-platform token artifacts and is CI-verified. Regenerate the HTML wiki via `python3 wikis/html/build.py`.

---

## Platform Overview

FedLearn comprises **seven deployable units** — backend, frontend, framework, **FL runtime**, desktop, mobile client, and containerised client:

```
┌──────────────────────────────────────────────────────────────────────────┐
│                        FedLearn Platform                                 │
│                                                                          │
│  ┌──────────────┐    REST / WebSocket    ┌───────────────────────────┐   │
│  │   Frontend   │◄──────────────────────►│      Backend (API)        │   │
│  │  React SPA   │   nginx :443 (/api,ws) │  Spring Boot 3 / Postgres │   │
│  └──────────────┘                        └──────────┬────────────────┘   │
│                                                     │ shells out to      │
│  ┌──────────────┐    gRPC TLS (:50000+)             │ run_fl_server.sh   │
│  │   Desktop    │◄──────────────────────►┌──────────▼────────────────┐   │
│  │  Electron 42 │   PyInstaller / Docker │  fl-runtime (executables) │   │
│  └──────────────┘                        │  fl_server.py / client.py │   │
│                                          │  recipes.py / init_model  │   │
│                                          └──────────┬────────────────┘   │
│                                                     │ import fedlearn    │
│                                          ┌──────────▼────────────────┐   │
│                                          │  Framework (Python lib)   │   │
│                                          │  fedlearn + PyTorch gRPC  │   │
│                                          └───────────────────────────┘   │
└──────────────────────────────────────────────────────────────────────────┘
```

| Component | Primary Language | Responsibility |
|---|---|---|
| [**Backend**](#backend) | Java (Spring Boot 3) | REST API, JWT auth, project lifecycle, FL orchestration, WebSocket log streaming |
| [**Frontend**](#frontend) | TypeScript (React 19 + Vite) | Ledger web dashboard, real-time monitoring, project management, auth flows |
| [**Framework**](#framework) | Python (PyTorch + gRPC) | Core FL **library** (`import fedlearn`) — coordinator, aggregation strategies, DP/audit engine, SecAgg, FoT, tree module, in-process simulator, 5-track benchmark suite |
| [**FL runtime**](#fl-runtime) | Python (scripts) | The **executable layer** launched by the backend (`fl_server.py`, `client.py`, `init_model.py`, `infer.py`, `recipes.py`, `data.py`) owning the 9-recipe catalog and training arms |
| [**Desktop**](#desktop) | TypeScript (Electron 42) | Local training orchestrator, hardware detection, Docker/PyInstaller execution |
| [**Mobile**](#mobile) | React Native 0.80 + C++ (ExecuTorch) | On-device FL client executing DeComFL natively via TurboModule (Android active; iOS native core gated on ExecuTorch migration, MO-14) |
| [**Client (Docker)**](#client-docker) | Docker (multi-arch) | Containerised FL client bundling `framework/` + `fl-runtime/` for Jetson / CUDA / CPU |

> **Library vs executable split:** `framework/` is the pip-installable library; `fl-runtime/` is the executable layer that imports `fedlearn` and is spawned by the backend.

---

## How the Components Connect

### Training Round — End-to-End Flow

```
User (Browser / Desktop)
   │  1. Create / configure a training project (recipe, strategy, training arm)
   ▼
Backend (Spring Boot API)
   │  2. Persist config to PostgreSQL; spawn `fl-runtime/run_fl_server.sh`
   ▼
fl-runtime — `fl_server.py` (drives framework `FLCoordinator` over gRPC TLS)
   │  3. Broadcast global model parameters (federable arm subset; float32-only)
   ▼
fl-runtime — `client.py` (Python / gRPC)   ◄── invoked by Desktop or client-docker
   │  4. Train locally; upload safetensors update (or DeComFL seeds+scalars)
   ▼
fl-runtime — `fl_server.py` → framework `FLCoordinator` + `Strategy`
   │  5. Aggregate updates → new global model; stream stdout logs
   ▼
Backend (WebSocket bridge) → STOMP `/topic/logs/{projectId}` → Frontend / Desktop
   │  6. Persist final model artifact & round metrics to PostgreSQL
```

### Edge TLS, SPA Hosting & Authentication Flow

- **Edge routing (`deploy/nginx/fedlearn.conf`):** nginx terminates HTTPS on `:443` (TLS 1.2/1.3, HSTS `max-age=31536000`), serves the built `frontend/dist/` SPA at `/` (`/assets/` immutable 1y cache, `/index.html` no-store, `try_files` React Router fallback), and proxies `/api/` (with 2 GB body cap on `/api/internal/`), `/actuator/health`, and `/ws-logs` (WebSocket upgrade) to Spring Boot on `127.0.0.1:8081`.
- **TLS Verification (`deploy/scripts/verify_tls_checklist.sh`):** Automates the 4 checks documented in `deploy/TLS.md` — edge Let's Encrypt cert inspection, HTTPS + HSTS + `wss://` upgrade probes, `certbot.timer` / renewal dry-run verification, and FL gRPC `:50000-50010` TLS boundary handshake inspection (`--dry-run` locally or `--host <domain>` against a live host).
- **Auth tokens:**
  - **Frontend:** HttpOnly `jwtToken` cookie (`withCredentials: true`, no `localStorage`, no Bearer header). `app.auth.cookie.secure` defaults to `false` for local `dev`, flips to `true` automatically in `ec2-bootstrap.sh` once edge HTTPS certs exist, and defaults to `true` in `production` (`SameSite=Strict`).
  - **Desktop:** JWT stored in OS keychain via Electron `safeStorage`.
  - **Mobile:** `Authorization: Bearer` accepted only alongside `X-FedLearn-Client` (`SE-9`), audience-scoped (`SE-20`).

### FL Server Provisioning & In-Process Simulation

- **Deployed orchestration (`FlServerManager`):** Spawns local FL server processes on ports `50000-50010` via `FlServerProcessRunner` -> `fl-runtime/run_fl_server.sh`. Setting `ecs.cluster-name` is rejected at boot by `FlOrchestrationModeValidator`.
- **In-Process Simulation (`framework/src/fedlearn/simulation/`):** `SimulatedFederation` drives production `FLCoordinator` and `Strategy` instances directly without gRPC ports or subprocesses, supporting deterministic `(seed, client_id, round)` PRNG scoping, `dirichlet_partition` / `iid_partition` / `shard_partition` / `pathological_partition`, configurable `wire_in_the_loop` safetensors round-trips, and scaling verified up to 5,000 clients.

---

## Component Wikis

### Backend

> **Path:** [`wikis/backend/`](./backend/README.md)  
> **Stack:** Java 21, Spring Boot 3, Spring Security 6, PostgreSQL 16, STOMP WebSocket

| Document | Description |
|---|---|
| [Architecture & Core Concepts](./backend/01_architecture_overview.md) | Directory structure, domain models, technology stack |
| [Security & Authentication](./backend/02_security_and_auth.md) | Stateless JWT filter chain, WebSocket handshake security, internal API key mechanism |
| [Project Management Lifecycle](./backend/03_project_management.md) | `ProjectService`, `ProjectController`, round configuration, model initialization |
| [Federated Orchestration](./backend/04_federated_orchestration.md) | `FlServerManager`, port reservation, `FlServerProcessRunner`, boot guards |
| [WebSocket Log Streaming](./backend/05_websocket_logs_streaming.md) | Stdout capture -> STOMP topics -> real-time observability |
| [Identity, Multi-Tenancy & Audit](./backend/06_identity_multitenancy_and_audit.md) | `V4`–`V7` migrations: org/project memberships, `OrgScopeFilter`, `@Auditable` |
| [Content-Addressed Model Artifact Registry](./backend/07_artifact_registry.md) | `artifact_blobs` / `model_artifacts` / `artifact_lineage` (`V12`/`V18`) |

- Schema is owned by Flyway (`ddl-auto=validate` outside `test`); highest migration is `V23` (`projects.training_arm` CHECK `('FULL','FROZEN_HEAD','OVA_LP')`).

---

### Frontend

> **Path:** [`wikis/frontend/`](./frontend/README.md)  
> **Stack:** React 19, TypeScript, Vite, Tailwind CSS, Axios, `@stomp/stompjs`

| Document | Description |
|---|---|
| [Architecture & State Management](./frontend/Architecture.md) | Tech stack overview, project structure, global contexts |
| [Routing & Authentication](./frontend/Routing_and_Auth.md) | React Router config, protected routes, HttpOnly cookie auth |
| [API & Services](./frontend/API_and_Services.md) | Axios interceptors, WebSocket integration, log store |
| [UI & Components](./frontend/UI_and_Components.md) | Ledger design system, component primitives, patterns |

---

### Framework

> **Path:** [`wikis/framework/`](./framework/README.md)  
> **Stack:** Python (floor 3.10+, CI 3.12), PyTorch, gRPC / Protocol Buffers

The core library (`fedlearn`) ships aggregation strategies, DP accounting & canary auditing, dropout-resilient SecAgg, FoT text distillation, tree model validation, simulation drivers, and the 5-track benchmark suite.

**Aggregation strategies & strategy interfaces:**

| Strategy / Engine | Location | Role |
|---|---|---|
| `FedAvg`, `FedProx`, `FedOpt`, `FedLoRA`, `DPFedAvg` | `server/strategy.py` | Synchronous first-order & central-DP strategies |
| `DeComFL` | `server/decomfl_strategy.py` | Dimension-free zeroth-order optimization via shared seeds + scalars |
| `RobustAggregator`, `ComposedStrategy` | `server/robust_aggregation.py`, `composed_strategy.py` | Median, trimmed-mean, Krum, Bulyan, centered clipping |
| `FedBuff`, `SCAFFOLD`, `FedNova` | `server/*` (benchmark adapter contract) | Asynchronous buffered FL, client control variates, normalized-step averaging |
| `LightSecAgg`, `CodedLightSecAgg` | `security/lightsecagg*.py` | Shamir & coded one-shot dropout-resilient secure aggregation |
| `RDPAccountant`, `gdp_accountant`, `canary_audit` | `privacy/*` | Subsampled RDP, Gaussian DP, and Andrew ICLR'24 one-run empirical audit |
| `run_fot_round` | `fot/round.py` | Federation-over-Text reasoning trace distillation + `TraceValidator` / `TraceRedactor` |

**5-Track OSS Benchmark Suite (`framework/benchmarks/suite/`):**
- `runner.py` (`--smoke` / `--full` / `--tracks` / `--seed` / `--out`) runs:
  1. `track1_medical_flamby.py` — FLamby cross-silo medical (`Fed-ISIC2019`, `Fed-Heart-Disease`)
  2. `track2_noniid_byzantine.py` — Non-IID Dirichlet (`alpha=0.1/0.5`) + `ByzFL`/`BackFed` (`IPM`, `ALIE`, `Sign-Flip`, `Backdoor`)
  3. `track3_dp_audit.py` — One-run DP canary & f-DP audit, `1.67x` boundary witness, `PLD`/`RDP`/`GDP` tightness, gradient inversion defense
  4. `track4_secagg_wan_scaling.py` — `LightSecAgg` / `Coded LightSecAgg` / `Willow` scaling (`N=10..1000`, `0-30%` dropout) + `FedBuff` vs sync WAN straggler trace
  5. `track5_edge_specialty.py` — `DeComFL` vs `HiSo` vs `FedAvg` wire/convergence, `FLoRA`/`FedSVD`, `DP-XGBoost` vs `TimberStrike`, `SIFU`/`InRun-Shapley`, `FoT`
- `report_builder.py` renders the self-contained Ledger HTML dashboard to `docs/artifacts/fedlearn-parallel-master-plan.html`.

| Document | Description |
|---|---|
| [Architecture & Package Overview](./framework/01_architecture_overview.md) | Module map, package layout, component interaction |
| [gRPC Communication Layer](./framework/02_grpc_communication.md) | Proto definitions, serialization, streaming, TLS, retry logic |
| [Server Internals](./framework/03_server_internals.md) | `start_server`, `FLCoordinator`, round lifecycle, heartbeat management |
| [Client Internals](./framework/04_client_internals.md) | `Client` ABC, `GrpcClient`, polling loop, large model streaming |
| [Aggregation Strategies](./framework/05_strategies.md) | `Strategy` ABC, `FedAvg`, extensibility |
| [DeComFL — Dimension-Free FL](./framework/06_decomfl.md) | Zeroth-order gradient estimation, seed/gradient protocol |
| [Data Partitioning & Non-IID](./framework/07_data_partitioning.md) | Dirichlet distribution, heterogeneous splits |
| [Examples Walkthrough](./framework/08_examples.md) | End-to-end traces for MNIST, LLM, and ECG federation |
| [Developer Guide](./framework/09_developer_guide.md) | Custom strategies, custom clients, testing, contributing |

---

### fl-runtime

> **Path:** [`wikis/fl-runtime/`](./fl-runtime/README.md)  
> **Stack:** Python scripts + `run_*.sh` / `.bat` wrappers; imports `framework/`

`fl-runtime/` is the executable FL layer spawned by the backend (`fl_server.py`, `client.py`, `init_model.py`, `infer.py`, `recipes.py`, `data.py`).

| Document | Description |
|---|---|
| [FL Runtime Overview](./fl-runtime/README.md) | Architecture and backend resolution |
| [Entry Points](./fl-runtime/01_entry_points.md) | `fl_server.py`, `client.py`, `init_model.py`, `infer.py` and wrappers |
| [Recipe Catalog](./fl-runtime/02_recipe_catalog.md) | `recipes.py` catalog, training arms, `--describe` |
| [Training Arms](./fl-runtime/03_training_arms.md) | `FULL` / `FROZEN_HEAD` / `OVA_LP` objectives and provenance |
| [The Federated Set](./fl-runtime/04_the_federated_set.md) | Float32 wire exclusion, subset federation, save-time merge |

#### Training arms

`TRAINING_ARMS = ("FULL", "FROZEN_HEAD", "OVA_LP")`, `DEFAULT_ARM = "FULL"`:
- `FULL`: trains and federates every float32 parameter under `cross_entropy`.
- `FROZEN_HEAD`: freezes backbone modules per `trainable_spec`, federating only head/adapter parameters under `cross_entropy`.
- `OVA_LP`: trains the same head subset under `one_vs_all` independent binary classifiers (`arXiv:2511.05028`).

#### Model-recipe catalog

`RECIPE_METADATA` in `fl-runtime/recipes.py` holds **9** active catalog entries served via `recipes.py --describe` -> `GET /api/model-recipes`:

| Key | Display name | Input | Supported arms |
|---|---|---|---|
| `PNEUMONIA_CNN` | Pneumonia Chest X-ray | image | `FULL`, `FROZEN_HEAD` |
| `CNN` | Image classifier (CIFAR-10) | image | `FULL`, `FROZEN_HEAD` |
| `CIFAR_RESNET18` | Image classifier (CIFAR-10, pretrained ResNet-18) | image | `FULL`, `FROZEN_HEAD`, `OVA_LP` |
| `MLP` | ECG heartbeat (Normal/Abnormal) | vector | `FULL` |
| `TRANSFORMER` | Text classifier (OPT-125M) | text | `FULL` |
| `LLM_LORA` | Text LLM (LoRA fine-tune) | text | `FULL` |
| `TINYNET_GOLDEN` | On-device DeComFL demo (TinyNet) | vector | `FULL` |
| `NIH_PNEUMONIA_CNN` | NIH pneumonia finding (present / absent) | image | `FULL` |
| `XGBOOST` | XGBoost binary classifier (numeric features) | vector | `FULL` |

Non-catalog dispatchable recipes (`BLOOD_CNN`, `FROZEN_DEMO`) remain runnable internally without appearing in `--describe`. `init_model.py` and `infer.py` resolve recipes data-driven via `recipes.get_recipe(...)`; `client.py` dispatches through `recipes.get_recipe(...)` and applies `apply_declared_arm` uniformly after model construction.

---

### Desktop

> **Path:** [`wikis/desktop/`](./desktop/README.md)  
> **Stack:** Electron 42, React 18, TypeScript 5.7, Webpack, PyInstaller, dockerode

| Document | Description |
|---|---|
| [Overview & Architecture](./desktop/01-overview-and-architecture.md) | Three-process model (main / preload / renderer), execution paths |
| [Security Model](./desktop/02-security-model.md) | BrowserWindow hardening, CSP, contextBridge, JWT confinement |
| [Main Process Deep Dive](./desktop/03-main-process.md) | `main.ts`, `ipc.handlers.ts`, `docker.service.ts`, `auth.service.ts`, `hardware.probe.ts` |
| [Preload & IPC Bridge](./desktop/04-preload-ipc-bridge.md) | `window.fedLearnAPI` reference |
| [Renderer & React Components](./desktop/05-renderer-components.md) | `App.tsx`, `AuthModal`, `HardwareSelector`, `LogPanel` |
| [Build, Packaging & Distribution](./desktop/06-build-and-packaging.md) | Webpack configs, electron-builder, PyInstaller bundling |
| [Hardware Profiles & Training Execution](./desktop/07-hardware-profiles.md) | MPS, CUDA, CPU, Jetson profiles |
| [Developer Guide & Contributing](./desktop/08-developer-guide.md) | Setup, scripts, extending IPC/profiles |

---

### Mobile

> **Path:** [`wikis/mobile/`](./mobile/README.md)  
> **Stack:** React Native 0.80, TypeScript, native C++ (ExecuTorch on shared core + Android; iOS native core pending ExecuTorch migration, MO-14)

- Uses **Ledger** design tokens generated from `design/tokens.json` into `mobile_client/src/theme/tokens.generated.ts` and `global.css`.
- Authenticates via `Authorization: Bearer` + `X-FedLearn-Client` (`SE-9`, `SE-20`) and executes the DeComFL C++ path over ExecuTorch on Android.

---

### Client (Docker)

> **Path:** [`wikis/client-docker/`](./client-docker/README.md)  
> **Stack:** Docker (multi-arch); packages `framework/` + `fl-runtime/`

- Configured via `PROJECT_ID`, `SERVER_ADDRESS`, `PARTITION_ID`, executing canonical `fl-runtime/client.py`.
- On Jetson JetPack 6+ / L4T R36.5, use `docker run --runtime nvidia` as default (device-mount fallback for older JetPack 5 environments).

---

## Developer Quick Start

### Run the Full Stack Locally

```bash
# 1. Start PostgreSQL
cd backend/fl-platform-api && docker compose up -d

# 2. Start the Backend (:8081)
SPRING_PROFILES_ACTIVE=dev ./gradlew bootRun

# 3. Start the Frontend (:5173)
cd frontend && npm install && npm run dev

# 4. Run the 5-track benchmark smoke suite & generate HTML report
cd framework && PYTHONPATH=src python benchmarks/suite/runner.py --smoke
PYTHONPATH=src python benchmarks/suite/report_builder.py

# 5. Validate nginx & TLS checklist (dry-run locally; --host <domain> on live host)
./deploy/scripts/verify_tls_checklist.sh --dry-run

# 6. Inspect the 9-recipe catalog (torch-free)
cd fl-runtime && python recipes.py --describe
```

> **Pinned toolchain:** Node 24 (`24.4.0`), Python `3.12.9` (library floor `>=3.10`), Java `21` (`temurin-21.0.7+6`). `.editorconfig` specifies 2 spaces by default and 4 spaces for Python and Java.

### Per-Unit Test & Verification Commands

```bash
cd framework         && PYTHONPATH=src python -m pytest -q
cd fl-runtime        && python -m pytest -q
cd backend/fl-platform-api && SPRING_PROFILES_ACTIVE=test ./gradlew test jacocoTestCoverageVerification
cd frontend          && npm run lint && npx tsc --noEmit && npm run test:coverage && npm run build
cd fedlearn-desktop  && npm run lint && npm test
cd mobile_client     && npm run lint && npx tsc --noEmit && npm test
./scripts/check_proto_mirror.sh
```

---

## Directory Structure

```
FedLearn-Platform/
├── backend/fl-platform-api/     <- Spring Boot 3 / Java 21 REST + STOMP control plane
├── framework/                   <- `fedlearn` Python library + benchmarks/suite/
├── fl-runtime/                  <- Executable FL layer (fl_server.py, client.py, 9 recipes)
├── frontend/                    <- React 19 / Vite 6 / Ledger SPA (dist/ served by nginx)
├── fedlearn-desktop/            <- Electron + dockerode orchestrator
├── client-docker/               <- Containerised FL client (repo-root build context)
├── mobile_client/               <- React Native 0.80 + ExecuTorch client
├── deploy/                      <- nginx/fedlearn.conf, TLS.md, scripts/verify_tls_checklist.sh
├── proto/                       <- Canonical gRPC contracts (fedlearn.v2, fot.v1, tree.v1)
├── design/                      <- tokens.json (Ledger source of truth) + build-tokens.mjs
├── scripts/                     <- check_proto_mirror.sh, ec2-bootstrap.sh, deploy-to-aws.sh
└── wikis/                       <- Documentation root
```
