"""Federation over Text (FoT) — a text/semantic federated-learning mode.

An ADDITIVE, local-LLM-only, non-PHI research mode that is orthogonal to the gradient
(DeComFL/FedAvg) path: the modules in this package import no torch and no gradient strategy, so
FoT logic cannot perturb gradient correctness or its structural privacy guarantee.

Clients run an LLM agent that solves their own tasks and emits abstracted reasoning traces; a
server distills traces into an interpretable insight library (plain JSON/markdown — no vector
store) broadcast back for in-context use. Reference: "Federation over Text" (arXiv 2604.16778).

All model calls go through the AgentBackend seam; DeterministicStubBackend makes the whole
module exercisable offline, while LocalHttpBackend targets local OpenAI-compatible runtimes
(Ollama, vLLM, or local HTTP servers).
"""
from fedlearn.fot.agent import ReasoningAgent, Task
from fedlearn.fot.backend import (
    BACKEND_DEFAULTS,
    AgentBackend,
    BackendError,
    ChatMessage,
    DeterministicStubBackend,
    LocalHttpBackend,
    get_backend,
)
from fedlearn.fot.distiller import (
    DistillationClusteringError,
    DistillationError,
    DistillationParseError,
    TraceDistiller,
    extract_insight_tags,
)
from fedlearn.fot.fot_client import (
    FotClientError,
    FotGrpcClient,
    LibraryFetchResult,
    SubmitTraceResult,
    build_fot_channel,
)
from fedlearn.fot.fot_server import (
    FOT_PROTECTED_METHODS,
    build_server,
    fot_interceptor_from_env,
    run_rounds,
    start_fot_server,
)
from fedlearn.fot.fot_servicer import FotServicer
from fedlearn.fot.model import Insight, InsightLibrary, ReasoningTrace, strip_json_fences
from fedlearn.fot.provenance import InsightLedger
from fedlearn.fot.redaction import LeakageScanner, TraceRedactor
from fedlearn.fot.round import run_fot_round
from fedlearn.fot.text_dp import (
    TextDPBudgetExhaustedError,
    TextDPConfig,
    TextDPMechanism,
    TextDPRoundRecord,
    dp_select_insights,
    exponential_mechanism_select,
)
from fedlearn.fot.trace_guard import TraceValidator

__all__ = [
    "BACKEND_DEFAULTS",
    "AgentBackend",
    "BackendError",
    "ChatMessage",
    "DeterministicStubBackend",
    "LocalHttpBackend",
    "get_backend",
    "DistillationClusteringError",
    "DistillationError",
    "DistillationParseError",
    "TraceDistiller",
    "extract_insight_tags",
    "FotClientError",
    "FotGrpcClient",
    "LibraryFetchResult",
    "SubmitTraceResult",
    "build_fot_channel",
    "FOT_PROTECTED_METHODS",
    "FotServicer",
    "build_server",
    "fot_interceptor_from_env",
    "run_rounds",
    "start_fot_server",
    "Insight",
    "InsightLibrary",
    "ReasoningTrace",
    "strip_json_fences",
    "ReasoningAgent",
    "Task",
    "InsightLedger",
    "LeakageScanner",
    "TraceRedactor",
    "TraceValidator",
    "TextDPBudgetExhaustedError",
    "TextDPConfig",
    "TextDPMechanism",
    "TextDPRoundRecord",
    "dp_select_insights",
    "exponential_mechanism_select",
    "run_fot_round",
]
