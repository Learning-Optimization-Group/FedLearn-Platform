import api from '../api/axiosConfig';
import { AxiosError, AxiosResponse, isAxiosError } from 'axios';

// ─── Error helpers ───────────────────────────────────────────────────────
//
// The backend's GlobalExceptionHandler returns {message} (and sometimes
// {error}); 403 means "not allowed" and 409 means "conflict" (e.g. demoting
// the last admin, or an owner request that already exists). These helpers let
// callers render those failures inline instead of guessing at the shape.

/** The HTTP status of an axios error, or undefined for non-HTTP failures. */
export function errorStatus(err: unknown): number | undefined {
    return isAxiosError(err) ? err.response?.status : undefined;
}

/** Pull a human-readable message out of a backend error response. */
export function errorMessage(err: unknown, fallback = 'Something went wrong. Please try again.'): string {
    if (isAxiosError(err)) {
        const data = (err as AxiosError<{ message?: string; error?: string }>).response?.data;
        if (data?.message) return data.message;
        if (data?.error) return data.error;
    }
    return fallback;
}

/** A 204 / empty-body response carries no resource. */
export function isEmptyBody(data: unknown): boolean {
    return data === '' || data == null;
}

// Type definitions
export interface LoginCredentials {
    username: string;
    password: string;
}

export interface RegisterData {
    username: string;
    email: string;
    password: string;
}

export interface ProjectData {
    name: string;
    modelType: string;
    modelName: string;
    optimizer: string;
    pretrainEpochs: number;
    /** "SEQ_CLASSIFICATION" (default) | "CAUSAL_LM". Only meaningful for LLM_LORA. */
    taskType?: string;
    trainingArm?: string;
    regulated?: boolean;
    dpEnabled?: boolean;
    dpTargetEpsilon?: number;
    dpDelta?: number;
    dpClipNorm?: number;
    initFromPretrained?: boolean;
    baseRef?: string;
    baseRefSha256?: string;
    derivationSpec?: string;
}

export interface StartServerData {
    /** Server optimizer settings, only for FedOpt; omitted values retain historical defaults. */
    fedOpt?: {variant?: 'adam' | 'yogi'; serverLearningRate?: number; beta1?: number; beta2?: number; tau?: number};
    strategy?: string;
    numRounds?: number;
    minClients?: number;
    /** Robust strategy only: the backend RobustMethod name (MEDIAN, TRIMMED_MEAN, KRUM, MULTI_KRUM, BULYAN, CENTERED_CLIP). */
    robustMethod?: string;
    /** Robust only: estimated share of malicious clients, in [0, 0.5). Sizes f for Krum, Multi-Krum and Bulyan. */
    byzantineFraction?: number;
    /** Robust TRIMMED_MEAN only: share trimmed from each end, in [0, 0.5). */
    trimRatio?: number;
    /** Robust CENTERED_CLIP only: clipping radius, > 0. */
    centeredClipTau?: number;
    /** DeComFL only: devices mask their updates so the server sees only the sum. Needs client auth on the server. */
    secureAggregation?: boolean;
    /** Secure aggregation only: shares needed to rebuild the sum, from 2 to clientsPerRound. Server default 2. */
    secureAggThreshold?: number;
    /** Devices a round waits for; it can still finish with minClients. Defaults to minClients on the server. */
    clientsPerRound?: number;
    /** Where participants' training data comes from; the server default is the recipe's fixture data. */
    dataSource?: 'FIXTURE' | 'LOCAL_SNAPSHOT';
    /** Privacy accountant for DP runs ('rdp' | 'gdp'). */
    dpAccountant?: 'rdp' | 'gdp';
    /** Adjacency relation for DP runs ('replace_one' | 'add_remove'). */
    dpAdjacency?: 'replace_one' | 'add_remove';
    /** Raw DP Gaussian noise multiplier z (mutually exclusive with target epsilon). */
    dpNoiseMultiplier?: number;
    /** Subsampling rate q in (0, 1] when sampled opt-in is enabled. */
    dpSamplingRate?: number;
    /** Explicit staging opt-in allowing clientsPerRound != minClients under DP. */
    dpAllowSampledOptIn?: boolean;
    /** Enforce strict DP release ledger on Robust + DP runs. */
    strictDpLedger?: boolean;
    /** FedProx proximal regularization term mu >= 0. */
    proximalMu?: number;
    /** ADFedAdam server learning rate in (0, 10]. */
    serverLearningRate?: number;
}

export interface Project {
    id: string;
    name: string;
    modelType: string;
    modelName: string;
    optimizer: string;
    /** Which parameters this project federates. Always present from the backend (defaults FULL). */
    trainingArm?: 'FULL' | 'FROZEN_HEAD';
    regulated?: boolean;
    dpEnabled?: boolean;
    dpTargetEpsilon?: number;
    dpDelta?: number;
    dpClipNorm?: number;
    initFromPretrained?: boolean;
    baseRefSha256?: string;
    derivationSpec?: string;
    // INITIALIZING: the one-time model-init worker is still preparing the weights (BA-1); CREATED: no
    // active run yet. Both were previously absent here though the backend always sent CREATED.
    status: 'INITIALIZING' | 'CREATED' | 'RUNNING' | 'STOPPED' | 'COMPLETED' | 'FAILED';
    serverPort?: number;
    activeRunId?: string | null;
}

export interface ProjectResult {
    id: string;
    serverRound: number;
    loss: number;
    accuracy: number;
    gpuUtilization?: number;
    timeDataLoadingS?: number;
    timeForwardBackwardS?: number;
    timeOptimizerStepS?: number;
    timeWireEncodeS?: number;
    timeAggregationS?: number;
    timeWireDecodeS?: number;
    timeEvalS?: number;
}

// ─── Authentication ──────────────────────────────────────────────────────
//
// Auth contract is cookie-only: the backend sets an HttpOnly `jwtToken`
// cookie on /auth/login and clears it on /auth/logout. JS never sees the
// token. To answer "am I logged in?" the SPA calls /auth/me.

export type Role = 'USER' | 'PROJECT_OWNER' | 'PLATFORM_ADMIN';

export interface AuthIdentity {
    username: string;
    email: string;
    role: Role;
}

export const loginUser = (credentials: LoginCredentials): Promise<AxiosResponse<AuthIdentity>> => {
    return api.post<AuthIdentity>('/auth/login', credentials);
};

export const registerUser = (userData: RegisterData): Promise<AxiosResponse> => {
    return api.post('/auth/register', userData);
};

/**
 * Returns the current user's identity if the session cookie is still valid;
 * otherwise the request fails with 401 (which the axios interceptor ignores
 * for this specific URL — see api/axiosConfig.ts).
 */
export const fetchCurrentUser = (): Promise<AxiosResponse<AuthIdentity>> => {
    return api.get<AuthIdentity>('/auth/me');
};

/**
 * Clears the auth cookie server-side. The frontend should also clear its
 * in-memory user state immediately; don't wait on this call's success.
 */
export const logoutUser = (): Promise<AxiosResponse<void>> => {
    return api.post<void>('/auth/logout');
};

// ─── Model recipe catalog ───────────────────────────────────────────────
//
// The backend owns the catalog of trainable model types (architectures,
// their base models and optimizers). The project modals fetch this at open
// time so the picker stays in sync with what the framework actually supports.

/** One arm's measured column of the trade-off. Values originate in the research record. */
export interface ArmFacts {
    /** Present on recipes measured by AUC (binary tasks); mutually exclusive with accuracyPct. */
    accuracyAuc?: number;
    /** Present on recipes measured by top-1 accuracy (multi-class tasks). */
    accuracyPct?: number;
    commTotalMb400r?: number;
    ondeviceMsPerStep?: number;
    /**
     * `null` means NOT MEASURED for this recipe — distinct from `false`, which is a measured
     * "infeasible". The UI must render null as absence rather than as a claim either way.
     */
    ondeviceFeasible?: boolean | null;
    summary?: string;
}

/**
 * The measured frozen-vs-full trade-off, attached by the catalog to recipes that offer a CHOICE
 * of arms. Generated from the campaign's verdict record, so
 * these numbers are a rendering of the measurement and never a hand-written claim.
 *
 * `caveats` is not decoration: the communication ratio is round-budget dependent and the accuracy
 * and on-device figures come from different hardware. Rendering a number without them states
 * something the record does not support.
 */
export interface ArmTradeoff {
    headline: string;
    commRatio?: number;
    ondeviceRatio?: number;
    measuredOn?: Record<string, string>;
    arms?: Record<string, ArmFacts>;
    caveats?: string[];
}

export interface ModelRecipe {
    key: string;
    displayName: string;
    inputKind: string;
    classes: string[];
    baseModels: string[];
    optimizers: string[];
    /** Training arms this recipe supports; absent for recipes that declare none. */
    supportedArms?: string[];
    /** Present only when the recipe offers more than one arm. */
    armTradeoff?: ArmTradeoff;
    /** Where a run's participants may take their training data from; absent means the fixture data only. */
    supportedDataSources?: string[];
}

/** Lists the model recipes the platform can train. */
export const fetchModelRecipes = (): Promise<AxiosResponse<ModelRecipe[]>> => {
    return api.get<ModelRecipe[]>('/model-recipes');
};

export interface StrategyCapability {
    key: string;
    label: string;
    description: string;
    supportsDP: boolean;
    robustMethods: string[];
    robustMethodsAllowedForDp: string[];
    dpAccountants: string[];
    dpAdjacencies: string[];
    supportsSecAgg: boolean;
    supportsClientsPerRound: boolean;
    asynchronous: boolean;
    userSelectable: boolean;
    requiredModelTypes: string[];
    hyperparameters: string[];
}

/** Lists supported aggregation strategies and their runtime capability constraints. */
export const fetchStrategies = (): Promise<AxiosResponse<StrategyCapability[]>> => {
    return api.get<StrategyCapability[]>('/strategies');
};

// Project Management Endpoints
export const fetchProjects = async (): Promise<AxiosResponse<Project[]>> => {
    return api.get<Project[]>('/projects');
};

export const createProject = (projectData: ProjectData): Promise<AxiosResponse<Project>> => {
    return api.post<Project>('/projects', projectData);
};

/**
 * Fetches a single project by id. Used to poll a just-created project while its model init runs
 * asynchronously (BA-1): the create response comes back INITIALIZING, and the UI polls this until the
 * project resolves to CREATED (ready) or FAILED.
 */
export const fetchProject = (projectId: string): Promise<AxiosResponse<Project>> => {
    return api.get<Project>(`/projects/${projectId}`);
};

export const startProjectServer = (projectId: string, startData: StartServerData): Promise<AxiosResponse<Project>> => {
    const body: StartServerData = {};
    if (startData?.fedOpt) {
        body.fedOpt = startData.fedOpt;
    }
    if (startData?.strategy) {
        body.strategy = startData.strategy;
    }
    if (startData?.numRounds !== undefined) {
        body.numRounds = startData.numRounds;
    }
    if (startData?.minClients !== undefined) {
        body.minClients = startData.minClients;
    }
    if (startData?.clientsPerRound !== undefined) {
        body.clientsPerRound = startData.clientsPerRound;
    }
    // Robust-aggregation fields. Checked with `!== undefined`, not truthiness: 0 is a real value here
    // (a trim ratio of 0 is the plain mean), and dropping it would let the server substitute its default.
    if (startData?.robustMethod) {
        body.robustMethod = startData.robustMethod;
    }
    if (startData?.byzantineFraction !== undefined) {
        body.byzantineFraction = startData.byzantineFraction;
    }
    if (startData?.trimRatio !== undefined) {
        body.trimRatio = startData.trimRatio;
    }
    if (startData?.centeredClipTau !== undefined) {
        body.centeredClipTau = startData.centeredClipTau;
    }
    // Secure aggregation is sent only when on: the backend refuses a threshold without it.
    if (startData?.secureAggregation) {
        body.secureAggregation = true;
        if (startData.secureAggThreshold !== undefined) {
            body.secureAggThreshold = startData.secureAggThreshold;
        }
    }
    if (startData?.dataSource) {
        body.dataSource = startData.dataSource;
    }
    if (startData?.dpAccountant) {
        body.dpAccountant = startData.dpAccountant;
    }
    if (startData?.dpAdjacency) {
        body.dpAdjacency = startData.dpAdjacency;
    }
    if (startData?.dpNoiseMultiplier !== undefined) {
        body.dpNoiseMultiplier = startData.dpNoiseMultiplier;
    }
    if (startData?.dpSamplingRate !== undefined) {
        body.dpSamplingRate = startData.dpSamplingRate;
    }
    if (startData?.dpAllowSampledOptIn !== undefined) {
        body.dpAllowSampledOptIn = startData.dpAllowSampledOptIn;
    }
    if (startData?.strictDpLedger !== undefined) {
        body.strictDpLedger = startData.strictDpLedger;
    }
    if (startData?.proximalMu !== undefined) {
        body.proximalMu = startData.proximalMu;
    }
    if (startData?.serverLearningRate !== undefined) {
        body.serverLearningRate = startData.serverLearningRate;
    }
    return api.post<Project>(`/projects/${projectId}/start`, body);
};

export const stopProjectServer = (projectId: string): Promise<AxiosResponse<Project>> => {
    return api.post<Project>(`/projects/${projectId}/stop`, {});
};

export interface RunStatusDto {
    runId: string;
    status: string;
    grpcEndpoint?: string | null;
    caFingerprint?: string | null;
}

export const resumeProjectServer = (projectId: string): Promise<AxiosResponse<RunStatusDto>> => {
    return api.post<RunStatusDto>(`/projects/${projectId}/resume`, {});
};

export const resumeRun = (runId: string): Promise<AxiosResponse<RunStatusDto>> => {
    return api.post<RunStatusDto>(`/runs/${runId}/resume`, {});
};

export const updateProject = (projectId: string, updateData: Partial<Project>): Promise<AxiosResponse<Project>> => {
    return api.patch<Project>(`/projects/${projectId}`, updateData);
};

export const fetchProjectResults = (projectId: string): Promise<AxiosResponse<ProjectResult[]>> => {
    return api.get<ProjectResult[]>(`/projects/${projectId}/results`);
};

/** A historical log line from GET /projects/{id}/logs. Shape matches the log store's input. */
export interface LogEntryDto {
    level?: string;
    message: string;
    timestamp?: string;
    stackTrace?: string;
}

export const fetchProjectLogs = (projectId: string): Promise<AxiosResponse<LogEntryDto[]>> => {
    return api.get<LogEntryDto[]>(`/projects/${projectId}/logs`);
};

export const deleteProject = (projectId: string): Promise<AxiosResponse<{ projectId: string; message: string }>> => {
    return api.delete<{ projectId: string; message: string }>(`/projects/${projectId}`);
};

// ─── Inference ("Use a model") ───────────────────────────────────────────
//
// Both the web app and the desktop app call these endpoints. The backend runs
// the real PyTorch model server-side and returns class probabilities.

export interface InferableModel {
    projectId: string;
    name: string;
    modelType: string;
    modelName: string;
    status: string;
    /** "image" → collect an image; "vector" → collect a numeric vector; "text" → collect raw text; "generation" → prompt + sliders; null → not runnable. */
    inputKind: 'image' | 'vector' | 'text' | 'generation' | null;
    classes: string[];
    supported: boolean;
}

export interface InferenceResult {
    modelType: string;
    predictedIndex: number;
    predictedLabel: string;
    classes: string[];
    probabilities: number[];
    logits: number[];
}

export interface InferencePayload {
    /** Base64 image (may include a data: URL prefix). For image models. */
    imageBase64?: string;
    /** Numeric feature vector. For tabular (MLP) models. */
    values?: number[];
    /** Raw text. For text models (LLM_LORA, TRANSFORMER). */
    text?: string;
    /** Prompt for generation models. */
    prompt?: string;
    /** Maximum number of tokens to generate. */
    maxNewTokens?: number;
    /** Sampling temperature (0–2). */
    temperature?: number;
    /** Prior conversation turns for multi-turn generation. */
    history?: { role: 'user' | 'assistant'; content: string }[];
}

export interface GenerationResult {
    modelType: string;
    prompt: string;
    generatedText: string;
    tokenCount: number;
    finishReason: string;
    requestId?: string;
}

/** Runs streaming generation; tokens arrive over /user/queue/inference, this resolves with the final text. */
export const runGeneration = (
    projectId: string,
    payload: {
        prompt: string;
        maxNewTokens: number;
        temperature: number;
        history?: { role: 'user' | 'assistant'; content: string }[];
        requestId?: string;
    },
): Promise<AxiosResponse<GenerationResult>> => {
    return api.post<GenerationResult>(`/inference/${projectId}/generate`, payload);
};

/** Cancels an in-flight generation owned by the current user on the project. */
export const stopGeneration = (
    projectId: string,
    requestId?: string,
): Promise<AxiosResponse<{ stopped: boolean }>> => {
    return api.post<{ stopped: boolean }>(
        `/inference/${projectId}/generate/stop`,
        undefined,
        requestId ? { params: { requestId } } : undefined,
    );
};

/** Lists the current user's trained models that can be run interactively. */
export const fetchInferableModels = (): Promise<AxiosResponse<InferableModel[]>> => {
    return api.get<InferableModel[]>('/inference/models');
};

/** Runs one inference against a project's trained model. */
export const runInference = (
    projectId: string,
    payload: InferencePayload,
): Promise<AxiosResponse<InferenceResult>> => {
    return api.post<InferenceResult>(`/inference/${projectId}`, payload);
};

// User / Client Management Endpoints
export interface User {
    id: number;
    username: string;
    email: string;
    role?: Role;
    createdAt?: string;
}

export const createUser = (userData: RegisterData): Promise<AxiosResponse<User>> => {
    return api.post<User>('/users', userData);
};

export const deleteUser = (userId: number): Promise<AxiosResponse<void>> => {
    return api.delete(`/users/${userId}`);
};

// ─── Project visibility (3 tiers) ────────────────────────────────────────
//
// PUBLIC     — anyone can join & train.
// RESTRICTED — discoverable; the owner approves join requests.
// PRIVATE    — hidden; invite-only.

export type Visibility = 'PUBLIC' | 'RESTRICTED' | 'PRIVATE';

/** Plain-language copy for each visibility tier (reused by selectors). */
export const VISIBILITY_HELP: Record<Visibility, string> = {
    PUBLIC: 'Anyone can join and train.',
    RESTRICTED: 'Discoverable — you approve join requests.',
    PRIVATE: 'Hidden — invite-only.',
};

type Decision = 'APPROVED' | 'DENIED';
type RequestStatus = 'PENDING' | 'APPROVED' | 'DENIED';

// ─── Admin (PLATFORM_ADMIN only — non-admins get 403) ────────────────────
//
// 403 here means "not allowed", NOT "session expired": the axios interceptor
// only logs out on 401, so callers should render these failures inline.

export interface AdminOverview {
    totalUsers: number;
    owners: number;
    admins: number;
    totalProjects: number;
    runningProjects: number;
    pendingOwnerRequests: number;
    pendingDeletionRequests: number;
    pendingAccessRequests: number;
}

export type UserStatus = 'PENDING' | 'ACTIVE' | 'SUSPENDED';

export interface AdminUser {
    id: number;
    username: string;
    email: string;
    role: Role;
    projectsOwned: number;
    memberships: number;
    createdAt: string;
    /** Present on the paginated search endpoint; absent on the legacy list. */
    status?: UserStatus;
    displayName?: string;
    lastLoginAt?: string;
}

export interface AdminProject {
    id: string;
    name: string;
    modelType: string;
    status: string;
    visibility: Visibility;
    ownerUsername: string;
    participantCount: number;
}

export interface OwnerRequest {
    id: number;
    userId: number;
    username: string;
    email: string;
    status: RequestStatus;
    message?: string;
    requestedAt: string;
    decidedAt?: string;
    decidedByUsername?: string;
}

export interface DeletionRequest {
    id: number;
    projectId: string;
    projectName: string;
    requestedByUsername: string;
    status: RequestStatus;
    reason?: string;
    requestedAt: string;
    decidedAt?: string;
    decidedByUsername?: string;
}

/** Platform-wide counts for the admin overview tiles. */
export const fetchAdminOverview = (): Promise<AxiosResponse<AdminOverview>> => {
    return api.get<AdminOverview>('/admin/overview');
};

/**
 * Change a user's platform role. The backend guards the last admin — demoting
 * it returns 409, which callers should surface (don't swallow).
 */
export const updateUserRole = (userId: number, role: Role): Promise<AxiosResponse<AdminUser>> => {
    return api.put<AdminUser>(`/admin/users/${userId}/role`, { role });
};

/** All projects across the platform (admin all-projects table). */
export const fetchAdminProjects = (): Promise<AxiosResponse<AdminProject[]>> => {
    return api.get<AdminProject[]>('/admin/projects');
};

/** Server-paginated envelope for the admin directories and the audit log. */
export interface Paged<T> {
    items: T[];
    page: number;
    size: number;
    total: number;
}

export interface AdminUserSearchParams {
    q?: string;
    role?: Role;
    status?: UserStatus;
    page?: number;
    size?: number;
}

export interface AdminProjectSearchParams {
    q?: string;
    status?: string;
    visibility?: Visibility;
    page?: number;
    size?: number;
}

export interface AuditEventItem {
    id: string;
    occurredAt: string;
    actorUserId?: number;
    actorUsername?: string;
    action: string;
    targetType?: string;
    targetId?: string;
    requestIp?: string;
    metadata?: string;
}

export interface AuditSearchParams {
    actor?: string;
    action?: string;
    targetType?: string;
    from?: string;
    to?: string;
    page?: number;
    size?: number;
}

export interface UserProfile {
    username: string;
    email: string;
    displayName?: string;
    avatarUrl?: string;
    role: Role;
    createdAt?: string;
    lastLoginAt?: string;
    emailVerified: boolean;
}

export interface UpdateProfileRequest {
    displayName?: string;
    email?: string;
    currentPassword?: string;
    newPassword?: string;
}

/** Search-first paginated users directory (admin). */
export const searchAdminUsers = (params: AdminUserSearchParams): Promise<AxiosResponse<Paged<AdminUser>>> => {
    return api.get<Paged<AdminUser>>('/admin/users/search', { params });
};

/** Search-first paginated projects directory (admin). */
export const searchAdminProjects = (params: AdminProjectSearchParams): Promise<AxiosResponse<Paged<AdminProject>>> => {
    return api.get<Paged<AdminProject>>('/admin/projects/search', { params });
};

/** Suspend or reactivate an account. Backend guards the last active admin. */
export const updateUserStatus = (userId: number, status: UserStatus): Promise<AxiosResponse<AdminUser>> => {
    return api.put<AdminUser>(`/admin/users/${userId}/status`, { status });
};

/** Paginated audit-event explorer (admin). */
export const fetchAuditEvents = (params: AuditSearchParams): Promise<AxiosResponse<Paged<AuditEventItem>>> => {
    return api.get<Paged<AuditEventItem>>('/admin/audit-events', { params });
};

/** The signed-in user's full profile. */
export const fetchMyProfile = (): Promise<AxiosResponse<UserProfile>> => {
    return api.get<UserProfile>('/users/me/profile');
};

/**
 * Update profile fields. Email change resets verification; password change
 * requires currentPassword and returns 403 when it doesn't match.
 */
export const updateMyProfile = (body: UpdateProfileRequest): Promise<AxiosResponse<UserProfile>> => {
    return api.patch<UserProfile>('/users/me/profile', body);
};

/** Owner-promotion requests. Omit `status` for all; pass PENDING for the queue. */
export const fetchOwnerRequests = (status?: RequestStatus): Promise<AxiosResponse<OwnerRequest[]>> => {
    return api.get<OwnerRequest[]>('/admin/owner-requests', { params: status ? { status } : undefined });
};

/** Approve or deny an owner-promotion request. */
export const decideOwnerRequest = (id: number, decision: Decision): Promise<AxiosResponse<OwnerRequest>> => {
    return api.put<OwnerRequest>(`/admin/owner-requests/${id}`, { decision });
};

/** Project-deletion requests. Omit `status` for all; pass PENDING for the queue. */
export const fetchDeletionRequests = (status?: RequestStatus): Promise<AxiosResponse<DeletionRequest[]>> => {
    return api.get<DeletionRequest[]>('/admin/deletion-requests', { params: status ? { status } : undefined });
};

/** Approve (permanently deletes the project) or deny a deletion request. */
export const decideDeletionRequest = (id: number, decision: Decision): Promise<AxiosResponse<DeletionRequest>> => {
    return api.put<DeletionRequest>(`/admin/deletion-requests/${id}`, { decision });
};

// ─── Owner promotion (any authenticated user) ────────────────────────────

/** Submit a request to be promoted to PROJECT_OWNER. 409 if already pending/owner. */
export const submitOwnerRequest = (message?: string): Promise<AxiosResponse<OwnerRequest>> => {
    return api.post<OwnerRequest>('/owner-requests', { message });
};

/**
 * The caller's own owner-promotion request, or HTTP 204 (empty body) if none.
 * Callers should treat a 204 / null body as "no request yet".
 */
export const fetchMyOwnerRequest = (): Promise<AxiosResponse<OwnerRequest | ''>> => {
    return api.get<OwnerRequest | ''>('/owner-requests/mine');
};

// ─── Owner-scoped project endpoints ──────────────────────────────────────
//
// These extend the existing /projects surface with the owner's relationship,
// visibility, and the access-request / membership / deletion-request flows.

export interface OwnedProject {
    id: string;
    name: string;
    modelType: string;
    modelName: string;
    trainingArm?: Project['trainingArm'];
    regulated?: boolean;
    dpEnabled?: boolean;
    dpTargetEpsilon?: number;
    dpDelta?: number;
    dpClipNorm?: number;
    initFromPretrained?: boolean;
    baseRefSha256?: string;
    derivationSpec?: string;
    status: Project['status'];
    visibility: Visibility;
    myRelationship: string;
    serverPort?: number;
    optimizer: string;
}

export interface AccessRequest {
    id: number;
    projectId: string;
    projectName: string;
    userId: number;
    username: string;
    status: RequestStatus;
    message?: string;
    requestedAt: string;
}

export interface Membership {
    projectId: string;
    userId: number;
    username: string;
    role: 'CLIENT' | 'MEMBER';
    partitionId?: number;
    joinedVia: string;
    addedAt: string;
}

export interface DiscoverableProject {
    id: string;
    name: string;
    visibility: Visibility;
    ownerUsername: string;
    modelType: string;
    description?: string;
    myRequestStatus: 'NONE' | 'PENDING' | 'APPROVED' | 'DENIED';
}

export interface ProjectVisibilityUpdate {
    visibility: Visibility;
    name?: string;
    description?: string;
}

/** The caller's owned projects (richer shape than the base /projects list). */
export const fetchOwnedProjects = (): Promise<AxiosResponse<OwnedProject[]>> => {
    return api.get<OwnedProject[]>('/projects');
};

/** Update a project's visibility (and optionally name/description). */
export const updateProjectVisibility = (
    projectId: string,
    update: ProjectVisibilityUpdate,
): Promise<AxiosResponse<OwnedProject>> => {
    return api.patch<OwnedProject>(`/projects/${projectId}`, update);
};

/** Pending (or all) join requests for a project the caller owns. */
export const fetchAccessRequests = (
    projectId: string,
    status?: RequestStatus,
): Promise<AxiosResponse<AccessRequest[]>> => {
    return api.get<AccessRequest[]>(`/projects/${projectId}/access-requests`, {
        params: status ? { status } : undefined,
    });
};

/** Approve or deny a join request on a project the caller owns. */
export const decideAccessRequest = (
    projectId: string,
    requestId: number,
    decision: Decision,
): Promise<AxiosResponse<AccessRequest>> => {
    return api.put<AccessRequest>(`/projects/${projectId}/access-requests/${requestId}`, { decision });
};

/** Members of a project the caller owns. */
export const fetchMemberships = (projectId: string): Promise<AxiosResponse<Membership[]>> => {
    return api.get<Membership[]>(`/projects/${projectId}/memberships`);
};

/** Add a user to a project by username. */
export const addMembership = (
    projectId: string,
    username: string,
    role: 'CLIENT' | 'MEMBER',
): Promise<AxiosResponse<Membership>> => {
    return api.post<Membership>(`/projects/${projectId}/memberships`, { username, role });
};

/** Remove a member from a project. */
export const removeMembership = (projectId: string, userId: number): Promise<AxiosResponse<void>> => {
    return api.delete<void>(`/projects/${projectId}/memberships/${userId}`);
};

/** Owner asks an admin to permanently delete a project. */
export const submitDeletionRequest = (
    projectId: string,
    reason?: string,
): Promise<AxiosResponse<DeletionRequest>> => {
    return api.post<DeletionRequest>(`/projects/${projectId}/deletion-request`, { reason });
};

/** The project's pending deletion request, or HTTP 204 (empty body) if none. */
export const fetchProjectDeletionRequest = (
    projectId: string,
): Promise<AxiosResponse<DeletionRequest | ''>> => {
    return api.get<DeletionRequest | ''>(`/projects/${projectId}/deletion-request`);
};

// ─── Discovery (any authenticated user) ──────────────────────────────────

/** Projects the caller can discover and request access to / join. */
export const fetchDiscoverableProjects = (): Promise<AxiosResponse<DiscoverableProject[]>> => {
    return api.get<DiscoverableProject[]>('/projects/discover');
};

/**
 * Request access to a project. PUBLIC auto-joins (returns a membership);
 * RESTRICTED creates a pending request; PRIVATE returns 403.
 */
export const requestProjectAccess = (
    projectId: string,
    message?: string,
): Promise<AxiosResponse<Membership | AccessRequest>> => {
    return api.post<Membership | AccessRequest>(`/projects/${projectId}/access-requests`, { message });
};

// ─── Benchmarking & observability (PLATFORM_ADMIN) ───────────────────────
//
// Mirrors the Java DTOs (camelCase 1:1). Every metric is nullable — a field is
// simply absent when the recipe task_type (classification vs generative) or the
// available data doesn't produce it.

/** Per-project benchmark rollup row (the runs table + drilldown header). */
export interface BenchmarkRun {
    projectId: string;
    runId?: string | null;
    runIdentityVerified?: boolean;
    projectName: string | null;
    modelType: string | null;
    taskType: string | null;
    roundsCompleted: number | null;
    finalLoss: number | null;
    finalAccuracy: number | null;
    bestAccuracy: number | null;
    bestRound: number | null;
    finalF1Macro: number | null;
    finalPerplexity: number | null;
    bestPerplexity: number | null;
    finalEce: number | null;
    targetAccuracy: number | null;
    roundsToTarget: number | null;
    msToTarget: number | null;
    totalRoundMs: number | null;
    avgRoundMs: number | null;
    modelSizeMb: number | null;
    paramCount: number | null;
    clientCount: number | null;
    firstRecordedAt: string | null;
    lastRecordedAt: string | null;
    primaryMetricName: string | null;
    primaryMetricValue: number | null;
}

/** Platform-wide aggregates + the full runs table (one fetch). */
export interface BenchmarkOverview {
    benchmarkedProjects: number;
    totalRoundsRecorded: number;
    classificationRuns: number;
    generativeRuns: number;
    avgFinalAccuracy: number | null;
    avgFinalF1Macro: number | null;
    bestAccuracy: number | null;
    bestAccuracyProject: string | null;
    avgRoundDurationMs: number | null;
    avgModelSizeMb: number | null;
    runs: BenchmarkRun[];
}

/** One round's scalar metrics — the unit of the per-run time series. */
export interface BenchmarkRoundPoint {
    serverRound: number;
    loss: number | null;
    accuracy: number | null;
    balancedAccuracy: number | null;
    precisionMacro: number | null;
    recallMacro: number | null;
    f1Macro: number | null;
    f1Micro: number | null;
    f1Weighted: number | null;
    mcc: number | null;
    cohenKappa: number | null;
    rocAuc: number | null;
    logLoss: number | null;
    ece: number | null;
    brier: number | null;
    perplexity: number | null;
    tokenAccuracy: number | null;
    roundDurationMs: number | null;
    evalDurationMs: number | null;
    modelSizeMb: number | null;
    paramCount: number | null;
    clientCount: number | null;
    samplesEvaluated: number | null;
}

export interface PerClassMetric {
    label: string;
    precision: number | null;
    recall: number | null;
    f1: number | null;
    support: number | null;
}

/** Full per-project drilldown. */
export interface ProjectBenchmark {
    runId?: string | null;
    summary: BenchmarkRun | null;
    rounds: BenchmarkRoundPoint[];
    taskType: string | null;
    classLabels: string[] | null;
    latestPerClass: PerClassMetric[] | null;
    latestConfusionMatrix: number[][] | null;
}

export const fetchBenchmarkOverview = (): Promise<AxiosResponse<BenchmarkOverview>> => {
    return api.get<BenchmarkOverview>('/admin/benchmarks/overview');
};

export const fetchProjectBenchmark = (
    projectId: string,
    runId?: string | null,
): Promise<AxiosResponse<ProjectBenchmark>> => {
    const path = `/admin/benchmarks/projects/${projectId}`;
    if (runId === null) return api.get<ProjectBenchmark>(path, { params: { legacy: true } });
    if (runId !== undefined) return api.get<ProjectBenchmark>(path, { params: { runId } });
    return api.get<ProjectBenchmark>(path);
};
