import { useEffect, useRef, useState } from 'react';
import { AlertCircle } from 'lucide-react';
import {
  Project,
  StartServerData,
  StrategyCapability,
  errorMessage,
  fetchModelRecipes,
  fetchStrategies,
  type ModelRecipe,
} from '../../services/apiServices';
import { createLogger } from '../../lib/logger';
import { Modal, Input, Select, Button, FormField } from '../ui';

const log = createLogger('StartProjectModal');

interface StartProjectModalProps {
  isOpen: boolean;
  project: Project | null;
  onClose: () => void;
  onSubmit: (projectId: string, config: StartServerData) => Promise<void>;
}

const ALL_ROBUST_METHODS = ['MEDIAN', 'TRIMMED_MEAN', 'KRUM', 'MULTI_KRUM', 'BULYAN', 'CENTERED_CLIP'];
const DEFAULT_DP_ROBUST_METHODS = ['TRIMMED_MEAN', 'CENTERED_CLIP'];

// Resilient static fallback matching GET /api/strategies if the catalog endpoint is unreachable.
const FALLBACK_STRATEGIES: StrategyCapability[] = [
  {
    key: 'FedAvg',
    label: 'Standard — averages everyone\'s learning (recommended)',
    description: 'Federated averaging across participating clients; supports Central DP.',
    supportsDP: true,
    robustMethods: [],
    robustMethodsAllowedForDp: [],
    dpAccountants: ['rdp', 'gdp'],
    dpAdjacencies: ['replace_one', 'add_remove'],
    supportsSecAgg: false,
    supportsClientsPerRound: true,
    asynchronous: false,
    userSelectable: true,
    requiredModelTypes: [],
    hyperparameters: [],
  },
  {
    key: 'FedProx',
    label: 'Stable — keeps clients close to the shared model on uneven data',
    description: 'Adds a proximal regularization penalty (mu) on client updates.',
    supportsDP: false,
    robustMethods: [],
    robustMethodsAllowedForDp: [],
    dpAccountants: [],
    dpAdjacencies: [],
    supportsSecAgg: false,
    supportsClientsPerRound: true,
    asynchronous: false,
    userSelectable: true,
    requiredModelTypes: [],
    hyperparameters: ['proximalMu'],
  },
  {
    key: 'DeComFL',
    label: 'Low-bandwidth — sends tiny updates',
    description: 'Zeroth-order scalar perturbation updates with optional LightSecAgg.',
    supportsDP: false,
    robustMethods: [],
    robustMethodsAllowedForDp: [],
    dpAccountants: [],
    dpAdjacencies: [],
    supportsSecAgg: true,
    supportsClientsPerRound: true,
    asynchronous: false,
    userSelectable: true,
    requiredModelTypes: [],
    hyperparameters: ['secureAggregation', 'secureAggThreshold'],
  },
  {
    key: 'FedOpt',
    label: 'Adaptive — adjusts how the server combines updates',
    description: 'Server-side adaptive optimization (Adam or Yogi).',
    supportsDP: false,
    robustMethods: [],
    robustMethodsAllowedForDp: [],
    dpAccountants: [],
    dpAdjacencies: [],
    supportsSecAgg: false,
    supportsClientsPerRound: true,
    asynchronous: false,
    userSelectable: true,
    requiredModelTypes: [],
    hyperparameters: ['fedOpt'],
  },
  {
    key: 'ADFedAdam',
    label: 'Anchor-Decoupled FedAdam — resolves optimizer drag under clipping',
    description: 'Decouples clipping center momentum from adaptive server learning rate.',
    supportsDP: false,
    robustMethods: [],
    robustMethodsAllowedForDp: [],
    dpAccountants: [],
    dpAdjacencies: [],
    supportsSecAgg: false,
    supportsClientsPerRound: true,
    asynchronous: false,
    userSelectable: true,
    requiredModelTypes: [],
    hyperparameters: ['centeredClipTau', 'serverLearningRate'],
  },
  {
    key: 'Robust',
    label: 'Robust — resists a few bad or noisy clients',
    description: 'Byzantine-robust aggregation; supports Central DP with TRIMMED_MEAN or CENTERED_CLIP.',
    supportsDP: true,
    robustMethods: ALL_ROBUST_METHODS,
    robustMethodsAllowedForDp: DEFAULT_DP_ROBUST_METHODS,
    dpAccountants: ['rdp', 'gdp'],
    dpAdjacencies: ['replace_one', 'add_remove'],
    supportsSecAgg: false,
    supportsClientsPerRound: true,
    asynchronous: false,
    userSelectable: true,
    requiredModelTypes: [],
    hyperparameters: ['robustMethod', 'byzantineFraction', 'trimRatio', 'centeredClipTau'],
  },
  {
    key: 'FoT',
    label: 'For text models',
    description: 'Federation over Text server.',
    supportsDP: false,
    robustMethods: [],
    robustMethodsAllowedForDp: [],
    dpAccountants: [],
    dpAdjacencies: [],
    supportsSecAgg: false,
    supportsClientsPerRound: false,
    asynchronous: false,
    userSelectable: true,
    requiredModelTypes: [],
    hyperparameters: [],
  },
  {
    key: 'FedBuff',
    label: 'FedBuff — buffered asynchronous federated aggregation',
    description: 'Asynchronous buffered aggregation.',
    supportsDP: false,
    robustMethods: [],
    robustMethodsAllowedForDp: [],
    dpAccountants: [],
    dpAdjacencies: [],
    supportsSecAgg: false,
    supportsClientsPerRound: true,
    asynchronous: true,
    userSelectable: true,
    requiredModelTypes: [],
    hyperparameters: [],
  },
  {
    key: 'SCAFFOLD',
    label: 'SCAFFOLD — variance reduction with control variates',
    description: 'Control variate drift correction.',
    supportsDP: false,
    robustMethods: [],
    robustMethodsAllowedForDp: [],
    dpAccountants: [],
    dpAdjacencies: [],
    supportsSecAgg: false,
    supportsClientsPerRound: true,
    asynchronous: false,
    userSelectable: true,
    requiredModelTypes: [],
    hyperparameters: [],
  },
  {
    key: 'FedNova',
    label: 'FedNova — normalized averaging for uneven local steps',
    description: 'Normalized objective-consistent averaging.',
    supportsDP: false,
    robustMethods: [],
    robustMethodsAllowedForDp: [],
    dpAccountants: [],
    dpAdjacencies: [],
    supportsSecAgg: false,
    supportsClientsPerRound: true,
    asynchronous: false,
    userSelectable: true,
    requiredModelTypes: [],
    hyperparameters: [],
  },
  {
    key: 'FedLoRA',
    label: 'FedLoRA — adapter-only federated fine-tuning (LLM_LORA)',
    description: 'Automatic strategy for LLM_LORA projects; supports Central DP.',
    supportsDP: true,
    robustMethods: [],
    robustMethodsAllowedForDp: [],
    dpAccountants: ['rdp', 'gdp'],
    dpAdjacencies: ['replace_one', 'add_remove'],
    supportsSecAgg: false,
    supportsClientsPerRound: true,
    asynchronous: false,
    userSelectable: false,
    requiredModelTypes: ['LLM_LORA'],
    hyperparameters: [],
  },
  {
    key: 'XgbBagging',
    label: 'XGBoost — combines trees trained by each client',
    description: 'Automatic tree bagging aggregation for XGBOOST.',
    supportsDP: false,
    robustMethods: [],
    robustMethodsAllowedForDp: [],
    dpAccountants: [],
    dpAdjacencies: [],
    supportsSecAgg: false,
    supportsClientsPerRound: false,
    asynchronous: false,
    userSelectable: false,
    requiredModelTypes: ['XGBOOST'],
    hyperparameters: [],
  },
];

type RobustParam = 'fraction' | 'trim' | 'tau' | null;

// Byzantine-robust aggregation rules the server implements (value = backend RobustMethod name).
const ROBUST_RULES: { value: string; label: string; help: string; param: RobustParam }[] = [
  { value: 'MEDIAN', label: 'Median — middle value for each weight', param: null,
    help: 'Tolerates up to half of devices being bad. The simplest choice.' },
  { value: 'TRIMMED_MEAN', label: 'Trimmed mean — drops the extremes', param: 'trim',
    help: 'Tolerates bad devices up to the share it trims from each end.' },
  { value: 'KRUM', label: 'Krum — keeps the single most typical update', param: 'fraction',
    help: 'Needs at least 3 devices, and more as the expected bad share grows. Uses one device’s update per round.' },
  { value: 'MULTI_KRUM', label: 'Multi-Krum — averages the most typical updates', param: 'fraction',
    help: 'Needs at least 3 devices, and more as the expected bad share grows.' },
  { value: 'BULYAN', label: 'Bulyan — strictest filtering', param: 'fraction',
    help: 'Needs many devices: fewer than a quarter can be bad, and 20 devices support about 1 in 5.' },
  { value: 'CENTERED_CLIP', label: 'Centered clipping — caps how far one update can pull', param: 'tau',
    help: 'Bounds each update instead of discarding any. The radius should match a typical update size.' },
];

// Secure aggregation's lowest reconstruction threshold, and its default: the server refuses anything lower.
const SECURE_AGG_MIN_THRESHOLD = 2;

export function StartProjectModal({ isOpen, project, onClose, onSubmit }: StartProjectModalProps) {
  const [strategy, setStrategy] = useState('FedAvg');
  const [fedOptVariant, setFedOptVariant] = useState<'adam' | 'yogi'>('adam');
  const [serverLearningRate, setServerLearningRate] = useState(1);
  const [adFedAdamServerLr, setAdFedAdamServerLr] = useState(0.1);
  const [proximalMu, setProximalMu] = useState(0.1);
  const [numRounds, setNumRounds] = useState(5);
  const [minClients, setMinClients] = useState(2);
  const [robustMethod, setRobustMethod] = useState('MEDIAN');
  const [byzantineFraction, setByzantineFraction] = useState(0.1);
  const [trimRatio, setTrimRatio] = useState(0.1);
  const [centeredClipTau, setCenteredClipTau] = useState(1);
  const [dpAccountant, setDpAccountant] = useState<'rdp' | 'gdp'>('gdp');
  const [dpAdjacency, setDpAdjacency] = useState<'replace_one' | 'add_remove'>('replace_one');
  const [secureAggregation, setSecureAggregation] = useState(false);
  const [secureAggThreshold, setSecureAggThreshold] = useState(SECURE_AGG_MIN_THRESHOLD);
  // null = follow "Devices needed to start" until the user sets a round size of their own.
  const [clientsPerRound, setClientsPerRound] = useState<number | null>(null);
  const [ownData, setOwnData] = useState(false);
  const [recipes, setRecipes] = useState<ModelRecipe[]>([]);
  const [strategies, setStrategies] = useState<StrategyCapability[]>(FALLBACK_STRATEGIES);
  const [isLoading, setIsLoading] = useState(false);
  const isSubmittingRef = useRef(false);
  const [error, setError] = useState('');

  // Fetch recipe and strategy catalogs when the modal opens (falling back cleanly when offline).
  useEffect(() => {
    if (!isOpen) return;
    let cancelled = false;
    fetchModelRecipes()
      .then((res) => { if (!cancelled) setRecipes(res.data ?? []); })
      .catch(() => { if (!cancelled) setRecipes([]); });
    fetchStrategies()
      .then((res) => {
        if (!cancelled && Array.isArray(res.data) && res.data.length > 0) {
          setStrategies(res.data);
        }
      })
      .catch(() => {
        if (!cancelled) setStrategies(FALLBACK_STRATEGIES);
      });
    return () => {
      cancelled = true;
    };
  }, [isOpen]);

  if (!project) return null;

  const isLlmLora = (project?.modelType ?? '').toUpperCase() === 'LLM_LORA';
  const isTree = project.modelType === 'XGBOOST';
  const isNih = project.modelType === 'NIH_PNEUMONIA_CNN';
  const effectiveStrategy = isLlmLora
    ? 'FedLoRA'
    : isTree
      ? 'XgbBagging'
      : isNih && !['FedAvg', 'Robust'].includes(strategy)
        ? 'FedAvg'
        : strategy;
  const selectableStrategies = strategies.filter((s) => s.userSelectable);
  const strategyOptions = isTree
    ? strategies.filter((s) => s.key === 'XgbBagging')
    : isNih
      ? selectableStrategies.filter((s) => ['FedAvg', 'Robust'].includes(s.key))
      : selectableStrategies;

  const strategyCap = strategies.find((s) => s.key === effectiveStrategy);
  const allowedDpRobustRules = (
    strategyCap?.robustMethodsAllowedForDp?.length
      ? strategyCap.robustMethodsAllowedForDp
      : DEFAULT_DP_ROBUST_METHODS
  ).map((r) => r.toUpperCase());

  const showRobust = !isTree && !isLlmLora && effectiveStrategy === 'Robust';
  const selectedRule = ROBUST_RULES.find((r) => r.value === robustMethod);
  const recipe = recipes.find((r) => r.key.toUpperCase() === (project.modelType ?? '').toUpperCase());
  // Text federation trains no model on device data, so it has no data source to choose.
  const showData = !isTree && !isNih && effectiveStrategy !== 'FoT'
    && (recipe?.supportedDataSources ?? []).includes('LOCAL_SNAPSHOT');
  const onOwnData = isTree || isNih || (showData && ownData);
  // Secure aggregation masks only DeComFL's gradient scalars, so it is offered only there.
  const showSecure = !isLlmLora && !isNih && effectiveStrategy === 'DeComFL' && !onOwnData;
  // Text federation has no rounds of devices to size.
  const showPerRound = !isTree && (isLlmLora || effectiveStrategy !== 'FoT');
  const perRound = clientsPerRound ?? minClients;

  const dpActive = Boolean(project.dpEnabled);
  const robustDpSupported = allowedDpRobustRules.includes(robustMethod.toUpperCase());
  const strategySupportsDp = effectiveStrategy === 'FedAvg'
    || effectiveStrategy === 'FedLoRA'
    || (effectiveStrategy === 'Robust' && robustDpSupported);

  let dpRefusalReason = '';
  if (dpActive) {
    if (effectiveStrategy === 'Robust' && !robustDpSupported) {
      dpRefusalReason =
        `Central DP is refused for ${robustMethod}: only TRIMMED_MEAN and CENTERED_CLIP `
        + 'have verified DP sensitivity bounds under Robust aggregation.';
    } else if (!strategySupportsDp) {
      dpRefusalReason =
        `Central DP is not supported for ${effectiveStrategy}. Choose FedAvg or Robust `
        + '(TRIMMED_MEAN / CENTERED_CLIP) for a DP project.';
    } else if (effectiveStrategy === 'Robust' && robustMethod === 'TRIMMED_MEAN' && dpAdjacency === 'add_remove') {
      dpRefusalReason =
        'Central DP with TRIMMED_MEAN requires replace_one adjacency (add_remove is unsupported).';
    } else if (showPerRound && Number(perRound) > Number(minClients)) {
      dpRefusalReason =
        `Devices per round (${perRound}) must equal Devices needed to start (${minClients}) `
        + 'on a Central DP run.';
    }
  }

  const handleRobustRuleChange = (nextRule: string) => {
    setRobustMethod(nextRule);
    if (nextRule === 'TRIMMED_MEAN' && dpAdjacency === 'add_remove') {
      setDpAdjacency('replace_one');
    }
  };

  const handleSubmit = async (e: React.FormEvent) => {
    e.preventDefault();
    if (isLoading || isSubmittingRef.current || dpRefusalReason) return;
    isSubmittingRef.current = true;
    setError('');
    try {
      setIsLoading(true);
      const config: StartServerData = {
        strategy: isLlmLora ? undefined : effectiveStrategy,
        numRounds: Number(numRounds),
        minClients: Number(minClients),
      };
      if (isLlmLora) {
        delete config.strategy;
      }
      if (!isLlmLora && effectiveStrategy === 'FedProx') {
        config.proximalMu = Number(proximalMu);
      }
      if (!isLlmLora && effectiveStrategy === 'FedOpt') {
        config.fedOpt = { variant: fedOptVariant, serverLearningRate: Number(serverLearningRate) };
      }
      if (!isLlmLora && effectiveStrategy === 'ADFedAdam') {
        config.centeredClipTau = Number(centeredClipTau);
        config.serverLearningRate = Number(adFedAdamServerLr);
      }
      if (showRobust && selectedRule) {
        config.robustMethod = selectedRule.value;
        if (selectedRule.param === 'fraction') config.byzantineFraction = Number(byzantineFraction);
        if (selectedRule.param === 'trim') config.trimRatio = Number(trimRatio);
        if (selectedRule.param === 'tau') config.centeredClipTau = Number(centeredClipTau);
      }
      if (dpActive && strategySupportsDp) {
        config.dpAccountant = dpAccountant;
        if (effectiveStrategy === 'Robust') {
          config.dpAdjacency = dpAdjacency;
          config.strictDpLedger = true;
        }
      }
      // Secure aggregation: sent only while DeComFL is selected and switched on.
      if (showSecure && secureAggregation) {
        config.secureAggregation = true;
        config.secureAggThreshold = Number(secureAggThreshold);
      }
      // Sent only when a round waits for more devices than the minimum; equal is what the server does anyway.
      if (showPerRound && Number(perRound) > Number(minClients)) {
        config.clientsPerRound = Number(perRound);
      }
      // The built-in data is the server default, so only a run on participants' own data names its source.
      if (onOwnData) {
        config.dataSource = 'LOCAL_SNAPSHOT';
      }
      await onSubmit(project.id, config);
      // Reset form defaults upon success
      setStrategy('FedAvg');
      setFedOptVariant('adam');
      setServerLearningRate(1);
      setAdFedAdamServerLr(0.1);
      setProximalMu(0.1);
      setNumRounds(5);
      setMinClients(2);
      setRobustMethod('MEDIAN');
      setByzantineFraction(0.1);
      setTrimRatio(0.1);
      setCenteredClipTau(1);
      setDpAccountant('gdp');
      setDpAdjacency('replace_one');
      setSecureAggregation(false);
      setSecureAggThreshold(SECURE_AGG_MIN_THRESHOLD);
      setClientsPerRound(null);
      setOwnData(false);
    } catch (err) {
      // Keep the modal open and surface the backend detail inline, so the
      // failure isn't hidden behind the modal on the route beneath it.
      setError(errorMessage(err, 'Could not start training. Please try again.'));
      log.error('startProject submit failed', err);
    } finally {
      isSubmittingRef.current = false;
      setIsLoading(false);
    }
  };

  return (
    <Modal
      open={isOpen}
      onClose={onClose}
      title="Start training"
      footer={
        <>
          <Button type="button" variant="secondary" onClick={onClose} disabled={isLoading}>
            Cancel
          </Button>
          <Button type="submit" form="start-project-form" disabled={isLoading || Boolean(dpRefusalReason)}>
            {isLoading ? 'Starting…' : 'Start training'}
          </Button>
        </>
      }
    >
      <p className="-mt-1 mb-5 text-body text-fg-muted">
        Set up this training run for <strong className="font-medium text-fg">{project.name}</strong>.
        You can change these any time you start again.
      </p>

      <form id="start-project-form" onSubmit={handleSubmit} className="flex flex-col gap-5">
        {error && (
          <p className="flex items-center gap-2 rounded-md border border-danger/30 bg-danger/10 px-3 py-2.5 text-label text-danger">
            <AlertCircle className="h-4 w-4 flex-shrink-0" strokeWidth={1.5} />
            {error}
          </p>
        )}

        {dpRefusalReason && (
          <p
            role="alert"
            className="flex items-start gap-2 rounded-md border border-danger/30 bg-danger/10 px-3 py-2.5 text-label text-danger"
          >
            <AlertCircle className="mt-0.5 h-4 w-4 flex-shrink-0" strokeWidth={1.5} />
            {dpRefusalReason}
          </p>
        )}

        {/* Strategy */}
        {isLlmLora ? (
          <FormField label="Training method">
            <div className="rounded-md border border-hairline bg-surface-2 px-3 py-2 text-caption text-fg-muted">
              FedLoRA (automatic for LoRA fine-tuning)
            </div>
          </FormField>
        ) : (
          <FormField label="Training method">
            <Select value={effectiveStrategy} onChange={(e) => setStrategy(e.target.value)}>
              {strategyOptions.map((s) => (
                <option key={s.key} value={s.key}>{s.label}</option>
              ))}
            </Select>
          </FormField>
        )}

        {!isLlmLora && effectiveStrategy === 'FedProx' && (
          <FormField
            label="Proximal penalty (μ)"
            help="Pulls local client updates toward the global model on non-IID data. Historical default: 0.1."
          >
            <Input
              type="number"
              min="0"
              step="any"
              required
              value={proximalMu}
              onChange={(e) => setProximalMu(Number(e.target.value))}
            />
          </FormField>
        )}

        {!isLlmLora && effectiveStrategy === 'FedOpt' && (
          <>
            <FormField label="Server optimizer">
              <Select value={fedOptVariant} onChange={(e) => setFedOptVariant(e.target.value as 'adam' | 'yogi')}>
                <option value="adam">Adam</option>
                <option value="yogi">Yogi</option>
              </Select>
            </FormField>
            <FormField label="Server learning rate" help="Controls the server update, separately from each device's training rate. Large values can make training unstable. Historical default: 1.">
              <Input type="number" min="0.00000001" max="10" step="any" required value={serverLearningRate} onChange={(e) => setServerLearningRate(Number(e.target.value))} />
            </FormField>
          </>
        )}

        {!isLlmLora && effectiveStrategy === 'ADFedAdam' && (
          <>
            <FormField
              label="Clipping radius (τ)"
              help="Anchor-Decoupled FedAdam decouples center momentum from the adaptive denominator, maintaining high accuracy even under tight clipping (τ ≤ 0.5)."
            >
              <Input
                type="number"
                min="0.0001"
                step="any"
                value={centeredClipTau}
                onChange={(e) => setCenteredClipTau(Number(e.target.value))}
                required
              />
            </FormField>
            <FormField
              label="Server learning rate"
              help="Adaptive server update step size for ADFedAdam. Default: 0.1."
            >
              <Input
                type="number"
                min="0.00000001"
                max="10"
                step="any"
                value={adFedAdamServerLr}
                onChange={(e) => setAdFedAdamServerLr(Number(e.target.value))}
                required
              />
            </FormField>
          </>
        )}

        {showRobust && (
          <>
            <FormField label="Aggregation rule" help={selectedRule?.help}>
              <Select value={robustMethod} onChange={(e) => handleRobustRuleChange(e.target.value)}>
                {ROBUST_RULES.map((r) => (
                  <option key={r.value} value={r.value}>{r.label}</option>
                ))}
              </Select>
            </FormField>
            {dpActive && robustDpSupported && (
              <p className="rounded-md border border-hairline bg-surface-2 px-3 py-2 text-caption text-fg-muted">
                Robust + Central DP active with <strong className="font-medium text-fg">{robustMethod}</strong> and strict DP release ledger enforcement.
              </p>
            )}
            {selectedRule?.param === 'fraction' && (
              <FormField
                label="Share of devices that may be malicious"
                help="Your estimate, from 0 to 0.49 — 0.1 means about 1 in 10. It decides how many updates the rule sets aside."
              >
                <Input
                  type="number"
                  min="0"
                  max="0.49"
                  step="0.01"
                  value={byzantineFraction}
                  onChange={(e) => setByzantineFraction(Number(e.target.value))}
                  required
                />
              </FormField>
            )}
            {selectedRule?.param === 'trim' && (
              <FormField
                label="Share trimmed from each end"
                help="From 0 to 0.49. This is also the largest share of bad devices the rule tolerates."
              >
                <Input
                  type="number"
                  min="0"
                  max="0.49"
                  step="0.01"
                  value={trimRatio}
                  onChange={(e) => setTrimRatio(Number(e.target.value))}
                  required
                />
              </FormField>
            )}
            {selectedRule?.param === 'tau' && (
              <FormField label="Clipping radius" help="How far a single update may pull the model. Must be above 0.">
                <Input
                  type="number"
                  min="0.0001"
                  step="any"
                  value={centeredClipTau}
                  onChange={(e) => setCenteredClipTau(Number(e.target.value))}
                  required
                />
              </FormField>
            )}
          </>
        )}

        {dpActive && strategySupportsDp && (
          <div className="grid grid-cols-1 gap-4 sm:grid-cols-2">
            <FormField
              label="DP accountant"
              help="Gaussian-DP (gdp) is exact when every client joins every round; Rényi DP (rdp) provides an upper bound."
            >
              <Select
                value={dpAccountant}
                onChange={(e) => setDpAccountant(e.target.value as 'rdp' | 'gdp')}
              >
                <option value="gdp">GDP (exact at q = 1)</option>
                <option value="rdp">RDP (Rényi accountant)</option>
              </Select>
            </FormField>
            {effectiveStrategy === 'Robust' && (
              <FormField
                label="DP adjacency"
                help="TRIMMED_MEAN requires replace_one; CENTERED_CLIP supports both."
              >
                <Select
                  value={dpAdjacency}
                  onChange={(e) => setDpAdjacency(e.target.value as 'replace_one' | 'add_remove')}
                >
                  <option value="replace_one">replace_one</option>
                  {robustMethod !== 'TRIMMED_MEAN' && (
                    <option value="add_remove">add_remove</option>
                  )}
                </Select>
              </FormField>
            )}
          </div>
        )}

        {isTree && (
          <p className="text-caption text-fg-muted">
            Each Python CPU client trains on its own CSV with columns f0, f1, f2, f3 and label (0 or 1).
            All selected clients must contribute every round. Android clients cannot join this model yet.
          </p>
        )}
        {showData && (
          <>
            <FormField
              label="Training data"
              help="Where each device's training examples come from."
            >
              <Select
                value={ownData ? 'LOCAL_SNAPSHOT' : 'FIXTURE'}
                onChange={(e) => setOwnData(e.target.value === 'LOCAL_SNAPSHOT')}
              >
                <option value="FIXTURE">Built-in sample data (for trying it out)</option>
                <option value="LOCAL_SNAPSHOT">Each phone's own dataset</option>
              </Select>
            </FormField>
            {ownData && (
              <p className="flex items-start gap-2 rounded-md border border-hairline bg-surface-2 px-3 py-2.5 text-label text-fg">
                <AlertCircle className="mt-0.5 h-4 w-4 flex-shrink-0 text-fg-muted" strokeWidth={1.5} />
                Only phones can join. Each phone trains on a dataset it has imported, which must match this model's
                inputs and classes; the data never leaves the phone.
              </p>
            )}
          </>
        )}

        {showSecure && (
          <>
            <FormField
              label="Secure aggregation"
              help="Each device masks its update, so the server only ever sees the combined result."
            >
              <Select
                value={secureAggregation ? 'on' : 'off'}
                onChange={(e) => setSecureAggregation(e.target.value === 'on')}
              >
                <option value="off">Off</option>
                <option value="on">On</option>
              </Select>
            </FormField>
            {secureAggregation && (
              <>
                <FormField
                  label="Devices needed to rebuild the sum"
                  help="At least 2, and no more than the devices per round."
                >
                  <Input
                    type="number"
                    min={SECURE_AGG_MIN_THRESHOLD}
                    max={perRound}
                    step="1"
                    value={secureAggThreshold}
                    onChange={(e) => setSecureAggThreshold(Number(e.target.value))}
                    required
                  />
                </FormField>
                <p className="flex items-start gap-2 rounded-md border border-warning/30 bg-warning/10 px-3 py-2.5 text-label text-fg">
                  <AlertCircle className="mt-0.5 h-4 w-4 flex-shrink-0 text-warning" strokeWidth={1.5} />
                  Phones can’t join a secure run yet, so devices need the desktop app or the Docker client. The
                  server also can’t screen individual updates for poisoning, because it never sees them.
                </p>
              </>
            )}
          </>
        )}

        <div className="grid grid-cols-2 gap-4">
          <FormField label="Training rounds" help="How many times devices share progress.">
            <Input
              type="number"
              min="1"
              value={numRounds}
              onChange={(e) => setNumRounds(Number(e.target.value))}
              required
            />
          </FormField>
          <FormField label="Devices needed to start" help={isTree ? 'All these clients must finish every round.' : 'The fewest a round can finish with if others drop out.'}>
            <Input
              type="number"
              min="1"
              value={minClients}
              onChange={(e) => setMinClients(Number(e.target.value))}
              required
            />
          </FormField>
          {showPerRound && (
            <FormField
              label="Devices per round"
              help="A round finishes once this many report. Set it above the minimum so one device dropping out doesn't stop training."
            >
              <Input
                type="number"
                min={minClients}
                value={perRound}
                onChange={(e) => setClientsPerRound(Number(e.target.value))}
                required
              />
            </FormField>
          )}
          {project?.dpEnabled && minClients < 3 && (
            <div className="col-span-2">
              <p className="flex items-start gap-2 rounded-md border border-warning/30 bg-warning/10 px-3 py-2.5 text-label text-fg">
                <AlertCircle className="mt-0.5 h-4 w-4 flex-shrink-0 text-warning" strokeWidth={1.5} />
                Small cohort size ({minClients} devices) under Differential Privacy may suffer heavy noise injection. A cohort of at least 3 devices is recommended.
              </p>
            </div>
          )}
        </div>
      </form>
    </Modal>
  );
}
