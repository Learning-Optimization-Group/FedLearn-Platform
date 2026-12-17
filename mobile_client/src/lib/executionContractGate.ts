// Execution contract v1 on Android. Before the phone downloads a model or opens local data, it decides from the
// run's published contract whether it may train at all, and projects the contract into the settings the native
// trainer runs with. Android is v1-dependent: a run without a READY contract it can execute exactly is refused
// with a precise reason, never approximated.
import { ArtifactBackend, BatchNormStats, BatchOrder, ContractIssueCodeSchema, DataSource, DropoutMasks, GradientEstimator, PerturbationRng, Recipe, SecureAggregation, Strategy,
  UpdateProtocol, type ArtifactVariant, type ExecutionContract, type LocalTraining, type ModelTraining,
} from '../gen/fedlearn/contract/v1/execution_contract_pb';
import { MalformedContractError, parseContractJson, validateContract } from './executionContract';
import { SERVER_PROTOCOL_VERSION } from './nativeCompatibility';
import { isNativeCoreAvailable, isNativeSecAggMaskingSupported } from './nativeCore';
import type { ContractProgram } from './modelProvisioning';

/** The contract fields of a run manifest or connection payload, as the backend serves them. */
export interface ContractCarrier {
  contractState?: string;
  contractId?: string;
  executionContract?: Record<string, unknown>;
  contractUnavailableReason?: string;
}

export type ContractRefusalCode =
  | 'CONTRACT_MISSING'
  | 'CONTRACT_LEGACY_ONLY'
  | 'CONTRACT_UNAVAILABLE'
  | 'CONTRACT_INVALID'
  | 'UNSUPPORTED_STRATEGY'
  | 'UNSUPPORTED_UPDATE_PROTOCOL'
  | 'UNSUPPORTED_SECURITY'
  | 'UNSUPPORTED_OPTIMIZER'
  | 'UNSUPPORTED_BATCHING'
  | 'UNSUPPORTED_DROPOUT'
  | 'UNSUPPORTED_BATCH_NORM'
  | 'MISSING_CPU_ARTIFACT'
  | 'FIXTURE_DATA_REFUSED'
  | 'UNSUPPORTED_DATA_SOURCE';

/**
 * The first-order strategies v1 approves: ordinary client training, with the strategy's own work on the server.
 * FedProx also adds the proximal term its contract states.
 */
export type FirstOrderStrategy = 'FedAvg' | 'FedOpt' | 'Robust' | 'FedProx';

const FIRST_ORDER_STRATEGIES: ReadonlyMap<Strategy, FirstOrderStrategy> = new Map([
  [Strategy.FEDAVG, 'FedAvg'],
  [Strategy.FEDOPT, 'FedOpt'],
  [Strategy.ROBUST, 'Robust'],
  [Strategy.FEDPROX, 'FedProx'],
]);

/** What the native trainer needs from the contract for one round. */
export interface ContractProjection {
  contractId: string;
  strategy: FirstOrderStrategy | 'DeComFL';
  learningRate: number;
  /** First-order: local epochs of one whole-batch step each. DeComFL: K, the zeroth-order local steps. */
  numLocalSteps: number;
  batchSize: number;
  /** The run's initial trainable state; a DeComFL round starts only from the server's model with this digest. */
  initialStateSha256: string;
  /** FedProx's proximal coefficient; 0 for every other strategy. */
  proximalMu: number;
  /** DeComFL only: the zeroth-order settings the native round holds the server's round config to. */
  zerothOrder?: { smoothing: number; numPerturbations: number };
  /** Where the training data comes from: the recipe's fixture served by the run, or a snapshot on this device. */
  dataSource: 'FIXTURE' | 'LOCAL_SNAPSHOT';
  /**
   * First-order training in the contract's reproducible batch order (BATCH_ORDER_SEEDED_PERMUTATION_V1): one step per
   * batchSize minibatch, seeded by the contract's seed (0 when absent) as an exact decimal string. Absent otherwise,
   * and then the device trains its whole dataset as one batch, so the dataset must fit in one.
   */
  minibatch?: { seed: string };
  /** First-order Adam (fresh each round) at learningRate, with the contract's moment settings. Absent means SGD. */
  adam?: { beta1: number; beta2: number; epsilon: number };
  /**
   * The model's dropout layers: their rates in forward order, with masks drawn from DROPOUT_MASKS_SEEDED_V1 seeded by
   * the contract's seed (0 when absent) as an exact decimal string. Absent for a model without dropout.
   */
  dropout?: { rates: number[]; seed: string };
  /**
   * The model's training-mode BatchNorm layers in order: their channels, momentum and values per example. The native
   * round updates their running statistics by BATCH_NORM_RUNNING_STATS_V1 and federates them. Absent without BatchNorm.
   */
  batchNorm?: { features: number; momentum: number; valuesPerExample: number }[];
}

export type ContractDecision =
  | { kind: 'train'; contract: ExecutionContract; projection: ContractProjection }
  | { kind: 'wait' }
  | { kind: 'refuse'; code: ContractRefusalCode; message: string };

/** The device's ABI: the only one the app ships native code for. */
const DEVICE_ABI = 'arm64-v8a';

function refuse(code: ContractRefusalCode, message: string): ContractDecision {
  return { kind: 'refuse', code, message };
}

/**
 * Whether the phone may train this run, and with what. Every refusal names what the phone cannot do, so the user
 * is told the real reason rather than seeing a round fail later.
 */
export function decideOnContract(
  carrier: ContractCarrier,
  expected: { runId?: string; projectId?: string },
): ContractDecision {
  switch (carrier.contractState) {
    case undefined:
    case null:
      return refuse('CONTRACT_MISSING',
        'This server does not publish execution contracts. Update the server, or use a client that trains on '
        + 'the legacy run fields.');
    case 'PENDING':
      return { kind: 'wait' };
    case 'LEGACY_ONLY':
      return refuse('CONTRACT_LEGACY_ONLY',
        'This run started before execution contracts and cannot be joined by this app. Start a new run.');
    case 'UNAVAILABLE':
      return refuse('CONTRACT_UNAVAILABLE',
        'This run has no execution contract'
        + (carrier.contractUnavailableReason ? ` (${carrier.contractUnavailableReason})` : '')
        + ', so this app cannot train it.');
    case 'READY':
      break;
    default:
      return refuse('CONTRACT_INVALID',
        `This run reports an execution contract state this app does not understand (${carrier.contractState}).`);
  }
  if (!carrier.executionContract || !carrier.contractId) {
    return refuse('CONTRACT_INVALID', 'This run reports a ready execution contract but did not send it.');
  }
  let contract: ExecutionContract;
  try {
    contract = parseContractJson(JSON.stringify(carrier.executionContract));
  } catch (e) {
    if (e instanceof MalformedContractError) {
      return refuse('CONTRACT_INVALID', 'This run\'s execution contract could not be read.');
    }
    throw e;
  }
  const issues = validateContract(contract, {
    readerProtocolVersion: SERVER_PROTOCOL_VERSION,
    expectedRunId: expected.runId,
    expectedProjectId: expected.projectId,
  });
  if (issues.length > 0) {
    const named = issues
      .map(i => `${ContractIssueCodeSchema.value[i.code]?.name ?? i.code} at ${i.path || 'the contract'}`)
      .sort();
    return refuse('CONTRACT_INVALID', `This run's execution contract is not one this app accepts: ${named.join(', ')}.`);
  }
  return projectContract(contract, carrier.contractId);
}

/**
 * The capability layer: given a valid contract, whether this app's trainer executes exactly what it states, and the
 * settings it runs with. Exported so each refusal is testable on its own, including for runs the approved matrix
 * does not publish yet.
 */
export function projectContract(contract: ExecutionContract, contractId: string): ContractDecision {
  if (contract.workload.case !== 'modelTraining') {
    return refuse('CONTRACT_INVALID', 'This run\'s execution contract describes no model training.');
  }
  const training = contract.workload.value;
  const source = dataSourceRefusal(training);
  if (source) {
    return source;
  }
  if (contract.strategy === Strategy.DECOMFL) {
    return projectDeComFL(contract, contractId, training);
  }
  const strategy = FIRST_ORDER_STRATEGIES.get(contract.strategy);
  if (!strategy) {
    return refuse('UNSUPPORTED_STRATEGY',
      'This app trains only the first-order weight path published for FedAvg, FedOpt, Robust and FedProx runs; '
      + 'this run uses another strategy.');
  }
  if (strategy === 'FedProx' && training.fedproxMu === undefined) {
    return refuse('CONTRACT_INVALID', 'This FedProx run\'s execution contract states no proximal coefficient.');
  }
  if (training.updateProtocol !== UpdateProtocol.UPDATE_TRAINABLE_STATE_F32) {
    return refuse('UNSUPPORTED_UPDATE_PROTOCOL', 'This run expects an update this app does not produce.');
  }
  if (contract.security?.secureAggregation !== SecureAggregation.SECAGG_NONE) {
    return refuse('UNSUPPORTED_SECURITY', 'This run requires secure aggregation, which this app cannot perform.');
  }
  const local = training.localTraining;
  if (!local) {
    return refuse('CONTRACT_INVALID', 'This run\'s execution contract states no local training.');
  }
  const optimizer = unsupportedOptimizer(local);
  if (optimizer) {
    return refuse('UNSUPPORTED_OPTIMIZER', optimizer);
  }

  const dropout = unsupportedDropout(training);
  if (dropout) {
    return refuse('UNSUPPORTED_DROPOUT', dropout);
  }
  if (training.batchNorm.some(b => b.runningStats !== BatchNormStats.BATCH_NORM_RUNNING_STATS_V1)) {
    return refuse('UNSUPPORTED_BATCH_NORM', 'This run updates BatchNorm running statistics in a way this app cannot '
      + 'reproduce.');
  }
  // The native trainer takes one step per local epoch over the whole local dataset, so it can reproduce a contract
  // whose every epoch is a single batch, keeping the final batch. The dataset's size is checked against batchSize
  // when the data is staged (runTrainingLoop).
  if (local.dropLast !== false || local.maxLocalSteps !== undefined) {
    return refuse('UNSUPPORTED_BATCHING',
      'This run batches its local training in a way this app\'s trainer cannot reproduce.');
  }
  if (!portableCpuVariant(training.artifacts)) {
    return refuse('MISSING_CPU_ARTIFACT', `This run has no portable CPU model for ${DEVICE_ABI} devices.`);
  }
  const seed = (contract.seed ?? 0n).toString();
  const adam = local.optimizer.case === 'adam' ? local.optimizer.value : undefined;
  return {
    kind: 'train',
    contract,
    projection: {
      contractId,
      strategy,
      learningRate: local.optimizer.case === 'sgd' || local.optimizer.case === 'adam'
        ? local.optimizer.value.learningRate : 0,
      numLocalSteps: local.localEpochs,
      batchSize: local.batchSize,
      initialStateSha256: training.initialStateSha256,
      proximalMu: training.fedproxMu ?? 0,
      dataSource: dataSourceOf(training),
      ...(local.batchOrder === BatchOrder.SEEDED_PERMUTATION_V1 ? { minibatch: { seed } } : {}),
      ...(adam ? { adam: { beta1: adam.beta1, beta2: adam.beta2, epsilon: adam.epsilon } } : {}),
      ...(training.dropout.length > 0 ? { dropout: { rates: training.dropout.map(d => d.rate), seed } } : {}),
      ...(training.batchNorm.length > 0 ? { batchNorm: training.batchNorm.map(b => ({
        features: b.numFeatures, momentum: b.momentum, valuesPerExample: b.valuesPerExample })) } : {}),
    },
  };
}

/** Why this app cannot draw the contract's dropout masks, or undefined when it can (or the model has no dropout). */
function unsupportedDropout(training: ModelTraining): string | undefined {
  if (training.dropout.some(d => d.masks !== DropoutMasks.SEEDED_V1)) {
    return 'This run draws dropout masks in a way this app cannot reproduce.';
  }
  return undefined;
}

/**
 * Where the run's training data comes from. A fixture run trains the recipe's committed data served by the run's
 * server: acceptable for development and demos, refused by a release build, whose training data must be the user's
 * own. A run on the user's own data trains a dataset snapshot the user binds at join (runTrainingLoop checks it).
 */
function dataSourceRefusal(training: ModelTraining): ContractDecision | undefined {
  const source = training.data?.source;
  if (source === DataSource.FIXTURE) {
    return __DEV__ ? undefined : refuse('FIXTURE_DATA_REFUSED',
      'This run trains on server-supplied test data, which a release build does not do.');
  }
  if (source === DataSource.LOCAL_SNAPSHOT) {
    return undefined;
  }
  return refuse('CONTRACT_INVALID', 'This run\'s execution contract does not say where its training data comes from.');
}

function dataSourceOf(training: ModelTraining): 'FIXTURE' | 'LOCAL_SNAPSHOT' {
  return training.data?.source === DataSource.LOCAL_SNAPSHOT ? 'LOCAL_SNAPSHOT' : 'FIXTURE';
}

/**
 * DeComFL: zeroth-order training whose update is gradient scalars. The native round computes the forward
 * difference only, draws perturbations with the generator that byte-matches torch.randn, and trains the staged
 * batch whole; anything else the contract states is refused.
 */
function projectDeComFL(contract: ExecutionContract, contractId: string, training: ModelTraining): ContractDecision {
  if (training.updateProtocol !== UpdateProtocol.UPDATE_DECOMFL_SCALAR) {
    return refuse('UNSUPPORTED_UPDATE_PROTOCOL', 'This DeComFL run expects an update this app does not produce.');
  }
  if (contract.security?.secureAggregation === SecureAggregation.SECAGG_LIGHTSECAGG_SCALAR) {
    const maskingReady =
      typeof isNativeCoreAvailable === 'function'
      && isNativeCoreAvailable()
      && typeof isNativeSecAggMaskingSupported === 'function'
      && isNativeSecAggMaskingSupported();
    if (!maskingReady) {
      return refuse('UNSUPPORTED_SECURITY', 'This run requires secure aggregation, which this app cannot perform.');
    }
  } else if (contract.security?.secureAggregation !== SecureAggregation.SECAGG_NONE) {
    return refuse('UNSUPPORTED_SECURITY', 'This run requires secure aggregation, which this app cannot perform.');
  }
  const local = training.localTraining;
  if (!local) {
    return refuse('CONTRACT_INVALID', 'This run\'s execution contract states no local training.');
  }
  if (local.optimizer.case !== 'zerothOrderSgd') {
    return refuse('UNSUPPORTED_OPTIMIZER', 'This DeComFL run does not state zeroth-order training.');
  }
  if (training.dropout.length > 0) {
    return refuse('UNSUPPORTED_DROPOUT', 'This DeComFL run states dropout, which this app\'s zeroth-order training '
      + 'draws no masks for.');
  }
  if (training.batchNorm.length > 0) {
    return refuse('UNSUPPORTED_BATCH_NORM', 'This DeComFL run trains BatchNorm, whose running statistics this app\'s '
      + 'zeroth-order training does not update.');
  }
  const zo = local.optimizer.value;
  if (zo.estimator !== GradientEstimator.ESTIMATOR_FORWARD) {
    return refuse('UNSUPPORTED_OPTIMIZER', 'This run uses a gradient estimator this app does not implement; it '
      + 'computes the forward difference only.');
  }
  if (zo.rng !== PerturbationRng.RNG_TORCH_CPU_RANDN_F32) {
    return refuse('UNSUPPORTED_OPTIMIZER', 'This run draws perturbations with a generator this app does not have.');
  }
  if (local.dropLast !== false) {
    return refuse('UNSUPPORTED_BATCHING',
      'This run batches its local training in a way this app\'s trainer cannot reproduce.');
  }
  if (contract.recipe === Recipe.CNN && (local.batchSize !== 32 || local.batchOrder !== BatchOrder.SEQUENTIAL)) {
    return refuse('UNSUPPORTED_BATCHING', 'CNN DeComFL requires one sequential batch of at most 32 local images.');
  }
  if (!portableCpuVariant(training.artifacts)) {
    return refuse('MISSING_CPU_ARTIFACT', `This run has no portable CPU model for ${DEVICE_ABI} devices.`);
  }
  return {
    kind: 'train',
    contract,
    projection: {
      contractId,
      strategy: 'DeComFL',
      learningRate: zo.learningRate,
      numLocalSteps: zo.numLocalSteps,
      batchSize: local.batchSize,
      initialStateSha256: training.initialStateSha256,
      proximalMu: 0,
      dataSource: dataSourceOf(training),
      zerothOrder: { smoothing: zo.smoothing, numPerturbations: zo.numPerturbations },
    },
  };
}

/** Why this app's trainer cannot run the contract's optimizer, or undefined when it can. */
function unsupportedOptimizer(local: LocalTraining): string | undefined {
  if (local.optimizer.case === 'sgd') {
    const sgd = local.optimizer.value;
    if (sgd.momentum !== 0 || sgd.dampening !== 0 || sgd.weightDecay !== 0 || sgd.nesterov !== false) {
      return 'This run trains with SGD settings this app implements no state for (momentum, dampening, weight '
        + 'decay or Nesterov).';
    }
  } else if (local.optimizer.case === 'adam') {
    const adam = local.optimizer.value;
    if ((adam.weightDecay ?? 0) !== 0 || adam.amsgrad === true) {
      return 'This run trains with Adam settings this app does not implement (weight decay or AMSGrad).';
    }
  } else {
    return `This run trains with ${local.optimizer.case ?? 'no'} optimizer; this app implements SGD and Adam.`;
  }
  if (local.gradientClipNorm !== undefined) {
    return 'This run clips gradients, which this app does not implement.';
  }
  if (local.resetOptimizerEachRound !== true) {
    return 'This run carries optimizer state between rounds, which this app does not implement.';
  }
  return undefined;
}

function portableCpuVariant(variants: readonly ArtifactVariant[]): ArtifactVariant | undefined {
  return variants.find(v => v.backend === ArtifactBackend.BACKEND_EXECUTORCH_CPU && v.abi === DEVICE_ABI);
}

/** The model programs the phone downloads: the portable CPU variant's files, with their digests and sizes. */
export function contractPrograms(contract: ExecutionContract): ContractProgram[] {
  if (contract.workload.case !== 'modelTraining') {
    return [];
  }
  const variant = portableCpuVariant(contract.workload.value.artifacts);
  return (variant?.files ?? []).map(f => ({
    relativePath: f.relativePath, sha256: f.sha256, byteSize: Number(f.byteSize),
  }));
}

/** What a staged bundle carries, as far as the contract binds it. */
export interface StagedBundleFacts {
  lossSha256: string;
  inferSha256: string;
  trainableSha256?: string;
  paramLayout: { name: string; shape: number[] }[];
}

/**
 * What the staged bundle has that the contract did not bind: each program whose digest differs from the contract's,
 * and the layout when it is not the contract's trainable layout. Empty means the bundle is the contract's.
 */
export function checkBundleAgainstContract(contract: ExecutionContract, bundle: StagedBundleFacts): string[] {
  if (contract.workload.case !== 'modelTraining') {
    return ['model training'];
  }
  const training = contract.workload.value;
  const variant = portableCpuVariant(training.artifacts);
  const digests = new Map((variant?.files ?? []).map(f => [f.relativePath, f.sha256]));
  const mismatched: string[] = [];
  for (const [name, staged] of [['loss.pte', bundle.lossSha256], ['infer.pte', bundle.inferSha256],
    ['trainable.pte', bundle.trainableSha256]] as const) {
    if (digests.get(name) !== staged) {
      mismatched.push(name);
    }
  }
  // The federated state: the trainable tensors, then each training-mode BatchNorm layer's running mean and variance.
  const runningStats = training.batchNorm.flatMap(b => [`${b.module}.running_mean:${b.numFeatures}`,
    `${b.module}.running_var:${b.numFeatures}`]);
  const stated = [...training.trainable.map(t => `${t.name}:${t.shape.join(',')}`), ...runningStats].join('|');
  const staged = bundle.paramLayout.map(p => `${p.name}:${p.shape.join(',')}`).join('|');
  if (stated !== staged) {
    mismatched.push('trainable parameter layout');
  }
  return mismatched;
}
