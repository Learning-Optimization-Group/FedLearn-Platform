import { describe, it, expect, vi, beforeEach } from 'vitest';
import { render, screen, fireEvent, within, waitFor } from '@testing-library/react';
import { StartProjectModal } from './StartProjectModal';
import {
  fetchModelRecipes,
  fetchStrategies,
  type ModelRecipe,
  type Project,
  type StrategyCapability,
} from '../../services/apiServices';

vi.mock('../../services/apiServices', async (importOriginal) => ({
  ...(await importOriginal<typeof import('../../services/apiServices')>()),
  fetchModelRecipes: vi.fn(),
  fetchStrategies: vi.fn(),
}));

const TINYNET: ModelRecipe = {
  key: 'TINYNET_GOLDEN', displayName: 'TinyNet', inputKind: 'vector', classes: ['c0', 'c1', 'c2'],
  baseModels: ['tinynet_golden'], optimizers: ['SGD'], supportedArms: ['FULL'],
  supportedDataSources: ['FIXTURE', 'LOCAL_SNAPSHOT'],
};
const CNN: ModelRecipe = {
  key: 'CNN', displayName: 'CNN', inputKind: 'image', classes: [], baseModels: [], optimizers: [],
};

beforeEach(() => {
  vi.mocked(fetchModelRecipes).mockReset().mockResolvedValue({ data: [CNN, TINYNET] } as never);
  vi.mocked(fetchStrategies).mockReset().mockResolvedValue({ data: [] } as never);
});

const PROJECT: Project = {
  id: 'p1',
  name: 'Fraud model',
  modelType: 'CNN',
  modelName: 'net',
  optimizer: 'Adam',
  status: 'CREATED',
};

it('starts NIH only on participant data with its approved strategies', async () => {
  const onSubmit = vi.fn().mockResolvedValue(undefined);
  render(<StartProjectModal isOpen project={{...PROJECT, modelType:'NIH_PNEUMONIA_CNN'}} onClose={vi.fn()} onSubmit={onSubmit} />);
  const values = screen.getAllByRole('option').map(o => (o as HTMLOptionElement).value);
  expect(values).toContain('FedAvg');
  expect(values).toContain('Robust');
  expect(values).not.toContain('DeComFL');
  expect(values).not.toContain('FIXTURE');
  fireEvent.click(screen.getByRole('button', {name:/start training/i}));
  await waitFor(() => expect(onSubmit).toHaveBeenCalledWith('p1', {
    strategy:'FedAvg',numRounds:5,minClients:2,dataSource:'LOCAL_SNAPSHOT',
  }));
});

it('starts XGBoost with tree aggregation and local data while keeping the cohort fixed', async () => {
  const onSubmit = vi.fn().mockResolvedValue(undefined);
  render(<StartProjectModal isOpen project={{...PROJECT, modelType:'XGBOOST'}} onClose={vi.fn()} onSubmit={onSubmit} />);
  const values = screen.getAllByRole('option').map(o => (o as HTMLOptionElement).value);
  expect(values).toContain('XgbBagging');
  expect(values).not.toContain('FedAvg');
  fireEvent.click(screen.getByRole('button', {name:/start training/i}));
  await waitFor(() => expect(onSubmit).toHaveBeenCalledWith('p1', {
    strategy:'XgbBagging',numRounds:5,minClients:2,dataSource:'LOCAL_SNAPSHOT',
  }));
});

/** The shape axios errors take when the backend returns a message body. */
function backendError(message: string): Error {
  return Object.assign(new Error(message), {
    isAxiosError: true,
    response: { data: { message } },
  });
}

// FE-4: a failed start must keep the modal open and surface the backend detail
// inline — not close silently or swallow the error behind the route beneath.
describe('StartProjectModal — start failures stay visible (FE-4)', () => {
  it('keeps the modal open and shows the backend detail inline when starting fails', async () => {
    const onSubmit = vi.fn().mockRejectedValue(
      backendError('No free port available in the 50000-50010 range.'),
    );
    const onClose = vi.fn();
    render(<StartProjectModal isOpen project={PROJECT} onClose={onClose} onSubmit={onSubmit} />);

    fireEvent.click(screen.getByRole('button', { name: /start training/i }));

    const dialog = await screen.findByRole('dialog');
    expect(
      await within(dialog).findByText('No free port available in the 50000-50010 range.'),
    ).toBeInTheDocument();
    // Still open, not closed/swallowed: the form and its submit are still there.
    expect(onClose).not.toHaveBeenCalled();
    expect(within(dialog).getByRole('button', { name: /start training/i })).toBeEnabled();
  });

  it('falls back to a readable message when the failure carries no backend detail', async () => {
    const onSubmit = vi.fn().mockRejectedValue(new Error('network down'));
    const onClose = vi.fn();
    render(<StartProjectModal isOpen project={PROJECT} onClose={onClose} onSubmit={onSubmit} />);

    fireEvent.click(screen.getByRole('button', { name: /start training/i }));

    expect(await screen.findByText('Could not start training. Please try again.')).toBeInTheDocument();
    expect(onClose).not.toHaveBeenCalled();
  });
});

// FR-11 / UI exposure: the strategy picker offers the strategies that run end-to-end when selected.
describe('StartProjectModal — strategy options', () => {
  it('offers every end-to-end strategy including FedProx (FR-32)', () => {
    render(<StartProjectModal isOpen project={PROJECT} onClose={vi.fn()} onSubmit={vi.fn()} />);
    const dialog = screen.getByRole('dialog');
    const values = within(dialog)
      .getAllByRole('option')
      .map((o) => (o as HTMLOptionElement).value);
    expect(values).toEqual(
      expect.arrayContaining(['FedAvg', 'FedProx', 'DeComFL', 'FedOpt', 'ADFedAdam', 'Robust', 'FoT']),
    );
    // FR-32: FedProx is now exposed — the production client honors its proximal term.
    expect(values).toContain('FedProx');
    // FR-25: ADFedAdam is now exposed to eliminate causal optimizer drag.
    expect(values).toContain('ADFedAdam');
  });
});

// Robust aggregation rule. The picker appears only for the Robust method and shows exactly the one
// parameter each rule reads. Robust fields must never be sent for another method: the backend rejects
// them there rather than silently ignoring them, so a user who tried Robust and switched back would
// otherwise get an error for a field they can no longer see.
describe('StartProjectModal — robust aggregation rule', () => {
  const FRACTION = 'Share of devices that may be malicious';
  const TRIM = 'Share trimmed from each end';
  const TAU = 'Clipping radius';
  const PARAM_LABELS = [FRACTION, TRIM, TAU];

  const chooseStrategy = (value: string) =>
    fireEvent.change(screen.getByLabelText('Training method'), { target: { value } });
  const chooseRule = (value: string) =>
    fireEvent.change(screen.getByLabelText('Aggregation rule'), { target: { value } });

  it('offers the rule picker only for the Robust method, with every server-side rule', () => {
    render(<StartProjectModal isOpen project={PROJECT} onClose={vi.fn()} onSubmit={vi.fn()} />);
    expect(screen.queryByLabelText('Aggregation rule')).not.toBeInTheDocument();

    chooseStrategy('Robust');
    const values = within(screen.getByLabelText('Aggregation rule'))
      .getAllByRole('option')
      .map((o) => (o as HTMLOptionElement).value);
    expect(values).toEqual(['MEDIAN', 'TRIMMED_MEAN', 'KRUM', 'MULTI_KRUM', 'BULYAN', 'CENTERED_CLIP']);
  });

  it.each([
    ['MEDIAN', [] as string[]],
    ['TRIMMED_MEAN', [TRIM]],
    ['KRUM', [FRACTION]],
    ['MULTI_KRUM', [FRACTION]],
    ['BULYAN', [FRACTION]],
    ['CENTERED_CLIP', [TAU]],
  ])('%s shows exactly the parameter it uses', (rule, expected) => {
    render(<StartProjectModal isOpen project={PROJECT} onClose={vi.fn()} onSubmit={vi.fn()} />);
    chooseStrategy('Robust');
    chooseRule(rule);
    for (const label of PARAM_LABELS) {
      if (expected.includes(label)) {
        expect(screen.getByLabelText(label)).toBeInTheDocument();
      } else {
        expect(screen.queryByLabelText(label)).not.toBeInTheDocument();
      }
    }
  });

  it('submits the chosen rule with its parameter', async () => {
    const onSubmit = vi.fn().mockResolvedValue(undefined);
    render(<StartProjectModal isOpen project={PROJECT} onClose={vi.fn()} onSubmit={onSubmit} />);
    chooseStrategy('Robust');
    chooseRule('BULYAN');
    fireEvent.change(screen.getByLabelText(FRACTION), { target: { value: '0.2' } });
    fireEvent.change(screen.getByLabelText('Devices needed to start'), { target: { value: '20' } });
    fireEvent.click(screen.getByRole('button', { name: /start training/i }));

    await waitFor(() => expect(onSubmit).toHaveBeenCalled());
    expect(onSubmit).toHaveBeenCalledWith('p1', {
      strategy: 'Robust', numRounds: 5, minClients: 20, robustMethod: 'BULYAN', byzantineFraction: 0.2,
    });
  });

  it('sends only the rule for median, which reads no parameter', async () => {
    const onSubmit = vi.fn().mockResolvedValue(undefined);
    render(<StartProjectModal isOpen project={PROJECT} onClose={vi.fn()} onSubmit={onSubmit} />);
    chooseStrategy('Robust');
    chooseRule('MEDIAN');
    fireEvent.click(screen.getByRole('button', { name: /start training/i }));

    await waitFor(() => expect(onSubmit).toHaveBeenCalled());
    expect(onSubmit).toHaveBeenCalledWith('p1', {
      strategy: 'Robust', numRounds: 5, minClients: 2, robustMethod: 'MEDIAN',
    });
  });

  it('sends no robust fields after switching back to another method', async () => {
    const onSubmit = vi.fn().mockResolvedValue(undefined);
    render(<StartProjectModal isOpen project={PROJECT} onClose={vi.fn()} onSubmit={onSubmit} />);
    chooseStrategy('Robust');
    chooseRule('KRUM');
    fireEvent.change(screen.getByLabelText(FRACTION), { target: { value: '0.1' } });
    chooseStrategy('FedAvg');
    fireEvent.click(screen.getByRole('button', { name: /start training/i }));

    await waitFor(() => expect(onSubmit).toHaveBeenCalled());
    const [, config] = onSubmit.mock.calls[0];
    expect(Object.keys(config).sort()).toEqual(['minClients', 'numRounds', 'strategy']);
  });
});

// Secure aggregation. Offered only for DeComFL, because masking exists only on DeComFL's gradient-scalar
// channel; on any other method the server flag would do nothing. The threshold appears only when it is on, and
// the dialog says plainly that phones cannot join a secure run yet.
describe('StartProjectModal — secure aggregation', () => {
  const SECURE = 'Secure aggregation';
  const THRESHOLD = 'Devices needed to rebuild the sum';

  const chooseStrategy = (value: string) =>
    fireEvent.change(screen.getByLabelText('Training method'), { target: { value } });
  const setSecure = (value: 'on' | 'off') =>
    fireEvent.change(screen.getByLabelText(SECURE), { target: { value } });
  const submit = () => fireEvent.click(screen.getByRole('button', { name: /start training/i }));

  it('is offered only for the DeComFL method', () => {
    render(<StartProjectModal isOpen project={PROJECT} onClose={vi.fn()} onSubmit={vi.fn()} />);
    expect(screen.queryByLabelText(SECURE)).not.toBeInTheDocument();
    chooseStrategy('Robust');
    expect(screen.queryByLabelText(SECURE)).not.toBeInTheDocument();
    chooseStrategy('DeComFL');
    expect(screen.getByLabelText(SECURE)).toBeInTheDocument();
  });

  it('shows the threshold only once it is on, and warns that phones cannot join', () => {
    render(<StartProjectModal isOpen project={PROJECT} onClose={vi.fn()} onSubmit={vi.fn()} />);
    chooseStrategy('DeComFL');
    expect(screen.queryByLabelText(THRESHOLD)).not.toBeInTheDocument();
    setSecure('on');
    expect(screen.getByLabelText(THRESHOLD)).toBeInTheDocument();
    expect(screen.getByText(/phones can.?t join/i)).toBeInTheDocument();
  });

  it('submits secure aggregation with its threshold', async () => {
    const onSubmit = vi.fn().mockResolvedValue(undefined);
    render(<StartProjectModal isOpen project={PROJECT} onClose={vi.fn()} onSubmit={onSubmit} />);
    chooseStrategy('DeComFL');
    setSecure('on');
    fireEvent.change(screen.getByLabelText(THRESHOLD), { target: { value: '3' } });
    fireEvent.change(screen.getByLabelText('Devices needed to start'), { target: { value: '5' } });
    submit();

    await waitFor(() => expect(onSubmit).toHaveBeenCalled());
    expect(onSubmit).toHaveBeenCalledWith('p1', {
      strategy: 'DeComFL', numRounds: 5, minClients: 5, secureAggregation: true, secureAggThreshold: 3,
    });
  });

  it('sends no secure-aggregation fields while it is off', async () => {
    const onSubmit = vi.fn().mockResolvedValue(undefined);
    render(<StartProjectModal isOpen project={PROJECT} onClose={vi.fn()} onSubmit={onSubmit} />);
    chooseStrategy('DeComFL');
    submit();

    await waitFor(() => expect(onSubmit).toHaveBeenCalled());
    expect(Object.keys(onSubmit.mock.calls[0][1]).sort()).toEqual(['minClients', 'numRounds', 'strategy']);
  });

  it('sends no secure-aggregation fields after switching to another method', async () => {
    const onSubmit = vi.fn().mockResolvedValue(undefined);
    render(<StartProjectModal isOpen project={PROJECT} onClose={vi.fn()} onSubmit={onSubmit} />);
    chooseStrategy('DeComFL');
    setSecure('on');
    chooseStrategy('FedAvg');
    submit();

    await waitFor(() => expect(onSubmit).toHaveBeenCalled());
    expect(Object.keys(onSubmit.mock.calls[0][1]).sort()).toEqual(['minClients', 'numRounds', 'strategy']);
  });
});

// Devices per round. A round finishes as soon as this many devices report, and can still finish with as few as
// "Devices needed to start" if some drop out. It follows that minimum until changed, and is sent only when larger.
describe('StartProjectModal — devices per round', () => {
  const PER_ROUND = 'Devices per round';
  const MIN = 'Devices needed to start';
  const chooseStrategy = (value: string) =>
    fireEvent.change(screen.getByLabelText('Training method'), { target: { value } });
  const submit = () => fireEvent.click(screen.getByRole('button', { name: /start training/i }));

  it('follows the minimum until changed, and then sends nothing extra', async () => {
    const onSubmit = vi.fn().mockResolvedValue(undefined);
    render(<StartProjectModal isOpen project={PROJECT} onClose={vi.fn()} onSubmit={onSubmit} />);
    fireEvent.change(screen.getByLabelText(MIN), { target: { value: '4' } });
    expect(screen.getByLabelText(PER_ROUND)).toHaveValue(4);
    submit();

    await waitFor(() => expect(onSubmit).toHaveBeenCalled());
    expect(Object.keys(onSubmit.mock.calls[0][1]).sort()).toEqual(['minClients', 'numRounds', 'strategy']);
  });

  it('sends a round size above the minimum', async () => {
    const onSubmit = vi.fn().mockResolvedValue(undefined);
    render(<StartProjectModal isOpen project={PROJECT} onClose={vi.fn()} onSubmit={onSubmit} />);
    fireEvent.change(screen.getByLabelText(MIN), { target: { value: '3' } });
    fireEvent.change(screen.getByLabelText(PER_ROUND), { target: { value: '5' } });
    submit();

    await waitFor(() => expect(onSubmit).toHaveBeenCalled());
    expect(onSubmit).toHaveBeenCalledWith('p1', { strategy: 'FedAvg', numRounds: 5, minClients: 3, clientsPerRound: 5 });
  });

  it('lets the secure-aggregation threshold go up to the round size', async () => {
    const onSubmit = vi.fn().mockResolvedValue(undefined);
    render(<StartProjectModal isOpen project={PROJECT} onClose={vi.fn()} onSubmit={onSubmit} />);
    chooseStrategy('DeComFL');
    fireEvent.change(screen.getByLabelText(MIN), { target: { value: '3' } });
    fireEvent.change(screen.getByLabelText(PER_ROUND), { target: { value: '5' } });
    fireEvent.change(screen.getByLabelText('Secure aggregation'), { target: { value: 'on' } });
    const threshold = screen.getByLabelText('Devices needed to rebuild the sum');
    expect(threshold).toHaveAttribute('max', '5');
    fireEvent.change(threshold, { target: { value: '4' } });
    submit();

    await waitFor(() => expect(onSubmit).toHaveBeenCalled());
    expect(onSubmit).toHaveBeenCalledWith('p1', {
      strategy: 'DeComFL', numRounds: 5, minClients: 3, clientsPerRound: 5, secureAggregation: true, secureAggThreshold: 4,
    });
  });

  it('is not offered for text federation, which has no rounds of devices', () => {
    render(<StartProjectModal isOpen project={PROJECT} onClose={vi.fn()} onSubmit={vi.fn()} />);
    expect(screen.getByLabelText(PER_ROUND)).toBeInTheDocument();
    chooseStrategy('FoT');
    expect(screen.queryByLabelText(PER_ROUND)).not.toBeInTheDocument();
  });
});

// Training data. A run can train on each phone's own dataset only where the project's recipe says so: that recipe
// has an on-device plan telling a phone what data to bring. Only phones train on their own data, and phones cannot
// join a secure run yet, so the two are never offered together.
describe('StartProjectModal — training data', () => {
  const DATA = 'Training data';
  const TINY_PROJECT: Project = { ...PROJECT, modelType: 'TINYNET_GOLDEN', modelName: 'tinynet_golden' };
  const submit = () => fireEvent.click(screen.getByRole('button', { name: /start training/i }));

  it('is offered for a recipe that trains on participants\' own data', async () => {
    render(<StartProjectModal isOpen project={TINY_PROJECT} onClose={vi.fn()} onSubmit={vi.fn()} />);
    expect(await screen.findByLabelText(DATA)).toBeInTheDocument();
  });

  it('is not offered for a recipe that trains only on its fixture data', async () => {
    render(<StartProjectModal isOpen project={PROJECT} onClose={vi.fn()} onSubmit={vi.fn()} />);
    await waitFor(() => expect(fetchModelRecipes).toHaveBeenCalled());
    expect(screen.queryByLabelText(DATA)).not.toBeInTheDocument();
  });

  it('is not offered when the catalog cannot be loaded', async () => {
    vi.mocked(fetchModelRecipes).mockRejectedValue(new Error('down'));
    render(<StartProjectModal isOpen project={TINY_PROJECT} onClose={vi.fn()} onSubmit={vi.fn()} />);
    await waitFor(() => expect(fetchModelRecipes).toHaveBeenCalled());
    expect(screen.queryByLabelText(DATA)).not.toBeInTheDocument();
  });

  it('submits a run on each phone\'s own dataset', async () => {
    const onSubmit = vi.fn().mockResolvedValue(undefined);
    render(<StartProjectModal isOpen project={TINY_PROJECT} onClose={vi.fn()} onSubmit={onSubmit} />);
    fireEvent.change(await screen.findByLabelText(DATA), { target: { value: 'LOCAL_SNAPSHOT' } });
    submit();

    await waitFor(() => expect(onSubmit).toHaveBeenCalled());
    expect(onSubmit).toHaveBeenCalledWith('p1', {
      strategy: 'FedAvg', numRounds: 5, minClients: 2, dataSource: 'LOCAL_SNAPSHOT',
    });
  });

  it('sends no data source for the built-in sample data, which is the server default', async () => {
    const onSubmit = vi.fn().mockResolvedValue(undefined);
    render(<StartProjectModal isOpen project={TINY_PROJECT} onClose={vi.fn()} onSubmit={onSubmit} />);
    await screen.findByLabelText(DATA);
    submit();

    await waitFor(() => expect(onSubmit).toHaveBeenCalled());
    expect(Object.keys(onSubmit.mock.calls[0][1]).sort()).toEqual(['minClients', 'numRounds', 'strategy']);
  });

  it('does not offer secure aggregation on participants\' own data', async () => {
    const onSubmit = vi.fn().mockResolvedValue(undefined);
    render(<StartProjectModal isOpen project={TINY_PROJECT} onClose={vi.fn()} onSubmit={onSubmit} />);
    fireEvent.change(screen.getByLabelText('Training method'), { target: { value: 'DeComFL' } });
    fireEvent.change(screen.getByLabelText('Secure aggregation'), { target: { value: 'on' } });
    fireEvent.change(await screen.findByLabelText(DATA), { target: { value: 'LOCAL_SNAPSHOT' } });
    expect(screen.queryByLabelText('Secure aggregation')).not.toBeInTheDocument();
    submit();

    await waitFor(() => expect(onSubmit).toHaveBeenCalled());
    expect(onSubmit.mock.calls[0][1]).not.toHaveProperty('secureAggregation');
    expect(onSubmit.mock.calls[0][1]).toMatchObject({ dataSource: 'LOCAL_SNAPSHOT' });
  });

  it('is not offered for text federation', async () => {
    render(<StartProjectModal isOpen project={TINY_PROJECT} onClose={vi.fn()} onSubmit={vi.fn()} />);
    await screen.findByLabelText(DATA);
    fireEvent.change(screen.getByLabelText('Training method'), { target: { value: 'FoT' } });
    expect(screen.queryByLabelText(DATA)).not.toBeInTheDocument();
  });
});


it('submits adaptive server settings and drops them after switching methods', async () => {
  const onSubmit = vi.fn().mockResolvedValue(undefined);
  render(<StartProjectModal isOpen project={PROJECT} onClose={vi.fn()} onSubmit={onSubmit} />);
  fireEvent.change(screen.getByRole('combobox'), {target:{value:'FedOpt'}});
  fireEvent.change(screen.getByLabelText('Server learning rate'), {target:{value:'0.01'}});
  fireEvent.click(screen.getByRole('button', {name:/start training/i}));
  await waitFor(() => expect(onSubmit).toHaveBeenCalledWith('p1', expect.objectContaining({
    fedOpt:{variant:'adam',serverLearningRate:0.01},
  })));
  fireEvent.click(screen.getByRole('button', {name:/start training/i}));
  await waitFor(() => expect(onSubmit).toHaveBeenCalledTimes(2));
  expect(onSubmit.mock.calls[1][1]).not.toHaveProperty('fedOpt');
});

it('submits ADFedAdam with centered clipping tau and serverLearningRate', async () => {
  const onSubmit = vi.fn().mockResolvedValue(undefined);
  render(<StartProjectModal isOpen project={PROJECT} onClose={vi.fn()} onSubmit={onSubmit} />);
  fireEvent.change(screen.getByRole('combobox'), {target:{value:'ADFedAdam'}});
  fireEvent.change(screen.getByLabelText('Clipping radius (τ)'), {target:{value:'0.5'}});
  fireEvent.change(screen.getByLabelText('Server learning rate'), {target:{value:'0.25'}});
  fireEvent.click(screen.getByRole('button', {name:/start training/i}));
  await waitFor(() => expect(onSubmit).toHaveBeenCalledWith('p1', expect.objectContaining({
    strategy: 'ADFedAdam',
    centeredClipTau: 0.5,
    serverLearningRate: 0.25,
  })));
});

describe('StartProjectModal — /api/strategies catalog and Robust+DP gating (M5)', () => {
  const DP_PROJECT: Project = {
    ...PROJECT,
    regulated: true,
    dpEnabled: true,
    dpTargetEpsilon: 6,
    dpDelta: 0.00001,
    dpClipNorm: 1.5,
  };

  const CATALOG: StrategyCapability[] = [
    {
      key: 'FedAvg',
      label: 'FedAvg (from catalog)',
      description: 'Averaging',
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
      label: 'FedProx (from catalog)',
      description: 'Proximal',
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
      key: 'Robust',
      label: 'Robust (from catalog)',
      description: 'Byzantine robust',
      supportsDP: true,
      robustMethods: ['MEDIAN', 'TRIMMED_MEAN', 'CENTERED_CLIP'],
      robustMethodsAllowedForDp: ['TRIMMED_MEAN', 'CENTERED_CLIP'],
      dpAccountants: ['rdp', 'gdp'],
      dpAdjacencies: ['replace_one', 'add_remove'],
      supportsSecAgg: false,
      supportsClientsPerRound: true,
      asynchronous: false,
      userSelectable: true,
      requiredModelTypes: [],
      hyperparameters: ['robustMethod', 'trimRatio', 'centeredClipTau'],
    },
    {
      key: 'FedLoRA',
      label: 'FedLoRA hidden',
      description: 'LoRA only',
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
  ];

  it('loads userSelectable strategies from /api/strategies and hides non-selectable entries', async () => {
    vi.mocked(fetchStrategies).mockResolvedValue({ data: CATALOG } as never);
    render(<StartProjectModal isOpen project={PROJECT} onClose={vi.fn()} onSubmit={vi.fn()} />);

    expect(await screen.findByRole('option', { name: 'FedAvg (from catalog)' })).toBeInTheDocument();
    expect(screen.getByRole('option', { name: 'Robust (from catalog)' })).toBeInTheDocument();
    expect(screen.queryByRole('option', { name: 'FedLoRA hidden' })).not.toBeInTheDocument();
  });

  it('falls back to static strategies when /api/strategies rejects', async () => {
    vi.mocked(fetchStrategies).mockRejectedValue(new Error('catalog offline'));
    render(<StartProjectModal isOpen project={PROJECT} onClose={vi.fn()} onSubmit={vi.fn()} />);

    await waitFor(() => expect(fetchStrategies).toHaveBeenCalled());
    expect(screen.getByRole('option', { name: /Standard — averages everyone/i })).toBeInTheDocument();
  });

  it('blocks non-DP strategies and unapproved Robust rules under Central DP, while allowing TRIMMED_MEAN and CENTERED_CLIP', async () => {
    vi.mocked(fetchStrategies).mockResolvedValue({ data: CATALOG } as never);
    const onSubmit = vi.fn().mockResolvedValue(undefined);
    render(<StartProjectModal isOpen project={DP_PROJECT} onClose={vi.fn()} onSubmit={onSubmit} />);

    await screen.findByRole('option', { name: 'Robust (from catalog)' });
    const startBtn = screen.getByRole('button', { name: /start training/i });

    // Non-DP strategy (FedProx) shows refusal and disables submit.
    fireEvent.change(screen.getByLabelText('Training method'), { target: { value: 'FedProx' } });
    expect(screen.getByRole('alert')).toHaveTextContent(/Central DP is not supported for FedProx/i);
    expect(startBtn).toBeDisabled();

    // Robust defaults to MEDIAN, which is refused for Central DP.
    fireEvent.change(screen.getByLabelText('Training method'), { target: { value: 'Robust' } });
    expect(screen.getByRole('alert')).toHaveTextContent(/Central DP is refused for MEDIAN/i);
    expect(startBtn).toBeDisabled();

    // CENTERED_CLIP supports both replace_one and add_remove adjacency.
    fireEvent.change(screen.getByLabelText('Aggregation rule'), { target: { value: 'CENTERED_CLIP' } });
    expect(screen.queryByRole('alert')).not.toBeInTheDocument();
    expect(startBtn).toBeEnabled();
    expect(screen.getByLabelText('DP adjacency')).toHaveValue('replace_one');
    expect(within(screen.getByLabelText('DP adjacency')).getByRole('option', { name: 'add_remove' })).toBeInTheDocument();
    fireEvent.change(screen.getByLabelText('DP adjacency'), { target: { value: 'add_remove' } });

    // Switching from CENTERED_CLIP (add_remove) to TRIMMED_MEAN resets dpAdjacency to replace_one and hides add_remove.
    fireEvent.change(screen.getByLabelText('Aggregation rule'), { target: { value: 'TRIMMED_MEAN' } });
    expect(screen.getByLabelText('DP adjacency')).toHaveValue('replace_one');
    expect(within(screen.getByLabelText('DP adjacency')).queryByRole('option', { name: 'add_remove' })).not.toBeInTheDocument();

    fireEvent.change(screen.getByLabelText('Share trimmed from each end'), { target: { value: '0.15' } });
    fireEvent.change(screen.getByLabelText('DP accountant'), { target: { value: 'rdp' } });
    fireEvent.change(screen.getByLabelText('Devices needed to start'), { target: { value: '3' } });
    fireEvent.click(startBtn);

    await waitFor(() => expect(onSubmit).toHaveBeenCalledWith('p1', {
      strategy: 'Robust',
      numRounds: 5,
      minClients: 3,
      robustMethod: 'TRIMMED_MEAN',
      trimRatio: 0.15,
      dpAccountant: 'rdp',
      dpAdjacency: 'replace_one',
      strictDpLedger: true,
    }));
  });

  it('submits CENTERED_CLIP with add_remove adjacency and warns/refuses on sampled or tiny DP cohorts', async () => {
    vi.mocked(fetchStrategies).mockResolvedValue({ data: CATALOG } as never);
    const onSubmit = vi.fn().mockResolvedValue(undefined);
    render(<StartProjectModal isOpen project={DP_PROJECT} onClose={vi.fn()} onSubmit={onSubmit} />);

    await screen.findByRole('option', { name: 'Robust (from catalog)' });
    // Default minClients = 2 shows small cohort warning under DP.
    expect(screen.getByText(/Small cohort size \(2 devices\) under Differential Privacy/i)).toBeInTheDocument();

    // Increasing clientsPerRound > minClients triggers refusal under DP.
    fireEvent.change(screen.getByLabelText('Devices per round'), { target: { value: '4' } });
    expect(screen.getByRole('alert')).toHaveTextContent(/must equal Devices needed to start/i);
    expect(screen.getByRole('button', { name: /start training/i })).toBeDisabled();

    // Re-align minClients = 4 (clears refusal and small cohort warning), then submit CENTERED_CLIP + add_remove.
    fireEvent.change(screen.getByLabelText('Devices needed to start'), { target: { value: '4' } });
    expect(screen.queryByRole('alert')).not.toBeInTheDocument();

    fireEvent.change(screen.getByLabelText('Training method'), { target: { value: 'Robust' } });
    fireEvent.change(screen.getByLabelText('Aggregation rule'), { target: { value: 'CENTERED_CLIP' } });
    fireEvent.change(screen.getByLabelText('DP adjacency'), { target: { value: 'add_remove' } });
    fireEvent.change(screen.getByLabelText('Clipping radius'), { target: { value: '1.25' } });
    fireEvent.click(screen.getByRole('button', { name: /start training/i }));

    await waitFor(() => expect(onSubmit).toHaveBeenCalledWith('p1', {
      strategy: 'Robust',
      numRounds: 5,
      minClients: 4,
      robustMethod: 'CENTERED_CLIP',
      centeredClipTau: 1.25,
      dpAccountant: 'gdp',
      dpAdjacency: 'add_remove',
      strictDpLedger: true,
    }));
  });
});
