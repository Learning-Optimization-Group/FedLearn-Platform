import { describe, it, expect, vi, beforeEach } from 'vitest';
import { render, screen, fireEvent, waitFor } from '@testing-library/react';
import type { AxiosResponse } from 'axios';
import { CreateProjectModalV2 } from './CreateProjectModal';
import * as api from '../../services/apiServices';

vi.mock('../../services/apiServices');

const RECIPE: api.ModelRecipe = {
  key: 'CNN',
  displayName: 'Image model (CNN)',
  inputKind: 'image',
  classes: [],
  baseModels: ['net'],
  optimizers: ['Adam'],
};

/** Minimal AxiosResponse wrapper — the modal only ever reads `.data`. */
function resp<T>(data: T): AxiosResponse<T> {
  return { data, status: 200, statusText: 'OK', headers: {}, config: {} } as unknown as AxiosResponse<T>;
}

function project(status: api.Project['status']): api.Project {
  return { id: 'p1', name: 'My proj', modelType: 'CNN', modelName: 'net', optimizer: 'Adam', status };
}

async function fillAndSubmit(onSubmit: Parameters<typeof CreateProjectModalV2>[0]['onSubmit']) {
  const onCreated = vi.fn();
  const onClose = vi.fn();
  render(<CreateProjectModalV2 isOpen onSubmit={onSubmit} onCreated={onCreated} onClose={onClose} />);
  // Wait for the recipe catalog to populate the picker, then fill the required name.
  await screen.findByRole('option', { name: /Image model/i });
  fireEvent.change(screen.getByPlaceholderText(/My first model/i), { target: { value: 'My proj' } });
  fireEvent.click(screen.getByRole('button', { name: /create project/i }));
  return { onCreated, onClose };
}

describe('CreateProjectModal — async init polling (BA-1)', () => {
  beforeEach(() => {
    vi.mocked(api.fetchModelRecipes).mockResolvedValue(resp([RECIPE]));
  });

  it('shows "Preparing" then closes + refreshes once the project is ready', async () => {
    const onSubmit = vi.fn().mockResolvedValue(project('INITIALIZING'));
    vi.mocked(api.fetchProject).mockResolvedValue(resp(project('CREATED')));

    const { onCreated, onClose } = await fillAndSubmit(onSubmit);

    expect(await screen.findByText(/Preparing your model/i)).toBeInTheDocument();
    await waitFor(() => expect(onClose).toHaveBeenCalledTimes(1), { timeout: 4000 });
    expect(onCreated).toHaveBeenCalledTimes(1);
    expect(api.fetchProject).toHaveBeenCalledWith('p1');
  });

  it('surfaces an error and stays open when init fails', async () => {
    const onSubmit = vi.fn().mockResolvedValue(project('INITIALIZING'));
    vi.mocked(api.fetchProject).mockResolvedValue(resp(project('FAILED')));

    const { onCreated, onClose } = await fillAndSubmit(onSubmit);

    expect(await screen.findByText(/Model preparation failed/i, {}, { timeout: 4000 })).toBeInTheDocument();
    expect(onClose).not.toHaveBeenCalled();
    expect(onCreated).toHaveBeenCalledTimes(1);   // list still refreshed so the failed project appears
  });

  it('closes immediately without polling when the project is already ready', async () => {
    const onSubmit = vi.fn().mockResolvedValue(project('CREATED'));

    const { onCreated, onClose } = await fillAndSubmit(onSubmit);

    await waitFor(() => expect(onClose).toHaveBeenCalledTimes(1));
    expect(onCreated).toHaveBeenCalledTimes(1);
    expect(api.fetchProject).not.toHaveBeenCalled();
  });
});

it('creates XGBoost without carrying neural warm-up rounds across model selection', async () => {
  vi.mocked(api.fetchModelRecipes).mockResolvedValue(resp([RECIPE, {
    ...RECIPE,key:'XGBOOST',displayName:'XGBoost',inputKind:'vector',classes:['0','1'],
    baseModels:['xgboost_binary'],optimizers:['TreeBoosting'],supportedArms:['FULL'],
    supportedDataSources:['LOCAL_SNAPSHOT'],
  }]));
  const onSubmit=vi.fn().mockResolvedValue(project('CREATED'));
  render(<CreateProjectModalV2 isOpen onSubmit={onSubmit} onCreated={vi.fn()} onClose={vi.fn()} />);
  await screen.findByRole('option',{name:'XGBoost'});
  fireEvent.change(screen.getByRole('spinbutton'),{target:{value:'7'}});
  fireEvent.change(screen.getAllByRole('combobox')[0],{target:{value:'XGBOOST'}});
  fireEvent.change(screen.getByPlaceholderText(/My first model/i),{target:{value:'Trees'}});
  expect(screen.queryByRole('spinbutton')).not.toBeInTheDocument();
  fireEvent.click(screen.getByRole('button',{name:/create project/i}));
  await waitFor(()=>expect(onSubmit).toHaveBeenCalledWith(expect.objectContaining({
    modelType:'XGBOOST',modelName:'xgboost_binary',optimizer:'TreeBoosting',pretrainEpochs:0,
  })));
});

describe('CreateProjectModal — regulated, DP, and V20 derivation policy fields', () => {
  beforeEach(() => {
    vi.mocked(api.fetchModelRecipes).mockResolvedValue(resp([
      RECIPE,
      {
        ...RECIPE,
        key: 'XGBOOST',
        displayName: 'XGBoost',
        inputKind: 'vector',
        classes: ['0', '1'],
        baseModels: ['xgboost_binary'],
        optimizers: ['TreeBoosting'],
      },
      {
        ...RECIPE,
        key: 'NIH_PNEUMONIA_CNN',
        displayName: 'NIH Pneumonia CNN',
        inputKind: 'image',
        classes: ['NORMAL', 'PNEUMONIA'],
        baseModels: ['nih_cnn'],
        optimizers: ['Adam'],
      },
    ]));
  });

  it('auto-enables and locks Central DP when Regulated workload is checked and submits DP bounds', async () => {
    const onSubmit = vi.fn().mockResolvedValue(project('CREATED'));
    render(<CreateProjectModalV2 isOpen onSubmit={onSubmit} onCreated={vi.fn()} onClose={vi.fn()} />);
    await screen.findByRole('option', { name: /Image model/i });

    const regulatedBox = screen.getByLabelText(/Regulated workload/i);
    const dpBox = screen.getByLabelText(/Enable Central Differential Privacy/i);
    expect(dpBox).not.toBeChecked();

    fireEvent.click(regulatedBox);
    expect(dpBox).toBeChecked();
    expect(dpBox).toBeDisabled();

    fireEvent.change(screen.getByLabelText(/Target epsilon/i), { target: { value: '4.5' } });
    fireEvent.change(screen.getByLabelText(/Delta/i), { target: { value: '0.0001' } });
    fireEvent.change(screen.getByLabelText(/Clip norm/i), { target: { value: '2.0' } });
    fireEvent.change(screen.getByPlaceholderText(/My first model/i), { target: { value: 'Regulated CNN' } });
    fireEvent.click(screen.getByRole('button', { name: /create project/i }));

    await waitFor(() => expect(onSubmit).toHaveBeenCalledWith(expect.objectContaining({
      name: 'Regulated CNN',
      regulated: true,
      dpEnabled: true,
      dpTargetEpsilon: 4.5,
      dpDelta: 0.0001,
      dpClipNorm: 2.0,
    })));
  });

  it('rejects out-of-range DP parameters inline without calling onSubmit', async () => {
    const onSubmit = vi.fn().mockResolvedValue(project('CREATED'));
    render(<CreateProjectModalV2 isOpen onSubmit={onSubmit} onCreated={vi.fn()} onClose={vi.fn()} />);
    await screen.findByRole('option', { name: /Image model/i });

    fireEvent.click(screen.getByLabelText(/Enable Central Differential Privacy/i));
    fireEvent.change(screen.getByLabelText(/Delta/i), { target: { value: '1' } });
    fireEvent.change(screen.getByPlaceholderText(/My first model/i), { target: { value: 'Bad DP' } });
    fireEvent.submit(screen.getByRole('dialog').querySelector('form')!);

    expect(await screen.findByText(/Differential privacy requires target epsilon > 0, delta in \(0, 1\)/i)).toBeInTheDocument();
    expect(onSubmit).not.toHaveBeenCalled();
  });

  it('validates and submits V20 pretrained derivation with normalized baseRefSha256', async () => {
    const onSubmit = vi.fn().mockResolvedValue(project('CREATED'));
    render(<CreateProjectModalV2 isOpen onSubmit={onSubmit} onCreated={vi.fn()} onClose={vi.fn()} />);
    await screen.findByRole('option', { name: /Image model/i });

    fireEvent.click(screen.getByLabelText(/Derive from pretrained base \(V20\)/i));
    const shaInput = screen.getByLabelText(/Base artifact SHA-256/i);

    fireEvent.change(screen.getByPlaceholderText(/My first model/i), { target: { value: 'Derived CNN' } });
    fireEvent.change(shaInput, { target: { value: 'not-hex' } });
    fireEvent.click(screen.getByRole('button', { name: /create project/i }));

    expect(await screen.findByText(/64-character hex digest/i)).toBeInTheDocument();
    expect(onSubmit).not.toHaveBeenCalled();

    const digestUpper = 'AB'.repeat(32);
    fireEvent.change(shaInput, { target: { value: `  ${digestUpper}  ` } });
    fireEvent.click(screen.getByRole('button', { name: /create project/i }));

    await waitFor(() => expect(onSubmit).toHaveBeenCalledWith(expect.objectContaining({
      name: 'Derived CNN',
      initFromPretrained: true,
      baseRef: digestUpper.toLowerCase(),
      baseRefSha256: digestUpper.toLowerCase(),
    })));
  });

  it('submits initFromPretrained without baseRef when optional SHA-256 is blank', async () => {
    const onSubmit = vi.fn().mockResolvedValue(project('CREATED'));
    render(<CreateProjectModalV2 isOpen onSubmit={onSubmit} onCreated={vi.fn()} onClose={vi.fn()} />);
    await screen.findByRole('option', { name: /Image model/i });

    fireEvent.click(screen.getByLabelText(/Derive from pretrained base \(V20\)/i));
    fireEvent.change(screen.getByPlaceholderText(/My first model/i), { target: { value: 'Derived No Sha' } });
    fireEvent.click(screen.getByRole('button', { name: /create project/i }));

    await waitFor(() => expect(onSubmit).toHaveBeenCalledWith(expect.objectContaining({
      name: 'Derived No Sha',
      initFromPretrained: true,
    })));
    const submitted = onSubmit.mock.calls[0][0];
    expect(submitted.baseRef).toBeUndefined();
    expect(submitted.baseRefSha256).toBeUndefined();
  });

  it('hides policy/derivation fields for NIH_PNEUMONIA_CNN and clears prior selections on switch', async () => {
    const onSubmit = vi.fn().mockResolvedValue(project('CREATED'));
    render(<CreateProjectModalV2 isOpen onSubmit={onSubmit} onCreated={vi.fn()} onClose={vi.fn()} />);
    await screen.findByRole('option', { name: /Image model/i });

    fireEvent.click(screen.getByLabelText(/Regulated workload/i));
    fireEvent.click(screen.getByLabelText(/Derive from pretrained base \(V20\)/i));

    fireEvent.change(screen.getByLabelText(/What kind of model/i), { target: { value: 'NIH_PNEUMONIA_CNN' } });
    expect(screen.queryByLabelText(/Regulated workload/i)).not.toBeInTheDocument();
    expect(screen.queryByLabelText(/Derive from pretrained base/i)).not.toBeInTheDocument();

    fireEvent.change(screen.getByPlaceholderText(/My first model/i), { target: { value: 'NIH Run' } });
    fireEvent.click(screen.getByRole('button', { name: /create project/i }));

    await waitFor(() => expect(onSubmit).toHaveBeenCalledWith(expect.objectContaining({
      modelType: 'NIH_PNEUMONIA_CNN',
      pretrainEpochs: 0,
    })));
    const submitted = onSubmit.mock.calls[0][0];
    expect(submitted.regulated).toBeUndefined();
    expect(submitted.dpEnabled).toBeUndefined();
    expect(submitted.initFromPretrained).toBeUndefined();
  });
});
