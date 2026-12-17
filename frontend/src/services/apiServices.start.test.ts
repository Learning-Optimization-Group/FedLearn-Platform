import { describe, it, expect, vi, beforeEach } from 'vitest';

vi.mock('../api/axiosConfig', () => ({
  default: { post: vi.fn(), get: vi.fn(), put: vi.fn(), patch: vi.fn(), delete: vi.fn() },
}));

import api from '../api/axiosConfig';
import {
  fetchStrategies,
  runGeneration,
  startProjectServer,
  stopGeneration,
  updateProject,
} from './apiServices';

// The start request body is built field by field, so a field the builder does not copy never reaches
// the backend -- silently. These pin the robust-aggregation fields through that seam.
describe('startProjectServer — request body', () => {
  beforeEach(() => {
    vi.mocked(api.post).mockReset().mockResolvedValue({ data: {} } as never);
    vi.mocked(api.get).mockReset().mockResolvedValue({ data: [] } as never);
    vi.mocked(api.patch).mockReset().mockResolvedValue({ data: {} } as never);
  });

  it('passes the robust rule and its attacker share through', async () => {
    await startProjectServer('p1', {
      strategy: 'Robust', numRounds: 5, minClients: 20, robustMethod: 'BULYAN', byzantineFraction: 0.2,
    });
    expect(api.post).toHaveBeenCalledWith('/projects/p1/start', {
      strategy: 'Robust', numRounds: 5, minClients: 20, robustMethod: 'BULYAN', byzantineFraction: 0.2,
    });
  });

  it('keeps a trim ratio of zero instead of dropping it', async () => {
    // Zero is a real choice here: trimming nothing is the plain mean. Dropping it lets the server
    // fall back to its default of 0.1 -- a different rule from the one selected.
    await startProjectServer('p1', { strategy: 'Robust', robustMethod: 'TRIMMED_MEAN', trimRatio: 0 });
    expect(api.post).toHaveBeenCalledWith('/projects/p1/start', {
      strategy: 'Robust', robustMethod: 'TRIMMED_MEAN', trimRatio: 0,
    });
  });

  it('passes the run\'s data source through', async () => {
    await startProjectServer('p1', { strategy: 'FedAvg', dataSource: 'LOCAL_SNAPSHOT' });
    expect(api.post).toHaveBeenCalledWith('/projects/p1/start', { strategy: 'FedAvg', dataSource: 'LOCAL_SNAPSHOT' });
  });

  it('passes the clipping radius through', async () => {
    await startProjectServer('p1', { strategy: 'Robust', robustMethod: 'CENTERED_CLIP', centeredClipTau: 1.5 });
    expect(api.post).toHaveBeenCalledWith('/projects/p1/start', {
      strategy: 'Robust', robustMethod: 'CENTERED_CLIP', centeredClipTau: 1.5,
    });
  });

  it('sends nothing robust for a plain start', async () => {
    await startProjectServer('p1', { strategy: 'FedAvg', numRounds: 5, minClients: 2 });
    expect(api.post).toHaveBeenCalledWith('/projects/p1/start', {
      strategy: 'FedAvg', numRounds: 5, minClients: 2,
    });
  });

  it('passes secure aggregation and its threshold through', async () => {
    await startProjectServer('p1', { strategy: 'DeComFL', secureAggregation: true, secureAggThreshold: 2 });
    expect(api.post).toHaveBeenCalledWith('/projects/p1/start', {
      strategy: 'DeComFL', secureAggregation: true, secureAggThreshold: 2,
    });
  });

  it('sends nothing secure when secure aggregation is off', async () => {
    await startProjectServer('p1', { strategy: 'DeComFL', secureAggregation: false });
    expect(api.post).toHaveBeenCalledWith('/projects/p1/start', { strategy: 'DeComFL' });
  });

  it('passes the round size through', async () => {
    await startProjectServer('p1', { strategy: 'FedAvg', minClients: 3, clientsPerRound: 5 });
    expect(api.post).toHaveBeenCalledWith('/projects/p1/start', { strategy: 'FedAvg', minClients: 3, clientsPerRound: 5 });
  });

  it('passes DP accountant, adjacency, ledger, proximalMu, and serverLearningRate through', async () => {
    await startProjectServer('p1', {
      strategy: 'Robust',
      robustMethod: 'CENTERED_CLIP',
      centeredClipTau: 1.0,
      dpAccountant: 'rdp',
      dpAdjacency: 'add_remove',
      dpNoiseMultiplier: 1.2,
      dpSamplingRate: 0.5,
      dpAllowSampledOptIn: true,
      strictDpLedger: true,
      proximalMu: 0.1,
      serverLearningRate: 0.25,
    });
    expect(api.post).toHaveBeenCalledWith('/projects/p1/start', {
      strategy: 'Robust',
      robustMethod: 'CENTERED_CLIP',
      centeredClipTau: 1.0,
      dpAccountant: 'rdp',
      dpAdjacency: 'add_remove',
      dpNoiseMultiplier: 1.2,
      dpSamplingRate: 0.5,
      dpAllowSampledOptIn: true,
      strictDpLedger: true,
      proximalMu: 0.1,
      serverLearningRate: 0.25,
    });
  });
});

describe('apiServices — M5 endpoints and methods', () => {
  beforeEach(() => {
    vi.mocked(api.post).mockReset().mockResolvedValue({ data: {} } as never);
    vi.mocked(api.get).mockReset().mockResolvedValue({ data: [] } as never);
    vi.mocked(api.patch).mockReset().mockResolvedValue({ data: {} } as never);
  });

  it('updateProject issues HTTP PATCH to /projects/{id}', async () => {
    await updateProject('p1', { name: 'Renamed', dpEnabled: true });
    expect(api.patch).toHaveBeenCalledWith('/projects/p1', { name: 'Renamed', dpEnabled: true });
    expect(api.put).not.toHaveBeenCalled();
  });

  it('fetchStrategies queries GET /strategies', async () => {
    await fetchStrategies();
    expect(api.get).toHaveBeenCalledWith('/strategies');
  });

  it('runGeneration and stopGeneration forward requestId', async () => {
    await runGeneration('p1', {
      prompt: 'hi',
      maxNewTokens: 64,
      temperature: 0.2,
      requestId: 'req-42',
    });
    expect(api.post).toHaveBeenCalledWith('/inference/p1/generate', {
      prompt: 'hi',
      maxNewTokens: 64,
      temperature: 0.2,
      requestId: 'req-42',
    });

    await stopGeneration('p1', 'req-42');
    expect(api.post).toHaveBeenCalledWith('/inference/p1/generate/stop', undefined, {
      params: { requestId: 'req-42' },
    });
  });
});
