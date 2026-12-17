import { describe, it, expect, vi, beforeEach } from 'vitest';
import { act, render, screen, fireEvent, waitFor } from '@testing-library/react';
import type { AxiosResponse } from 'axios';
import { Client as StompClient } from '@stomp/stompjs';
import { PlaygroundView } from './PlaygroundView';
import * as api from '../../services/apiServices';

vi.mock('../../services/apiServices');
vi.mock('@stomp/stompjs', () => ({ Client: vi.fn() }));

/** Minimal AxiosResponse wrapper — the view only ever reads `.data`. */
function resp<T>(data: T): AxiosResponse<T> {
  return { data, status: 200, statusText: 'OK', headers: {}, config: {} } as unknown as AxiosResponse<T>;
}

const MODEL: api.InferableModel = {
  projectId: 'p1',
  name: 'Story model',
  modelType: 'LLM_LORA',
  modelName: 'tiny-gpt',
  status: 'COMPLETED',
  inputKind: 'generation',
  classes: [],
  supported: true,
};

async function enterPromptAndSend(text: string) {
  const promptBox = await screen.findByPlaceholderText(/message the model/i);
  // Flush the mount-time selectedId reset effect so it cannot clear the controlled input.
  await act(async () => {
    await Promise.resolve();
  });
  fireEvent.change(promptBox, { target: { value: text } });
  const sendBtn = screen.getByRole('button', { name: /send/i });
  await waitFor(() => expect(sendBtn).toBeEnabled());
  fireEvent.click(sendBtn);
}

// FE-3: the WS token stream is only a live preview; the REST response carries
// the authoritative generation. When the broker is unreachable and nothing
// streams, the committed bubble must fall back to the REST body — not end up
// blank.
describe('PlaygroundView — generation falls back to the REST body (FE-3)', () => {
  beforeEach(() => {
    // Broker unreachable: activate() fails the socket instead of connecting,
    // so the /user/queue/inference subscription never goes live and no token
    // arrives.
    vi.mocked(StompClient).mockImplementation(function () {
      const client = {
        onConnect: null,
        onStompError: null,
        onWebSocketError: null as ((e: unknown) => void) | null,
        active: false,
        subscribe: vi.fn(),
        deactivate: vi.fn(),
        activate: vi.fn(() => {
          client.onWebSocketError?.(new Error('connection refused'));
        }),
      };
      return client as unknown as InstanceType<typeof StompClient>;
    });
    vi.mocked(api.fetchInferableModels).mockResolvedValue(resp([MODEL]));
  });

  it('commits the REST generation text when nothing streamed', async () => {
    vi.mocked(api.runGeneration).mockResolvedValue(
      resp({
        modelType: 'LLM_LORA',
        prompt: 'Tell me a story',
        generatedText: 'Once upon a time the models federated.',
        tokenCount: 8,
        finishReason: 'completed',
      }),
    );

    render(<PlaygroundView />);
    await enterPromptAndSend('Tell me a story');

    // The assistant bubble must carry the REST body — a dead stream must not
    // leave a blank bubble.
    expect(await screen.findByText('Once upon a time the models federated.')).toBeInTheDocument();
    expect(api.runGeneration).toHaveBeenCalledWith(
      'p1',
      expect.objectContaining({ prompt: 'Tell me a story', requestId: expect.any(String) }),
    );
    // The in-flight placeholder is gone once the reply is committed.
    expect(screen.queryByText('Generating…')).not.toBeInTheDocument();
  });
});

// FE-8: the chat stream must surface an honest connecting/live/reconnecting/
// error indicator instead of a silent stall — this exercises the "error"
// phase (broker unreachable, never connected) and confirms it clears once
// the reply commits.
describe('PlaygroundView — honest stream indicator (FE-8)', () => {
  beforeEach(() => {
    vi.mocked(StompClient).mockImplementation(function () {
      const client = {
        onConnect: null,
        onStompError: null,
        onWebSocketError: null as ((e: unknown) => void) | null,
        active: false,
        subscribe: vi.fn(),
        deactivate: vi.fn(),
        activate: vi.fn(() => {
          client.onWebSocketError?.(new Error('connection refused'));
        }),
      };
      return client as unknown as InstanceType<typeof StompClient>;
    });
    vi.mocked(api.fetchInferableModels).mockResolvedValue(resp([MODEL]));
  });

  it('shows the dropped-socket indicator while streaming, then clears once the reply commits', async () => {
    let resolveGeneration!: (value: AxiosResponse<api.GenerationResult>) => void;
    vi.mocked(api.runGeneration).mockReturnValue(
      new Promise((resolve) => { resolveGeneration = resolve; }),
    );

    render(<PlaygroundView />);
    await enterPromptAndSend('Tell me a story');

    // The socket never connects (broker unreachable) — honest state must
    // read "error", never a silent stall or a fake "Live".
    expect(await screen.findByText('Stream unavailable')).toBeInTheDocument();
    expect(screen.queryByText('Live')).not.toBeInTheDocument();

    resolveGeneration(
      resp({
        modelType: 'LLM_LORA',
        prompt: 'Tell me a story',
        generatedText: 'Once upon a time the models federated.',
        tokenCount: 8,
        finishReason: 'completed',
      }),
    );

    expect(await screen.findByText('Once upon a time the models federated.')).toBeInTheDocument();
    // The indicator only applies to an in-flight stream — it disappears once
    // the send completes and `streaming` flips back off.
    expect(screen.queryByText('Stream unavailable')).not.toBeInTheDocument();
  });
});

describe('PlaygroundView — user-scoped inference queue (/user/queue/inference)', () => {
  let subscriptions: Map<string, (msg: { body: string }) => void>;

  beforeEach(() => {
    subscriptions = new Map();
    vi.mocked(StompClient).mockImplementation(function () {
      const client = {
        onConnect: null as ((frame: unknown) => void) | null,
        onStompError: null,
        onWebSocketError: null,
        onWebSocketClose: null,
        active: false,
        subscribe: vi.fn((topic: string, cb: (msg: { body: string }) => void) => {
          subscriptions.set(topic, cb);
          return { unsubscribe: vi.fn() };
        }),
        deactivate: vi.fn(),
        activate: vi.fn(() => {
          client.active = true;
          client.onConnect?.({});
        }),
      };
      return client as unknown as InstanceType<typeof StompClient>;
    });
    vi.mocked(api.fetchInferableModels).mockResolvedValue(resp([MODEL]));
    vi.mocked(api.stopGeneration).mockResolvedValue(resp({ stopped: true }));
  });

  it('subscribes to /user/queue/inference, filters tokens by requestId/projectId, and passes requestId on stop', async () => {
    let resolveGeneration!: (value: AxiosResponse<api.GenerationResult>) => void;
    vi.mocked(api.runGeneration).mockReturnValue(
      new Promise((resolve) => { resolveGeneration = resolve; }),
    );

    render(<PlaygroundView />);
    await enterPromptAndSend('Stream check');

    await waitFor(() => expect(api.runGeneration).toHaveBeenCalledTimes(1));
    expect(subscriptions.has('/user/queue/inference')).toBe(true);
    expect([...subscriptions.keys()].some((t) => t.startsWith('/topic/inference'))).toBe(false);

    const [, sentPayload] = vi.mocked(api.runGeneration).mock.calls[0];
    const requestId = sentPayload.requestId;
    expect(typeof requestId).toBe('string');
    expect((requestId ?? '').length).toBeGreaterThan(0);

    const onMessage = subscriptions.get('/user/queue/inference')!;
    act(() => {
      onMessage({ body: JSON.stringify({ projectId: 'p1', requestId: 'other-req', token: 'NOPE1 ' }) });
      onMessage({ body: JSON.stringify({ projectId: 'other-proj', requestId, token: 'NOPE2 ' }) });
      onMessage({ body: JSON.stringify({ projectId: 'p1', requestId, token: 'Live ' }) });
      onMessage({ body: JSON.stringify({ projectId: 'p1', requestId, token: 'preview' }) });
    });

    expect(await screen.findByText(/Live preview/)).toBeInTheDocument();
    expect(screen.queryByText(/NOPE1|NOPE2/)).not.toBeInTheDocument();

    fireEvent.click(screen.getByRole('button', { name: /stop/i }));
    expect(api.stopGeneration).toHaveBeenCalledWith('p1', requestId);

    await act(async () => {
      resolveGeneration(
        resp({
          modelType: 'LLM_LORA',
          prompt: 'Stream check',
          generatedText: 'Live preview',
          tokenCount: 2,
          finishReason: 'stopped',
          requestId,
        }),
      );
    });

    await waitFor(() => {
      expect(screen.getByRole('button', { name: /send/i })).toBeInTheDocument();
      expect(screen.getByText('Live preview')).toBeInTheDocument();
    });
  });
});
