// App-wide training run state: TrainingScreen's former component state + effects, lifted
// into a provider mounted under the authenticated navigator (AppNavigator) so Home,
// Projects, and the stage-2 pushes all read/drive ONE run.
//
// Ownership rules preserved from the screen:
//   · exactly one STOMP subscription per joined run (the provider owns the handle — a
//     pushed screen reading `logs` must never re-subscribe);
//   · the MO-3 server-status heartbeat runs while joined, independent of the round loop;
//   · the cooperative stop flag (stopRef) is polled by the training loop; Stop also aborts
//     the native path (nativeCore.stop) and the Android foreground service;
//   · known refusals (FedAvg-unsupported / model-delivery-unavailable) log as INFO, all
//     other loop failures set `error` + a WARN line — identical to the old catch branch.
//
// New in the lift (additive, not behavioral): every completed round is appended to the
// persisted contribution ledger (contributionLedger.ts).
import React, {
  createContext,
  useCallback,
  useContext,
  useEffect,
  useMemo,
  useReducer,
  useRef,
} from 'react';

import { fetchRunManifest, joinRun } from '../lib/runJoin';
import nativeCore from '../lib/nativeCore';
import { connectStomp, type StompHandle } from '../lib/stompClient';
import { foregroundService } from '../lib/foregroundService';
import {
  runTrainingLoop,
  ExecutionContractRefusedError,
  MobileFedAvgUnsupportedError,
  MobileSecureAggregationUnsupportedError,
} from '../lib/training';
import { startServerStatusHeartbeat, type ServerStatusHeartbeatHandle } from '../lib/statusHeartbeat';
import { ModelDeliveryUnavailableError } from '../lib/modelProvisioning';
import type { DatasetSnapshot } from '../lib/datasetService';
import { readError } from '../lib/errors';
import { contributionLedger } from '../lib/contributionLedger';
import { diagnosticJournal } from '../lib/diagnosticJournal';
import { SingleFlight } from '../lib/singleFlight';
import {
  initialTrainingState,
  trainingReducer,
  type TrainingState,
} from './trainingReducer';

export interface TrainingContextValue {
  state: TrainingState;
  /** Join the project's active run (registers the native FL client). */
  join: (projectId: string, projectName?: string) => Promise<void>;
  /**
   * Start the on-device training loop for the joined run. A run on the device's own data trains `dataset`, which the
   * loop checks against the run's contract; it stays pinned (state.datasetInUse) until training ends.
   */
  startTraining: (dataset?: DatasetSnapshot) => Promise<void>;
  /** Abort training + native path + foreground service and reset to notJoined. */
  stopTraining: () => Promise<void>;
}

const TrainingContext = createContext<TrainingContextValue | null>(null);
// The native core is app-wide. Keep its participation gate across authenticated
// provider lifetimes so a late enrollment cannot overlap a new login's training.
const participationFlight = new SingleFlight();

export function TrainingProvider({ children }: { children: React.ReactNode }) {
  const [state, dispatch] = useReducer(trainingReducer, initialTrainingState);
  const stompRef = useRef<StompHandle | null>(null);
  const heartbeatRef = useRef<ServerStatusHeartbeatHandle | null>(null);
  const stopRef = useRef(false); // cooperative stop flag polled by the training loop
  const mountedRef = useRef(true);
  const joined = state.joined;
  const projectName = state.projectName;

  useEffect(() => {
    mountedRef.current = true;
    return () => {
      mountedRef.current = false;
      stopRef.current = true;
      foregroundService.stop();
      heartbeatRef.current?.stop();
      heartbeatRef.current = null;
      stompRef.current?.deactivate();
      stompRef.current = null;
      // Abort promptly, then also stop any registration created while a pending
      // enrollment unwinds. The shared gate stays closed through both aborts.
      void participationFlight.abortAndWait(() => nativeCore.stop()).catch(() => {});
    };
  }, []);

  // Once joined, stream the server's round logs for this project (parity with desktop's Activity
  // Log). Same /ws-logs STOMP endpoint the web dashboard uses, authenticated with the mobile
  // Bearer token. The provider is the ONE owner of this subscription.
  useEffect(() => {
    if (!joined) return;
    let alive = true;
    dispatch({ type: 'LOGS_CLEAR' });
    (async () => {
      try {
        const handle = await connectStomp(
          (msg) => alive && dispatch({ type: 'LOG_APPEND', body: msg, level: 'WARN' }),
        );
        if (!alive) {
          handle.deactivate();
          return;
        }
        stompRef.current = handle;
        handle.subscribe(`/topic/logs/${joined.projectId}`, (body) => {
          if (alive) dispatch({ type: 'LOG_APPEND', body });
        });
      } catch (e) {
        if (alive) dispatch({ type: 'LOG_APPEND', body: readError(e), level: 'WARN' });
      }
    })();
    return () => {
      alive = false;
      stompRef.current?.deactivate();
      stompRef.current = null;
    };
  }, [joined]);

  // MO-3: once joined, a server-status heartbeat independent of the training round cadence keeps
  // the live round number / deadline honest even while a DeComFL round occupies the loop.
  // Best-effort: a failed poll is swallowed (the heartbeat keeps retrying).
  useEffect(() => {
    if (!joined) {
      dispatch({ type: 'SERVER_STATUS', status: null });
      return;
    }
    const hb = startServerStatusHeartbeat({
      runId: joined.runId,
      onStatus: (status) => dispatch({ type: 'SERVER_STATUS', status }),
      onError: () => {
        /* best-effort telemetry — the card holds its last value until a poll succeeds */
      },
    });
    heartbeatRef.current = hb;
    return () => {
      hb.stop();
      if (heartbeatRef.current === hb) heartbeatRef.current = null;
    };
  }, [joined]);

  const join = useCallback(async (projectId: string, name?: string) => {
    if (!mountedRef.current) return;
    return participationFlight.run(async () => {
      dispatch({ type: 'JOIN_START' });
      try {
        const result = await joinRun({ projectId });
        if (!mountedRef.current) return;
        dispatch({ type: 'JOIN_SUCCESS', joined: result, projectName: name });
        void diagnosticJournal.append('join', 'registered for training').catch(() => {});
      } catch (e) {
        if (!mountedRef.current) return;
        // MO-16: readError, not String(e) — an axios join failure otherwise renders as
        // the meaningless "[object Object]".
        dispatch({ type: 'JOIN_FAILURE', error: readError(e) });
        void diagnosticJournal.append('join-error', readError(e)).catch(() => {});
      }
    }, () => dispatch({ type: 'LOG_APPEND', body: 'Join or training is already active.', level: 'WARN' }));
  }, []);

  // Start the on-device training loop: stage the model + local data, then run rounds. All compute
  // is on-device; only seeds + gradient scalars are uploaded (raw data never leaves).
  const startTraining = useCallback(async (dataset?: DatasetSnapshot) => {
    if (!joined || !mountedRef.current) return;
    return participationFlight.run(async () => {
      const ledgerProjectName = projectName ?? joined.projectId;
      dispatch({ type: 'TRAINING_START', datasetId: dataset?.snapshotId });
      stopRef.current = false;
      foregroundService.start();
      try {
        await runTrainingLoop(joined, {
          onLog: (line) => {
            if (!mountedRef.current) return;
            dispatch({ type: 'LOG_APPEND', body: line });
            void diagnosticJournal.append('training', line).catch(() => {});
          },
          onRound: (r) => {
            if (!mountedRef.current) return;
            dispatch({ type: 'ROUND_RESULT', round: r });
            void diagnosticJournal.append('upload', `round ${r.round}; bytes ${r.uplinkBytes}`).catch(() => {});
            // Persist the completed round to the device-local contribution ledger. Best-effort:
            // a storage failure must never interrupt the run.
            void contributionLedger
              .record({
                projectId: joined.projectId,
                projectName: ledgerProjectName,
                round: r.round,
                wallClockMs: r.computeMs,
                bytesUp: r.uplinkBytes,
                bytesDown: r.downlinkBytes,
                at: new Date().toISOString(),
              })
              .catch(() => {});
          },
          shouldStop: () => stopRef.current || !mountedRef.current,
          onRunEnded: () => {
            if (!mountedRef.current) return;
            heartbeatRef.current?.stop();
            heartbeatRef.current = null;
            dispatch({ type: 'SERVER_STATUS', status: null });
          },
          onPauseChange: (pause) => {
            if (!mountedRef.current) return;
            dispatch({ type: 'PAUSE_STATE', reason: pause?.message ?? null });
          },
        }, {
          // A run's contract is published while its bundle stages, so wait for it rather than refusing at once.
          contract: { fetchManifest: fetchRunManifest },
          dataset,
        });
      } catch (e) {
        if (!mountedRef.current) return;
        void diagnosticJournal.append('training-error', readError(e)).catch(() => {});
        if (
          e instanceof ModelDeliveryUnavailableError ||
          e instanceof MobileFedAvgUnsupportedError ||
          e instanceof MobileSecureAggregationUnsupportedError ||
          e instanceof ExecutionContractRefusedError
        ) {
          // Known "can't train here (yet)" refusals — informational, not a failure.
          dispatch({ type: 'LOG_APPEND', body: e.message, level: 'INFO' });
        } else {
          dispatch({ type: 'TRAINING_ERROR', error: readError(e) });
        }
      } finally {
        foregroundService.stop();
        if (mountedRef.current) dispatch({ type: 'TRAINING_END' });
      }
    }, () => dispatch({ type: 'LOG_APPEND', body: 'Join or training is already active.', level: 'WARN' }));
  }, [joined, projectName]);

  // Stop = abort the native gRPC/training path (sets the abort flag + joins threads), stop the
  // Android foreground service, tear down the STOMP stream, and reset to notJoined.
  const stopTraining = useCallback(async () => {
    if (!mountedRef.current) return;
    dispatch({ type: 'STOP_START' });
    stopRef.current = true; // break the training loop before the native abort
    try {
      await participationFlight.abortAndWait(() => nativeCore.stop());
    } catch {
      /* already stopped / not registered */
    }
    if (!mountedRef.current) return;
    foregroundService.stop();
    stompRef.current?.deactivate();
    stompRef.current = null;
    dispatch({ type: 'STOP_COMPLETE' });
  }, []);

  const value = useMemo<TrainingContextValue>(
    () => ({ state, join, startTraining, stopTraining }),
    [state, join, startTraining, stopTraining],
  );

  return <TrainingContext.Provider value={value}>{children}</TrainingContext.Provider>;
}

/** Read the shared training run. Throws outside <TrainingProvider> (a wiring bug, not a state). */
export function useTraining(): TrainingContextValue {
  const ctx = useContext(TrainingContext);
  if (!ctx) throw new Error('useTraining must be used within a TrainingProvider');
  return ctx;
}
