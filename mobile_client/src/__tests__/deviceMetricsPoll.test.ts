// The Home screen's device-metrics poll: the seam that finally feeds DeviceBanner real data
// (it previously received a hard-coded null and could never render). Mirrors the MO-3
// heartbeat contract: immediate first poll, fixed cadence via recursive setTimeout, a failed
// poll delivers null (hide, don't go stale) and never ends polling, stop() suppresses late
// callbacks.
import {
  getDevicePauseState,
  LOW_BATTERY_PAUSE_THRESHOLD,
  startDeviceMetricsPoll,
} from '../lib/deviceMetricsPoll';
import type { DeviceMetrics } from '../lib/nativeCore';

function metrics(over: Partial<DeviceMetrics> = {}): DeviceMetrics {
  return {
    peakRssBytes: 128 * 1024 * 1024,
    thermalState: 'NOMINAL',
    batteryLevel: 0.8,
    batteryCharging: false,
    ...over,
  };
}

describe('startDeviceMetricsPoll', () => {
  beforeEach(() => {
    jest.useFakeTimers();
  });
  afterEach(() => {
    jest.clearAllTimers();
    jest.useRealTimers();
  });

  it('polls immediately, then on the configured interval', async () => {
    const getMetrics = jest.fn().mockResolvedValue(metrics());
    const onMetrics = jest.fn();

    const poll = startDeviceMetricsPoll({ onMetrics, intervalMs: 15000, getMetrics });

    expect(getMetrics).toHaveBeenCalledTimes(1); // immediate, not gated on the interval
    await jest.advanceTimersByTimeAsync(0);
    expect(onMetrics).toHaveBeenLastCalledWith(expect.objectContaining({ thermalState: 'NOMINAL' }));

    await jest.advanceTimersByTimeAsync(15000);
    expect(getMetrics).toHaveBeenCalledTimes(2);
    await jest.advanceTimersByTimeAsync(15000);
    expect(getMetrics).toHaveBeenCalledTimes(3);

    poll.stop();
  });

  it('delivers null on a failed poll and keeps polling (banner hides rather than staling)', async () => {
    const getMetrics = jest
      .fn()
      .mockRejectedValueOnce(new Error('bridge busy'))
      .mockResolvedValue(metrics({ thermalState: 'SERIOUS' }));
    const onMetrics = jest.fn();

    const poll = startDeviceMetricsPoll({ onMetrics, intervalMs: 1000, getMetrics });

    await jest.advanceTimersByTimeAsync(0);
    expect(onMetrics).toHaveBeenLastCalledWith(null);

    await jest.advanceTimersByTimeAsync(1000);
    expect(getMetrics).toHaveBeenCalledTimes(2);
    expect(onMetrics).toHaveBeenLastCalledWith(expect.objectContaining({ thermalState: 'SERIOUS' }));

    poll.stop();
  });

  it('stop() halts polling and suppresses a poll that settles late', async () => {
    let resolve!: (m: DeviceMetrics) => void;
    const getMetrics = jest.fn().mockReturnValue(new Promise<DeviceMetrics>((r) => { resolve = r; }));
    const onMetrics = jest.fn();

    const poll = startDeviceMetricsPoll({ onMetrics, intervalMs: 1000, getMetrics });
    poll.stop();
    resolve(metrics()); // in-flight poll settles after stop
    await jest.advanceTimersByTimeAsync(5000);

    expect(onMetrics).not.toHaveBeenCalled();
    expect(getMetrics).toHaveBeenCalledTimes(1); // never rescheduled
  });
});

describe('getDevicePauseState & LOW_BATTERY_PAUSE_THRESHOLD (MO-10)', () => {
  it('defines LOW_BATTERY_PAUSE_THRESHOLD as 0.15', () => {
    expect(LOW_BATTERY_PAUSE_THRESHOLD).toBe(0.15);
  });

  it('returns null for null metrics or healthy nominal conditions', () => {
    expect(getDevicePauseState(null)).toBeNull();
    expect(getDevicePauseState(metrics({ thermalState: 'NOMINAL', batteryLevel: 0.8, batteryCharging: false }))).toBeNull();
    expect(getDevicePauseState(metrics({ thermalState: 'FAIR', batteryLevel: 0.15, batteryCharging: false }))).toBeNull();
    expect(getDevicePauseState(metrics({ thermalState: 'NOMINAL', batteryLevel: -1, batteryCharging: false }))).toBeNull();
  });

  it.each(['SERIOUS', 'CRITICAL'])('pauses for thermal throttling when thermalState is %s', (thermalState) => {
    const pause = getDevicePauseState(metrics({ thermalState, batteryLevel: 0.9, batteryCharging: true }));
    expect(pause).toEqual({
      reason: 'thermal',
      message: `Device thermal state: ${thermalState} — training paused to cool down`,
    });
  });

  it('pauses for low battery below 0.15 when unplugged, and clears when charging', () => {
    expect(getDevicePauseState(metrics({ batteryLevel: 0.14, batteryCharging: false }))).toEqual({
      reason: 'battery',
      message: 'Battery low — connect a charger to keep training',
    });
    expect(getDevicePauseState(metrics({ batteryLevel: 0.14, batteryCharging: true }))).toBeNull();
  });

  it('prioritizes thermal pause over low battery when both conditions hold', () => {
    expect(getDevicePauseState(metrics({ thermalState: 'CRITICAL', batteryLevel: 0.05, batteryCharging: false }))?.reason)
      .toBe('thermal');
  });
});
