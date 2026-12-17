import React from 'react';
import { Text, View } from 'react-native';
import { AlertTriangle, BatteryLow } from 'lucide-react-native';

import { getDevicePauseState } from '../lib/deviceMetricsPoll';
import type { DeviceMetrics } from '../lib/nativeCore';
import { useThemeTokens } from '../theme/useThemeTokens';
import { withAlpha } from '../theme/withAlpha';

// Surfaces a throttling/draining phone so the round loop can pause (15-LLD §10 bound 3).
// Ledger banner style: warning tint fill + warning text (AA in both schemes), never
// white-on-warning.
export function DeviceBanner({ metrics }: { metrics: DeviceMetrics | null }) {
  const { colors } = useThemeTokens();
  const pause = getDevicePauseState(metrics);
  if (!pause) return null;

  const Icon = pause.reason === 'thermal' ? AlertTriangle : BatteryLow;

  return (
    <View
      accessibilityRole="alert"
      className="mx-4 my-2 p-3 rounded-md border flex-row items-center"
      style={{
        backgroundColor: withAlpha(colors.warning, 0.12),
        borderColor: withAlpha(colors.warning, 0.3),
      }}>
      <Icon color={colors.warning} size={18} strokeWidth={1.5} />
      <Text className="text-warning text-label font-sans ml-2 flex-1">{pause.message}</Text>
    </View>
  );
}
