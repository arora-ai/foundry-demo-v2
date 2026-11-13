/**
 * Factory Bridge – Collects live MillOS state for CLARA backend.
 * Snapshots machine data, production metrics, and alarms into a
 * JSON payload that travels with each chat request.
 */
import { useProductionStore } from './productionStore';
import { useUIStore } from './uiStore';
import { useGameSimulationStore } from './gameSimulationStore';
import { useSafetyStore } from './safetyStore';

export interface FactorySnapshot {
  machines: Array<{
    id: string;
    name: string;
    type: string;
    status: string;
    metrics: {
      rpm: number;
      temperature: number;
      vibration: number;
      load: number;
      wear: number;
      efficiency: number;
    };
    fillLevel?: number;
  }>;
  production: {
    productionSpeed: number;
    totalBagsProduced: number;
    metrics: {
      throughput: number;
      efficiency: number;
      uptime: number;
      quality: number;
    };
  };
  alarms: Array<{
    id: string;
    tagId: string;
    type: string;
    priority: string;
    currentValue: number;
    threshold: number;
    acknowledged: boolean;
  }>;
  shift: {
    current: string;
    gameTime: number;
    gameDay: number;
  };
  safety: {
    nearMisses: number;
    safetyStops: number;
    daysSinceIncident: number;
  };
}

/**
 * Take a point-in-time snapshot of the entire factory state.
 * Called by claraStore before every chat request.
 */
export function getFactorySnapshot(): FactorySnapshot {
  const prod = useProductionStore.getState();
  const ui = useUIStore.getState();
  const game = useGameSimulationStore.getState();
  const safety = useSafetyStore.getState();

  return {
    machines: prod.machines.map((m) => ({
      id: m.id,
      name: m.name,
      type: m.type,
      status: m.status,
      metrics: {
        rpm: m.metrics.rpm,
        temperature: m.metrics.temperature,
        vibration: m.metrics.vibration,
        load: m.metrics.load,
        wear: m.metrics.wear,
        efficiency: m.metrics.efficiency,
      },
      fillLevel: m.fillLevel,
    })),
    production: {
      productionSpeed: prod.productionSpeed,
      totalBagsProduced: prod.totalBagsProduced,
      metrics: { ...prod.metrics },
    },
    alarms: ui.alerts.map((a) => ({
      id: a.id,
      tagId: a.machineId || a.id,
      type: a.type || 'unknown',
      priority: a.type === 'critical' ? 'CRITICAL' : a.type === 'warning' ? 'HIGH' : 'MEDIUM',
      currentValue: 0,
      threshold: 0,
      acknowledged: a.acknowledged,
    })),
    shift: {
      current: game.currentShift,
      gameTime: game.gameTime,
      gameDay: game.gameDay,
    },
    safety: {
      nearMisses: safety.safetyMetrics.nearMisses,
      safetyStops: safety.safetyMetrics.safetyStops,
      daysSinceIncident: safety.safetyMetrics.daysSinceIncident,
    },
  };
}

/**
 * Execute an action returned by the CLARA backend on MillOS stores.
 * Returns a human-readable description of what was done.
 */
export function executeFactoryAction(action: Record<string, unknown>): string {
  const prod = useProductionStore.getState();
  const ui = useUIStore.getState();

  switch (action.type) {
    case 'update_machine_status': {
      const machineId = action.machine_id as string;
      const status = action.status as 'running' | 'idle' | 'warning' | 'critical';
      prod.updateMachineStatus(machineId, status);
      return `Machine ${machineId} → ${status}`;
    }

    case 'set_production_speed': {
      const speed = action.speed as number;
      prod.setProductionSpeed(speed);
      return `Production speed → ${(speed * 100).toFixed(0)}%`;
    }

    case 'acknowledge_alarm': {
      const alarmMachineId = action.machine_id as string;
      // Find and acknowledge matching alerts
      const matching = ui.alerts.filter(
        (a) => a.machineId === alarmMachineId && !a.acknowledged
      );
      matching.forEach((a) => ui.acknowledgeAlert(a.id));
      return `Acknowledged ${matching.length} alarm(s) on ${alarmMachineId}`;
    }

    case 'request_state_sync':
      // No-op: state is always sent with the next request
      return 'State sync requested';

    default:
      console.warn('[FactoryBridge] Unknown action type:', action.type);
      return `Unknown action: ${action.type}`;
  }
}
