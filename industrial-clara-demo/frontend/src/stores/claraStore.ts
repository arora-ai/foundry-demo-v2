/**
 * Industrial CLARA v1.0 – Chat Store (Zustand)
 * Manages chat messages, session state, and API communication
 * with the CLARA backend (LangGraph + Foundry Local).
 */
import { create } from 'zustand';
import { getFactorySnapshot, executeFactoryAction } from './factoryBridge';

// ---------------------------------------------------------------------------
// Types
// ---------------------------------------------------------------------------

export interface ClaraMessage {
  id: string;
  role: 'user' | 'assistant' | 'system';
  content: string;
  timestamp: number;
  agent?: string;
  sources?: string[];
  actions?: Array<Record<string, unknown>>;
  actionResults?: string[];
  processing_time?: number;
  isLoading?: boolean;
}

export interface ShiftLogEntry {
  id?: string;
  operator: string;
  zone: string;
  category: 'production' | 'quality' | 'safety' | 'maintenance' | 'general';
  description: string;
  severity: 'info' | 'warning' | 'critical';
  resolved: boolean;
}

interface ClaraStore {
  // --- State ---
  messages: ClaraMessage[];
  isOpen: boolean;
  isLoading: boolean;
  sessionId: string;
  backendUrl: string;
  activeTab: 'chat' | 'handover';

  // Shift handover
  shiftLogs: ShiftLogEntry[];
  currentShift: 'morning' | 'afternoon' | 'night';
  currentZone: string;
  operatorName: string;
  handoverResult: string | null;

  // --- Actions ---
  toggle: () => void;
  setOpen: (open: boolean) => void;
  setActiveTab: (tab: 'chat' | 'handover') => void;

  // Chat
  sendMessage: (content: string) => Promise<void>;
  clearMessages: () => void;

  // Handover
  setOperatorName: (name: string) => void;
  setCurrentShift: (shift: 'morning' | 'afternoon' | 'night') => void;
  setCurrentZone: (zone: string) => void;
  addShiftLog: (entry: ShiftLogEntry) => Promise<void>;
  generateHandover: () => Promise<void>;
  clearHandover: () => void;
}

// ---------------------------------------------------------------------------
// Helpers
// ---------------------------------------------------------------------------

const CLARA_API = '';

function generateId(): string {
  return `${Date.now()}-${Math.random().toString(36).slice(2, 8)}`;
}

// ---------------------------------------------------------------------------
// Store
// ---------------------------------------------------------------------------

export const useClaraStore = create<ClaraStore>((set, get) => ({
  // Initial state
  messages: [
    {
      id: 'welcome',
      role: 'assistant',
      content:
        "👋 I'm **Industrial CLARA**, your AI workforce companion.\n\n" +
        "I can help with:\n" +
        "• **Factory Control** — Start/stop machines, read telemetry, check alarms\n" +
        "• **SOP Lookup** — Ask about any procedure, process, or safety protocol\n" +
        "• **Shift Handover** — Log events and generate handover briefings\n" +
        "• **General Questions** — Factory operations, processes, guidance\n\n" +
        'Try: *"What\'s the status of all machines?"* or *"Start Roller Mill 3"*',
      timestamp: Date.now(),
      agent: 'System',
    },
  ],
  isOpen: false,
  isLoading: false,
  sessionId: generateId(),
  backendUrl: CLARA_API,
  activeTab: 'chat',

  shiftLogs: [],
  currentShift: 'morning',
  currentZone: 'all',
  operatorName: '',
  handoverResult: null,

  // --- Actions ---

  toggle: () => set((s) => ({ isOpen: !s.isOpen })),
  setOpen: (open) => set({ isOpen: open }),
  setActiveTab: (tab) => set({ activeTab: tab }),

  sendMessage: async (content: string) => {
    const userMsg: ClaraMessage = {
      id: generateId(),
      role: 'user',
      content,
      timestamp: Date.now(),
    };

    const loadingMsg: ClaraMessage = {
      id: generateId(),
      role: 'assistant',
      content: '',
      timestamp: Date.now(),
      isLoading: true,
    };

    set((s) => ({
      messages: [...s.messages, userMsg, loadingMsg],
      isLoading: true,
    }));

    try {
      // Collect live factory state to send with the query
      const factoryState = getFactorySnapshot();

      const res = await fetch(`${get().backendUrl}/api/chat`, {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({
          message: content,
          session_id: get().sessionId,
          factory_state: factoryState,
        }),
      });

      if (!res.ok) throw new Error(`HTTP ${res.status}`);
      const data = await res.json();

      // Execute any factory actions returned by the backend
      const actionResults: string[] = [];
      if (data.actions && Array.isArray(data.actions)) {
        for (const action of data.actions) {
          const result = executeFactoryAction(action);
          actionResults.push(result);
        }
      }

      const assistantMsg: ClaraMessage = {
        id: generateId(),
        role: 'assistant',
        content: data.response,
        timestamp: Date.now(),
        agent: data.agent,
        sources: data.sources,
        actions: data.actions,
        actionResults,
        processing_time: data.processing_time,
      };

      set((s) => ({
        messages: s.messages.filter((m) => m.id !== loadingMsg.id).concat(assistantMsg),
        isLoading: false,
      }));
    } catch (err) {
      const errorMsg: ClaraMessage = {
        id: generateId(),
        role: 'assistant',
        content: `⚠️ Connection error: ${err instanceof Error ? err.message : 'Unknown error'}. Is the CLARA backend running on http://127.0.0.1:8000?`,
        timestamp: Date.now(),
        agent: 'System',
      };

      set((s) => ({
        messages: s.messages.filter((m) => m.id !== loadingMsg.id).concat(errorMsg),
        isLoading: false,
      }));
    }
  },

  clearMessages: () =>
    set((s) => ({
      messages: s.messages.filter((m) => m.id === 'welcome'),
      sessionId: generateId(),
    })),

  setOperatorName: (name) => set({ operatorName: name }),
  setCurrentShift: (shift) => set({ currentShift: shift }),
  setCurrentZone: (zone) => set({ currentZone: zone }),

  addShiftLog: async (entry: ShiftLogEntry) => {
    set((s) => ({ shiftLogs: [...s.shiftLogs, entry] }));

    try {
      const { currentShift, currentZone, backendUrl } = get();
      await fetch(
        `${backendUrl}/api/handover/log?shift=${currentShift}&zone=${currentZone}`,
        {
          method: 'POST',
          headers: { 'Content-Type': 'application/json' },
          body: JSON.stringify(entry),
        }
      );
    } catch {
      // Log added to local state even if backend is down
    }
  },

  generateHandover: async () => {
    const { backendUrl, operatorName, currentShift, currentZone, shiftLogs } = get();
    set({ isLoading: true, handoverResult: null });

    try {
      const res = await fetch(`${backendUrl}/api/handover/generate`, {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({
          operator_name: operatorName || 'Operator',
          shift: currentShift,
          zone: currentZone,
          logs: shiftLogs,
          notes: '',
        }),
      });

      if (!res.ok) throw new Error(`HTTP ${res.status}`);
      const data = await res.json();

      set({
        handoverResult: data.summary,
        isLoading: false,
      });
    } catch (err) {
      set({
        handoverResult: `⚠️ Error generating handover: ${err instanceof Error ? err.message : 'Unknown'}`,
        isLoading: false,
      });
    }
  },

  clearHandover: () =>
    set({
      shiftLogs: [],
      handoverResult: null,
    }),
}));
