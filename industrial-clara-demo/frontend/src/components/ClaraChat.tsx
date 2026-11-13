/**
 * Industrial CLARA v1.0 – Chat Panel Component
 * Floating chat interface integrated into the Industrial CLARA 3D factory.
 * Two tabs: Chat (SOP/General) and Shift Handover.
 */
import React, { useState, useRef, useEffect, useCallback } from 'react';
import { AnimatePresence, motion } from 'framer-motion';
import {
  MessageCircle,
  Send,
  X,
  Trash2,
  Bot,
  User,
  FileText,
  ClipboardList,
  ChevronDown,
  Plus,
  Loader2,
} from 'lucide-react';
import { useClaraStore, type ClaraMessage, type ShiftLogEntry } from '../stores/claraStore';

// ---------------------------------------------------------------------------
// Markdown-lite renderer (bold, bullet, newline)
// ---------------------------------------------------------------------------
function renderMarkdown(text: string): React.ReactNode[] {
  const lines = text.split('\n');
  const elements: React.ReactNode[] = [];
  let i = 0;

  while (i < lines.length) {
    const line = lines[i];
    const trimmed = line.trim();

    // Detect markdown table (starts with |)
    if (trimmed.startsWith('|') && trimmed.endsWith('|')) {
      const tableLines: string[] = [];
      while (i < lines.length && lines[i].trim().startsWith('|')) {
        tableLines.push(lines[i].trim());
        i++;
      }
      // Parse table: skip separator row (|---|...)
      const rows = tableLines.filter((r) => !r.match(/^\|[\s\-:|]+\|$/));
      if (rows.length > 0) {
        const headerCells = rows[0].split('|').filter(Boolean).map((c) => c.trim());
        const bodyRows = rows.slice(1);
        elements.push(
          <div key={`tbl-${i}`} className="overflow-x-auto my-1">
            <table className="w-full text-[10px] border-collapse">
              <thead>
                <tr className="border-b border-slate-600/50">
                  {headerCells.map((cell, ci) => (
                    <th key={ci} className="text-left text-slate-400 font-medium px-1.5 py-0.5">
                      {cell}
                    </th>
                  ))}
                </tr>
              </thead>
              <tbody>
                {bodyRows.map((row, ri) => {
                  const cells = row.split('|').filter(Boolean).map((c) => c.trim());
                  return (
                    <tr key={ri} className="border-b border-slate-700/30">
                      {cells.map((cell, ci) => (
                        <td key={ci} className="px-1.5 py-0.5 text-slate-300">
                          {cell}
                        </td>
                      ))}
                    </tr>
                  );
                })}
              </tbody>
            </table>
          </div>
        );
      }
      continue;
    }

    // Headings (## and ###)
    if (trimmed.startsWith('### ')) {
      elements.push(
        <div key={i} className="text-[11px] font-semibold text-blue-300 mt-1.5">
          {trimmed.slice(4)}
        </div>
      );
      i++;
      continue;
    }
    if (trimmed.startsWith('## ')) {
      elements.push(
        <div key={i} className="text-xs font-bold text-blue-200 mt-1">
          {trimmed.slice(3)}
        </div>
      );
      i++;
      continue;
    }

    // Bold & Italic inline
    const parts = line.split(/(\*\*.*?\*\*)/g).map((seg, j) => {
      if (seg.startsWith('**') && seg.endsWith('**')) {
        return (
          <strong key={j} className="font-semibold text-white">
            {seg.slice(2, -2)}
          </strong>
        );
      }
      const italicParts = seg.split(/(\*.*?\*)/g).map((s, k) => {
        if (s.startsWith('*') && s.endsWith('*') && !s.startsWith('**')) {
          return (
            <em key={k} className="italic text-slate-300">
              {s.slice(1, -1)}
            </em>
          );
        }
        return s;
      });
      return <React.Fragment key={j}>{italicParts}</React.Fragment>;
    });

    // Bullets
    if (trimmed.startsWith('•') || trimmed.startsWith('- ') || trimmed.startsWith('* ')) {
      elements.push(
        <div key={i} className="flex gap-1.5 ml-2">
          <span className="text-blue-400 flex-shrink-0">•</span>
          <span>{parts}</span>
        </div>
      );
      i++;
      continue;
    }

    // Numbered steps
    if (/^(Step\s+)?\d+[.):]/.test(trimmed)) {
      elements.push(
        <div key={i} className="flex gap-1.5 ml-1 text-emerald-300/90">
          <span>{parts}</span>
        </div>
      );
      i++;
      continue;
    }

    // Warning/status lines
    if (trimmed.startsWith('⚠️') || trimmed.startsWith('🔧') || trimmed.startsWith('🌡️')) {
      elements.push(
        <div key={i} className="text-amber-300/90 bg-amber-900/20 rounded px-1.5 py-0.5 mt-0.5">
          {parts}
        </div>
      );
      i++;
      continue;
    }

    // Regular line
    elements.push(
      <div key={i} className={trimmed === '' ? 'h-2' : ''}>
        {parts}
      </div>
    );
    i++;
  }
  return elements;
}

// ---------------------------------------------------------------------------
// Chat message bubble
// ---------------------------------------------------------------------------
const MessageBubble: React.FC<{ msg: ClaraMessage }> = ({ msg }) => {
  const isUser = msg.role === 'user';

  if (msg.isLoading) {
    return (
      <div className="flex gap-2 items-start">
        <div className="w-6 h-6 rounded-full bg-blue-600 flex items-center justify-center flex-shrink-0 mt-0.5">
          <Bot className="w-3.5 h-3.5 text-white" />
        </div>
        <div className="bg-slate-800/80 rounded-lg px-3 py-2 max-w-[85%]">
          <div className="flex items-center gap-2 text-xs text-slate-400">
            <Loader2 className="w-3 h-3 animate-spin" />
            CLARA is thinking...
          </div>
        </div>
      </div>
    );
  }

  return (
    <div className={`flex gap-2 items-start ${isUser ? 'flex-row-reverse' : ''}`}>
      <div
        className={`w-6 h-6 rounded-full flex items-center justify-center flex-shrink-0 mt-0.5 ${
          isUser ? 'bg-emerald-600' : 'bg-blue-600'
        }`}
      >
        {isUser ? (
          <User className="w-3.5 h-3.5 text-white" />
        ) : (
          <Bot className="w-3.5 h-3.5 text-white" />
        )}
      </div>
      <div
        className={`rounded-lg px-3 py-2 max-w-[85%] text-xs leading-relaxed ${
          isUser
            ? 'bg-emerald-900/60 border border-emerald-700/40 text-emerald-100'
            : 'bg-slate-800/80 border border-slate-700/40 text-slate-200'
        }`}
      >
        {isUser ? msg.content : renderMarkdown(msg.content)}

        {/* Meta line for assistant messages */}
        {!isUser && (msg.agent || msg.processing_time) && (
          <div className="mt-1.5 pt-1.5 border-t border-slate-700/30 flex items-center gap-2 text-[10px] text-slate-500">
            {msg.agent && <span className="bg-slate-700/50 px-1.5 py-0.5 rounded">{msg.agent}</span>}
            {msg.processing_time && <span>{msg.processing_time.toFixed(1)}s</span>}
            {msg.sources && msg.sources.length > 0 && (
              <span className="flex items-center gap-0.5">
                <FileText className="w-2.5 h-2.5" />
                {msg.sources.length} source{msg.sources.length > 1 ? 's' : ''}
              </span>
            )}
          </div>
        )}

        {/* Factory action execution results */}
        {!isUser && msg.actionResults && msg.actionResults.length > 0 && (
          <div className="mt-1.5 pt-1.5 border-t border-emerald-700/30">
            {msg.actionResults.map((result, i) => (
              <div key={i} className="flex items-center gap-1.5 text-[10px] text-emerald-400">
                <span className="w-1.5 h-1.5 rounded-full bg-emerald-400 animate-pulse" />
                ⚡ {result}
              </div>
            ))}
          </div>
        )}
      </div>
    </div>
  );
};

// ---------------------------------------------------------------------------
// Shift Handover Tab
// ---------------------------------------------------------------------------
const HandoverTab: React.FC = () => {
  const {
    shiftLogs,
    currentShift,
    currentZone,
    operatorName,
    handoverResult,
    isLoading,
    setOperatorName,
    setCurrentShift,
    setCurrentZone,
    addShiftLog,
    generateHandover,
    clearHandover,
  } = useClaraStore();

  const [showLogForm, setShowLogForm] = useState(false);
  const [logDesc, setLogDesc] = useState('');
  const [logCategory, setLogCategory] = useState<ShiftLogEntry['category']>('production');
  const [logSeverity, setLogSeverity] = useState<ShiftLogEntry['severity']>('info');

  const handleAddLog = () => {
    if (!logDesc.trim()) return;
    addShiftLog({
      operator: operatorName || 'Operator',
      zone: currentZone,
      category: logCategory,
      description: logDesc.trim(),
      severity: logSeverity,
      resolved: false,
    });
    setLogDesc('');
    setShowLogForm(false);
  };

  return (
    <div className="flex flex-col h-full">
      {/* Config */}
      <div className="p-2 space-y-2 border-b border-slate-700/50">
        <input
          type="text"
          placeholder="Your name"
          value={operatorName}
          onChange={(e) => setOperatorName(e.target.value)}
          className="w-full bg-slate-800/60 border border-slate-600/40 rounded px-2 py-1 text-xs text-white placeholder-slate-500 focus:outline-none focus:border-blue-500/50"
        />
        <div className="flex gap-2">
          <select
            value={currentShift}
            onChange={(e) => setCurrentShift(e.target.value as 'morning' | 'afternoon' | 'night')}
            className="flex-1 bg-slate-800/60 border border-slate-600/40 rounded px-2 py-1 text-xs text-white focus:outline-none"
          >
            <option value="morning">Morning (06:00–14:00)</option>
            <option value="afternoon">Afternoon (14:00–22:00)</option>
            <option value="night">Night (22:00–06:00)</option>
          </select>
          <input
            type="text"
            placeholder="Zone"
            value={currentZone}
            onChange={(e) => setCurrentZone(e.target.value)}
            className="w-20 bg-slate-800/60 border border-slate-600/40 rounded px-2 py-1 text-xs text-white placeholder-slate-500 focus:outline-none"
          />
        </div>
      </div>

      {/* Logs list */}
      <div className="flex-1 overflow-y-auto p-2 space-y-1.5">
        {shiftLogs.length === 0 && !handoverResult ? (
          <div className="text-center text-slate-500 text-xs py-6">
            No shift events logged yet.
            <br />
            Add events during your shift, then generate a handover briefing at shift end.
          </div>
        ) : null}

        {shiftLogs.map((log, i) => (
          <div
            key={i}
            className={`rounded px-2 py-1.5 text-xs border ${
              log.severity === 'critical'
                ? 'bg-red-900/30 border-red-700/40 text-red-200'
                : log.severity === 'warning'
                ? 'bg-amber-900/30 border-amber-700/40 text-amber-200'
                : 'bg-slate-800/50 border-slate-700/30 text-slate-300'
            }`}
          >
            <div className="flex items-center gap-1.5 text-[10px] text-slate-500 mb-0.5">
              <span className="uppercase font-medium">{log.category}</span>
              <span>•</span>
              <span className="uppercase">{log.severity}</span>
            </div>
            {log.description}
          </div>
        ))}

        {/* Handover result */}
        {handoverResult && (
          <div className="mt-3 rounded-lg bg-blue-950/40 border border-blue-700/30 p-3 text-xs text-blue-100 leading-relaxed whitespace-pre-wrap">
            {handoverResult}
          </div>
        )}
      </div>

      {/* Add log form */}
      {showLogForm && (
        <div className="p-2 border-t border-slate-700/50 space-y-1.5">
          <textarea
            placeholder="Describe the event..."
            value={logDesc}
            onChange={(e) => setLogDesc(e.target.value)}
            rows={2}
            className="w-full bg-slate-800/60 border border-slate-600/40 rounded px-2 py-1 text-xs text-white placeholder-slate-500 focus:outline-none resize-none"
          />
          <div className="flex gap-1.5">
            <select
              value={logCategory}
              onChange={(e) => setLogCategory(e.target.value as ShiftLogEntry['category'])}
              className="flex-1 bg-slate-800/60 border border-slate-600/40 rounded px-1.5 py-1 text-[10px] text-white"
            >
              <option value="production">Production</option>
              <option value="quality">Quality</option>
              <option value="safety">Safety</option>
              <option value="maintenance">Maintenance</option>
              <option value="general">General</option>
            </select>
            <select
              value={logSeverity}
              onChange={(e) => setLogSeverity(e.target.value as ShiftLogEntry['severity'])}
              className="flex-1 bg-slate-800/60 border border-slate-600/40 rounded px-1.5 py-1 text-[10px] text-white"
            >
              <option value="info">Info</option>
              <option value="warning">Warning</option>
              <option value="critical">Critical</option>
            </select>
            <button
              onClick={handleAddLog}
              disabled={!logDesc.trim()}
              className="px-3 py-1 bg-blue-600 hover:bg-blue-500 disabled:bg-slate-700 text-white rounded text-[10px] font-medium"
            >
              Add
            </button>
          </div>
        </div>
      )}

      {/* Bottom actions */}
      <div className="p-2 border-t border-slate-700/50 flex gap-1.5">
        <button
          onClick={() => setShowLogForm(!showLogForm)}
          className="flex items-center gap-1 px-2 py-1.5 bg-slate-700/60 hover:bg-slate-600/60 text-slate-300 rounded text-[10px] font-medium"
        >
          <Plus className="w-3 h-3" />
          Log Event
        </button>
        <button
          onClick={generateHandover}
          disabled={isLoading}
          className="flex-1 flex items-center justify-center gap-1 px-2 py-1.5 bg-blue-600 hover:bg-blue-500 disabled:bg-slate-700 text-white rounded text-[10px] font-medium"
        >
          {isLoading ? (
            <Loader2 className="w-3 h-3 animate-spin" />
          ) : (
            <ClipboardList className="w-3 h-3" />
          )}
          Generate Handover
        </button>
        {handoverResult && (
          <button
            onClick={clearHandover}
            className="px-2 py-1.5 bg-slate-700/60 hover:bg-slate-600/60 text-slate-400 rounded text-[10px]"
          >
            <Trash2 className="w-3 h-3" />
          </button>
        )}
      </div>
    </div>
  );
};

// ---------------------------------------------------------------------------
// Main CLARA Panel
// ---------------------------------------------------------------------------
export const ClaraChat: React.FC = () => {
  const {
    messages,
    isOpen,
    isLoading,
    activeTab,
    toggle,
    setActiveTab,
    sendMessage,
    clearMessages,
  } = useClaraStore();

  const [input, setInput] = useState('');
  const messagesEndRef = useRef<HTMLDivElement>(null);
  const inputRef = useRef<HTMLInputElement>(null);

  // Auto-scroll
  useEffect(() => {
    messagesEndRef.current?.scrollIntoView({ behavior: 'smooth' });
  }, [messages]);

  // Focus input on open
  useEffect(() => {
    if (isOpen && activeTab === 'chat') {
      setTimeout(() => inputRef.current?.focus(), 200);
    }
  }, [isOpen, activeTab]);

  const handleSend = useCallback(() => {
    const text = input.trim();
    if (!text || isLoading) return;
    setInput('');
    sendMessage(text);
  }, [input, isLoading, sendMessage]);

  const handleKeyDown = useCallback(
    (e: React.KeyboardEvent) => {
      if (e.key === 'Enter' && !e.shiftKey) {
        e.preventDefault();
        handleSend();
      }
      if (e.key === 'Escape') toggle();
    },
    [handleSend, toggle]
  );

  return (
    <div className="fixed bottom-4 left-4 z-[100]">
      <AnimatePresence>
        {isOpen && (
          <motion.div
            initial={{ opacity: 0, y: 20, scale: 0.95 }}
            animate={{ opacity: 1, y: 0, scale: 1 }}
            exit={{ opacity: 0, y: 20, scale: 0.95 }}
            transition={{ duration: 0.15 }}
            className="absolute bottom-16 left-0 w-96 bg-slate-900/95 backdrop-blur-md rounded-xl border border-slate-700/60 shadow-2xl overflow-hidden flex flex-col"
            style={{ height: '520px' }}
          >
            {/* Header */}
            <div className="flex items-center justify-between px-3 py-2 bg-slate-800/60 border-b border-slate-700/50">
              <div className="flex items-center gap-2">
                <div className="w-2 h-2 rounded-full bg-emerald-400 animate-pulse" />
                <span className="text-xs font-bold text-white tracking-wide">
                  INDUSTRIAL CLARA
                </span>
                <span className="text-[9px] text-slate-500 font-mono">v1.0</span>
              </div>
              <div className="flex items-center gap-1">
                <button
                  onClick={clearMessages}
                  className="p-1 hover:bg-slate-700/50 rounded transition-colors"
                  title="Clear chat"
                >
                  <Trash2 className="w-3 h-3 text-slate-500 hover:text-slate-300" />
                </button>
                <button
                  onClick={toggle}
                  className="p-1 hover:bg-slate-700/50 rounded transition-colors"
                >
                  <X className="w-3.5 h-3.5 text-slate-400" />
                </button>
              </div>
            </div>

            {/* Tabs */}
            <div className="flex border-b border-slate-700/50">
              <button
                onClick={() => setActiveTab('chat')}
                className={`flex-1 flex items-center justify-center gap-1.5 px-3 py-1.5 text-[10px] font-medium transition-colors ${
                  activeTab === 'chat'
                    ? 'text-blue-400 border-b-2 border-blue-400 bg-slate-800/40'
                    : 'text-slate-500 hover:text-slate-300'
                }`}
              >
                <MessageCircle className="w-3 h-3" />
                Chat
              </button>
              <button
                onClick={() => setActiveTab('handover')}
                className={`flex-1 flex items-center justify-center gap-1.5 px-3 py-1.5 text-[10px] font-medium transition-colors ${
                  activeTab === 'handover'
                    ? 'text-blue-400 border-b-2 border-blue-400 bg-slate-800/40'
                    : 'text-slate-500 hover:text-slate-300'
                }`}
              >
                <ClipboardList className="w-3 h-3" />
                Shift Handover
              </button>
            </div>

            {/* Tab content */}
            {activeTab === 'chat' ? (
              <>
                {/* Messages */}
                <div className="flex-1 overflow-y-auto p-3 space-y-3">
                  {messages.map((msg) => (
                    <MessageBubble key={msg.id} msg={msg} />
                  ))}
                  <div ref={messagesEndRef} />
                </div>

                {/* Input */}
                <div className="p-2 border-t border-slate-700/50">
                  <div className="flex gap-2">
                    <input
                      ref={inputRef}
                      type="text"
                      value={input}
                      onChange={(e) => setInput(e.target.value)}
                      onKeyDown={handleKeyDown}
                      placeholder="Ask CLARA anything..."
                      maxLength={500}
                      disabled={isLoading}
                      className="flex-1 bg-slate-800/50 border border-slate-600/50 rounded-lg px-3 py-2 text-xs text-white placeholder-slate-500 focus:outline-none focus:border-blue-500/50 disabled:opacity-50"
                    />
                    <button
                      onClick={handleSend}
                      disabled={!input.trim() || isLoading}
                      className="px-3 py-2 bg-blue-600 hover:bg-blue-500 disabled:bg-slate-700 disabled:cursor-not-allowed text-white rounded-lg transition-colors"
                    >
                      <Send className="w-4 h-4" />
                    </button>
                  </div>
                  <div className="flex items-center justify-between mt-1.5 px-1">
                    <span className="text-[9px] text-slate-600">
                      Powered by Foundry Local • Edge AI
                    </span>
                    <span className="text-[9px] text-slate-600">
                      {input.length}/500
                    </span>
                  </div>
                </div>
              </>
            ) : (
              <HandoverTab />
            )}
          </motion.div>
        )}
      </AnimatePresence>

      {/* Floating toggle button */}
      <button
        onClick={toggle}
        className={`relative p-3.5 rounded-full shadow-lg transition-all duration-200 ${
          isOpen
            ? 'bg-blue-600 text-white scale-90'
            : 'bg-gradient-to-br from-blue-600 to-blue-700 hover:from-blue-500 hover:to-blue-600 text-white'
        }`}
        title="Industrial CLARA"
      >
        {isOpen ? (
          <ChevronDown className="w-5 h-5" />
        ) : (
          <Bot className="w-5 h-5" />
        )}

        {/* Pulse ring when closed */}
        {!isOpen && (
          <span className="absolute inset-0 rounded-full bg-blue-500 animate-ping opacity-20" />
        )}
      </button>
    </div>
  );
};
