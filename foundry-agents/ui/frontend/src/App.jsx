import React, { useState, useEffect, useRef } from 'react';
import { 
  Send, Upload, Trash2, FileText, Bot, User, Activity, 
  FolderOpen, RefreshCw, X, CheckCircle, AlertCircle, Info,
  Cpu, Database, Zap, MessageSquare, Layers, ChevronDown, ChevronRight, Hash
} from 'lucide-react';

const API_BASE = 'http://localhost:8000';
const WS_BASE = 'ws://localhost:8000';

// ============================================================================
// MAIN APP - LIGHT THEME
// ============================================================================
function App() {
  const [messages, setMessages] = useState([]);
  const [input, setInput] = useState('');
  const [loading, setLoading] = useState(false);
  const [documents, setDocuments] = useState([]);
  const [logs, setLogs] = useState([]);
  const [activeTab, setActiveTab] = useState('chat');
  const [uploadProgress, setUploadProgress] = useState(null);
  const [chunks, setChunks] = useState(null);
  const [chunksLoading, setChunksLoading] = useState(false);
  const [expandedChunks, setExpandedChunks] = useState({});
  const [selectedSource, setSelectedSource] = useState('all');
  
  const messagesEndRef = useRef(null);
  const logsEndRef = useRef(null);
  const wsRef = useRef(null);
  const fileInputRef = useRef(null);

  // Auto-scroll messages
  useEffect(() => {
    messagesEndRef.current?.scrollIntoView({ behavior: 'smooth' });
  }, [messages]);

  // Auto-scroll logs
  useEffect(() => {
    logsEndRef.current?.scrollIntoView({ behavior: 'smooth' });
  }, [logs]);

  // Connect to WebSocket for logs
  useEffect(() => {
    connectWebSocket();
    fetchDocuments();
    
    return () => {
      if (wsRef.current) {
        wsRef.current.close();
      }
    };
  }, []);

  const connectWebSocket = () => {
    try {
      wsRef.current = new WebSocket(`${WS_BASE}/ws/logs`);
      
      wsRef.current.onmessage = (event) => {
        const log = JSON.parse(event.data);
        setLogs(prev => [...prev.slice(-99), log]);
      };
      
      wsRef.current.onclose = () => {
        setTimeout(connectWebSocket, 3000);
      };
    } catch (e) {
      console.error('WebSocket error:', e);
    }
  };

  const fetchDocuments = async () => {
    try {
      const res = await fetch(`${API_BASE}/api/documents`);
      const data = await res.json();
      setDocuments(data);
    } catch (e) {
      console.error('Failed to fetch documents:', e);
    }
  };

  const sendMessage = async () => {
    if (!input.trim() || loading) return;
    
    const userMessage = { role: 'user', content: input };
    setMessages(prev => [...prev, userMessage]);
    setInput('');
    setLoading(true);
    
    try {
      const res = await fetch(`${API_BASE}/api/chat`, {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ message: input }),
      });
      
      const data = await res.json();
      
      const botMessage = {
        role: 'assistant',
        content: data.response,
        sources: data.sources,
        agent: data.agent,
        processingTime: data.processing_time,
      };
      
      setMessages(prev => [...prev, botMessage]);
    } catch (e) {
      setMessages(prev => [...prev, {
        role: 'assistant',
        content: 'Error: Failed to get response. Make sure the backend is running.',
        error: true,
      }]);
    } finally {
      setLoading(false);
    }
  };

  const uploadFile = async (file) => {
    setUploadProgress({ name: file.name, status: 'uploading' });
    
    const formData = new FormData();
    formData.append('file', file);
    
    try {
      const res = await fetch(`${API_BASE}/api/documents/upload`, {
        method: 'POST',
        body: formData,
      });
      
      if (res.ok) {
        setUploadProgress({ name: file.name, status: 'success' });
        fetchDocuments();
      } else {
        const error = await res.json();
        setUploadProgress({ name: file.name, status: 'error', message: error.detail });
      }
    } catch (e) {
      setUploadProgress({ name: file.name, status: 'error', message: e.message });
    }
    
    setTimeout(() => setUploadProgress(null), 3000);
  };

  const deleteDocument = async (filename) => {
    if (!confirm(`Delete "${filename}"?`)) return;
    
    try {
      await fetch(`${API_BASE}/api/documents/${encodeURIComponent(filename)}`, {
        method: 'DELETE',
      });
      fetchDocuments();
    } catch (e) {
      console.error('Failed to delete document:', e);
    }
  };

  const cleanupAll = async () => {
    if (!confirm('Delete ALL documents? This cannot be undone.')) return;
    
    try {
      await fetch(`${API_BASE}/api/documents`, { method: 'DELETE' });
      fetchDocuments();
    } catch (e) {
      console.error('Failed to cleanup:', e);
    }
  };

  const handleFileSelect = (e) => {
    const file = e.target.files[0];
    if (file) uploadFile(file);
  };

  const handleDrop = (e) => {
    e.preventDefault();
    const file = e.dataTransfer.files[0];
    if (file) uploadFile(file);
  };

  const fetchChunks = async () => {
    setChunksLoading(true);
    try {
      const res = await fetch(`${API_BASE}/api/chunks`);
      const data = await res.json();
      setChunks(data);
    } catch (e) {
      console.error('Failed to fetch chunks:', e);
    } finally {
      setChunksLoading(false);
    }
  };

  const toggleChunkExpanded = (chunkId) => {
    setExpandedChunks(prev => ({
      ...prev,
      [chunkId]: !prev[chunkId]
    }));
  };

  const filteredChunks = chunks?.all_chunks?.filter(
    chunk => selectedSource === 'all' || chunk.source === selectedSource
  ) || [];

  return (
    <div className="h-screen bg-gray-50 text-gray-900 flex flex-col">
      {/* Header */}
      <header className="bg-gradient-to-r from-indigo-900 via-blue-900 to-indigo-900 px-6 py-4 shadow-lg">
        <div className="flex items-center justify-between">
          <div className="flex items-center gap-3">
            <div className="w-12 h-12 bg-white rounded-xl flex items-center justify-center shadow-md">
              <span className="text-2xl">🤖</span>
            </div>
            <div>
              <h1 className="text-2xl font-bold text-white tracking-tight">Clara</h1>
              <p className="text-sm text-blue-200">Tata Agratas AI Assistant</p>
            </div>
          </div>
          <div className="flex items-center gap-3 text-sm">
            <span className="flex items-center gap-1.5 px-3 py-1.5 bg-white/10 text-white rounded-full border border-white/20 backdrop-blur-sm">
              <span className="w-2 h-2 bg-green-400 rounded-full animate-pulse"></span>
              Online
            </span>
            <span className="px-3 py-1.5 bg-white/10 text-blue-200 rounded-full border border-white/20 text-xs font-medium">
              Powered by Foundry Local
            </span>
          </div>
        </div>
      </header>

      {/* Main Content */}
      <div className="flex-1 flex overflow-hidden">
        {/* Left Panel - Chat & Documents */}
        <div className="flex-1 flex flex-col border-r border-gray-200">
          {/* Tabs */}
          <div className="flex border-b border-gray-200 bg-white">
            <button
              onClick={() => setActiveTab('chat')}
              className={`flex items-center gap-2 px-4 py-3 text-sm font-medium transition-colors ${
                activeTab === 'chat' 
                  ? 'text-indigo-600 border-b-2 border-indigo-600 bg-indigo-50/50' 
                  : 'text-gray-500 hover:text-gray-900 hover:bg-gray-50'
              }`}
            >
              <MessageSquare className="w-4 h-4" />
              Chat
            </button>
            <button
              onClick={() => setActiveTab('documents')}
              className={`flex items-center gap-2 px-4 py-3 text-sm font-medium transition-colors ${
                activeTab === 'documents' 
                  ? 'text-indigo-600 border-b-2 border-indigo-600 bg-indigo-50/50' 
                  : 'text-gray-500 hover:text-gray-900 hover:bg-gray-50'
              }`}
            >
              <FolderOpen className="w-4 h-4" />
              Documents
              <span className="px-1.5 py-0.5 text-xs bg-gray-200 text-gray-600 rounded">{documents.length}</span>
            </button>
            <button
              onClick={() => { setActiveTab('chunks'); if (!chunks) fetchChunks(); }}
              className={`flex items-center gap-2 px-4 py-3 text-sm font-medium transition-colors ${
                activeTab === 'chunks' 
                  ? 'text-indigo-600 border-b-2 border-indigo-600 bg-indigo-50/50' 
                  : 'text-gray-500 hover:text-gray-900 hover:bg-gray-50'
              }`}
            >
              <Layers className="w-4 h-4" />
              Chunks
              {chunks && <span className="px-1.5 py-0.5 text-xs bg-gray-200 text-gray-600 rounded">{chunks.total_chunks}</span>}
            </button>
          </div>

          {/* Chat Tab */}
          {activeTab === 'chat' && (
            <div className="flex-1 flex flex-col bg-gray-50">
              {/* Messages */}
              <div className="flex-1 overflow-y-auto p-4 space-y-4">
                {messages.length === 0 && (
                  <div className="flex flex-col items-center justify-center h-full text-gray-400">
                    <div className="text-6xl mb-4">👋</div>
                    <p className="text-xl font-semibold text-gray-700">Hi! I'm Clara</p>
                    <p className="text-sm text-gray-500 mt-1">Your AI assistant at Tata Agratas</p>
                    <p className="text-xs text-gray-400 mt-4">Ask me anything or try: "How do I maintain my battery?"</p>
                  </div>
                )}
                
                {messages.map((msg, i) => (
                  <div key={i} className={`flex gap-3 fade-in ${msg.role === 'user' ? 'justify-end' : ''}`}>
                    {msg.role === 'assistant' && (
                      <div className="w-8 h-8 bg-gradient-to-br from-indigo-500 to-blue-600 rounded-lg flex items-center justify-center flex-shrink-0 shadow-md">
                        <span className="text-sm">🤖</span>
                      </div>
                    )}
                    <div className={`max-w-[80%] ${msg.role === 'user' ? 'order-first' : ''}`}>
                      <div className={`rounded-lg px-4 py-3 shadow-sm ${
                        msg.role === 'user' 
                          ? 'bg-indigo-600 text-white' 
                          : msg.error 
                            ? 'bg-red-50 border border-red-200 text-red-700' 
                            : 'bg-white border border-gray-200'
                      }`}>
                        <p className="whitespace-pre-wrap">{msg.content}</p>
                      </div>
                      {msg.sources && msg.sources.length > 0 && (
                        <div className="mt-2 flex flex-wrap gap-1">
                          {msg.sources.map((src, j) => (
                            <span key={j} className="text-xs px-2 py-1 bg-gray-100 text-gray-600 rounded-full flex items-center gap-1 border border-gray-200">
                              <FileText className="w-3 h-3" />
                              {src}
                            </span>
                          ))}
                        </div>
                      )}
                      {msg.processingTime && (
                        <p className="text-xs text-gray-400 mt-1">
                          {msg.agent} • {msg.processingTime.toFixed(2)}s
                        </p>
                      )}
                    </div>
                    {msg.role === 'user' && (
                      <div className="w-8 h-8 bg-gray-200 rounded-lg flex items-center justify-center flex-shrink-0">
                        <User className="w-5 h-5 text-gray-600" />
                      </div>
                    )}
                  </div>
                ))}
                
                {loading && (
                  <div className="flex gap-3 fade-in">
                    <div className="w-8 h-8 bg-gradient-to-br from-indigo-500 to-blue-600 rounded-lg flex items-center justify-center shadow-md">
                        <span className="text-sm">🤖</span>
                    </div>
                    <div className="bg-white border border-gray-200 rounded-lg px-4 py-3 shadow-sm">
                      <span className="typing-cursor text-gray-500">Clara is thinking</span>
                    </div>
                  </div>
                )}
                
                <div ref={messagesEndRef} />
              </div>

              {/* Input */}
              <div className="p-4 border-t border-gray-200 bg-white">
                <div className="flex gap-2">
                  <input
                    type="text"
                    value={input}
                    onChange={(e) => setInput(e.target.value)}
                    onKeyDown={(e) => e.key === 'Enter' && sendMessage()}
                    placeholder="Ask Clara anything..."
                    className="flex-1 bg-gray-50 border border-gray-300 rounded-lg px-4 py-3 focus:outline-none focus:border-indigo-500 focus:ring-2 focus:ring-indigo-100 transition-all"
                  />
                  <button
                    onClick={sendMessage}
                    disabled={loading || !input.trim()}
                    className="px-4 py-3 bg-indigo-600 hover:bg-indigo-700 disabled:opacity-50 disabled:cursor-not-allowed rounded-lg transition-colors text-white shadow-md"
                  >
                    <Send className="w-5 h-5" />
                  </button>
                </div>
              </div>
            </div>
          )}

          {/* Documents Tab */}
          {activeTab === 'documents' && (
            <div className="flex-1 overflow-y-auto p-4 bg-gray-50">
              {/* Upload Area */}
              <div
                onDrop={handleDrop}
                onDragOver={(e) => e.preventDefault()}
                className="border-2 border-dashed border-gray-300 rounded-lg p-8 text-center mb-4 hover:border-blue-400 hover:bg-blue-50/50 transition-colors cursor-pointer bg-white"
                onClick={() => fileInputRef.current?.click()}
              >
                <input
                  ref={fileInputRef}
                  type="file"
                  onChange={handleFileSelect}
                  accept=".pdf,.txt,.md,.docx,.json"
                  className="hidden"
                />
                <Upload className="w-10 h-10 mx-auto mb-3 text-gray-400" />
                <p className="text-gray-600">Drop files here or click to upload</p>
                <p className="text-sm text-gray-400 mt-1">PDF, TXT, MD, DOCX, JSON</p>
              </div>

              {/* Upload Progress */}
              {uploadProgress && (
                <div className={`mb-4 p-3 rounded-lg flex items-center gap-2 ${
                  uploadProgress.status === 'success' ? 'bg-green-50 text-green-700 border border-green-200' :
                  uploadProgress.status === 'error' ? 'bg-red-50 text-red-700 border border-red-200' :
                  'bg-blue-50 text-blue-700 border border-blue-200'
                }`}>
                  {uploadProgress.status === 'uploading' && <RefreshCw className="w-4 h-4 animate-spin" />}
                  {uploadProgress.status === 'success' && <CheckCircle className="w-4 h-4" />}
                  {uploadProgress.status === 'error' && <AlertCircle className="w-4 h-4" />}
                  <span>{uploadProgress.name}</span>
                  {uploadProgress.message && <span>- {uploadProgress.message}</span>}
                </div>
              )}

              {/* Actions */}
              <div className="flex justify-between items-center mb-4">
                <h3 className="font-medium text-gray-900">Knowledge Base</h3>
                <div className="flex gap-2">
                  <button
                    onClick={fetchDocuments}
                    className="p-2 text-gray-500 hover:text-gray-900 hover:bg-gray-100 rounded transition-colors"
                  >
                    <RefreshCw className="w-4 h-4" />
                  </button>
                  <button
                    onClick={cleanupAll}
                    disabled={documents.length === 0}
                    className="flex items-center gap-1 px-3 py-1.5 text-sm text-red-600 hover:bg-red-50 disabled:opacity-50 rounded transition-colors"
                  >
                    <Trash2 className="w-4 h-4" />
                    Clear All
                  </button>
                </div>
              </div>

              {/* Document List */}
              {documents.length === 0 ? (
                <div className="text-center text-gray-400 py-8">
                  <FileText className="w-12 h-12 mx-auto mb-2 opacity-50" />
                  <p>No documents uploaded</p>
                </div>
              ) : (
                <div className="space-y-2">
                  {documents.map((doc, i) => (
                    <div key={i} className="flex items-center justify-between p-3 bg-white rounded-lg hover:bg-gray-50 group border border-gray-200 shadow-sm">
                      <div className="flex items-center gap-3">
                        <FileText className="w-5 h-5 text-blue-500" />
                        <div>
                          <p className="font-medium text-gray-900">{doc.name}</p>
                          <p className="text-xs text-gray-500">
                            {(doc.size / 1024).toFixed(1)} KB • {doc.type}
                          </p>
                        </div>
                      </div>
                      <button
                        onClick={() => deleteDocument(doc.name)}
                        className="p-2 text-gray-400 hover:text-red-500 opacity-0 group-hover:opacity-100 transition-all"
                      >
                        <X className="w-4 h-4" />
                      </button>
                    </div>
                  ))}
                </div>
              )}
            </div>
          )}

          {/* Chunks Tab */}
          {activeTab === 'chunks' && (
            <div className="flex-1 overflow-y-auto p-4 bg-gray-50">
              {/* Refresh & Clear Buttons */}
              <div className="flex justify-between items-center mb-4">
                <h3 className="font-medium flex items-center gap-2 text-gray-900">
                  <Layers className="w-5 h-5 text-purple-500" />
                  FAISS Vector Store
                </h3>
                <div className="flex gap-2">
                  <button
                    onClick={fetchChunks}
                    disabled={chunksLoading}
                    className="flex items-center gap-1 px-3 py-1.5 text-sm bg-white hover:bg-gray-50 border border-gray-300 rounded transition-colors"
                  >
                    <RefreshCw className={`w-4 h-4 ${chunksLoading ? 'animate-spin' : ''}`} />
                    Refresh
                  </button>
                  <button
                    onClick={async () => {
                      if (confirm('Clear the FAISS index? Documents will need to be re-indexed.')) {
                        try {
                          await fetch(`${API_BASE}/api/index`, { method: 'DELETE' });
                          setChunks(null);
                          fetchChunks();
                        } catch (e) {
                          console.error('Failed to clear index:', e);
                        }
                      }
                    }}
                    className="flex items-center gap-1 px-3 py-1.5 text-sm bg-red-50 hover:bg-red-100 text-red-600 border border-red-200 rounded transition-colors"
                  >
                    <Trash2 className="w-4 h-4" />
                    Clear Index
                  </button>
                </div>
              </div>

              {chunksLoading ? (
                <div className="text-center py-8 text-gray-500">
                  <RefreshCw className="w-8 h-8 mx-auto mb-2 animate-spin" />
                  <p>Loading chunks...</p>
                </div>
              ) : chunks ? (
                <>
                  {/* Stats Cards */}
                  <div className="grid grid-cols-2 gap-3 mb-4">
                    <div className="bg-white rounded-lg p-3 border border-gray-200 shadow-sm">
                      <div className="text-2xl font-bold text-purple-600">{chunks.total_chunks}</div>
                      <div className="text-xs text-gray-500">Total Chunks</div>
                    </div>
                    <div className="bg-white rounded-lg p-3 border border-gray-200 shadow-sm">
                      <div className="text-2xl font-bold text-blue-600">{chunks.vector_dimensions}</div>
                      <div className="text-xs text-gray-500">Vector Dimensions</div>
                    </div>
                    <div className="bg-white rounded-lg p-3 border border-gray-200 shadow-sm">
                      <div className="text-lg font-bold text-green-600">{chunks.chunk_size}</div>
                      <div className="text-xs text-gray-500">Chunk Size (chars)</div>
                    </div>
                    <div className="bg-white rounded-lg p-3 border border-gray-200 shadow-sm">
                      <div className="text-lg font-bold text-amber-600">{chunks.chunk_overlap}</div>
                      <div className="text-xs text-gray-500">Overlap (chars)</div>
                    </div>
                  </div>

                  {/* Chunking Info */}
                  <div className="bg-gradient-to-r from-purple-50 to-blue-50 border border-purple-200 rounded-lg p-3 mb-4">
                    <div className="text-sm font-medium text-purple-700 mb-1">RecursiveCharacterTextSplitter</div>
                    <div className="text-xs text-gray-600">
                      Separators: <code className="bg-white px-1 rounded border border-gray-200">\n\n → \n → . → space</code>
                    </div>
                    <div className="text-xs text-gray-600 mt-1">
                      Embeddings: <code className="bg-white px-1 rounded border border-gray-200">{chunks.embedding_model}</code>
                    </div>
                  </div>

                  {/* Source Filter */}
                  <div className="mb-4">
                    <label className="text-xs text-gray-500 mb-1 block">Filter by Source</label>
                    <select
                      value={selectedSource}
                      onChange={(e) => setSelectedSource(e.target.value)}
                      className="w-full bg-white border border-gray-300 rounded-lg px-3 py-2 text-sm focus:outline-none focus:border-blue-500 focus:ring-2 focus:ring-blue-100"
                    >
                      <option value="all">All Sources ({chunks.total_chunks} chunks)</option>
                      {Object.entries(chunks.chunks_by_source).map(([source, count]) => (
                        <option key={source} value={source}>{source} ({count} chunks)</option>
                      ))}
                    </select>
                  </div>

                  {/* Chunks List */}
                  <div className="space-y-2">
                    {filteredChunks.map((chunk) => (
                      <div key={chunk.id} className="bg-white rounded-lg overflow-hidden border border-gray-200 shadow-sm">
                        <button
                          onClick={() => toggleChunkExpanded(chunk.id)}
                          className="w-full flex items-center justify-between p-3 hover:bg-gray-50 transition-colors text-left"
                        >
                          <div className="flex items-center gap-3">
                            <div className="w-8 h-8 bg-purple-100 rounded flex items-center justify-center text-purple-600 text-xs font-mono">
                              #{chunk.id}
                            </div>
                            <div>
                              <div className="text-sm font-medium flex items-center gap-2 text-gray-900">
                                <FileText className="w-3 h-3 text-gray-400" />
                                {chunk.source}
                                {chunk.page !== null && (
                                  <span className="text-xs text-gray-500">Page {chunk.page + 1}</span>
                                )}
                              </div>
                              <div className="text-xs text-gray-500">
                                {chunk.length} chars
                                {chunk.start_index !== null && ` • Start: ${chunk.start_index}`}
                              </div>
                            </div>
                          </div>
                          {expandedChunks[chunk.id] ? (
                            <ChevronDown className="w-4 h-4 text-gray-400" />
                          ) : (
                            <ChevronRight className="w-4 h-4 text-gray-400" />
                          )}
                        </button>
                        
                        {expandedChunks[chunk.id] && (
                          <div className="px-3 pb-3">
                            <div className="bg-gray-50 rounded p-3 text-xs font-mono text-gray-700 whitespace-pre-wrap max-h-64 overflow-y-auto border border-gray-200">
                              {chunk.content}
                            </div>
                          </div>
                        )}
                        
                        {!expandedChunks[chunk.id] && (
                          <div className="px-3 pb-3 pt-0">
                            <div className="text-xs text-gray-500 truncate">
                              {chunk.preview}
                            </div>
                          </div>
                        )}
                      </div>
                    ))}
                  </div>
                </>
              ) : (
                <div className="text-center py-8 text-gray-400">
                  <Layers className="w-12 h-12 mx-auto mb-2 opacity-50" />
                  <p>Click refresh to load chunks</p>
                </div>
              )}
            </div>
          )}
        </div>

        {/* Right Panel - Activity Log */}
        <div className="w-80 flex flex-col bg-white border-l border-gray-200">
          <div className="px-4 py-3 border-b border-gray-200 flex items-center justify-between bg-gray-50">
            <div className="flex items-center gap-2">
              <Activity className="w-4 h-4 text-green-500" />
              <h3 className="font-medium text-gray-900">Activity</h3>
              <span className="text-xs text-gray-400">({logs.length})</span>
            </div>
            <button
              onClick={() => setLogs([])}
              className="text-xs text-gray-400 hover:text-gray-600 px-2 py-1 hover:bg-gray-100 rounded"
            >
              Clear
            </button>
          </div>
          
          <div className="flex-1 overflow-y-auto p-2 bg-gray-50">
            {logs.length === 0 ? (
              <div className="text-gray-400 text-center py-8">
                <Activity className="w-8 h-8 mx-auto mb-2 opacity-50" />
                <p className="text-sm">Waiting for activity...</p>
              </div>
            ) : (
              <div className="space-y-1">
                {logs
                  .filter(log => {
                    const msg = log.message;
                    // Filter out noisy logs
                    if (msg.includes('Log viewer connected') || msg.includes('Log viewer disconnected')) return false;
                    if (msg.includes('Listing documents in knowledge base')) return false;
                    if (msg.includes('Found') && msg.includes('documents')) return false;
                    if (msg.includes('HTTP Request:')) return false;
                    return true;
                  })
                  .map((log, i) => {
                  const msg = log.message;
                  const isQuery = msg.includes('💬');
                  const isSearch = msg.includes('🔍') || msg.includes('📄');
                  const isSuccess = msg.includes('✅');
                  const isSource = msg.includes('📚');
                  const isInit = msg.includes('🚀') || msg.includes('🎯');
                  const isError = msg.includes('❌') || log.level === 'ERROR';
                  const isReindex = msg.includes('🔄');
                  
                  return (
                    <div 
                      key={i} 
                      className={`px-2 py-1.5 rounded text-xs fade-in ${
                        isError ? 'bg-red-50 border-l-2 border-red-400' :
                        isQuery ? 'bg-blue-50 border-l-2 border-blue-400' :
                        isSuccess ? 'bg-green-50 border-l-2 border-green-400' :
                        isSource ? 'bg-purple-50 border-l-2 border-purple-400' :
                        isInit ? 'bg-amber-50 border-l-2 border-amber-400' :
                        isReindex ? 'bg-orange-50 border-l-2 border-orange-400' :
                        'bg-white border-l-2 border-gray-200'
                      }`}
                    >
                      <div className="flex items-start justify-between gap-2">
                        <span className={`flex-1 ${
                          isError ? 'text-red-700' :
                          isQuery ? 'text-blue-700' :
                          isSuccess ? 'text-green-700' :
                          isSource ? 'text-purple-700' :
                          isInit ? 'text-amber-700' :
                          isReindex ? 'text-orange-700' :
                          'text-gray-600'
                        }`}>
                          {msg.length > 60 ? msg.substring(0, 60) + '...' : msg}
                        </span>
                        <span className="text-gray-400 text-[10px] whitespace-nowrap">
                          {new Date(log.timestamp).toLocaleTimeString([], {hour: '2-digit', minute:'2-digit', second:'2-digit'})}
                        </span>
                      </div>
                    </div>
                  );
                })}
              </div>
            )}
            <div ref={logsEndRef} />
          </div>

          {/* System Info */}
          <div className="p-3 border-t border-gray-200 text-xs text-gray-500 bg-white">
            <div className="flex items-center gap-2 mb-2">
              <Cpu className="w-3 h-3 text-blue-500" />
              <span>LLM: Foundry Local (qwen2.5)</span>
            </div>
            <div className="flex items-center gap-2 mb-2">
              <Database className="w-3 h-3 text-purple-500" />
              <span>Vector Store: FAISS</span>
            </div>
            <div className="flex items-center gap-2">
              <Zap className="w-3 h-3 text-amber-500" />
              <span>Embeddings: all-MiniLM-L6-v2</span>
            </div>
          </div>
        </div>
      </div>
    </div>
  );
}

export default App;
