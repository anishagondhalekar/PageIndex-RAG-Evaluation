import { useEffect, useMemo, useState, type FormEvent } from 'react';
import {
  FileText,
  GitCompareArrows,
  Loader2,
  Send,
  Sparkles,
  Zap,
} from 'lucide-react';
import { api, ApiError } from '../services/api';
import type {
  AnswerWithContexts,
  ArchitectureName,
  DocumentResponse,
  HistoryItemResponse,
  IndexRecord,
} from '../types/api';
import {
  ARCHITECTURE_ORDER,
  ARCHITECTURES,
  formatMs,
  formatNumber,
} from '../utils/formatters';
import { AnswerResultCard } from '../components/rag/AnswerResultCard';
import { Card } from '../components/ui/Card';
import { EmptyState, ErrorBanner } from '../components/ui/States';
import { IndexStatusBadge } from '../components/ui/StatusBadge';

export type RagSelectionMode = ArchitectureName | 'compare';

interface CompareRagPageProps {
  documents: DocumentResponse[];
  indexesByDoc: Record<string, IndexRecord[]>;
  selectedDocumentId: string;
  onSelectDocument: (documentId: string) => void;
  onNavigateToDocuments: () => void;
  initialHistoryItem?: HistoryItemResponse | null;
  onClearInitialHistoryItem?: () => void;
  onQueryCompleted?: () => void;
}

const MODE_OPTIONS: { id: RagSelectionMode; label: string; badge: string }[] = [
  { id: 'compare', label: 'Compare All (3-Way)', badge: 'Concurrent' },
  { id: 'vector', label: 'Vector RAG', badge: 'Flat FAISS' },
  { id: 'hierarchical', label: 'Hierarchical RAG', badge: '2-Stage' },
  { id: 'pageindex', label: 'Page-Indexed RAG', badge: 'Tree Search' },
];

export function CompareRagPage({
  documents,
  indexesByDoc,
  selectedDocumentId,
  onSelectDocument,
  onNavigateToDocuments,
  initialHistoryItem,
  onClearInitialHistoryItem,
  onQueryCompleted,
}: CompareRagPageProps) {
  const [mode, setMode] = useState<RagSelectionMode>('compare');
  const [question, setQuestion] = useState('');
  const [isRunning, setIsRunning] = useState(false);
  const [runError, setRunError] = useState<string | null>(null);
  const [activeQueryText, setActiveQueryText] = useState<string | null>(null);
  const [activeMode, setActiveMode] = useState<RagSelectionMode>('compare');
  const [resultsByArch, setResultsByArch] = useState<
    Partial<Record<ArchitectureName, AnswerWithContexts>>
  >({});

  // Load a persisted query from History if requested
  useEffect(() => {
    if (!initialHistoryItem) return;
    onSelectDocument(initialHistoryItem.query.document_id);
    setQuestion(initialHistoryItem.query.query_text);
    setActiveQueryText(initialHistoryItem.query.query_text);

    const mapped: Partial<Record<ArchitectureName, AnswerWithContexts>> = {};
    for (const item of initialHistoryItem.answers) {
      mapped[item.answer.architecture] = item;
    }
    setResultsByArch(mapped);

    if (initialHistoryItem.answers.length === 1 && initialHistoryItem.query.mode === 'single') {
      const singleArch = initialHistoryItem.answers[0].answer.architecture;
      setMode(singleArch);
      setActiveMode(singleArch);
    } else {
      setMode('compare');
      setActiveMode('compare');
    }
    onClearInitialHistoryItem?.();
  }, [initialHistoryItem, onClearInitialHistoryItem, onSelectDocument]);

  const selectedDoc = useMemo(
    () => documents.find((d) => d.id === selectedDocumentId) ?? null,
    [documents, selectedDocumentId],
  );

  const selectedDocIndexes = useMemo(() => {
    if (!selectedDoc) return {};
    const list = indexesByDoc[selectedDoc.id] ?? [];
    return Object.fromEntries(list.map((r) => [r.architecture, r])) as Partial<
      Record<ArchitectureName, IndexRecord>
    >;
  }, [indexesByDoc, selectedDoc]);

  const readyCount = ARCHITECTURE_ORDER.filter(
    (arch) => selectedDocIndexes[arch]?.status === 'completed',
  ).length;

  const handleSubmit = async (e?: FormEvent) => {
    e?.preventDefault();
    if (!selectedDoc) {
      setRunError('Please upload and select a document first.');
      return;
    }
    const trimmed = question.trim();
    if (!trimmed) {
      setRunError('Please enter a research question.');
      return;
    }

    setRunError(null);
    setIsRunning(true);
    setActiveQueryText(trimmed);
    setActiveMode(mode);
    setResultsByArch({});

    try {
      if (mode === 'compare') {
        const resp = await api.compareArchitectures({
          document_id: selectedDoc.id,
          query: trimmed,
        });
        setResultsByArch(resp.results);
      } else {
        const resp = await api.querySingle({
          document_id: selectedDoc.id,
          query: trimmed,
          architecture: mode,
        });
        const first = resp.answers[0];
        setResultsByArch(first ? { [mode]: first } : {});
      }
      onQueryCompleted?.();
    } catch (err) {
      setRunError(
        err instanceof ApiError
          ? err.message
          : 'Failed to execute query against the FastAPI backend.',
      );
    } finally {
      setIsRunning(false);
    }
  };

  // Compute comparison summary highlights when Compare All has results
  const compareSummary = useMemo(() => {
    if (activeMode !== 'compare') return null;
    const entries = ARCHITECTURE_ORDER.map((arch) => ({
      arch,
      item: resultsByArch[arch],
    })).filter(
      (e): e is { arch: ArchitectureName; item: AnswerWithContexts } =>
        !!e.item && e.item.answer.status === 'success',
    );
    if (entries.length === 0) return null;

    const withTime = entries.filter((e) => e.item.answer.total_time_ms !== null);
    const fastest = withTime.sort(
      (a, b) => (a.item.answer.total_time_ms ?? 0) - (b.item.answer.total_time_ms ?? 0),
    )[0];

    const withTokens = entries.filter((e) => e.item.answer.total_tokens !== null);
    const lowestTokens = withTokens.sort(
      (a, b) => (a.item.answer.total_tokens ?? 0) - (b.item.answer.total_tokens ?? 0),
    )[0];

    const allCitedPages = Array.from(
      new Set(entries.flatMap((e) => e.item.answer.cited_pages)),
    ).sort((a, b) => a - b);

    return { fastest, lowestTokens, allCitedPages, successCount: entries.length };
  }, [activeMode, resultsByArch]);

  const hasAnyResults = Object.keys(resultsByArch).length > 0;

  return (
    <div className="space-y-6">
      {/* Header */}
      <div className="flex flex-wrap items-center justify-between gap-3">
        <div>
          <h1 className="text-xl font-semibold tracking-tight text-slate-900">
            Compare RAG Workbench
          </h1>
          <p className="mt-0.5 text-xs text-slate-500">
            Query a single architecture or run Vector, Hierarchical, and Page-Indexed RAG concurrently using the same Groq prompt and parameters.
          </p>
        </div>
      </div>

      {/* Query Control Panel */}
      <Card className="p-5">
        <form onSubmit={(e) => void handleSubmit(e)} className="space-y-4">
          <div className="grid gap-4 lg:grid-cols-12">
            {/* Document Selector */}
            <div className="lg:col-span-5">
              <label
                htmlFor="rag-document-select"
                className="mb-1.5 block text-xs font-semibold text-slate-700"
              >
                Target Document
              </label>
              {documents.length === 0 ? (
                <button
                  type="button"
                  onClick={onNavigateToDocuments}
                  className="flex w-full items-center justify-between rounded-lg border border-dashed border-slate-300 bg-slate-50 px-3 py-2 text-xs text-slate-600 hover:border-indigo-400 hover:text-indigo-700"
                >
                  <span>No PDFs uploaded — click to upload one</span>
                  <FileText className="h-4 w-4" />
                </button>
              ) : (
                <select
                  id="rag-document-select"
                  value={selectedDocumentId}
                  onChange={(e) => onSelectDocument(e.target.value)}
                  className="w-full rounded-lg border border-slate-300 bg-white px-3 py-2 text-sm text-slate-900 shadow-2xs focus:border-indigo-500 focus:ring-2 focus:ring-indigo-500/20 focus:outline-none"
                >
                  {documents.map((doc) => (
                    <option key={doc.id} value={doc.id}>
                      {doc.original_filename} ({doc.page_count} pp.)
                    </option>
                  ))}
                </select>
              )}

              {selectedDoc && (
                <div className="mt-2 flex flex-wrap items-center gap-1.5">
                  {ARCHITECTURE_ORDER.map((arch) => (
                    <IndexStatusBadge
                      key={arch}
                      architecture={arch}
                      status={selectedDocIndexes[arch]?.status}
                    />
                  ))}
                </div>
              )}
            </div>

            {/* Architecture Mode Selector */}
            <div className="lg:col-span-7">
              <span className="mb-1.5 block text-xs font-semibold text-slate-700">
                Retrieval Mode
              </span>
              <div className="grid grid-cols-2 gap-2 sm:grid-cols-4">
                {MODE_OPTIONS.map((opt) => {
                  const selected = mode === opt.id;
                  return (
                    <button
                      key={opt.id}
                      type="button"
                      onClick={() => setMode(opt.id)}
                      className={`flex flex-col items-start rounded-lg border px-3 py-2 text-left transition ${
                        selected
                          ? 'border-indigo-600 bg-indigo-50/80 text-indigo-950 ring-1 ring-indigo-600/30'
                          : 'border-slate-200 bg-white text-slate-700 hover:border-slate-300 hover:bg-slate-50'
                      }`}
                    >
                      <span className="text-xs font-semibold">{opt.label}</span>
                      <span
                        className={`mt-0.5 text-[10px] ${
                          selected ? 'text-indigo-700' : 'text-slate-400'
                        }`}
                      >
                        {opt.badge}
                      </span>
                    </button>
                  );
                })}
              </div>
            </div>
          </div>

          {selectedDoc && readyCount === 0 && (
            <div className="flex flex-wrap items-center justify-between gap-2 rounded-lg border border-amber-200 bg-amber-50 px-3.5 py-2.5 text-xs text-amber-900">
              <span>
                No retrieval indexes are completed yet for{' '}
                <strong>{selectedDoc.original_filename}</strong>. Build or wait for indexing in Documents before querying.
              </span>
              <button
                type="button"
                onClick={onNavigateToDocuments}
                className="rounded-md border border-amber-300 bg-white px-2.5 py-1 text-xs font-medium text-amber-800 hover:bg-amber-100"
              >
                Manage Indexes
              </button>
            </div>
          )}

          {/* Question Input */}
          <div>
            <label
              htmlFor="rag-question-input"
              className="mb-1.5 block text-xs font-semibold text-slate-700"
            >
              Research Question
            </label>
            <div className="flex flex-col gap-2.5 sm:flex-row">
              <textarea
                id="rag-question-input"
                rows={2}
                value={question}
                onChange={(e) => setQuestion(e.target.value)}
                onKeyDown={(e) => {
                  if ((e.ctrlKey || e.metaKey) && e.key === 'Enter') {
                    e.preventDefault();
                    void handleSubmit();
                  }
                }}
                placeholder="Ask a technical question grounded in the selected PDF (e.g., How does scaled dot-product attention prevent vanishing gradients in softmax?)..."
                className="min-h-[68px] flex-1 resize-y rounded-xl border border-slate-300 bg-white px-3.5 py-2.5 text-sm text-slate-900 placeholder:text-slate-400 focus:border-indigo-500 focus:ring-2 focus:ring-indigo-500/20 focus:outline-none"
              />
              <button
                type="submit"
                disabled={isRunning || !selectedDoc || !question.trim()}
                className="inline-flex shrink-0 items-center justify-center gap-2 rounded-xl bg-indigo-600 px-5 py-3 text-sm font-semibold text-white shadow-xs transition hover:bg-indigo-700 disabled:cursor-not-allowed disabled:bg-slate-200 disabled:text-slate-500 sm:self-end"
              >
                {isRunning ? (
                  <>
                    <Loader2 className="h-4 w-4 animate-spin" />
                    {mode === 'compare' ? 'Comparing...' : 'Querying...'}
                  </>
                ) : (
                  <>
                    {mode === 'compare' ? (
                      <GitCompareArrows className="h-4 w-4" />
                    ) : (
                      <Send className="h-4 w-4" />
                    )}
                    {mode === 'compare' ? 'Compare All' : `Run ${ARCHITECTURES[mode].shortLabel}`}
                  </>
                )}
              </button>
            </div>
            <p className="mt-1.5 text-[11px] text-slate-400">
              Press Ctrl+Enter to submit • Answers cite pages strictly from retrieved context and admit insufficient evidence when absent.
            </p>
          </div>
        </form>
      </Card>

      {runError && (
        <ErrorBanner
          title="Query Execution Failed"
          message={runError}
          onRetry={() => void handleSubmit()}
        />
      )}

      {/* Results Area */}
      {isRunning ? (
        <div className="space-y-4">
          <div className="flex items-center gap-2 text-xs font-medium text-indigo-700">
            <Loader2 className="h-4 w-4 animate-spin" />
            {activeMode === 'compare'
              ? `Running concurrent retrieval & Groq generation across all 3 architectures for "${activeQueryText}"...`
              : `Running ${ARCHITECTURES[activeMode].label} for "${activeQueryText}"...`}
          </div>
          {activeMode === 'compare' ? (
            <div className="grid gap-4 xl:grid-cols-3">
              {ARCHITECTURE_ORDER.map((arch) => (
                <AnswerResultCard key={arch} architecture={arch} isLoading compact />
              ))}
            </div>
          ) : (
            <AnswerResultCard architecture={activeMode} isLoading />
          )}
        </div>
      ) : hasAnyResults ? (
        <div className="space-y-4">
          {/* Active Query Banner & Comparison Highlights */}
          <div className="flex flex-wrap items-center justify-between gap-3 rounded-xl border border-slate-200 bg-white px-4 py-3 shadow-2xs">
            <div className="min-w-0">
              <div className="text-[11px] font-semibold tracking-wide text-slate-400 uppercase">
                Query ({activeMode === 'compare' ? 'Parallel 3-Way Comparison' : ARCHITECTURES[activeMode].label})
              </div>
              <div className="mt-0.5 text-sm font-medium text-slate-900">{activeQueryText}</div>
            </div>

            {compareSummary && (
              <div className="flex flex-wrap items-center gap-2 text-xs">
                {compareSummary.fastest && (
                  <span className="inline-flex items-center gap-1 rounded-lg border border-emerald-200 bg-emerald-50 px-2.5 py-1 font-medium text-emerald-800">
                    <Zap className="h-3.5 w-3.5 text-emerald-600" />
                    Fastest: {ARCHITECTURES[compareSummary.fastest.arch].shortLabel} (
                    {formatMs(compareSummary.fastest.item.answer.total_time_ms)})
                  </span>
                )}
                {compareSummary.lowestTokens && (
                  <span className="inline-flex items-center gap-1 rounded-lg border border-indigo-200 bg-indigo-50 px-2.5 py-1 font-medium text-indigo-800">
                    <Sparkles className="h-3.5 w-3.5 text-indigo-600" />
                    Leanest: {ARCHITECTURES[compareSummary.lowestTokens.arch].shortLabel} (
                    {formatNumber(compareSummary.lowestTokens.item.answer.total_tokens)} tok)
                  </span>
                )}
              </div>
            )}
          </div>

          {activeMode === 'compare' ? (
            <div className="grid gap-4 xl:grid-cols-3">
              {ARCHITECTURE_ORDER.map((arch) => (
                <AnswerResultCard
                  key={arch}
                  architecture={arch}
                  result={resultsByArch[arch]}
                  compact
                  onGoToDocuments={onNavigateToDocuments}
                />
              ))}
            </div>
          ) : (
            <AnswerResultCard
              architecture={activeMode}
              result={resultsByArch[activeMode]}
              onGoToDocuments={onNavigateToDocuments}
            />
          )}
        </div>
      ) : (
        <EmptyState
          icon={<GitCompareArrows className="h-5 w-5" />}
          title="Ready for comparative question answering"
          description={
            documents.length === 0
              ? 'Upload and index a PDF in the Documents tab first, then return here to run single or side-by-side RAG queries.'
              : 'Select an indexed PDF, choose a single architecture or Compare All, and enter a question above to inspect cited answers, latencies, tokens, and retrieved contexts.'
          }
          action={
            documents.length === 0 ? (
              <button
                type="button"
                onClick={onNavigateToDocuments}
                className="rounded-lg bg-indigo-600 px-3.5 py-2 text-xs font-medium text-white hover:bg-indigo-700"
              >
                Go to Documents
              </button>
            ) : undefined
          }
        />
      )}
    </div>
  );
}
