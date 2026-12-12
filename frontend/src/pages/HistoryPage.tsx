import { useCallback, useEffect, useMemo, useState } from 'react';
import {
  ChevronDown,
  ChevronUp,
  GitCompareArrows,
  History as HistoryIcon,
  RefreshCw,
} from 'lucide-react';
import { api, ApiError } from '../services/api';
import type { DocumentResponse, HistoryItemResponse, QueryMode } from '../types/api';
import { formatDateTime, formatMs, formatNumber } from '../utils/formatters';
import { AnswerResultCard } from '../components/rag/AnswerResultCard';
import { Card } from '../components/ui/Card';
import { EmptyState, ErrorBanner, LoadingSkeleton } from '../components/ui/States';
import { ArchitectureBadge } from '../components/ui/StatusBadge';

interface HistoryPageProps {
  documents: DocumentResponse[];
  onOpenInCompare: (item: HistoryItemResponse) => void;
}

export function HistoryPage({ documents, onOpenInCompare }: HistoryPageProps) {
  const [filterDocId, setFilterDocId] = useState<string>('');
  const [filterMode, setFilterMode] = useState<QueryMode | 'all'>('all');
  const [items, setItems] = useState<HistoryItemResponse[]>([]);
  const [expandedIds, setExpandedIds] = useState<Record<string, boolean>>({});
  const [loading, setLoading] = useState(true);
  const [error, setError] = useState<string | null>(null);

  const docNameById = useMemo(
    () => Object.fromEntries(documents.map((d) => [d.id, d.original_filename])),
    [documents],
  );

  const loadHistory = useCallback(async () => {
    setLoading(true);
    setError(null);
    try {
      const list = await api.listHistory({
        document_id: filterDocId || undefined,
        limit: 100,
      });
      setItems(list);
    } catch (err) {
      setError(err instanceof ApiError ? err.message : 'Failed to load query history.');
    } finally {
      setLoading(false);
    }
  }, [filterDocId]);

  useEffect(() => {
    void loadHistory();
  }, [loadHistory]);

  const filteredItems = useMemo(() => {
    if (filterMode === 'all') return items;
    return items.filter((i) => i.query.mode === filterMode);
  }, [filterMode, items]);

  const toggleExpand = (id: string) =>
    setExpandedIds((prev) => ({ ...prev, [id]: !prev[id] }));

  return (
    <div className="space-y-6">
      <div className="flex flex-wrap items-center justify-between gap-3">
        <div>
          <h1 className="text-xl font-semibold tracking-tight text-slate-900">
            Query History
          </h1>
          <p className="mt-0.5 text-xs text-slate-500">
            Inspect persisted single, comparison, and benchmark queries, and reopen any previous run in Compare RAG.
          </p>
        </div>
        <div className="flex flex-wrap items-center gap-2">
          <select
            aria-label="Filter history by document"
            value={filterDocId}
            onChange={(e) => setFilterDocId(e.target.value)}
            className="rounded-lg border border-slate-200 bg-white px-3 py-1.5 text-xs text-slate-700"
          >
            <option value="">All documents</option>
            {documents.map((d) => (
              <option key={d.id} value={d.id}>
                {d.original_filename}
              </option>
            ))}
          </select>

          <select
            aria-label="Filter history by mode"
            value={filterMode}
            onChange={(e) => setFilterMode(e.target.value as QueryMode | 'all')}
            className="rounded-lg border border-slate-200 bg-white px-3 py-1.5 text-xs text-slate-700"
          >
            <option value="all">All modes</option>
            <option value="compare">Compare</option>
            <option value="single">Single</option>
            <option value="benchmark">Benchmark</option>
          </select>

          <button
            type="button"
            onClick={() => void loadHistory()}
            disabled={loading}
            className="inline-flex items-center gap-1.5 rounded-lg border border-slate-200 bg-white px-3 py-1.5 text-xs font-medium text-slate-700 hover:bg-slate-50"
          >
            <RefreshCw className={`h-3.5 w-3.5 ${loading ? 'animate-spin' : ''}`} />
            Refresh
          </button>
        </div>
      </div>

      {error && (
        <ErrorBanner title="Could not load history" message={error} onRetry={() => void loadHistory()} />
      )}

      {loading && filteredItems.length === 0 ? (
        <LoadingSkeleton rows={4} />
      ) : filteredItems.length === 0 ? (
        <EmptyState
          icon={<HistoryIcon className="h-5 w-5" />}
          title="No persisted queries found"
          description="Queries run in Compare RAG or Evaluation will be automatically logged here from SQLite."
        />
      ) : (
        <div className="space-y-3">
          {filteredItems.map((item) => {
            const isOpen = !!expandedIds[item.query.id];
            const docName = docNameById[item.query.document_id] || item.query.document_id;
            return (
              <Card key={item.query.id}>
                <div className="p-4">
                  <div className="flex flex-wrap items-start justify-between gap-3">
                    <div className="min-w-0 flex-1">
                      <div className="flex flex-wrap items-center gap-2">
                        <span className="rounded-md bg-slate-100 px-2 py-0.5 font-mono text-[10px] font-semibold text-slate-600 uppercase">
                          {item.query.mode}
                        </span>
                        <span className="text-xs font-medium text-indigo-700">{docName}</span>
                        <span className="text-[11px] text-slate-400">
                          {formatDateTime(item.query.created_at)}
                        </span>
                      </div>
                      <p className="mt-1.5 text-sm font-semibold text-slate-900">
                        {item.query.query_text}
                      </p>

                      <div className="mt-2.5 flex flex-wrap items-center gap-3 text-xs">
                        {item.answers.map((a) => (
                          <div
                            key={a.answer.id}
                            className="inline-flex items-center gap-2 rounded-lg border border-slate-200 bg-slate-50 px-2.5 py-1"
                          >
                            <ArchitectureBadge architecture={a.answer.architecture} />
                            <span className="font-mono text-[11px] text-slate-600">
                              {formatMs(a.answer.total_time_ms)}
                            </span>
                            <span className="font-mono text-[11px] text-slate-400">
                              {formatNumber(a.answer.total_tokens)} tok
                            </span>
                          </div>
                        ))}
                      </div>
                    </div>

                    <div className="flex items-center gap-2">
                      <button
                        type="button"
                        onClick={() => onOpenInCompare(item)}
                        className="inline-flex items-center gap-1 rounded-lg border border-indigo-200 bg-indigo-50 px-2.5 py-1.5 text-xs font-medium text-indigo-700 hover:bg-indigo-100"
                      >
                        <GitCompareArrows className="h-3.5 w-3.5" />
                        Reopen
                      </button>
                      <button
                        type="button"
                        onClick={() => toggleExpand(item.query.id)}
                        className="inline-flex items-center gap-1 rounded-lg border border-slate-200 bg-white px-2.5 py-1.5 text-xs font-medium text-slate-700 hover:bg-slate-50"
                      >
                        {isOpen ? (
                          <>
                            Hide <ChevronUp className="h-3.5 w-3.5" />
                          </>
                        ) : (
                          <>
                            Details <ChevronDown className="h-3.5 w-3.5" />
                          </>
                        )}
                      </button>
                    </div>
                  </div>

                  {isOpen && (
                    <div
                      className={`mt-4 grid gap-4 border-t border-slate-100 pt-4 ${
                        item.answers.length > 1 ? 'xl:grid-cols-3' : 'grid-cols-1'
                      }`}
                    >
                      {item.answers.map((bundled) => (
                        <AnswerResultCard
                          key={bundled.answer.id}
                          architecture={bundled.answer.architecture}
                          result={bundled}
                          compact={item.answers.length > 1}
                        />
                      ))}
                    </div>
                  )}
                </div>
              </Card>
            );
          })}
        </div>
      )}
    </div>
  );
}
