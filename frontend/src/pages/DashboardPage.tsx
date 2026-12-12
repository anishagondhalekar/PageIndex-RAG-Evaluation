import { useCallback, useEffect, useMemo, useState } from 'react';
import {
  Activity,
  AlertTriangle,
  BarChart3,
  Coins,
  Database,
  FileText,
  FlaskConical,
  HardDrive,
  MessageSquare,
  RefreshCw,
  TrendingUp,
} from 'lucide-react';
import {
  Bar,
  BarChart,
  CartesianGrid,
  Legend,
  ResponsiveContainer,
  Tooltip,
  XAxis,
  YAxis,
} from 'recharts';
import { api, ApiError } from '../services/api';
import type {
  ArchitectureMetricsSummary,
  ArchitectureName,
  CategoryArchitectureMetrics,
  DashboardMetricsResponse,
  DocumentResponse,
  EvalRunRecord,
  MetricStats,
} from '../types/api';
import {
  ARCHITECTURE_ORDER,
  ARCHITECTURES,
  formatBytes,
  formatMs,
  formatNumber,
  formatScore,
} from '../utils/formatters';
import { Card, CardHeader } from '../components/ui/Card';
import { EmptyState, ErrorBanner, LoadingSkeleton } from '../components/ui/States';
import { ArchitectureBadge } from '../components/ui/StatusBadge';

interface DashboardPageProps {
  documents: DocumentResponse[];
  onNavigateToCompare: () => void;
  onNavigateToEvaluation: () => void;
}

type CategoryMetricKey =
  | 'correctness'
  | 'relevance'
  | 'faithfulness'
  | 'context_relevance'
  | 'page_f1'
  | 'citation_accuracy'
  | 'total_latency_ms'
  | 'total_tokens';

const CATEGORY_METRIC_OPTIONS: { key: CategoryMetricKey; label: string; isPercent: boolean }[] = [
  { key: 'correctness', label: 'Answer Correctness (%)', isPercent: true },
  { key: 'relevance', label: 'Answer Relevance (%)', isPercent: true },
  { key: 'faithfulness', label: 'Groundedness (%)', isPercent: true },
  { key: 'context_relevance', label: 'Retrieval Relevance (%)', isPercent: true },
  { key: 'page_f1', label: 'Page F1 (%)', isPercent: true },
  { key: 'citation_accuracy', label: 'Citation Accuracy (%)', isPercent: true },
  { key: 'total_latency_ms', label: 'Total Latency (ms)', isPercent: false },
  { key: 'total_tokens', label: 'Total Tokens', isPercent: false },
];

function formatScoreWithStd(mean: number | null | undefined, std: number | null | undefined): string {
  if (mean === null || mean === undefined) return '—';
  const base = formatScore(mean);
  if (std === null || std === undefined) return base;
  return `${base} ± ${(std * 100).toFixed(1)}%`;
}

function formatMsWithStd(mean: number | null | undefined, std: number | null | undefined): string {
  if (mean === null || mean === undefined) return '—';
  const base = formatMs(mean);
  if (std === null || std === undefined) return base;
  return `${base} ± ${Math.round(std)} ms`;
}

function formatStatCell(stats: MetricStats, isPercent: boolean, isMs = false): string {
  if (stats.mean === null || stats.mean === undefined) return '—';
  if (isPercent) {
    return `${(stats.mean * 100).toFixed(1)}%${stats.std !== null ? ` ± ${(stats.std * 100).toFixed(1)}` : ''}`;
  }
  if (isMs) {
    return `${Math.round(stats.mean)} ms${stats.std !== null ? ` ± ${Math.round(stats.std)}` : ''}`;
  }
  return `${Math.round(stats.mean)}${stats.std !== null ? ` ± ${Math.round(stats.std)}` : ''}`;
}

export function DashboardPage({
  documents,
  onNavigateToCompare,
  onNavigateToEvaluation,
}: DashboardPageProps) {
  const [filterDocId, setFilterDocId] = useState<string>('');
  const [filterEvalRunId, setFilterEvalRunId] = useState<string>('');
  const [categoryMetric, setCategoryMetric] = useState<CategoryMetricKey>('correctness');

  const [metrics, setMetrics] = useState<DashboardMetricsResponse | null>(null);
  const [evalRuns, setEvalRuns] = useState<EvalRunRecord[]>([]);
  const [loading, setLoading] = useState(true);
  const [error, setError] = useState<string | null>(null);

  const loadDashboard = useCallback(async () => {
    setLoading(true);
    setError(null);
    try {
      const [m, runs] = await Promise.all([
        api.getDashboardMetrics({
          document_id: filterDocId || undefined,
          eval_run_id: filterEvalRunId || undefined,
        }),
        api.listEvaluations({
          document_id: filterDocId || undefined,
          limit: 50,
        }),
      ]);
      setMetrics(m);
      setEvalRuns(runs);
    } catch (err) {
      setError(
        err instanceof ApiError ? err.message : 'Failed to load dashboard metrics from backend.',
      );
    } finally {
      setLoading(false);
    }
  }, [filterDocId, filterEvalRunId]);

  useEffect(() => {
    void loadDashboard();
  }, [loadDashboard]);

  const hasEvaluations = useMemo(
    () => (metrics?.architectures.some((a) => a.eval_count > 0) ?? false),
    [metrics],
  );

  const hasAnyQueries = useMemo(
    () => (metrics?.architectures.some((a) => a.query_count > 0) ?? false),
    [metrics],
  );

  const qualityChartData = useMemo(() => {
    if (!metrics || !hasEvaluations) return [];
    return metrics.architectures.map((a) => ({
      name: ARCHITECTURES[a.architecture].shortLabel,
      correctness: a.avg_correctness ? Number((a.avg_correctness * 100).toFixed(1)) : 0,
      relevance: a.avg_relevance ? Number((a.avg_relevance * 100).toFixed(1)) : 0,
      groundedness: a.avg_faithfulness ? Number((a.avg_faithfulness * 100).toFixed(1)) : 0,
      retrievalRelevance: a.avg_context_relevance
        ? Number((a.avg_context_relevance * 100).toFixed(1))
        : 0,
    }));
  }, [hasEvaluations, metrics]);

  const retrievalChartData = useMemo(() => {
    if (!metrics || !hasEvaluations) return [];
    return metrics.architectures.map((a) => ({
      name: ARCHITECTURES[a.architecture].shortLabel,
      precision: a.avg_citation_precision ? Number((a.avg_citation_precision * 100).toFixed(1)) : 0,
      recall: a.avg_citation_recall ? Number((a.avg_citation_recall * 100).toFixed(1)) : 0,
      f1: a.avg_page_f1 ? Number((a.avg_page_f1 * 100).toFixed(1)) : 0,
      citationAccuracy: a.avg_citation_accuracy
        ? Number((a.avg_citation_accuracy * 100).toFixed(1))
        : 0,
    }));
  }, [hasEvaluations, metrics]);

  const operationalLatencyData = useMemo(() => {
    if (!metrics) return [];
    return metrics.architectures.map((a) => {
      const retMs = a.avg_eval_retrieval_latency_ms ?? a.avg_retrieval_time_ms ?? 0;
      const totMs = a.avg_eval_latency_ms ?? a.avg_total_time_ms ?? 0;
      const genMs = Math.max(0, totMs - retMs);
      return {
        name: ARCHITECTURES[a.architecture].shortLabel,
        retrievalMs: Math.round(retMs),
        generationMs: Math.round(genMs),
        indexingMs: Math.round(a.avg_indexing_time_ms ?? 0),
      };
    });
  }, [metrics]);

  const operationalTokenStorageData = useMemo(() => {
    if (!metrics) return [];
    return metrics.architectures.map((a) => {
      const promptT = a.avg_eval_prompt_tokens ?? a.avg_prompt_tokens ?? 0;
      const compT = a.avg_eval_completion_tokens ?? a.avg_completion_tokens ?? 0;
      return {
        name: ARCHITECTURES[a.architecture].shortLabel,
        promptTokens: Math.round(promptT),
        completionTokens: Math.round(compT),
        storageKb: a.avg_storage_bytes ? Number((a.avg_storage_bytes / 1024).toFixed(1)) : 0,
      };
    });
  }, [metrics]);

  // Build category-level chart & table data
  const categoryNames = useMemo(() => {
    if (!metrics) return [];
    return Array.from(new Set(metrics.categories.map((c) => c.category)));
  }, [metrics]);

  const categoryLookup = useMemo(() => {
    const map: Record<string, Partial<Record<ArchitectureName, CategoryArchitectureMetrics>>> = {};
    for (const row of metrics?.categories ?? []) {
      if (!map[row.category]) map[row.category] = {};
      map[row.category][row.architecture] = row;
    }
    return map;
  }, [metrics]);

  const selectedCatMeta =
    CATEGORY_METRIC_OPTIONS.find((m) => m.key === categoryMetric) ?? CATEGORY_METRIC_OPTIONS[0];

  const categoryChartData = useMemo(() => {
    return categoryNames.map((cat) => {
      const row: Record<string, string | number> = { category: cat };
      for (const arch of ARCHITECTURE_ORDER) {
        const entry = categoryLookup[cat]?.[arch];
        const stat = entry?.[categoryMetric];
        const val = stat?.mean;
        row[arch] =
          val !== null && val !== undefined
            ? selectedCatMeta.isPercent
              ? Number((val * 100).toFixed(1))
              : Math.round(val)
            : 0;
      }
      return row;
    });
  }, [categoryLookup, categoryMetric, categoryNames, selectedCatMeta.isPercent]);

  // Dynamically derive data-driven strengths & weaknesses ONLY from actual measured results
  const measuredInsights = useMemo(() => {
    if (!metrics || !hasEvaluations) return [];
    const active = metrics.architectures.filter((a) => a.eval_success_count > 0);
    if (active.length === 0) return [];

    const maxBy = (fn: (a: ArchitectureMetricsSummary) => number | null | undefined) => {
      const valid = active.filter((a) => fn(a) !== null && fn(a) !== undefined);
      if (valid.length === 0) return null;
      return valid.reduce((best, cur) => ((fn(cur) ?? -1) > (fn(best) ?? -1) ? cur : best));
    };
    const minBy = (fn: (a: ArchitectureMetricsSummary) => number | null | undefined) => {
      const valid = active.filter((a) => fn(a) !== null && fn(a) !== undefined);
      if (valid.length === 0) return null;
      return valid.reduce((best, cur) => ((fn(cur) ?? Infinity) < (fn(best) ?? Infinity) ? cur : best));
    };

    const bestCorrect = maxBy((a) => a.avg_correctness);
    const bestFaithful = maxBy((a) => a.avg_faithfulness);
    const bestPageF1 = maxBy((a) => a.avg_page_f1);
    const fastestTotal = minBy((a) => a.avg_eval_latency_ms ?? a.avg_total_time_ms);
    const leanestTokens = minBy((a) => a.avg_eval_total_tokens ?? a.avg_total_tokens);
    const smallestStorage = minBy((a) => a.avg_storage_bytes);

    return active.map((a) => {
      const strengths: string[] = [];
      const weaknesses: string[] = [];

      if (bestCorrect?.architecture === a.architecture) {
        strengths.push(`Highest measured correctness (${formatScore(a.avg_correctness)})`);
      }
      if (bestFaithful?.architecture === a.architecture) {
        strengths.push(`Highest measured groundedness (${formatScore(a.avg_faithfulness)})`);
      }
      if (bestPageF1?.architecture === a.architecture) {
        strengths.push(`Highest page retrieval F1 (${formatScore(a.avg_page_f1)})`);
      }
      if (fastestTotal?.architecture === a.architecture) {
        strengths.push(
          `Lowest end-to-end latency (${formatMs(a.avg_eval_latency_ms ?? a.avg_total_time_ms)})`,
        );
      }
      if (leanestTokens?.architecture === a.architecture) {
        strengths.push(
          `Lowest token usage (${formatNumber(a.avg_eval_total_tokens ?? a.avg_total_tokens)} tokens/q)`,
        );
      }
      if (smallestStorage?.architecture === a.architecture) {
        strengths.push(
          `Smallest index storage (${formatBytes(a.avg_storage_bytes ?? 0)})`,
        );
      }

      if (a.eval_failure_count > 0) {
        weaknesses.push(`${a.eval_failure_count} failed evaluation item(s)`);
      }
      if (a.avg_correctness !== null && bestCorrect && a.architecture !== bestCorrect.architecture) {
        const diff = ((bestCorrect.avg_correctness ?? 0) - a.avg_correctness) * 100;
        if (diff >= 1.0) {
          weaknesses.push(`Correctness trails top result by ${diff.toFixed(1)} pp`);
        }
      }
      if (a.avg_page_f1 !== null && bestPageF1 && a.architecture !== bestPageF1.architecture) {
        const diff = ((bestPageF1.avg_page_f1 ?? 0) - a.avg_page_f1) * 100;
        if (diff >= 1.0) {
          weaknesses.push(`Page F1 trails top result by ${diff.toFixed(1)} pp`);
        }
      }
      const myLat = a.avg_eval_latency_ms ?? a.avg_total_time_ms;
      const fastLat = fastestTotal?.avg_eval_latency_ms ?? fastestTotal?.avg_total_time_ms;
      if (myLat !== null && myLat !== undefined && fastLat && a.architecture !== fastestTotal?.architecture) {
        const ratio = myLat / fastLat;
        if (ratio >= 1.2) {
          weaknesses.push(`${ratio.toFixed(1)}× slower latency than fastest architecture`);
        }
      }

      return {
        architecture: a.architecture,
        strengths: strengths.length > 0 ? strengths : ['Consistent baseline metrics across evaluated queries'],
        weaknesses: weaknesses.length > 0 ? weaknesses : ['No major regressions observed in this dataset'],
      };
    });
  }, [hasEvaluations, metrics]);

  return (
    <div className="space-y-6">
      {/* Header & Filters */}
      <div className="flex flex-wrap items-center justify-between gap-3">
        <div>
          <h1 className="text-xl font-semibold tracking-tight text-slate-900">
            Evaluation &amp; Telemetry Dashboard
          </h1>
          <p className="mt-0.5 text-xs text-slate-500">
            Live SQLite metrics across quality, retrieval, operational costs, and per-category benchmark variance.
          </p>
        </div>

        <div className="flex flex-wrap items-center gap-2">
          <select
            aria-label="Filter by document"
            value={filterDocId}
            onChange={(e) => {
              setFilterDocId(e.target.value);
              setFilterEvalRunId('');
            }}
            className="rounded-lg border border-slate-200 bg-white px-3 py-1.5 text-xs text-slate-700"
          >
            <option value="">All Documents</option>
            {documents.map((d) => (
              <option key={d.id} value={d.id}>
                {d.original_filename}
              </option>
            ))}
          </select>

          <select
            aria-label="Filter by experiment"
            value={filterEvalRunId}
            onChange={(e) => setFilterEvalRunId(e.target.value)}
            className="rounded-lg border border-slate-200 bg-white px-3 py-1.5 text-xs text-slate-700"
          >
            <option value="">All Experiments</option>
            {evalRuns.map((run) => (
              <option key={run.id} value={run.id}>
                {run.dataset_name} ({run.repetitions}x • {run.status})
              </option>
            ))}
          </select>

          <button
            type="button"
            onClick={() => void loadDashboard()}
            disabled={loading}
            className="inline-flex items-center gap-1.5 rounded-lg border border-slate-200 bg-white px-3 py-1.5 text-xs font-medium text-slate-700 shadow-2xs hover:bg-slate-50 disabled:opacity-50"
          >
            <RefreshCw className={`h-3.5 w-3.5 ${loading ? 'animate-spin' : ''}`} />
            Refresh
          </button>
        </div>
      </div>

      {error && (
        <ErrorBanner
          title="Could not load dashboard metrics"
          message={error}
          onRetry={() => void loadDashboard()}
        />
      )}

      {loading && !metrics ? (
        <LoadingSkeleton rows={4} />
      ) : metrics ? (
        <>
          {/* KPI Summary Cards */}
          <div className="grid gap-4 sm:grid-cols-2 lg:grid-cols-4">
            <Card className="p-5">
              <div className="flex items-center justify-between">
                <span className="text-xs font-medium text-slate-500">Uploaded PDFs</span>
                <FileText className="h-4 w-4 text-indigo-500" />
              </div>
              <p className="mt-2 font-mono text-2xl font-semibold text-slate-900">
                {metrics.total_documents}
              </p>
              <p className="mt-1 text-[11px] text-slate-400">Stored &amp; page-extracted</p>
            </Card>

            <Card className="p-5">
              <div className="flex items-center justify-between">
                <span className="text-xs font-medium text-slate-500">Total Queries</span>
                <MessageSquare className="h-4 w-4 text-emerald-500" />
              </div>
              <p className="mt-2 font-mono text-2xl font-semibold text-slate-900">
                {metrics.total_queries}
              </p>
              <p className="mt-1 text-[11px] text-slate-400">Single, Compare &amp; Benchmark</p>
            </Card>

            <Card className="p-5">
              <div className="flex items-center justify-between">
                <span className="text-xs font-medium text-slate-500">Evaluation Runs</span>
                <FlaskConical className="h-4 w-4 text-amber-500" />
              </div>
              <p className="mt-2 font-mono text-2xl font-semibold text-slate-900">
                {metrics.total_eval_runs}
              </p>
              <p className="mt-1 text-[11px] text-slate-400">Persisted in SQLite</p>
            </Card>

            <Card className="p-5">
              <div className="flex items-center justify-between">
                <span className="text-xs font-medium text-slate-500">Evaluated Samples</span>
                <Activity className="h-4 w-4 text-violet-500" />
              </div>
              <p className="mt-2 font-mono text-2xl font-semibold text-slate-900">
                {metrics.architectures.reduce((acc, a) => acc + a.eval_count, 0)}
              </p>
              <p className="mt-1 text-[11px] text-slate-400">Across all 3 architectures</p>
            </Card>
          </div>

          {!hasEvaluations && !hasAnyQueries ? (
            <EmptyState
              icon={<BarChart3 className="h-5 w-5" />}
              title="No benchmark experiments executed yet"
              description="Metrics and comparative charts are calculated strictly from persisted evaluation records in SQLite. Run the 30-question benchmark in Evaluation or ask questions in Compare RAG to populate live charts."
              action={
                <div className="flex flex-wrap justify-center gap-2">
                  <button
                    type="button"
                    onClick={onNavigateToEvaluation}
                    className="rounded-lg bg-indigo-600 px-3.5 py-2 text-xs font-medium text-white hover:bg-indigo-700"
                  >
                    Run Benchmark Evaluation
                  </button>
                  <button
                    type="button"
                    onClick={onNavigateToCompare}
                    className="rounded-lg border border-slate-200 bg-white px-3.5 py-2 text-xs font-medium text-slate-700 hover:bg-slate-50"
                  >
                    Open Compare RAG
                  </button>
                </div>
              }
            />
          ) : (
            <>
              {/* Group 1: Quality Metrics */}
              <div className="space-y-4">
                <div className="flex items-center gap-2">
                  <TrendingUp className="h-4 w-4 text-indigo-600" />
                  <h2 className="text-sm font-semibold text-slate-900">
                    1. Answer &amp; Retrieval Quality Metrics (Mean ± Std Dev)
                  </h2>
                </div>

                {!hasEvaluations ? (
                  <EmptyState
                    icon={<FlaskConical className="h-5 w-5" />}
                    title="No LLM-judge quality evaluations recorded yet"
                    description="Run an evaluation in the Evaluation tab to measure Answer Correctness, Answer Relevance, Groundedness, and Retrieval Relevance."
                    action={
                      <button
                        type="button"
                        onClick={onNavigateToEvaluation}
                        className="rounded-lg bg-indigo-600 px-3.5 py-2 text-xs font-medium text-white hover:bg-indigo-700"
                      >
                        Go to Evaluation
                      </button>
                    }
                  />
                ) : (
                  <div className="grid gap-6 lg:grid-cols-12">
                    <Card className="lg:col-span-6">
                      <CardHeader
                        title="Quality Scorecards"
                        subtitle="4 Groq LLM-as-a-judge evaluators (temperature = 0.0)"
                      />
                      <div className="overflow-x-auto">
                        <table className="w-full text-left text-xs">
                          <thead className="border-b border-slate-100 bg-slate-50/70 text-[11px] font-semibold text-slate-500 uppercase">
                            <tr>
                              <th className="px-4 py-2.5">Arch</th>
                              <th className="px-3 py-2.5">Correctness</th>
                              <th className="px-3 py-2.5">Relevance</th>
                              <th className="px-3 py-2.5">Groundedness</th>
                              <th className="px-3 py-2.5">Ret. Rel.</th>
                            </tr>
                          </thead>
                          <tbody className="divide-y divide-slate-100">
                            {metrics.architectures.map((a) => (
                              <tr key={a.architecture}>
                                <td className="px-4 py-3">
                                  <ArchitectureBadge architecture={a.architecture} />
                                </td>
                                <td className="px-3 py-3 font-mono text-slate-900">
                                  {formatScoreWithStd(a.avg_correctness, a.std_correctness)}
                                </td>
                                <td className="px-3 py-3 font-mono text-slate-900">
                                  {formatScoreWithStd(a.avg_relevance, a.std_relevance)}
                                </td>
                                <td className="px-3 py-3 font-mono text-slate-900">
                                  {formatScoreWithStd(a.avg_faithfulness, a.std_faithfulness)}
                                </td>
                                <td className="px-3 py-3 font-mono text-slate-900">
                                  {formatScoreWithStd(a.avg_context_relevance, a.std_context_relevance)}
                                </td>
                              </tr>
                            ))}
                          </tbody>
                        </table>
                      </div>
                    </Card>

                    <Card className="lg:col-span-6">
                      <CardHeader
                        title="Quality Comparison (%)"
                        subtitle="Correctness, Relevance, Groundedness & Retrieval Relevance"
                      />
                      <div className="h-64 p-4">
                        <ResponsiveContainer width="100%" height="100%">
                          <BarChart data={qualityChartData}>
                            <CartesianGrid strokeDasharray="3 3" stroke="#e2e8f0" />
                            <XAxis dataKey="name" tick={{ fontSize: 12 }} />
                            <YAxis domain={[0, 100]} tick={{ fontSize: 12 }} />
                            <Tooltip />
                            <Legend wrapperStyle={{ fontSize: 11 }} />
                            <Bar dataKey="correctness" name="Correctness" fill="#4f46e5" radius={[3, 3, 0, 0]} />
                            <Bar dataKey="relevance" name="Relevance" fill="#0ea5e9" radius={[3, 3, 0, 0]} />
                            <Bar dataKey="groundedness" name="Groundedness" fill="#059669" radius={[3, 3, 0, 0]} />
                            <Bar dataKey="retrievalRelevance" name="Retrieval Rel." fill="#d97706" radius={[3, 3, 0, 0]} />
                          </BarChart>
                        </ResponsiveContainer>
                      </div>
                    </Card>
                  </div>
                )}
              </div>

              {/* Group 2: Retrieval & Citation Metrics */}
              {hasEvaluations && (
                <div className="space-y-4">
                  <div className="flex items-center gap-2">
                    <Database className="h-4 w-4 text-emerald-600" />
                    <h2 className="text-sm font-semibold text-slate-900">
                      2. Page-Level Retrieval &amp; Citation Metrics
                    </h2>
                  </div>

                  <div className="grid gap-6 lg:grid-cols-12">
                    <Card className="lg:col-span-6">
                      <CardHeader
                        title="Retrieval & Citation Scorecards"
                        subtitle="Evaluated against gold expected pages (mean ± std dev)"
                      />
                      <div className="overflow-x-auto">
                        <table className="w-full text-left text-xs">
                          <thead className="border-b border-slate-100 bg-slate-50/70 text-[11px] font-semibold text-slate-500 uppercase">
                            <tr>
                              <th className="px-4 py-2.5">Arch</th>
                              <th className="px-3 py-2.5">Precision</th>
                              <th className="px-3 py-2.5">Recall</th>
                              <th className="px-3 py-2.5">Page F1</th>
                              <th className="px-3 py-2.5">Cit. Acc.</th>
                            </tr>
                          </thead>
                          <tbody className="divide-y divide-slate-100">
                            {metrics.architectures.map((a) => (
                              <tr key={a.architecture}>
                                <td className="px-4 py-3">
                                  <ArchitectureBadge architecture={a.architecture} />
                                </td>
                                <td className="px-3 py-3 font-mono text-slate-900">
                                  {formatScoreWithStd(a.avg_citation_precision, a.std_citation_precision)}
                                </td>
                                <td className="px-3 py-3 font-mono text-slate-900">
                                  {formatScoreWithStd(a.avg_citation_recall, a.std_citation_recall)}
                                </td>
                                <td className="px-3 py-3 font-mono text-slate-900">
                                  {formatScoreWithStd(a.avg_page_f1, a.std_page_f1)}
                                </td>
                                <td className="px-3 py-3 font-mono text-slate-900">
                                  {formatScoreWithStd(a.avg_citation_accuracy, a.std_citation_accuracy)}
                                </td>
                              </tr>
                            ))}
                          </tbody>
                        </table>
                      </div>
                    </Card>

                    <Card className="lg:col-span-6">
                      <CardHeader
                        title="Precision, Recall, F1 & Citation Accuracy (%)"
                        subtitle="Page-level retrieval overlap and inline citation fidelity"
                      />
                      <div className="h-64 p-4">
                        <ResponsiveContainer width="100%" height="100%">
                          <BarChart data={retrievalChartData}>
                            <CartesianGrid strokeDasharray="3 3" stroke="#e2e8f0" />
                            <XAxis dataKey="name" tick={{ fontSize: 12 }} />
                            <YAxis domain={[0, 100]} tick={{ fontSize: 12 }} />
                            <Tooltip />
                            <Legend wrapperStyle={{ fontSize: 11 }} />
                            <Bar dataKey="precision" name="Precision" fill="#6366f1" radius={[3, 3, 0, 0]} />
                            <Bar dataKey="recall" name="Recall" fill="#10b981" radius={[3, 3, 0, 0]} />
                            <Bar dataKey="f1" name="Page F1" fill="#8b5cf6" radius={[3, 3, 0, 0]} />
                            <Bar dataKey="citationAccuracy" name="Cit. Accuracy" fill="#f59e0b" radius={[3, 3, 0, 0]} />
                          </BarChart>
                        </ResponsiveContainer>
                      </div>
                    </Card>
                  </div>
                </div>
              )}

              {/* Group 3: Operational Costs */}
              <div className="space-y-4">
                <div className="flex items-center gap-2">
                  <HardDrive className="h-4 w-4 text-amber-600" />
                  <h2 className="text-sm font-semibold text-slate-900">
                    3. Operational Costs (Latency, Tokens, Indexing Time &amp; Storage)
                  </h2>
                </div>

                <Card>
                  <div className="overflow-x-auto">
                    <table className="w-full text-left text-xs">
                      <thead className="border-b border-slate-100 bg-slate-50/70 text-[11px] font-semibold text-slate-500 uppercase">
                        <tr>
                          <th className="px-4 py-3">Architecture</th>
                          <th className="px-3 py-3">Retrieval Latency</th>
                          <th className="px-3 py-3">Total Response Time</th>
                          <th className="px-3 py-3">Input / Output Tokens</th>
                          <th className="px-3 py-3">Total Tokens</th>
                          <th className="px-3 py-3">Indexing Time</th>
                          <th className="px-3 py-3">Index Storage</th>
                        </tr>
                      </thead>
                      <tbody className="divide-y divide-slate-100">
                        {metrics.architectures.map((a) => {
                          const retLat = a.avg_eval_retrieval_latency_ms ?? a.avg_retrieval_time_ms;
                          const totLat = a.avg_eval_latency_ms ?? a.avg_total_time_ms;
                          const pTok = a.avg_eval_prompt_tokens ?? a.avg_prompt_tokens;
                          const cTok = a.avg_eval_completion_tokens ?? a.avg_completion_tokens;
                          const tTok = a.avg_eval_total_tokens ?? a.avg_total_tokens;
                          return (
                            <tr key={a.architecture}>
                              <td className="px-4 py-3">
                                <ArchitectureBadge architecture={a.architecture} />
                              </td>
                              <td className="px-3 py-3 font-mono text-slate-800">
                                {formatMsWithStd(retLat, a.std_eval_retrieval_latency_ms)}
                              </td>
                              <td className="px-3 py-3 font-mono font-semibold text-slate-900">
                                {formatMsWithStd(totLat, a.std_eval_latency_ms)}
                              </td>
                              <td className="px-3 py-3 font-mono text-slate-600">
                                {formatNumber(pTok)} / {formatNumber(cTok)}
                              </td>
                              <td className="px-3 py-3 font-mono text-slate-900">
                                {formatNumber(tTok)}
                              </td>
                              <td className="px-3 py-3 font-mono text-slate-800">
                                {formatMs(a.avg_indexing_time_ms)}
                              </td>
                              <td className="px-3 py-3 font-mono text-slate-800">
                                {a.avg_storage_bytes ? formatBytes(a.avg_storage_bytes) : '—'}
                              </td>
                            </tr>
                          );
                        })}
                      </tbody>
                    </table>
                  </div>
                </Card>

                <div className="grid gap-6 lg:grid-cols-2">
                  <Card>
                    <CardHeader
                      title="Latency Breakdown (ms)"
                      subtitle="Retrieval, generation, and indexing build time"
                    />
                    <div className="h-64 p-4">
                      <ResponsiveContainer width="100%" height="100%">
                        <BarChart data={operationalLatencyData}>
                          <CartesianGrid strokeDasharray="3 3" stroke="#e2e8f0" />
                          <XAxis dataKey="name" tick={{ fontSize: 12 }} />
                          <YAxis tick={{ fontSize: 12 }} />
                          <Tooltip />
                          <Legend wrapperStyle={{ fontSize: 11 }} />
                          <Bar dataKey="retrievalMs" name="Retrieval (ms)" stackId="q" fill="#4f46e5" />
                          <Bar dataKey="generationMs" name="Generation (ms)" stackId="q" fill="#10b981" />
                          <Bar dataKey="indexingMs" name="Indexing Time (ms)" fill="#f59e0b" radius={[3, 3, 0, 0]} />
                        </BarChart>
                      </ResponsiveContainer>
                    </div>
                  </Card>

                  <Card>
                    <CardHeader
                      title="Token Consumption & Storage (KB)"
                      subtitle="Prompt/completion tokens and persisted index footprint"
                      action={<Coins className="h-4 w-4 text-slate-400" />}
                    />
                    <div className="h-64 p-4">
                      <ResponsiveContainer width="100%" height="100%">
                        <BarChart data={operationalTokenStorageData}>
                          <CartesianGrid strokeDasharray="3 3" stroke="#e2e8f0" />
                          <XAxis dataKey="name" tick={{ fontSize: 12 }} />
                          <YAxis tick={{ fontSize: 12 }} />
                          <Tooltip />
                          <Legend wrapperStyle={{ fontSize: 11 }} />
                          <Bar dataKey="promptTokens" name="Prompt Tokens" stackId="t" fill="#6366f1" />
                          <Bar dataKey="completionTokens" name="Completion Tokens" stackId="t" fill="#d97706" />
                          <Bar dataKey="storageKb" name="Storage (KB)" fill="#059669" radius={[3, 3, 0, 0]} />
                        </BarChart>
                      </ResponsiveContainer>
                    </div>
                  </Card>
                </div>
              </div>

              {/* Category-Wise Performance Analysis */}
              {categoryNames.length > 0 && (
                <div className="space-y-4">
                  <div className="flex flex-wrap items-center justify-between gap-3">
                    <div>
                      <h2 className="text-sm font-semibold text-slate-900">
                        4. Per-Category Performance &amp; Run-to-Run Variation
                      </h2>
                      <p className="text-xs text-slate-500">
                        Mean ± standard deviation computed across repetitions for each benchmark category
                      </p>
                    </div>
                    <select
                      aria-label="Select category metric"
                      value={categoryMetric}
                      onChange={(e) => setCategoryMetric(e.target.value as CategoryMetricKey)}
                      className="rounded-lg border border-slate-200 bg-white px-3 py-1.5 text-xs font-medium text-slate-700"
                    >
                      {CATEGORY_METRIC_OPTIONS.map((opt) => (
                        <option key={opt.key} value={opt.key}>
                          {opt.label}
                        </option>
                      ))}
                    </select>
                  </div>

                  <Card>
                    <CardHeader
                      title={`Category Comparison — ${selectedCatMeta.label}`}
                      subtitle="Grouped across Vector, Hierarchical, and Page-Indexed RAG"
                    />
                    <div className="h-80 p-4">
                      <ResponsiveContainer width="100%" height="100%">
                        <BarChart data={categoryChartData}>
                          <CartesianGrid strokeDasharray="3 3" stroke="#e2e8f0" />
                          <XAxis
                            dataKey="category"
                            tick={{ fontSize: 10 }}
                            interval={0}
                            angle={-15}
                            textAnchor="end"
                            height={60}
                          />
                          <YAxis
                            domain={selectedCatMeta.isPercent ? [0, 100] : ['auto', 'auto']}
                            tick={{ fontSize: 11 }}
                          />
                          <Tooltip />
                          <Legend wrapperStyle={{ fontSize: 11 }} />
                          <Bar dataKey="vector" name="Vector" fill="#4f46e5" radius={[3, 3, 0, 0]} />
                          <Bar dataKey="hierarchical" name="Hierarchical" fill="#059669" radius={[3, 3, 0, 0]} />
                          <Bar dataKey="pageindex" name="PageIndex" fill="#d97706" radius={[3, 3, 0, 0]} />
                        </BarChart>
                      </ResponsiveContainer>
                    </div>
                  </Card>

                  <Card>
                    <CardHeader
                      title="Category Breakdown Table (Mean ± Std Dev)"
                      subtitle="Showing Correctness, Page F1, and Latency per category"
                    />
                    <div className="overflow-x-auto">
                      <table className="w-full text-left text-xs">
                        <thead className="border-b border-slate-100 bg-slate-50/70 text-[11px] font-semibold text-slate-500 uppercase">
                          <tr>
                            <th className="px-4 py-2.5">Category</th>
                            <th className="px-3 py-2.5">Samples</th>
                            <th className="px-3 py-2.5">Vector ({selectedCatMeta.label})</th>
                            <th className="px-3 py-2.5">Hierarchical ({selectedCatMeta.label})</th>
                            <th className="px-3 py-2.5">PageIndex ({selectedCatMeta.label})</th>
                          </tr>
                        </thead>
                        <tbody className="divide-y divide-slate-100">
                          {categoryNames.map((cat) => {
                            const v = categoryLookup[cat]?.vector;
                            const h = categoryLookup[cat]?.hierarchical;
                            const p = categoryLookup[cat]?.pageindex;
                            const sampleN = v?.sample_count ?? h?.sample_count ?? p?.sample_count ?? 0;
                            const isMs = categoryMetric === 'total_latency_ms';
                            return (
                              <tr key={cat} className="hover:bg-slate-50/60">
                                <td className="px-4 py-2.5 font-medium text-slate-900">{cat}</td>
                                <td className="px-3 py-2.5 font-mono text-slate-500">{sampleN}</td>
                                <td className="px-3 py-2.5 font-mono text-slate-800">
                                  {v ? formatStatCell(v[categoryMetric], selectedCatMeta.isPercent, isMs) : '—'}
                                </td>
                                <td className="px-3 py-2.5 font-mono text-slate-800">
                                  {h ? formatStatCell(h[categoryMetric], selectedCatMeta.isPercent, isMs) : '—'}
                                </td>
                                <td className="px-3 py-2.5 font-mono text-slate-800">
                                  {p ? formatStatCell(p[categoryMetric], selectedCatMeta.isPercent, isMs) : '—'}
                                </td>
                              </tr>
                            );
                          })}
                        </tbody>
                      </table>
                    </div>
                  </Card>
                </div>
              )}

              {/* Data-Driven Strengths, Weaknesses & Failure Cases */}
              {measuredInsights.length > 0 && (
                <div className="space-y-4">
                  <h2 className="text-sm font-semibold text-slate-900">
                    5. Measured Strengths, Weaknesses &amp; Failure Cases
                  </h2>
                  <div className="grid gap-4 lg:grid-cols-3">
                    {measuredInsights.map((ins) => (
                      <Card key={ins.architecture} className="p-4">
                        <ArchitectureBadge architecture={ins.architecture} />
                        <div className="mt-3 space-y-2.5 text-xs">
                          <div>
                            <div className="font-semibold text-emerald-700">Measured Strengths</div>
                            <ul className="mt-1 list-disc space-y-1 pl-4 text-slate-600">
                              {ins.strengths.map((s, idx) => (
                                <li key={idx}>{s}</li>
                              ))}
                            </ul>
                          </div>
                          <div>
                            <div className="font-semibold text-amber-700">Observed Trade-offs / Weaknesses</div>
                            <ul className="mt-1 list-disc space-y-1 pl-4 text-slate-600">
                              {ins.weaknesses.map((w, idx) => (
                                <li key={idx}>{w}</li>
                              ))}
                            </ul>
                          </div>
                        </div>
                      </Card>
                    ))}
                  </div>

                  {metrics.failure_examples.length > 0 && (
                    <Card>
                      <CardHeader
                        title={`Low-Scoring & Failed Cases (${metrics.failure_examples.length})`}
                        subtitle="Recorded evaluation items with status=failed or correctness/groundedness < 50%"
                        action={<AlertTriangle className="h-4 w-4 text-amber-500" />}
                      />
                      <div className="divide-y divide-slate-100">
                        {metrics.failure_examples.map((f) => (
                          <div key={f.id} className="flex flex-wrap items-start justify-between gap-3 px-5 py-3 text-xs">
                            <div className="min-w-0 flex-1">
                              <div className="flex flex-wrap items-center gap-2">
                                <ArchitectureBadge architecture={f.architecture} />
                                <span className="font-mono font-semibold text-slate-700">
                                  {f.question_id} (Rep {f.repetition})
                                </span>
                                {f.category && (
                                  <span className="rounded bg-slate-100 px-2 py-0.5 text-[10px] text-slate-600">
                                    {f.category}
                                  </span>
                                )}
                              </div>
                              <p className="mt-1 font-medium text-slate-900">{f.question_text}</p>
                              <p className="mt-0.5 text-[11px] text-slate-500">
                                {f.error_message || f.judge_reasoning || 'Low score recorded'}
                              </p>
                            </div>
                            <div className="shrink-0 text-right font-mono text-[11px]">
                              <div>Corr: {formatScore(f.correctness_score)}</div>
                              <div>Faith: {formatScore(f.faithfulness_score)}</div>
                            </div>
                          </div>
                        ))}
                      </div>
                    </Card>
                  )}
                </div>
              )}
            </>
          )}
        </>
      ) : null}
    </div>
  );
}
