import { useCallback, useEffect, useState, type FormEvent } from 'react';
import {
  BookMarked,
  CheckCircle2,
  CloudUpload,
  FlaskConical,
  Loader2,
  Plus,
  RefreshCw,
  Trash2,
  Upload,
} from 'lucide-react';
import { api, ApiError } from '../services/api';
import type {
  ArchitectureName,
  DocumentResponse,
  EvalQuestionInput,
  EvalRunDetailResponse,
  EvalRunRecord,
} from '../types/api';
import {
  ARCHITECTURE_ORDER,
  ARCHITECTURES,
  formatDateTime,
  formatMs,
  formatNumber,
  formatScore,
} from '../utils/formatters';
import { Card, CardHeader } from '../components/ui/Card';
import { EmptyState, ErrorBanner, LoadingSkeleton } from '../components/ui/States';
import { ArchitectureBadge } from '../components/ui/StatusBadge';

interface EvaluationPageProps {
  documents: DocumentResponse[];
  selectedDocumentId: string;
  onSelectDocument: (documentId: string) => void;
}

interface EditableQuestion {
  question_id: string;
  category: string;
  question: string;
  reference_answer: string;
  expected_pages_text: string;
}

export function EvaluationPage({
  documents,
  selectedDocumentId,
  onSelectDocument,
}: EvaluationPageProps) {
  const [datasetName, setDatasetName] = useState('attention-rag-benchmark-v1');
  const [selectedArchitectures, setSelectedArchitectures] = useState<ArchitectureName[]>([
    ...ARCHITECTURE_ORDER,
  ]);
  const [repetitions, setRepetitions] = useState<number>(3);
  const [useLangsmith, setUseLangsmith] = useState(true);
  const [questions, setQuestions] = useState<EditableQuestion[]>([
    {
      question_id: 'q01',
      category: 'Simple factual',
      question: '',
      reference_answer: '',
      expected_pages_text: '',
    },
  ]);

  const [loadingBenchmark, setLoadingBenchmark] = useState(false);
  const [syncingLangSmith, setSyncingLangSmith] = useState(false);
  const [syncMessage, setSyncMessage] = useState<string | null>(null);

  const [running, setRunning] = useState(false);
  const [runError, setRunError] = useState<string | null>(null);
  const [runs, setRuns] = useState<EvalRunRecord[]>([]);
  const [runsLoading, setRunsLoading] = useState(true);
  const [selectedDetail, setSelectedDetail] = useState<EvalRunDetailResponse | null>(null);
  const [detailLoading, setDetailLoading] = useState(false);

  const loadRuns = useCallback(async () => {
    setRunsLoading(true);
    try {
      const list = await api.listEvaluations({ limit: 30 });
      setRuns(list);
      if (list.length > 0) {
        const detail = await api.getEvaluationDetail(list[0].id);
        setSelectedDetail(detail);
      }
    } catch {
      // ignore initial error
    } finally {
      setRunsLoading(false);
    }
  }, []);

  useEffect(() => {
    void loadRuns();
  }, [loadRuns]);

  const handleLoadAttentionBenchmark = async () => {
    setRunError(null);
    setLoadingBenchmark(true);
    try {
      const catalog = await api.getAttentionBenchmark();
      setDatasetName(catalog.dataset_name);
      setQuestions(
        catalog.questions.map((q) => ({
          question_id: q.question_id,
          category: q.category || 'General',
          question: q.question,
          reference_answer: q.reference_answer,
          expected_pages_text: q.expected_pages.join(', '),
        })),
      );
    } catch (err) {
      setRunError(err instanceof ApiError ? err.message : 'Could not load benchmark dataset.');
    } finally {
      setLoadingBenchmark(false);
    }
  };

  const handleSyncLangSmith = async () => {
    setRunError(null);
    setSyncMessage(null);
    setSyncingLangSmith(true);
    try {
      const res = await api.syncAttentionBenchmarkToLangSmith();
      setSyncMessage(
        `Synced ${res.dataset_name} (${res.question_count} questions across ${res.categories.length} categories) to LangSmith (id: ${res.dataset_id}).`,
      );
    } catch (err) {
      setRunError(err instanceof ApiError ? err.message : 'LangSmith dataset sync failed.');
    } finally {
      setSyncingLangSmith(false);
    }
  };

  const toggleArch = (arch: ArchitectureName) => {
    setSelectedArchitectures((prev) =>
      prev.includes(arch) ? prev.filter((a) => a !== arch) : [...prev, arch],
    );
  };

  const addQuestion = () => {
    setQuestions((prev) => [
      ...prev,
      {
        question_id: `q${String(prev.length + 1).padStart(2, '0')}`,
        category: 'General',
        question: '',
        reference_answer: '',
        expected_pages_text: '',
      },
    ]);
  };

  const removeQuestion = (idx: number) => {
    setQuestions((prev) => (prev.length > 1 ? prev.filter((_, i) => i !== idx) : prev));
  };

  const handleImportJson = async (file: File) => {
    setRunError(null);
    try {
      const raw = await file.text();
      const parsed = JSON.parse(raw) as unknown;
      const items = Array.isArray(parsed)
        ? parsed
        : (parsed as { questions?: unknown[] })?.questions;
      if (!Array.isArray(items) || items.length === 0) {
        setRunError('JSON must be an array of questions or { "questions": [...] }.');
        return;
      }
      const mapped: EditableQuestion[] = items.map((item: unknown, idx) => {
        const obj = item as Record<string, unknown>;
        const pages = Array.isArray(obj.expected_pages)
          ? obj.expected_pages.map(Number).filter((n) => Number.isInteger(n) && n >= 1)
          : [];
        return {
          question_id: String(obj.question_id || `q${idx + 1}`),
          category: String(obj.category || 'General'),
          question: String(obj.question || ''),
          reference_answer: String(obj.reference_answer || ''),
          expected_pages_text: pages.join(', '),
        };
      });
      setQuestions(mapped);
    } catch {
      setRunError('Could not parse JSON benchmark file.');
    }
  };

  const handleRunEval = async (e: FormEvent) => {
    e.preventDefault();
    setRunError(null);

    if (!selectedDocumentId) {
      setRunError('Select a document before running an evaluation.');
      return;
    }
    if (selectedArchitectures.length === 0) {
      setRunError('Select at least one architecture to evaluate.');
      return;
    }

    const formattedQuestions: EvalQuestionInput[] = questions
      .filter((q) => q.question.trim().length > 0)
      .map((q, idx) => ({
        question_id: q.question_id.trim() || `q${idx + 1}`,
        category: q.category.trim() || 'General',
        question: q.question.trim(),
        reference_answer: q.reference_answer.trim(),
        expected_pages: q.expected_pages_text
          .split(/[,\s]+/)
          .map((s) => Number(s.trim()))
          .filter((n) => Number.isInteger(n) && n >= 1),
      }));

    if (formattedQuestions.length === 0) {
      setRunError('Enter at least one non-empty benchmark question.');
      return;
    }

    setRunning(true);
    try {
      const detail = await api.runEvaluation({
        document_id: selectedDocumentId,
        dataset_name: datasetName.trim() || 'custom-benchmark',
        architectures: selectedArchitectures,
        questions: formattedQuestions,
        repetitions,
        use_langsmith: useLangsmith,
      });
      setSelectedDetail(detail);
      const updated = await api.listEvaluations({ limit: 30 });
      setRuns(updated);
    } catch (err) {
      setRunError(err instanceof ApiError ? err.message : 'Evaluation run failed.');
    } finally {
      setRunning(false);
    }
  };

  const handleSelectRun = async (runId: string) => {
    setDetailLoading(true);
    try {
      const detail = await api.getEvaluationDetail(runId);
      setSelectedDetail(detail);
    } finally {
      setDetailLoading(false);
    }
  };

  return (
    <div className="space-y-6">
      <div className="flex flex-wrap items-center justify-between gap-3">
        <div>
          <h1 className="text-xl font-semibold tracking-tight text-slate-900">
            LangSmith &amp; Multi-Judge Evaluation
          </h1>
          <p className="mt-0.5 text-xs text-slate-500">
            Run 3-repetition comparative benchmarks scored by 4 Groq LLM judges, page-level F1, citation accuracy, and LangSmith traces.
          </p>
        </div>
        <div className="flex flex-wrap items-center gap-2">
          <button
            type="button"
            onClick={() => void handleLoadAttentionBenchmark()}
            disabled={loadingBenchmark}
            className="inline-flex items-center gap-1.5 rounded-lg border border-indigo-200 bg-indigo-50 px-3 py-1.5 text-xs font-medium text-indigo-700 hover:bg-indigo-100 disabled:opacity-50"
          >
            <BookMarked className="h-3.5 w-3.5" />
            {loadingBenchmark ? 'Loading...' : 'Load attention-rag-benchmark-v1 (30 Qs)'}
          </button>
          <button
            type="button"
            onClick={() => void handleSyncLangSmith()}
            disabled={syncingLangSmith}
            className="inline-flex items-center gap-1.5 rounded-lg border border-slate-200 bg-white px-3 py-1.5 text-xs font-medium text-slate-700 hover:bg-slate-50 disabled:opacity-50"
          >
            <CloudUpload className="h-3.5 w-3.5" />
            {syncingLangSmith ? 'Syncing...' : 'Sync Dataset to LangSmith'}
          </button>
          <button
            type="button"
            onClick={() => void loadRuns()}
            className="inline-flex items-center gap-1.5 rounded-lg border border-slate-200 bg-white px-3 py-1.5 text-xs font-medium text-slate-700 hover:bg-slate-50"
          >
            <RefreshCw className={`h-3.5 w-3.5 ${runsLoading ? 'animate-spin' : ''}`} />
            Refresh
          </button>
        </div>
      </div>

      {syncMessage && (
        <div className="flex items-center gap-2 rounded-xl border border-emerald-200 bg-emerald-50 px-4 py-3 text-xs text-emerald-900">
          <CheckCircle2 className="h-4 w-4 shrink-0 text-emerald-600" />
          <span>{syncMessage}</span>
        </div>
      )}

      {/* Benchmark Builder Form */}
      <Card>
        <CardHeader
          title="Configure Evaluation Experiment"
          subtitle="Results are persisted to SQLite and optionally logged as LangSmith experiments"
          action={
            <label className="inline-flex cursor-pointer items-center gap-1.5 rounded-lg border border-slate-200 bg-white px-2.5 py-1.5 text-xs font-medium text-slate-700 hover:bg-slate-50">
              <Upload className="h-3.5 w-3.5" />
              Import JSON
              <input
                type="file"
                accept=".json,application/json"
                className="hidden"
                onChange={(e) => {
                  const file = e.target.files?.[0];
                  if (file) void handleImportJson(file);
                  e.target.value = '';
                }}
              />
            </label>
          }
        />
        <form onSubmit={(e) => void handleRunEval(e)} className="space-y-4 p-5">
          <div className="grid gap-4 md:grid-cols-4">
            <div>
              <label className="mb-1 block text-xs font-semibold text-slate-700">Document</label>
              <select
                value={selectedDocumentId}
                onChange={(e) => onSelectDocument(e.target.value)}
                className="w-full rounded-lg border border-slate-300 bg-white px-3 py-2 text-xs text-slate-900"
              >
                {documents.length === 0 ? (
                  <option value="">No documents available</option>
                ) : (
                  documents.map((doc) => (
                    <option key={doc.id} value={doc.id}>
                      {doc.original_filename} ({doc.page_count} pp.)
                    </option>
                  ))
                )}
              </select>
            </div>

            <div>
              <label className="mb-1 block text-xs font-semibold text-slate-700">
                Dataset Name
              </label>
              <input
                type="text"
                value={datasetName}
                onChange={(e) => setDatasetName(e.target.value)}
                className="w-full rounded-lg border border-slate-300 bg-white px-3 py-2 text-xs text-slate-900"
              />
            </div>

            <div>
              <label className="mb-1 block text-xs font-semibold text-slate-700">
                Repetitions
              </label>
              <select
                value={repetitions}
                onChange={(e) => setRepetitions(Number(e.target.value))}
                className="w-full rounded-lg border border-slate-300 bg-white px-3 py-2 text-xs text-slate-900"
              >
                <option value={1}>1 repetition</option>
                <option value={3}>3 repetitions (Mean ± Std)</option>
              </select>
            </div>

            <div>
              <span className="mb-1 block text-xs font-semibold text-slate-700">
                Targets
              </span>
              <div className="flex flex-wrap gap-1.5 pt-0.5">
                {ARCHITECTURE_ORDER.map((arch) => {
                  const active = selectedArchitectures.includes(arch);
                  return (
                    <button
                      key={arch}
                      type="button"
                      onClick={() => toggleArch(arch)}
                      className={`rounded-lg border px-2 py-1.5 text-xs font-medium transition ${
                        active
                          ? 'border-indigo-500 bg-indigo-50 text-indigo-800'
                          : 'border-slate-200 bg-white text-slate-500'
                      }`}
                    >
                      {ARCHITECTURES[arch].shortLabel}
                    </button>
                  );
                })}
              </div>
            </div>
          </div>

          <div className="space-y-2.5">
            <div className="flex items-center justify-between">
              <span className="text-xs font-semibold text-slate-700">
                Benchmark Questions ({questions.length})
              </span>
              <button
                type="button"
                onClick={addQuestion}
                className="inline-flex items-center gap-1 rounded-lg border border-slate-200 bg-white px-2.5 py-1 text-xs font-medium text-slate-700 hover:bg-slate-50"
              >
                <Plus className="h-3.5 w-3.5" />
                Add Question
              </button>
            </div>

            <div className="max-h-96 space-y-2 overflow-y-auto pr-1">
              {questions.map((q, idx) => (
                <div
                  key={idx}
                  className="grid gap-2 rounded-xl border border-slate-200 bg-slate-50/70 p-3 md:grid-cols-12"
                >
                  <div className="md:col-span-1">
                    <label className="mb-1 block text-[10px] font-medium text-slate-500">ID</label>
                    <input
                      type="text"
                      value={q.question_id}
                      onChange={(e) =>
                        setQuestions((prev) =>
                          prev.map((item, i) =>
                            i === idx ? { ...item, question_id: e.target.value } : item,
                          ),
                        )
                      }
                      className="w-full rounded-lg border border-slate-300 bg-white px-2 py-1.5 font-mono text-xs"
                    />
                  </div>
                  <div className="md:col-span-2">
                    <label className="mb-1 block text-[10px] font-medium text-slate-500">
                      Category
                    </label>
                    <input
                      type="text"
                      value={q.category}
                      onChange={(e) =>
                        setQuestions((prev) =>
                          prev.map((item, i) =>
                            i === idx ? { ...item, category: e.target.value } : item,
                          ),
                        )
                      }
                      className="w-full rounded-lg border border-slate-300 bg-white px-2 py-1.5 text-xs"
                    />
                  </div>
                  <div className="md:col-span-4">
                    <label className="mb-1 block text-[10px] font-medium text-slate-500">
                      Question
                    </label>
                    <input
                      type="text"
                      placeholder="Enter evaluation question..."
                      value={q.question}
                      onChange={(e) =>
                        setQuestions((prev) =>
                          prev.map((item, i) =>
                            i === idx ? { ...item, question: e.target.value } : item,
                          ),
                        )
                      }
                      className="w-full rounded-lg border border-slate-300 bg-white px-2.5 py-1.5 text-xs"
                    />
                  </div>
                  <div className="md:col-span-3">
                    <label className="mb-1 block text-[10px] font-medium text-slate-500">
                      Reference Answer
                    </label>
                    <input
                      type="text"
                      placeholder="Expected answer..."
                      value={q.reference_answer}
                      onChange={(e) =>
                        setQuestions((prev) =>
                          prev.map((item, i) =>
                            i === idx ? { ...item, reference_answer: e.target.value } : item,
                          ),
                        )
                      }
                      className="w-full rounded-lg border border-slate-300 bg-white px-2.5 py-1.5 text-xs"
                    />
                  </div>
                  <div className="flex items-end gap-1.5 md:col-span-2">
                    <div className="flex-1">
                      <label className="mb-1 block text-[10px] font-medium text-slate-500">
                        Gold Pages
                      </label>
                      <input
                        type="text"
                        placeholder="e.g. 2, 4"
                        value={q.expected_pages_text}
                        onChange={(e) =>
                          setQuestions((prev) =>
                            prev.map((item, i) =>
                              i === idx ? { ...item, expected_pages_text: e.target.value } : item,
                            ),
                          )
                        }
                        className="w-full rounded-lg border border-slate-300 bg-white px-2 py-1.5 font-mono text-xs"
                      />
                    </div>
                    {questions.length > 1 && (
                      <button
                        type="button"
                        onClick={() => removeQuestion(idx)}
                        className="rounded-lg border border-slate-200 bg-white p-1.5 text-slate-400 hover:border-rose-200 hover:text-rose-600"
                        title="Remove question"
                      >
                        <Trash2 className="h-3.5 w-3.5" />
                      </button>
                    )}
                  </div>
                </div>
              ))}
            </div>
          </div>

          {runError && <ErrorBanner title="Evaluation Error" message={runError} />}

          <div className="flex flex-wrap items-center justify-between gap-3 pt-1">
            <label className="inline-flex items-center gap-2 text-xs text-slate-600">
              <input
                type="checkbox"
                checked={useLangsmith}
                onChange={(e) => setUseLangsmith(e.target.checked)}
                className="rounded border-slate-300 text-indigo-600"
              />
              Execute through LangSmith <code>evaluate()</code> and store traces/scores in LangSmith
            </label>

            <button
              type="submit"
              disabled={running || documents.length === 0}
              className="inline-flex items-center gap-2 rounded-xl bg-indigo-600 px-4 py-2 text-xs font-semibold text-white shadow-xs hover:bg-indigo-700 disabled:bg-slate-200 disabled:text-slate-500"
            >
              {running ? (
                <>
                  <Loader2 className="h-4 w-4 animate-spin" />
                  Running {repetitions}x Benchmark...
                </>
              ) : (
                <>
                  <FlaskConical className="h-4 w-4" />
                  Run Evaluation
                </>
              )}
            </button>
          </div>
        </form>
      </Card>

      {/* Persisted Evaluation Runs & Detailed Scores */}
      <div className="grid gap-6 lg:grid-cols-12">
        <Card className="lg:col-span-4">
          <CardHeader title={`Evaluation Runs (${runs.length})`} />
          <div className="divide-y divide-slate-100">
            {runsLoading && runs.length === 0 ? (
              <div className="p-4">
                <LoadingSkeleton rows={3} />
              </div>
            ) : runs.length === 0 ? (
              <p className="p-6 text-center text-xs text-slate-400">
                No evaluation runs yet. Submit a benchmark above.
              </p>
            ) : (
              runs.map((r) => {
                const active = selectedDetail?.run.id === r.id;
                return (
                  <button
                    key={r.id}
                    type="button"
                    onClick={() => void handleSelectRun(r.id)}
                    className={`flex w-full items-start justify-between gap-2 px-4 py-3 text-left transition ${
                      active ? 'bg-indigo-50/70' : 'hover:bg-slate-50'
                    }`}
                  >
                    <div className="min-w-0">
                      <div className="truncate text-xs font-semibold text-slate-900">
                        {r.dataset_name}
                      </div>
                      <div className="mt-0.5 text-[11px] text-slate-500">
                        {r.question_count} Qs × {r.repetitions} rep • {formatDateTime(r.started_at)}
                      </div>
                    </div>
                    <span
                      className={`shrink-0 rounded-full px-2 py-0.5 text-[10px] font-semibold ${
                        r.status === 'completed'
                          ? 'bg-emerald-50 text-emerald-700'
                          : 'bg-rose-50 text-rose-700'
                      }`}
                    >
                      {r.status}
                    </span>
                  </button>
                );
              })
            )}
          </div>
        </Card>

        <Card className="lg:col-span-8">
          <CardHeader
            title={
              selectedDetail
                ? `Run Results — ${selectedDetail.run.dataset_name}`
                : 'Evaluation Score Details'
            }
            subtitle={
              selectedDetail
                ? `Judge: ${selectedDetail.run.judge_model} • Gen: ${selectedDetail.run.generation_model} • ${selectedDetail.run.repetitions} rep(s)`
                : 'Select a run from the list'
            }
          />
          {detailLoading ? (
            <div className="p-5">
              <LoadingSkeleton rows={3} />
            </div>
          ) : !selectedDetail ? (
            <div className="p-6">
              <EmptyState
                icon={<CheckCircle2 className="h-5 w-5" />}
                title="No run selected"
                description="Execute a benchmark or select a persisted evaluation run on the left to inspect per-question and per-category scores."
              />
            </div>
          ) : (
            <div className="space-y-4 p-5">
              {/* Summary per architecture */}
              <div className="grid gap-3 sm:grid-cols-3">
                {selectedDetail.run.architectures.map((arch) => {
                  const s = selectedDetail.run.summary[arch];
                  return (
                    <div
                      key={arch}
                      className="rounded-xl border border-slate-200 bg-slate-50/70 p-3 text-xs"
                    >
                      <ArchitectureBadge architecture={arch} />
                      <div className="mt-2.5 grid grid-cols-2 gap-y-1 text-[11px]">
                        <span className="text-slate-500">Correctness</span>
                        <span className="text-right font-mono font-semibold text-slate-900">
                          {formatScore(s?.avg_correctness)}
                        </span>
                        <span className="text-slate-500">Relevance</span>
                        <span className="text-right font-mono font-semibold text-slate-900">
                          {formatScore(s?.avg_relevance)}
                        </span>
                        <span className="text-slate-500">Groundedness</span>
                        <span className="text-right font-mono font-semibold text-slate-900">
                          {formatScore(s?.avg_faithfulness)}
                        </span>
                        <span className="text-slate-500">Retrieval Rel.</span>
                        <span className="text-right font-mono font-semibold text-slate-900">
                          {formatScore(s?.avg_context_relevance)}
                        </span>
                        <span className="text-slate-500">Page F1</span>
                        <span className="text-right font-mono font-semibold text-slate-900">
                          {formatScore(s?.avg_page_f1)}
                        </span>
                        <span className="text-slate-500">Cit. Accuracy</span>
                        <span className="text-right font-mono font-semibold text-slate-900">
                          {formatScore(s?.avg_citation_accuracy)}
                        </span>
                        <span className="text-slate-500">Avg Latency</span>
                        <span className="text-right font-mono text-slate-700">
                          {formatMs(s?.avg_latency_ms)}
                        </span>
                      </div>
                    </div>
                  );
                })}
              </div>

              {/* Per-question scores table */}
              <div className="max-h-96 overflow-auto rounded-lg border border-slate-200">
                <table className="w-full text-left text-xs">
                  <thead className="sticky top-0 border-b border-slate-200 bg-slate-50 text-[11px] font-semibold text-slate-500 uppercase">
                    <tr>
                      <th className="px-3 py-2.5">QID / Rep</th>
                      <th className="px-3 py-2.5">Category</th>
                      <th className="px-3 py-2.5">Arch</th>
                      <th className="px-3 py-2.5">Corr / Rel</th>
                      <th className="px-3 py-2.5">Grnd / Ret</th>
                      <th className="px-3 py-2.5">F1 / CitAcc</th>
                      <th className="px-3 py-2.5">Tokens</th>
                    </tr>
                  </thead>
                  <tbody className="divide-y divide-slate-100">
                    {selectedDetail.scores.map((sc) => (
                      <tr key={sc.id} className="align-top">
                        <td className="px-3 py-2.5 font-mono font-semibold text-slate-700">
                          {sc.question_id}{' '}
                          <span className="text-[10px] text-slate-400">r{sc.repetition}</span>
                        </td>
                        <td className="px-3 py-2.5 text-[11px] text-slate-600">
                          {sc.category || 'General'}
                        </td>
                        <td className="px-3 py-2.5">
                          <ArchitectureBadge architecture={sc.architecture} />
                        </td>
                        <td className="px-3 py-2.5 font-mono">
                          {formatScore(sc.correctness_score)} / {formatScore(sc.relevance_score)}
                        </td>
                        <td className="px-3 py-2.5 font-mono">
                          {formatScore(sc.faithfulness_score)} / {formatScore(sc.context_relevance)}
                        </td>
                        <td className="px-3 py-2.5 font-mono">
                          {formatScore(sc.page_f1)} / {formatScore(sc.citation_accuracy)}
                        </td>
                        <td className="px-3 py-2.5 font-mono text-slate-600">
                          {formatNumber(sc.total_tokens)}
                        </td>
                      </tr>
                    ))}
                  </tbody>
                </table>
              </div>
            </div>
          )}
        </Card>
      </div>
    </div>
  );
}
