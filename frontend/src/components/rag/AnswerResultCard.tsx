import { Fragment, useState } from 'react';
import {
  AlertCircle,
  BookOpen,
  ChevronDown,
  ChevronUp,
  Clock,
  Coins,
  FileText,
  Gauge,
  Info,
  ShieldAlert,
  Sparkles,
} from 'lucide-react';
import type { AnswerWithContexts, ArchitectureName } from '../../types/api';
import {
  ARCHITECTURES,
  formatMs,
  formatNumber,
  formatScore,
  isInsufficientEvidenceAnswer,
} from '../../utils/formatters';
import { ArchitectureBadge } from '../ui/StatusBadge';

const CITATION_TOKEN_RE = /(\[(?:pp?\.?|pages?)\s*\d+(?:\s*[-–]\s*\d+)?\])/gi;

function renderAnswerWithCitations(text: string) {
  const parts = text.split(CITATION_TOKEN_RE);
  return parts.map((part, idx) => {
    if (CITATION_TOKEN_RE.test(part)) {
      CITATION_TOKEN_RE.lastIndex = 0;
      return (
        <span
          key={idx}
          className="mx-0.5 inline-flex items-center rounded bg-indigo-50 px-1.5 py-0.5 font-mono text-[11px] font-semibold text-indigo-700 ring-1 ring-indigo-200/80"
        >
          {part}
        </span>
      );
    }
    return <Fragment key={idx}>{part}</Fragment>;
  });
}

interface AnswerResultCardProps {
  architecture: ArchitectureName;
  result?: AnswerWithContexts;
  isLoading?: boolean;
  compact?: boolean;
  onGoToDocuments?: () => void;
}

export function AnswerResultCard({
  architecture,
  result,
  isLoading = false,
  compact = false,
  onGoToDocuments,
}: AnswerResultCardProps) {
  const [contextsExpanded, setContextsExpanded] = useState(false);
  const [expandedItems, setExpandedItems] = useState<Record<string, boolean>>({});
  const meta = ARCHITECTURES[architecture];

  if (isLoading) {
    return (
      <div className="flex h-full flex-col rounded-xl border border-slate-200 bg-white shadow-xs">
        <div className="flex items-center justify-between border-b border-slate-100 px-4 py-3">
          <ArchitectureBadge architecture={architecture} />
          <span className="text-[11px] font-medium text-slate-400">Running...</span>
        </div>
        <div className="animate-pulse space-y-4 p-4">
          <div className="space-y-2">
            <div className="h-3.5 w-3/4 rounded bg-slate-200" />
            <div className="h-3 w-full rounded bg-slate-200/80" />
            <div className="h-3 w-5/6 rounded bg-slate-200/80" />
            <div className="h-3 w-2/3 rounded bg-slate-200/80" />
          </div>
          <div className="grid grid-cols-2 gap-2 pt-2">
            <div className="h-14 rounded-lg bg-slate-100" />
            <div className="h-14 rounded-lg bg-slate-100" />
          </div>
          <div className="h-10 rounded-lg bg-slate-100" />
        </div>
      </div>
    );
  }

  if (!result) {
    return (
      <div className="flex h-full flex-col items-center justify-center rounded-xl border border-dashed border-slate-200 bg-slate-50/50 p-6 text-center">
        <ArchitectureBadge architecture={architecture} />
        <p className="mt-2 text-xs text-slate-500">No result returned for this architecture.</p>
      </div>
    );
  }

  const { answer, contexts, eval_score } = result;
  const retrievedPages = Array.isArray(answer.metadata?.retrieved_pages)
    ? (answer.metadata.retrieved_pages as number[])
    : Array.from(
        new Set(
          contexts.flatMap((c) =>
            Array.from({ length: Math.max(1, c.page_end - c.page_start + 1) }, (_, i) => c.page_start + i),
          ),
        ),
      ).sort((a, b) => a - b);

  const insufficient = isInsufficientEvidenceAnswer(answer.answer_text);
  const treeReasoning =
    typeof answer.metadata?.reasoning === 'string' ? answer.metadata.reasoning : null;
  const stage1Sections = Array.isArray(answer.metadata?.stage1_sections_selected)
    ? (answer.metadata.stage1_sections_selected as string[])
    : null;

  const toggleItem = (id: string) =>
    setExpandedItems((prev) => ({ ...prev, [id]: !prev[id] }));

  return (
    <div className="flex h-full flex-col rounded-xl border border-slate-200 bg-white shadow-xs">
      {/* Header */}
      <div className="flex flex-wrap items-center justify-between gap-2 border-b border-slate-100 px-4 py-3">
        <div className="flex items-center gap-2">
          <ArchitectureBadge architecture={architecture} />
          <span
            className={`rounded-full px-2 py-0.5 text-[11px] font-medium ${
              answer.status === 'success'
                ? 'bg-emerald-50 text-emerald-700'
                : 'bg-rose-50 text-rose-700'
            }`}
          >
            {answer.status === 'success' ? 'Success' : 'Failed'}
          </span>
        </div>
        {answer.model_name && (
          <span className="rounded bg-slate-100 px-2 py-0.5 font-mono text-[11px] text-slate-600">
            {answer.model_name}
          </span>
        )}
      </div>

      {/* Body */}
      <div className="flex flex-1 flex-col gap-4 p-4">
        {answer.status === 'failed' ? (
          <div className="rounded-lg border border-rose-200 bg-rose-50 p-3.5 text-rose-900">
            <div className="flex items-start gap-2">
              <AlertCircle className="mt-0.5 h-4 w-4 shrink-0 text-rose-600" />
              <div>
                <p className="text-xs font-semibold">{meta.label} Execution Failed</p>
                <p className="mt-1 text-xs leading-relaxed text-rose-700">
                  {answer.error_message || 'Unknown error occurred during retrieval or generation.'}
                </p>
                {onGoToDocuments &&
                  answer.error_message?.toLowerCase().includes('not built') && (
                    <button
                      type="button"
                      onClick={onGoToDocuments}
                      className="mt-2.5 rounded-md border border-rose-300 bg-white px-2.5 py-1 text-xs font-medium text-rose-700 hover:bg-rose-100"
                    >
                      Go to Documents to build index
                    </button>
                  )}
              </div>
            </div>
          </div>
        ) : (
          <>
            {insufficient && (
              <div className="flex items-center gap-2 rounded-lg border border-amber-200 bg-amber-50 px-3 py-2 text-xs text-amber-800">
                <ShieldAlert className="h-4 w-4 shrink-0 text-amber-600" />
                <span>Model reported insufficient evidence in the retrieved context.</span>
              </div>
            )}

            {/* Answer Text */}
            <div className="rounded-lg border border-slate-100 bg-slate-50/60 p-3.5">
              <div className="mb-1.5 flex items-center justify-between">
                <span className="text-[11px] font-semibold tracking-wide text-slate-500 uppercase">
                  Generated Answer
                </span>
                {answer.context_tokens !== null && (
                  <span className="font-mono text-[11px] text-slate-400">
                    {formatNumber(answer.context_tokens)} ctx tokens
                  </span>
                )}
              </div>
              <div className="whitespace-pre-wrap text-sm leading-relaxed text-slate-800">
                {answer.answer_text
                  ? renderAnswerWithCitations(answer.answer_text)
                  : 'No answer generated.'}
              </div>
            </div>

            {/* Source Citations & Retrieved Pages */}
            <div className="space-y-2">
              <div className="flex flex-wrap items-center gap-1.5">
                <span className="inline-flex items-center gap-1 text-[11px] font-semibold text-slate-500">
                  <BookOpen className="h-3.5 w-3.5" />
                  Cited Pages:
                </span>
                {answer.cited_pages.length > 0 ? (
                  answer.cited_pages.map((p) => (
                    <span
                      key={p}
                      className="rounded-md border border-indigo-200 bg-indigo-50 px-1.5 py-0.5 font-mono text-[11px] font-medium text-indigo-700"
                    >
                      p. {p}
                    </span>
                  ))
                ) : (
                  <span className="text-xs text-slate-400">None cited</span>
                )}
              </div>

              <div className="flex flex-wrap items-center gap-1.5">
                <span className="inline-flex items-center gap-1 text-[11px] font-semibold text-slate-500">
                  <FileText className="h-3.5 w-3.5" />
                  Retrieved Pages:
                </span>
                {retrievedPages.length > 0 ? (
                  retrievedPages.map((p) => (
                    <span
                      key={p}
                      className="rounded-md border border-slate-200 bg-slate-50 px-1.5 py-0.5 font-mono text-[11px] text-slate-600"
                    >
                      p. {p}
                    </span>
                  ))
                ) : (
                  <span className="text-xs text-slate-400">None</span>
                )}
              </div>
            </div>

            {/* Latency & Token Metrics */}
            <div className={`grid gap-2 ${compact ? 'grid-cols-2' : 'grid-cols-2 sm:grid-cols-4'}`}>
              <div className="rounded-lg border border-slate-100 bg-slate-50/80 px-3 py-2">
                <div className="flex items-center gap-1 text-[11px] text-slate-500">
                  <Gauge className="h-3 w-3" />
                  Retrieval
                </div>
                <p className="mt-0.5 font-mono text-sm font-semibold text-slate-900">
                  {formatMs(answer.retrieval_time_ms)}
                </p>
              </div>

              <div className="rounded-lg border border-slate-100 bg-slate-50/80 px-3 py-2">
                <div className="flex items-center gap-1 text-[11px] text-slate-500">
                  <Clock className="h-3 w-3" />
                  Total Time
                </div>
                <p className="mt-0.5 font-mono text-sm font-semibold text-slate-900">
                  {formatMs(answer.total_time_ms)}
                </p>
              </div>

              <div className="rounded-lg border border-slate-100 bg-slate-50/80 px-3 py-2">
                <div className="flex items-center gap-1 text-[11px] text-slate-500">
                  <Coins className="h-3 w-3" />
                  Total Tokens
                </div>
                <p className="mt-0.5 font-mono text-sm font-semibold text-slate-900">
                  {formatNumber(answer.total_tokens)}
                </p>
              </div>

              <div className="rounded-lg border border-slate-100 bg-slate-50/80 px-3 py-2">
                <div className="text-[11px] text-slate-500">In / Out Tokens</div>
                <p className="mt-0.5 font-mono text-xs font-medium text-slate-700">
                  {formatNumber(answer.prompt_tokens)} / {formatNumber(answer.completion_tokens)}
                </p>
              </div>
            </div>

            {/* Architecture-specific retrieval trace */}
            {(treeReasoning || (stage1Sections && stage1Sections.length > 0)) && (
              <div className="rounded-lg border border-slate-200/80 bg-slate-50 px-3 py-2 text-xs text-slate-600">
                <div className="flex items-center gap-1.5 font-medium text-slate-700">
                  <Info className="h-3.5 w-3.5 text-slate-500" />
                  {treeReasoning ? 'Tree Search Reasoning' : 'Stage 1 Parent Sections'}
                </div>
                {treeReasoning && <p className="mt-1 leading-relaxed">{treeReasoning}</p>}
                {stage1Sections && (
                  <p className="mt-1 text-slate-600">{stage1Sections.join(' • ')}</p>
                )}
              </div>
            )}

            {/* Evaluation Scores (when available) */}
            {eval_score && (
              <div className="rounded-lg border border-violet-200/80 bg-violet-50/60 p-3">
                <div className="mb-2 flex items-center justify-between">
                  <span className="inline-flex items-center gap-1.5 text-[11px] font-semibold tracking-wide text-violet-800 uppercase">
                    <Sparkles className="h-3.5 w-3.5" />
                    Evaluation Scores
                  </span>
                  <span className="font-mono text-[10px] text-violet-600">
                    Q: {eval_score.question_id}
                  </span>
                </div>
                <div className="grid grid-cols-2 gap-1.5 sm:grid-cols-3">
                  <div className="rounded bg-white/80 px-2 py-1 text-center">
                    <div className="text-[10px] text-slate-500">Correctness</div>
                    <div className="font-mono text-xs font-semibold text-slate-900">
                      {formatScore(eval_score.correctness_score)}
                    </div>
                  </div>
                  <div className="rounded bg-white/80 px-2 py-1 text-center">
                    <div className="text-[10px] text-slate-500">Relevance</div>
                    <div className="font-mono text-xs font-semibold text-slate-900">
                      {formatScore(eval_score.relevance_score)}
                    </div>
                  </div>
                  <div className="rounded bg-white/80 px-2 py-1 text-center">
                    <div className="text-[10px] text-slate-500">Groundedness</div>
                    <div className="font-mono text-xs font-semibold text-slate-900">
                      {formatScore(eval_score.faithfulness_score)}
                    </div>
                  </div>
                  <div className="rounded bg-white/80 px-2 py-1 text-center">
                    <div className="text-[10px] text-slate-500">Retrieval Rel.</div>
                    <div className="font-mono text-xs font-semibold text-slate-900">
                      {formatScore(eval_score.context_relevance)}
                    </div>
                  </div>
                  <div className="rounded bg-white/80 px-2 py-1 text-center">
                    <div className="text-[10px] text-slate-500">Page F1</div>
                    <div className="font-mono text-xs font-semibold text-slate-900">
                      {formatScore(eval_score.page_f1)}
                    </div>
                  </div>
                  <div className="rounded bg-white/80 px-2 py-1 text-center">
                    <div className="text-[10px] text-slate-500">Cit. Acc</div>
                    <div className="font-mono text-xs font-semibold text-slate-900">
                      {formatScore(eval_score.citation_accuracy)}
                    </div>
                  </div>
                </div>
                {eval_score.judge_reasoning && (
                  <p className="mt-2 text-[11px] leading-relaxed text-violet-900/80">
                    {eval_score.judge_reasoning}
                  </p>
                )}
              </div>
            )}

            {/* Expandable Retrieved Context */}
            <div className="mt-auto border-t border-slate-100 pt-3">
              <button
                type="button"
                onClick={() => setContextsExpanded((v) => !v)}
                className="flex w-full items-center justify-between rounded-lg border border-slate-200 bg-slate-50 px-3 py-2 text-xs font-medium text-slate-700 transition hover:bg-slate-100"
              >
                <span>
                  Retrieved Context ({contexts.length}{' '}
                  {contexts.length === 1 ? 'passage' : 'passages'})
                </span>
                {contextsExpanded ? (
                  <ChevronUp className="h-4 w-4 text-slate-500" />
                ) : (
                  <ChevronDown className="h-4 w-4 text-slate-500" />
                )}
              </button>

              {contextsExpanded && (
                <div className="mt-2.5 space-y-2">
                  {contexts.length === 0 ? (
                    <p className="px-2 py-3 text-center text-xs text-slate-400">
                      No context passages were returned.
                    </p>
                  ) : (
                    contexts.map((ctx) => {
                      const isLong = ctx.text.length > 360;
                      const isOpen = !!expandedItems[ctx.id];
                      const shownText =
                        isLong && !isOpen ? `${ctx.text.slice(0, 360)}...` : ctx.text;
                      const pageSpan =
                        ctx.page_start === ctx.page_end
                          ? `p. ${ctx.page_start}`
                          : `pp. ${ctx.page_start}-${ctx.page_end}`;

                      return (
                        <div
                          key={ctx.id}
                          className="rounded-lg border border-slate-200/80 bg-white p-3 text-xs"
                        >
                          <div className="mb-1.5 flex flex-wrap items-center justify-between gap-2">
                            <div className="flex flex-wrap items-center gap-1.5">
                              <span className="rounded bg-slate-100 px-1.5 py-0.5 font-mono text-[11px] font-semibold text-slate-700">
                                #{ctx.rank}
                              </span>
                              <span className="rounded bg-indigo-50 px-1.5 py-0.5 font-mono text-[11px] font-medium text-indigo-700">
                                {pageSpan}
                              </span>
                              {ctx.title && (
                                <span className="font-medium text-slate-800">{ctx.title}</span>
                              )}
                              {ctx.node_id && (
                                <span className="font-mono text-[10px] text-slate-400">
                                  ({ctx.node_id})
                                </span>
                              )}
                            </div>
                            <div className="flex items-center gap-2 font-mono text-[10px] text-slate-500">
                              {ctx.score !== null && <span>sim={ctx.score.toFixed(3)}</span>}
                              <span>{ctx.token_count} tok</span>
                            </div>
                          </div>
                          <p className="whitespace-pre-wrap leading-relaxed text-slate-600">
                            {shownText}
                          </p>
                          {isLong && (
                            <button
                              type="button"
                              onClick={() => toggleItem(ctx.id)}
                              className="mt-1.5 text-[11px] font-medium text-indigo-600 hover:underline"
                            >
                              {isOpen ? 'Show less' : 'Show full passage'}
                            </button>
                          )}
                        </div>
                      );
                    })
                  )}
                </div>
              )}
            </div>
          </>
        )}
      </div>
    </div>
  );
}
