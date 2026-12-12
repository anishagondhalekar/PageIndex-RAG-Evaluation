import { useCallback, useEffect, useMemo, useRef, useState, type DragEvent } from 'react';
import {
  AlertCircle,
  CheckCircle2,
  Eye,
  FileText,
  FileUp,
  GitCompareArrows,
  Loader2,
  RefreshCw,
  RotateCcw,
  Trash2,
  X,
} from 'lucide-react';
import { api, ApiError } from '../services/api';
import type {
  ArchitectureName,
  DocumentResponse,
  HealthResponse,
  IndexRecord,
  PageContent,
} from '../types/api';
import {
  ARCHITECTURE_ORDER,
  ARCHITECTURES,
  formatBytes,
  formatDateTime,
  formatMs,
} from '../utils/formatters';
import { Card, CardHeader } from '../components/ui/Card';
import { EmptyState, ErrorBanner, LoadingSkeleton } from '../components/ui/States';
import { IndexStatusBadge } from '../components/ui/StatusBadge';

interface DocumentsPageProps {
  documents: DocumentResponse[];
  indexesByDoc: Record<string, IndexRecord[]>;
  selectedDocumentId: string;
  onSelectDocument: (documentId: string) => void;
  onRefreshDocuments: () => Promise<void>;
  onRefreshIndexes: (documentId: string) => Promise<IndexRecord[]>;
  onNavigateToCompare: (documentId: string) => void;
  health: HealthResponse | null;
  loading: boolean;
  loadError: string | null;
}

function summarizeIndexMeta(arch: ArchitectureName, meta: Record<string, unknown>): string | null {
  if (arch === 'vector' && typeof meta.chunk_count === 'number') {
    return `${meta.chunk_count} chunks`;
  }
  if (
    arch === 'hierarchical' &&
    typeof meta.section_count === 'number' &&
    typeof meta.leaf_count === 'number'
  ) {
    return `${meta.section_count} sections • ${meta.leaf_count} leaves`;
  }
  if (arch === 'pageindex' && typeof meta.node_count === 'number') {
    return `${meta.node_count} tree nodes`;
  }
  return null;
}

export function DocumentsPage({
  documents,
  indexesByDoc,
  selectedDocumentId,
  onSelectDocument,
  onRefreshDocuments,
  onRefreshIndexes,
  onNavigateToCompare,
  health,
  loading,
  loadError,
}: DocumentsPageProps) {
  const fileInputRef = useRef<HTMLInputElement | null>(null);
  const [dragActive, setDragActive] = useState(false);
  const [uploading, setUploading] = useState(false);
  const [uploadProgress, setUploadProgress] = useState(0);
  const [uploadFilename, setUploadFilename] = useState<string | null>(null);
  const [uploadError, setUploadError] = useState<string | null>(null);
  const [uploadSuccessDoc, setUploadSuccessDoc] = useState<DocumentResponse | null>(null);

  const [actionBusy, setActionBusy] = useState<Record<string, boolean>>({});
  const [actionError, setActionError] = useState<string | null>(null);

  const [inspectDoc, setInspectDoc] = useState<DocumentResponse | null>(null);
  const [inspectPages, setInspectPages] = useState<PageContent[]>([]);
  const [inspectLoading, setInspectLoading] = useState(false);
  const [inspectError, setInspectError] = useState<string | null>(null);

  const maxUploadMb = health?.config.max_upload_size_mb ?? 50;
  const maxUploadPages = health?.config.max_upload_pages ?? 250;

  // Poll any documents whose indexes are queued or processing
  const activePollingDocIds = useMemo(() => {
    return documents
      .filter((doc) => {
        const records = indexesByDoc[doc.id] ?? [];
        return records.some((r) => r.status === 'queued' || r.status === 'processing');
      })
      .map((d) => d.id);
  }, [documents, indexesByDoc]);

  useEffect(() => {
    if (activePollingDocIds.length === 0) return;
    const timer = window.setInterval(async () => {
      await Promise.all(activePollingDocIds.map((id) => onRefreshIndexes(id)));
      await onRefreshDocuments();
    }, 2500);
    return () => window.clearInterval(timer);
  }, [activePollingDocIds, onRefreshDocuments, onRefreshIndexes]);

  const validateFile = (file: File): string | null => {
    if (!file.name.toLowerCase().endsWith('.pdf')) {
      return `Invalid file "${file.name}". Only .pdf files are supported.`;
    }
    if (file.size === 0) {
      return `File "${file.name}" is empty (0 bytes).`;
    }
    const maxBytes = maxUploadMb * 1024 * 1024;
    if (file.size > maxBytes) {
      return `File "${file.name}" (${formatBytes(file.size)}) exceeds the ${maxUploadMb} MB limit.`;
    }
    return null;
  };

  const handleUploadFile = useCallback(
    async (file: File) => {
      setUploadError(null);
      setActionError(null);
      setUploadSuccessDoc(null);

      const validationMsg = validateFile(file);
      if (validationMsg) {
        setUploadError(validationMsg);
        return;
      }

      setUploading(true);
      setUploadProgress(0);
      setUploadFilename(file.name);

      try {
        const created = await api.uploadDocument(file, (pct) => setUploadProgress(pct));
        setUploadProgress(100);
        setUploadSuccessDoc(created);
        onSelectDocument(created.id);

        // Immediately start independent background indexing for all 3 architectures
        await api.triggerIndexing(created.id, { background: true });
        await onRefreshDocuments();
        await onRefreshIndexes(created.id);
      } catch (err) {
        const msg =
          err instanceof ApiError ? err.message : 'Unexpected error during PDF upload.';
        setUploadError(msg);
      } finally {
        setUploading(false);
      }
    },
    [maxUploadMb, onRefreshDocuments, onRefreshIndexes, onSelectDocument],
  );

  const onDrop = (e: DragEvent<HTMLDivElement>) => {
    e.preventDefault();
    e.stopPropagation();
    setDragActive(false);
    const file = e.dataTransfer.files?.[0];
    if (file) {
      void handleUploadFile(file);
    }
  };

  const handleTriggerIndex = async (
    documentId: string,
    architectures?: ArchitectureName[],
  ) => {
    const busyKey = architectures ? `${documentId}:${architectures.join(',')}` : `${documentId}:all`;
    setActionError(null);
    setActionBusy((prev) => ({ ...prev, [busyKey]: true }));
    try {
      await api.triggerIndexing(documentId, { architectures, background: true });
      await onRefreshIndexes(documentId);
      await onRefreshDocuments();
    } catch (err) {
      setActionError(
        err instanceof ApiError ? err.message : 'Failed to start indexing job.',
      );
    } finally {
      setActionBusy((prev) => ({ ...prev, [busyKey]: false }));
    }
  };

  const handleDeleteDocument = async (doc: DocumentResponse) => {
    if (
      !window.confirm(
        `Delete "${doc.original_filename}" and all associated indexes, queries, and evaluations?`,
      )
    ) {
      return;
    }
    setActionError(null);
    setActionBusy((prev) => ({ ...prev, [`del:${doc.id}`]: true }));
    try {
      await api.deleteDocument(doc.id);
      if (uploadSuccessDoc?.id === doc.id) {
        setUploadSuccessDoc(null);
      }
      await onRefreshDocuments();
    } catch (err) {
      setActionError(err instanceof ApiError ? err.message : 'Failed to delete document.');
    } finally {
      setActionBusy((prev) => ({ ...prev, [`del:${doc.id}`]: false }));
    }
  };

  const handleInspectPages = async (doc: DocumentResponse) => {
    setInspectDoc(doc);
    setInspectPages([]);
    setInspectError(null);
    setInspectLoading(true);
    try {
      const pages = await api.getDocumentPages(doc.id);
      setInspectPages(pages);
    } catch (err) {
      setInspectError(
        err instanceof ApiError ? err.message : 'Failed to load extracted pages.',
      );
    } finally {
      setInspectLoading(false);
    }
  };

  return (
    <div className="space-y-6">
      {/* Page Header */}
      <div className="flex flex-wrap items-center justify-between gap-3">
        <div>
          <h1 className="text-xl font-semibold tracking-tight text-slate-900">
            Documents &amp; Indexing
          </h1>
          <p className="mt-0.5 text-xs text-slate-500">
            Upload research PDFs and monitor independent Vector, Hierarchical, and PageIndex pipelines.
          </p>
        </div>
        <button
          type="button"
          onClick={() => void onRefreshDocuments()}
          disabled={loading}
          className="inline-flex items-center gap-1.5 rounded-lg border border-slate-200 bg-white px-3 py-1.5 text-xs font-medium text-slate-700 shadow-2xs transition hover:bg-slate-50 disabled:opacity-50"
        >
          <RefreshCw className={`h-3.5 w-3.5 ${loading ? 'animate-spin' : ''}`} />
          Refresh
        </button>
      </div>

      {/* Drag & Drop Upload Card */}
      <Card>
        <CardHeader
          title="Upload PDF Document"
          subtitle={`Accepted format: .pdf • Max size: ${maxUploadMb} MB • Max pages: ${maxUploadPages}`}
        />
        <div className="p-5">
          <div
            onDragOver={(e) => {
              e.preventDefault();
              setDragActive(true);
            }}
            onDragLeave={(e) => {
              e.preventDefault();
              setDragActive(false);
            }}
            onDrop={onDrop}
            onClick={() => !uploading && fileInputRef.current?.click()}
            role="button"
            tabIndex={0}
            onKeyDown={(e) => {
              if ((e.key === 'Enter' || e.key === ' ') && !uploading) {
                e.preventDefault();
                fileInputRef.current?.click();
              }
            }}
            className={`flex cursor-pointer flex-col items-center justify-center rounded-xl border-2 border-dashed px-6 py-9 text-center transition ${
              dragActive
                ? 'border-indigo-500 bg-indigo-50/70'
                : 'border-slate-300 bg-slate-50/50 hover:border-indigo-400 hover:bg-slate-50'
            } ${uploading ? 'pointer-events-none opacity-80' : ''}`}
          >
            <input
              ref={fileInputRef}
              type="file"
              accept=".pdf,application/pdf"
              className="hidden"
              onChange={(e) => {
                const file = e.target.files?.[0];
                if (file) void handleUploadFile(file);
                e.target.value = '';
              }}
            />

            <div className="mb-3 flex h-12 w-12 items-center justify-center rounded-full bg-indigo-50 text-indigo-600 ring-1 ring-indigo-100">
              {uploading ? (
                <Loader2 className="h-5 w-5 animate-spin" />
              ) : (
                <FileUp className="h-5 w-5" />
              )}
            </div>

            {uploading ? (
              <div className="w-full max-w-sm space-y-2">
                <p className="text-sm font-medium text-slate-900">
                  Uploading {uploadFilename}...
                </p>
                <div className="h-2 w-full overflow-hidden rounded-full bg-slate-200">
                  <div
                    className="h-full rounded-full bg-indigo-600 transition-all duration-200"
                    style={{ width: `${uploadProgress}%` }}
                  />
                </div>
                <p className="font-mono text-xs text-slate-500">
                  {uploadProgress < 100
                    ? `${uploadProgress}% uploaded`
                    : 'Validating PDF & extracting 1-based pages...'}
                </p>
              </div>
            ) : (
              <>
                <p className="text-sm font-medium text-slate-900">
                  Drag and drop a PDF here, or{' '}
                  <span className="text-indigo-600 underline decoration-indigo-300 underline-offset-2">
                    browse files
                  </span>
                </p>
                <p className="mt-1 text-xs text-slate-500">
                  Pages are extracted with 1-based page numbers and queued across all three RAG engines.
                </p>
              </>
            )}
          </div>

          {uploadError && (
            <div className="mt-4">
              <ErrorBanner title="Upload Rejected" message={uploadError} />
            </div>
          )}

          {uploadSuccessDoc && (
            <div className="mt-4 flex flex-wrap items-center justify-between gap-3 rounded-xl border border-emerald-200 bg-emerald-50/70 px-4 py-3 text-xs text-emerald-900">
              <div className="flex items-start gap-2.5">
                <CheckCircle2 className="mt-0.5 h-4 w-4 shrink-0 text-emerald-600" />
                <div>
                  <p className="font-semibold">
                    Uploaded &ldquo;{uploadSuccessDoc.original_filename}&rdquo;
                  </p>
                  <p className="mt-0.5 text-emerald-700">
                    {uploadSuccessDoc.page_count} pages •{' '}
                    {formatBytes(uploadSuccessDoc.file_size_bytes)} • SHA-256{' '}
                    <span className="font-mono">{uploadSuccessDoc.sha256.slice(0, 12)}</span> •
                    Background indexing started.
                  </p>
                </div>
              </div>
              <button
                type="button"
                onClick={() => onNavigateToCompare(uploadSuccessDoc.id)}
                className="inline-flex items-center gap-1.5 rounded-lg bg-emerald-700 px-3 py-1.5 text-xs font-medium text-white hover:bg-emerald-800"
              >
                <GitCompareArrows className="h-3.5 w-3.5" />
                Open in Compare RAG
              </button>
            </div>
          )}
        </div>
      </Card>

      {loadError && (
        <ErrorBanner
          title="Could not load documents"
          message={loadError}
          onRetry={() => void onRefreshDocuments()}
        />
      )}

      {actionError && <ErrorBanner title="Indexing / Action Error" message={actionError} />}

      {/* Uploaded Documents List */}
      <div className="space-y-4">
        <div className="flex items-center justify-between">
          <h2 className="text-sm font-semibold text-slate-900">
            Uploaded Corpus ({documents.length})
          </h2>
          {activePollingDocIds.length > 0 && (
            <span className="inline-flex items-center gap-1.5 text-xs text-sky-700">
              <Loader2 className="h-3.5 w-3.5 animate-spin" />
              Live-updating indexing progress...
            </span>
          )}
        </div>

        {loading && documents.length === 0 ? (
          <LoadingSkeleton rows={3} />
        ) : documents.length === 0 ? (
          <EmptyState
            icon={<FileText className="h-5 w-5" />}
            title="No PDFs uploaded yet"
            description="Upload a research paper or technical PDF above to build Vector, Hierarchical, and PageIndex indexes."
          />
        ) : (
          <div className="space-y-4">
            {documents.map((doc) => {
              const isSelected = doc.id === selectedDocumentId;
              const docIndexes = indexesByDoc[doc.id] ?? [];
              const indexByArch = Object.fromEntries(
                docIndexes.map((r) => [r.architecture, r]),
              ) as Partial<Record<ArchitectureName, IndexRecord>>;

              const anyCompleted = docIndexes.some((r) => r.status === 'completed');
              const anyBusy = docIndexes.some(
                (r) => r.status === 'queued' || r.status === 'processing',
              );

              return (
                <Card
                  key={doc.id}
                  className={`transition ${
                    isSelected
                      ? 'border-indigo-400 ring-2 ring-indigo-500/15'
                      : 'hover:border-slate-300'
                  }`}
                >
                  <div className="p-5">
                    {/* Document Header Row */}
                    <div className="flex flex-wrap items-start justify-between gap-4">
                      <div className="flex items-start gap-3">
                        <button
                          type="button"
                          onClick={() => onSelectDocument(doc.id)}
                          className={`mt-0.5 flex h-9 w-9 shrink-0 items-center justify-center rounded-lg border transition ${
                            isSelected
                              ? 'border-indigo-500 bg-indigo-600 text-white'
                              : 'border-slate-200 bg-slate-50 text-slate-500 hover:border-indigo-300'
                          }`}
                          title={isSelected ? 'Active document' : 'Select document'}
                        >
                          <FileText className="h-4 w-4" />
                        </button>
                        <div>
                          <div className="flex flex-wrap items-center gap-2">
                            <button
                              type="button"
                              onClick={() => onSelectDocument(doc.id)}
                              className="text-left text-sm font-semibold text-slate-900 hover:text-indigo-700"
                            >
                              {doc.original_filename}
                            </button>
                            {isSelected && (
                              <span className="rounded-full bg-indigo-50 px-2 py-0.5 text-[11px] font-semibold text-indigo-700 ring-1 ring-indigo-200">
                                Active Document
                              </span>
                            )}
                            <span
                              className={`rounded-full px-2 py-0.5 text-[11px] font-medium ${
                                doc.status === 'indexed'
                                  ? 'bg-emerald-50 text-emerald-700'
                                  : doc.status === 'failed'
                                    ? 'bg-rose-50 text-rose-700'
                                    : 'bg-slate-100 text-slate-600'
                              }`}
                            >
                              {doc.status}
                            </span>
                          </div>
                          <div className="mt-1 flex flex-wrap items-center gap-x-3 gap-y-1 text-xs text-slate-500">
                            <span className="font-medium text-slate-700">
                              {doc.page_count} {doc.page_count === 1 ? 'page' : 'pages'}
                            </span>
                            <span>•</span>
                            <span>{formatBytes(doc.file_size_bytes)}</span>
                            <span>•</span>
                            <span>Uploaded {formatDateTime(doc.created_at)}</span>
                            <span>•</span>
                            <span className="font-mono text-[11px]">
                              sha256:{doc.sha256.slice(0, 10)}
                            </span>
                          </div>
                        </div>
                      </div>

                      {/* Document Actions */}
                      <div className="flex flex-wrap items-center gap-2">
                        <button
                          type="button"
                          onClick={() => onSelectDocument(doc.id)}
                          className={`rounded-lg border px-2.5 py-1.5 text-xs font-medium transition ${
                            isSelected
                              ? 'border-indigo-200 bg-indigo-50 text-indigo-700'
                              : 'border-slate-200 bg-white text-slate-700 hover:bg-slate-50'
                          }`}
                        >
                          {isSelected ? 'Selected' : 'Select'}
                        </button>

                        <button
                          type="button"
                          onClick={() => void handleInspectPages(doc)}
                          className="inline-flex items-center gap-1 rounded-lg border border-slate-200 bg-white px-2.5 py-1.5 text-xs font-medium text-slate-700 hover:bg-slate-50"
                        >
                          <Eye className="h-3.5 w-3.5" />
                          Pages
                        </button>

                        <button
                          type="button"
                          onClick={() => void handleTriggerIndex(doc.id)}
                          disabled={!!actionBusy[`${doc.id}:all`] || anyBusy}
                          className="inline-flex items-center gap-1 rounded-lg border border-slate-200 bg-white px-2.5 py-1.5 text-xs font-medium text-slate-700 hover:bg-slate-50 disabled:opacity-50"
                        >
                          <RotateCcw className="h-3.5 w-3.5" />
                          {anyCompleted ? 'Re-index All' : 'Index All'}
                        </button>

                        <button
                          type="button"
                          onClick={() => onNavigateToCompare(doc.id)}
                          disabled={!anyCompleted}
                          title={
                            anyCompleted
                              ? 'Query and compare architectures on this document'
                              : 'Wait until at least one architecture finishes indexing'
                          }
                          className="inline-flex items-center gap-1 rounded-lg bg-indigo-600 px-3 py-1.5 text-xs font-medium text-white shadow-2xs transition hover:bg-indigo-700 disabled:cursor-not-allowed disabled:bg-slate-200 disabled:text-slate-500"
                        >
                          <GitCompareArrows className="h-3.5 w-3.5" />
                          Compare RAG
                        </button>

                        <button
                          type="button"
                          onClick={() => void handleDeleteDocument(doc)}
                          disabled={!!actionBusy[`del:${doc.id}`]}
                          className="inline-flex items-center rounded-lg border border-slate-200 bg-white p-1.5 text-slate-500 transition hover:border-rose-200 hover:bg-rose-50 hover:text-rose-600 disabled:opacity-50"
                          title="Delete document"
                        >
                          <Trash2 className="h-3.5 w-3.5" />
                        </button>
                      </div>
                    </div>

                    {/* Separate Per-Architecture Indexing Status Grid */}
                    <div className="mt-4 grid gap-3 md:grid-cols-3">
                      {ARCHITECTURE_ORDER.map((arch) => {
                        const rec = indexByArch[arch];
                        const meta = ARCHITECTURES[arch];
                        const summary = rec ? summarizeIndexMeta(arch, rec.metadata) : null;
                        const retryBusy = !!actionBusy[`${doc.id}:${arch}`];
                        const canRetry =
                          rec?.status === 'failed' || rec?.status === 'queued' || !rec;

                        return (
                          <div
                            key={arch}
                            className="flex flex-col justify-between rounded-lg border border-slate-200/80 bg-slate-50/70 p-3"
                          >
                            <div>
                              <div className="flex items-center justify-between gap-2">
                                <span className="text-xs font-semibold text-slate-800">
                                  {meta.label}
                                </span>
                                <IndexStatusBadge status={rec?.status} />
                              </div>

                              <div className="mt-2 flex flex-wrap items-center gap-x-2 gap-y-1 text-[11px] text-slate-500">
                                {rec?.build_time_ms !== null && rec?.build_time_ms !== undefined && (
                                  <span className="font-mono">
                                    {formatMs(rec.build_time_ms)}
                                  </span>
                                )}
                                {summary && <span>• {summary}</span>}
                                {!rec && <span>Not queued yet</span>}
                              </div>

                              {rec?.status === 'failed' && rec.error_message && (
                                <div className="mt-2 flex items-start gap-1.5 rounded-md border border-rose-200 bg-rose-50 px-2 py-1.5 text-[11px] text-rose-800">
                                  <AlertCircle className="mt-0.5 h-3.5 w-3.5 shrink-0 text-rose-600" />
                                  <span className="line-clamp-3">{rec.error_message}</span>
                                </div>
                              )}
                            </div>

                            {canRetry && (
                              <div className="mt-2.5 flex justify-end">
                                <button
                                  type="button"
                                  onClick={() => void handleTriggerIndex(doc.id, [arch])}
                                  disabled={retryBusy}
                                  className="inline-flex items-center gap-1 rounded-md border border-slate-300 bg-white px-2 py-1 text-[11px] font-medium text-slate-700 hover:bg-slate-100 disabled:opacity-50"
                                >
                                  <RotateCcw
                                    className={`h-3 w-3 ${retryBusy ? 'animate-spin' : ''}`}
                                  />
                                  {rec?.status === 'failed' ? 'Retry' : 'Start Index'}
                                </button>
                              </div>
                            )}
                          </div>
                        );
                      })}
                    </div>
                  </div>
                </Card>
              );
            })}
          </div>
        )}
      </div>

      {/* Extracted Pages Inspection Modal */}
      {inspectDoc && (
        <div className="fixed inset-0 z-50 flex items-center justify-center bg-slate-950/50 p-4 backdrop-blur-xs">
          <div className="flex max-h-[85vh] w-full max-w-3xl flex-col rounded-2xl border border-slate-200 bg-white shadow-xl">
            <div className="flex items-center justify-between border-b border-slate-100 px-5 py-4">
              <div>
                <h3 className="text-sm font-semibold text-slate-900">
                  Extracted 1-Based Pages — {inspectDoc.original_filename}
                </h3>
                <p className="text-xs text-slate-500">
                  {inspectDoc.page_count} pages cleaned &amp; stored in SQLite
                </p>
              </div>
              <button
                type="button"
                onClick={() => setInspectDoc(null)}
                className="rounded-lg p-1.5 text-slate-400 hover:bg-slate-100 hover:text-slate-700"
              >
                <X className="h-4 w-4" />
              </button>
            </div>
            <div className="flex-1 space-y-3 overflow-y-auto p-5">
              {inspectLoading ? (
                <LoadingSkeleton rows={4} />
              ) : inspectError ? (
                <ErrorBanner message={inspectError} />
              ) : (
                inspectPages.map((p) => (
                  <div
                    key={p.page_number}
                    className="rounded-xl border border-slate-200 bg-slate-50/70 p-4"
                  >
                    <div className="mb-2 flex items-center justify-between">
                      <span className="rounded bg-indigo-50 px-2 py-0.5 font-mono text-xs font-semibold text-indigo-700">
                        Page {p.page_number}
                      </span>
                      <span className="font-mono text-[11px] text-slate-400">
                        {p.char_count.toLocaleString()} chars
                      </span>
                    </div>
                    <pre className="whitespace-pre-wrap font-sans text-xs leading-relaxed text-slate-700">
                      {p.text || '(Empty page)'}
                    </pre>
                  </div>
                ))
              )}
            </div>
          </div>
        </div>
      )}
    </div>
  );
}
