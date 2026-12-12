import { useCallback, useEffect, useMemo, useState } from 'react';
import { FileText, Sparkles } from 'lucide-react';
import { MobileMenuButton, Sidebar, type NavSection } from './components/layout/Sidebar';
import { CompareRagPage } from './pages/CompareRagPage';
import { DashboardPage } from './pages/DashboardPage';
import { DocumentsPage } from './pages/DocumentsPage';
import { EvaluationPage } from './pages/EvaluationPage';
import { HistoryPage } from './pages/HistoryPage';
import { api, ApiError } from './services/api';
import type {
  DocumentResponse,
  HealthResponse,
  HistoryItemResponse,
  IndexRecord,
} from './types/api';

export function App() {
  const [activeSection, setActiveSection] = useState<NavSection>('compare');
  const [mobileMenuOpen, setMobileMenuOpen] = useState(false);

  const [health, setHealth] = useState<HealthResponse | null>(null);
  const [backendHealthy, setBackendHealthy] = useState<boolean | null>(null);

  const [documents, setDocuments] = useState<DocumentResponse[]>([]);
  const [indexesByDoc, setIndexesByDoc] = useState<Record<string, IndexRecord[]>>({});
  const [selectedDocumentId, setSelectedDocumentId] = useState<string>('');
  const [docsLoading, setDocsLoading] = useState(true);
  const [docsError, setDocsError] = useState<string | null>(null);

  const [historyToOpen, setHistoryToOpen] = useState<HistoryItemResponse | null>(null);

  const refreshHealth = useCallback(async () => {
    try {
      const h = await api.getHealth();
      setHealth(h);
      setBackendHealthy(h.status === 'ok');
    } catch {
      setBackendHealthy(false);
    }
  }, []);

  const refreshIndexes = useCallback(async (documentId: string): Promise<IndexRecord[]> => {
    try {
      const recs = await api.getDocumentIndexes(documentId);
      setIndexesByDoc((prev) => ({ ...prev, [documentId]: recs }));
      return recs;
    } catch {
      return [];
    }
  }, []);

  const refreshDocuments = useCallback(async () => {
    setDocsLoading(true);
    setDocsError(null);
    try {
      const docs = await api.listDocuments();
      setDocuments(docs);
      setSelectedDocumentId((prev) => {
        if (prev && docs.some((d) => d.id === prev)) return prev;
        return docs[0]?.id ?? '';
      });

      const entries = await Promise.all(
        docs.map(async (d) => {
          try {
            const recs = await api.getDocumentIndexes(d.id);
            return [d.id, recs] as const;
          } catch {
            return [d.id, []] as const;
          }
        }),
      );
      setIndexesByDoc(Object.fromEntries(entries));
    } catch (err) {
      setDocsError(
        err instanceof ApiError
          ? err.message
          : 'Unable to reach FastAPI backend. Ensure uvicorn is running on port 8000.',
      );
    } finally {
      setDocsLoading(false);
    }
  }, []);

  useEffect(() => {
    void refreshHealth();
    void refreshDocuments();
  }, [refreshDocuments, refreshHealth]);

  const activeDoc = useMemo(
    () => documents.find((d) => d.id === selectedDocumentId) ?? null,
    [documents, selectedDocumentId],
  );

  return (
    <div className="flex min-h-screen bg-slate-50 text-slate-900">
      <Sidebar
        activeSection={activeSection}
        onSelectSection={setActiveSection}
        mobileOpen={mobileMenuOpen}
        onCloseMobile={() => setMobileMenuOpen(false)}
        backendHealthy={backendHealthy}
        generationModel={health?.config.groq_generation_model}
      />

      <div className="flex min-w-0 flex-1 flex-col">
        {/* Top Context Header */}
        <header className="sticky top-0 z-30 border-b border-slate-200/80 bg-white/90 backdrop-blur-sm">
          <div className="mx-auto flex max-w-7xl items-center justify-between gap-3 px-4 py-3 sm:px-6 lg:px-8">
            <div className="flex items-center gap-3">
              <MobileMenuButton onClick={() => setMobileMenuOpen(true)} />
              <div className="flex items-center gap-2 text-xs text-slate-500">
                <FileText className="h-3.5 w-3.5 text-slate-400" />
                <span className="hidden sm:inline">Active PDF:</span>
                {activeDoc ? (
                  <button
                    type="button"
                    onClick={() => setActiveSection('documents')}
                    className="max-w-[260px] truncate rounded-md bg-slate-100 px-2 py-0.5 font-medium text-slate-800 hover:bg-slate-200"
                    title={activeDoc.original_filename}
                  >
                    {activeDoc.original_filename} ({activeDoc.page_count} pp.)
                  </button>
                ) : (
                  <button
                    type="button"
                    onClick={() => setActiveSection('documents')}
                    className="rounded-md bg-amber-50 px-2 py-0.5 font-medium text-amber-800 hover:bg-amber-100"
                  >
                    None selected — Upload PDF
                  </button>
                )}
              </div>
            </div>

            {health && (
              <div className="hidden items-center gap-2 text-[11px] text-slate-500 md:flex">
                <Sparkles className="h-3.5 w-3.5 text-indigo-500" />
                <span className="font-mono">
                  Gen: {health.config.groq_generation_model} • Judge:{' '}
                  {health.config.groq_judge_model}
                </span>
              </div>
            )}
          </div>
        </header>

        {/* Main Workspace */}
        <main className="mx-auto w-full max-w-7xl flex-1 px-4 py-6 sm:px-6 lg:px-8">
          {activeSection === 'dashboard' && (
            <DashboardPage
              documents={documents}
              onNavigateToCompare={() => setActiveSection('compare')}
              onNavigateToEvaluation={() => setActiveSection('evaluation')}
            />
          )}

          {activeSection === 'documents' && (
            <DocumentsPage
              documents={documents}
              indexesByDoc={indexesByDoc}
              selectedDocumentId={selectedDocumentId}
              onSelectDocument={setSelectedDocumentId}
              onRefreshDocuments={refreshDocuments}
              onRefreshIndexes={refreshIndexes}
              onNavigateToCompare={(docId) => {
                setSelectedDocumentId(docId);
                setActiveSection('compare');
              }}
              health={health}
              loading={docsLoading}
              loadError={docsError}
            />
          )}

          {activeSection === 'compare' && (
            <CompareRagPage
              documents={documents}
              indexesByDoc={indexesByDoc}
              selectedDocumentId={selectedDocumentId}
              onSelectDocument={setSelectedDocumentId}
              onNavigateToDocuments={() => setActiveSection('documents')}
              initialHistoryItem={historyToOpen}
              onClearInitialHistoryItem={() => setHistoryToOpen(null)}
              onQueryCompleted={() => void refreshDocuments()}
            />
          )}

          {activeSection === 'evaluation' && (
            <EvaluationPage
              documents={documents}
              selectedDocumentId={selectedDocumentId}
              onSelectDocument={setSelectedDocumentId}
            />
          )}

          {activeSection === 'history' && (
            <HistoryPage
              documents={documents}
              onOpenInCompare={(item) => {
                setHistoryToOpen(item);
                setActiveSection('compare');
              }}
            />
          )}
        </main>
      </div>
    </div>
  );
}

export default App;
