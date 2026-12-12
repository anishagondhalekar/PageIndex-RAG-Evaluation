import { fireEvent, render, screen, waitFor } from '@testing-library/react';
import { beforeEach, describe, expect, it, vi } from 'vitest';
import { App } from '../App';
import { DashboardPage } from '../pages/DashboardPage';
import { DocumentsPage } from '../pages/DocumentsPage';
import { HistoryPage } from '../pages/HistoryPage';
import { api } from '../services/api';
import type {
  DashboardMetricsResponse,
  DocumentResponse,
  HistoryItemResponse,
  IndexRecord,
} from '../types/api';

vi.mock('../services/api', () => {
  return {
    ApiError: class ApiError extends Error {
      status: number;
      code: string;
      constructor(message: string, status = 500, code = 'api_error') {
        super(message);
        this.status = status;
        this.code = code;
      }
    },
    api: {
      getHealth: vi.fn(),
      listDocuments: vi.fn(),
      getDocumentIndexes: vi.fn(),
      triggerIndexing: vi.fn(),
      uploadDocument: vi.fn(),
      deleteDocument: vi.fn(),
      getDocumentPages: vi.fn(),
      querySingle: vi.fn(),
      compareArchitectures: vi.fn(),
      listHistory: vi.fn(),
      getDashboardMetrics: vi.fn(),
      listEvaluations: vi.fn(),
      getEvaluationDetail: vi.fn(),
      getAttentionBenchmark: vi.fn(),
      syncAttentionBenchmarkToLangSmith: vi.fn(),
      runEvaluation: vi.fn(),
    },
  };
});

const mockDoc: DocumentResponse = {
  id: 'doc-1',
  original_filename: 'attention.pdf',
  sha256: 'abcdef1234567890',
  file_size_bytes: 204800,
  page_count: 15,
  status: 'indexed',
  error_message: null,
  created_at: '2026-12-10T10:00:00Z',
};

const mockIndexes: IndexRecord[] = [
  {
    id: 'i1',
    document_id: 'doc-1',
    architecture: 'vector',
    status: 'completed',
    artifact_path: 'data/indexes/doc-1/vector',
    external_doc_id: null,
    metadata: { chunk_count: 42 },
    build_time_ms: 120,
    error_message: null,
    created_at: '2026-12-10T10:00:00Z',
    updated_at: '2026-12-10T10:01:00Z',
  },
  {
    id: 'i2',
    document_id: 'doc-1',
    architecture: 'hierarchical',
    status: 'processing',
    artifact_path: null,
    external_doc_id: null,
    metadata: {},
    build_time_ms: null,
    error_message: null,
    created_at: '2026-12-10T10:00:00Z',
    updated_at: '2026-12-10T10:01:00Z',
  },
  {
    id: 'i3',
    document_id: 'doc-1',
    architecture: 'pageindex',
    status: 'failed',
    artifact_path: null,
    external_doc_id: null,
    metadata: {},
    build_time_ms: null,
    error_message: 'PageIndex API timeout',
    created_at: '2026-12-10T10:00:00Z',
    updated_at: '2026-12-10T10:01:00Z',
  },
];

const emptyMetrics: DashboardMetricsResponse = {
  total_documents: 1,
  total_queries: 0,
  total_eval_runs: 0,
  filtered_document_id: null,
  filtered_eval_run_id: null,
  architectures: [
    {
      architecture: 'vector',
      query_count: 0,
      success_count: 0,
      failure_count: 0,
      avg_retrieval_time_ms: null,
      avg_generation_time_ms: null,
      avg_total_time_ms: null,
      avg_prompt_tokens: null,
      avg_completion_tokens: null,
      avg_total_tokens: null,
      avg_indexing_time_ms: null,
      avg_storage_bytes: null,
      eval_count: 0,
      eval_success_count: 0,
      eval_failure_count: 0,
      avg_correctness: null,
      std_correctness: null,
      avg_relevance: null,
      std_relevance: null,
      avg_faithfulness: null,
      std_faithfulness: null,
      avg_context_relevance: null,
      std_context_relevance: null,
      avg_citation_precision: null,
      std_citation_precision: null,
      avg_citation_recall: null,
      std_citation_recall: null,
      avg_page_f1: null,
      std_page_f1: null,
      avg_citation_accuracy: null,
      std_citation_accuracy: null,
      avg_eval_retrieval_latency_ms: null,
      std_eval_retrieval_latency_ms: null,
      avg_eval_latency_ms: null,
      std_eval_latency_ms: null,
      avg_eval_prompt_tokens: null,
      avg_eval_completion_tokens: null,
      avg_eval_total_tokens: null,
    },
  ],
  categories: [],
  failure_examples: [],
};

describe('Frontend Comparative RAG Dashboard & Workflows', () => {
  beforeEach(() => {
    vi.clearAllMocks();
    vi.mocked(api.getHealth).mockResolvedValue({
      status: 'ok',
      database: 'ok',
      config: {
        app_name: 'RAG',
        app_env: 'test',
        log_level: 'INFO',
        groq_configured: true,
        pageindex_configured: true,
        langsmith_configured: true,
        groq_generation_model: 'openai/gpt-oss-20b',
        groq_judge_model: 'openai/gpt-oss-120b',
        embedding_model: 'all-MiniLM-L6-v2',
        max_context_tokens: 3000,
        generation_max_tokens: 1024,
        generation_temperature: 0,
        request_timeout_seconds: 60,
        max_upload_size_mb: 50,
        max_upload_pages: 250,
        pageindex_mode: 'hosted',
      },
    });
    vi.mocked(api.listDocuments).mockResolvedValue([mockDoc]);
    vi.mocked(api.getDocumentIndexes).mockResolvedValue(mockIndexes);
  });

  it('displays PDF upload validation, per-architecture statuses, and retry option', async () => {
    vi.mocked(api.triggerIndexing).mockResolvedValue(mockIndexes);
    const onSelectDocument = vi.fn();
    const onRefreshDocuments = vi.fn().mockResolvedValue(undefined);
    const onRefreshIndexes = vi.fn().mockResolvedValue(mockIndexes);

    render(
      <DocumentsPage
        documents={[mockDoc]}
        indexesByDoc={{ 'doc-1': mockIndexes }}
        selectedDocumentId="doc-1"
        onSelectDocument={onSelectDocument}
        onRefreshDocuments={onRefreshDocuments}
        onRefreshIndexes={onRefreshIndexes}
        onNavigateToCompare={vi.fn()}
        health={null}
        loading={false}
        loadError={null}
      />,
    );

    expect(screen.getByText('attention.pdf')).toBeInTheDocument();
    expect(screen.getByText('Completed')).toBeInTheDocument();
    expect(screen.getByText('Processing')).toBeInTheDocument();
    expect(screen.getByText('Failed')).toBeInTheDocument();
    expect(screen.getByText('PageIndex API timeout')).toBeInTheDocument();

    fireEvent.click(screen.getByRole('button', { name: /Retry/i }));
    await waitFor(() => {
      expect(api.triggerIndexing).toHaveBeenCalledWith('doc-1', {
        architectures: ['pageindex'],
        background: true,
      });
    });
  });

  it('runs single RAG QA and three-way side-by-side comparison', async () => {
    vi.mocked(api.querySingle).mockResolvedValue({
      query: {
        id: 'q-single',
        document_id: 'doc-1',
        query_text: 'What is N?',
        mode: 'single',
        created_at: '2026-12-10T10:02:00Z',
      },
      answers: [
        {
          answer: {
            id: 'a-1',
            query_id: 'q-single',
            architecture: 'vector',
            status: 'success',
            answer_text: 'N equals 6 layers [p. 3].',
            cited_pages: [3],
            retrieval_time_ms: 15,
            generation_time_ms: 180,
            total_time_ms: 195,
            prompt_tokens: 100,
            completion_tokens: 25,
            total_tokens: 125,
            context_tokens: 80,
            model_name: 'openai/gpt-oss-20b',
            error_message: null,
            metadata: { retrieved_pages: [3] },
            created_at: '2026-12-10T10:02:00Z',
          },
          contexts: [
            {
              id: 'c-1',
              answer_id: 'a-1',
              rank: 1,
              page_start: 3,
              page_end: 3,
              title: 'Chunk p3_c0',
              node_id: 'p3_c0',
              score: 0.91,
              text: 'The encoder is composed of a stack of N = 6 identical layers.',
              token_count: 14,
            },
          ],
          eval_score: null,
        },
      ],
    });

    vi.mocked(api.compareArchitectures).mockResolvedValue({
      query: {
        id: 'q-cmp',
        document_id: 'doc-1',
        query_text: 'How is attention scaled?',
        mode: 'compare',
        created_at: '2026-12-10T10:03:00Z',
      },
      results: {
        vector: {
          answer: {
            id: 'av',
            query_id: 'q-cmp',
            architecture: 'vector',
            status: 'success',
            answer_text: 'Vector answer [p. 4].',
            cited_pages: [4],
            retrieval_time_ms: 10,
            generation_time_ms: 100,
            total_time_ms: 110,
            prompt_tokens: 90,
            completion_tokens: 20,
            total_tokens: 110,
            context_tokens: 70,
            model_name: 'openai/gpt-oss-20b',
            error_message: null,
            metadata: { retrieved_pages: [4] },
            created_at: '2026-12-10T10:03:00Z',
          },
          contexts: [],
          eval_score: null,
        },
        hierarchical: {
          answer: {
            id: 'ah',
            query_id: 'q-cmp',
            architecture: 'hierarchical',
            status: 'success',
            answer_text: 'Hierarchical answer [p. 4].',
            cited_pages: [4],
            retrieval_time_ms: 20,
            generation_time_ms: 110,
            total_time_ms: 130,
            prompt_tokens: 95,
            completion_tokens: 22,
            total_tokens: 117,
            context_tokens: 75,
            model_name: 'openai/gpt-oss-20b',
            error_message: null,
            metadata: { retrieved_pages: [4] },
            created_at: '2026-12-10T10:03:00Z',
          },
          contexts: [],
          eval_score: null,
        },
        pageindex: {
          answer: {
            id: 'ap',
            query_id: 'q-cmp',
            architecture: 'pageindex',
            status: 'success',
            answer_text: 'PageIndex answer [p. 4].',
            cited_pages: [4],
            retrieval_time_ms: 200,
            generation_time_ms: 115,
            total_time_ms: 315,
            prompt_tokens: 140,
            completion_tokens: 24,
            total_tokens: 164,
            context_tokens: 100,
            model_name: 'openai/gpt-oss-20b',
            error_message: null,
            metadata: { retrieved_pages: [4] },
            created_at: '2026-12-10T10:03:00Z',
          },
          contexts: [],
          eval_score: null,
        },
      },
    });

    render(<App />);
    await waitFor(() => expect(screen.getByLabelText(/Target Document/i)).toBeInTheDocument());

    // 1. Single mode
    fireEvent.click(screen.getByRole('button', { name: /Vector RAG/i }));
    fireEvent.change(screen.getByLabelText(/Research Question/i), {
      target: { value: 'What is N?' },
    });
    fireEvent.click(screen.getByRole('button', { name: /Run Vector/i }));
    await waitFor(() => expect(screen.getByText(/N equals 6 layers/i)).toBeInTheDocument());

    // 2. Three-way Compare All
    fireEvent.click(screen.getByRole('button', { name: /Compare All \(3-Way\)/i }));
    fireEvent.change(screen.getByLabelText(/Research Question/i), {
      target: { value: 'How is attention scaled?' },
    });
    fireEvent.click(screen.getByRole('button', { name: /^Compare All$/i }));
    await waitFor(() => {
      expect(screen.getByText(/Vector answer/i)).toBeInTheDocument();
      expect(screen.getByText(/Hierarchical answer/i)).toBeInTheDocument();
      expect(screen.getByText(/PageIndex answer/i)).toBeInTheDocument();
    });
  });

  it('reopens a persisted query from History into Compare RAG', async () => {
    const historyItem: HistoryItemResponse = {
      query: {
        id: 'hist-1',
        document_id: 'doc-1',
        query_text: 'Persisted question?',
        mode: 'compare',
        created_at: '2026-12-10T10:05:00Z',
      },
      answers: [
        {
          answer: {
            id: 'ha-1',
            query_id: 'hist-1',
            architecture: 'vector',
            status: 'success',
            answer_text: 'Reopened answer [p. 2].',
            cited_pages: [2],
            retrieval_time_ms: 12,
            generation_time_ms: 95,
            total_time_ms: 107,
            prompt_tokens: 80,
            completion_tokens: 15,
            total_tokens: 95,
            context_tokens: 60,
            model_name: 'openai/gpt-oss-20b',
            error_message: null,
            metadata: { retrieved_pages: [2] },
            created_at: '2026-12-10T10:05:00Z',
          },
          contexts: [],
          eval_score: null,
        },
      ],
    };
    vi.mocked(api.listHistory).mockResolvedValue([historyItem]);
    const onOpen = vi.fn();

    render(<HistoryPage documents={[mockDoc]} onOpenInCompare={onOpen} />);
    await waitFor(() => expect(screen.getByText('Persisted question?')).toBeInTheDocument());

    fireEvent.click(screen.getByRole('button', { name: /Reopen/i }));
    expect(onOpen).toHaveBeenCalledWith(historyItem);
  });

  it('renders Dashboard empty state when no experiments exist and applies filters when populated', async () => {
    vi.mocked(api.listEvaluations).mockResolvedValue([]);
    vi.mocked(api.getDashboardMetrics).mockResolvedValueOnce(emptyMetrics);

    render(
      <DashboardPage
        documents={[mockDoc]}
        onNavigateToCompare={vi.fn()}
        onNavigateToEvaluation={vi.fn()}
      />,
    );

    await waitFor(() =>
      expect(screen.getByText(/No benchmark experiments executed yet/i)).toBeInTheDocument(),
    );

    const populatedMetrics: DashboardMetricsResponse = {
      ...emptyMetrics,
      total_queries: 3,
      total_eval_runs: 1,
      architectures: [
        {
          ...emptyMetrics.architectures[0],
          query_count: 1,
          success_count: 1,
          eval_count: 3,
          eval_success_count: 3,
          avg_correctness: 0.88,
          std_correctness: 0.04,
          avg_relevance: 0.91,
          std_relevance: 0.03,
          avg_faithfulness: 0.95,
          std_faithfulness: 0.02,
          avg_context_relevance: 0.85,
          std_context_relevance: 0.05,
          avg_citation_precision: 0.8,
          std_citation_precision: 0.05,
          avg_citation_recall: 0.9,
          std_citation_recall: 0.04,
          avg_page_f1: 0.847,
          std_page_f1: 0.04,
          avg_citation_accuracy: 0.85,
          std_citation_accuracy: 0.03,
          avg_eval_retrieval_latency_ms: 14,
          avg_eval_latency_ms: 210,
          avg_eval_prompt_tokens: 500,
          avg_eval_completion_tokens: 90,
          avg_eval_total_tokens: 590,
          avg_indexing_time_ms: 150,
          avg_storage_bytes: 32768,
        },
      ],
      categories: [
        {
          category: 'Simple factual',
          architecture: 'vector',
          sample_count: 3,
          correctness: { mean: 0.88, std: 0.04, count: 3 },
          relevance: { mean: 0.91, std: 0.03, count: 3 },
          faithfulness: { mean: 0.95, std: 0.02, count: 3 },
          context_relevance: { mean: 0.85, std: 0.05, count: 3 },
          citation_precision: { mean: 0.8, std: 0.05, count: 3 },
          citation_recall: { mean: 0.9, std: 0.04, count: 3 },
          page_f1: { mean: 0.847, std: 0.04, count: 3 },
          citation_accuracy: { mean: 0.85, std: 0.03, count: 3 },
          retrieval_latency_ms: { mean: 14, std: 2, count: 3 },
          total_latency_ms: { mean: 210, std: 15, count: 3 },
          total_tokens: { mean: 590, std: 20, count: 3 },
        },
      ],
    };

    vi.mocked(api.getDashboardMetrics).mockResolvedValueOnce(populatedMetrics);
    fireEvent.change(screen.getByLabelText(/Filter by document/i), {
      target: { value: 'doc-1' },
    });

    await waitFor(() => {
      expect(api.getDashboardMetrics).toHaveBeenCalledWith({
        document_id: 'doc-1',
        eval_run_id: undefined,
      });
      expect(screen.getByText(/Answer & Retrieval Quality Metrics/i)).toBeInTheDocument();
      expect(screen.getByText(/Per-Category Performance/i)).toBeInTheDocument();
      expect(screen.getByText('Simple factual')).toBeInTheDocument();
    });
  });
});
