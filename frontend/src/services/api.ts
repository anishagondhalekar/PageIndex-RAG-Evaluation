import type {
  ArchitectureName,
  BenchmarkCatalogResponse,
  CompareResponse,
  DashboardMetricsResponse,
  DocumentResponse,
  EvalRunDetailResponse,
  EvalRunRecord,
  EvalRunRequest,
  HealthResponse,
  HistoryItemResponse,
  IndexRecord,
  PageContent,
} from '../types/api';

const API_BASE = (import.meta.env.VITE_API_BASE_URL as string | undefined)?.replace(/\/$/, '') ?? '';

export class ApiError extends Error {
  status: number;
  code: string;

  constructor(message: string, status = 500, code = 'api_error') {
    super(message);
    this.name = 'ApiError';
    this.status = status;
    this.code = code;
  }
}

async function parseErrorBody(res: Response): Promise<{ code: string; message: string }> {
  try {
    const data = await res.json();
    if (data?.error?.message) {
      return {
        code: String(data.error.code || 'api_error'),
        message: String(data.error.message),
      };
    }
    if (typeof data?.detail === 'string') {
      return { code: 'validation_error', message: data.detail };
    }
    if (Array.isArray(data?.detail) && data.detail[0]?.msg) {
      return { code: 'validation_error', message: String(data.detail[0].msg) };
    }
  } catch {
    // ignore JSON parse failure
  }
  return {
    code: 'http_error',
    message: `Request failed with status ${res.status} (${res.statusText || 'Unknown error'})`,
  };
}

async function requestJson<T>(path: string, init?: RequestInit): Promise<T> {
  const res = await fetch(`${API_BASE}${path}`, {
    ...init,
    headers: {
      ...(init?.body instanceof FormData ? {} : { 'Content-Type': 'application/json' }),
      ...(init?.headers ?? {}),
    },
  });

  if (!res.ok) {
    const err = await parseErrorBody(res);
    throw new ApiError(err.message, res.status, err.code);
  }

  if (res.status === 204) {
    return undefined as T;
  }
  return (await res.json()) as T;
}

export const api = {
  getHealth: (): Promise<HealthResponse> => requestJson<HealthResponse>('/api/health'),

  listDocuments: (): Promise<DocumentResponse[]> =>
    requestJson<DocumentResponse[]>('/api/documents'),

  getDocument: (documentId: string): Promise<DocumentResponse> =>
    requestJson<DocumentResponse>(`/api/documents/${encodeURIComponent(documentId)}`),

  getDocumentPages: (documentId: string): Promise<PageContent[]> =>
    requestJson<PageContent[]>(`/api/documents/${encodeURIComponent(documentId)}/pages`),

  getDocumentIndexes: (documentId: string): Promise<IndexRecord[]> =>
    requestJson<IndexRecord[]>(`/api/documents/${encodeURIComponent(documentId)}/indexes`),

  triggerIndexing: (
    documentId: string,
    options?: { architectures?: ArchitectureName[]; background?: boolean },
  ): Promise<IndexRecord[]> =>
    requestJson<IndexRecord[]>(`/api/documents/${encodeURIComponent(documentId)}/index`, {
      method: 'POST',
      body: JSON.stringify({
        architectures: options?.architectures,
        background: options?.background ?? true,
      }),
    }),

  uploadDocument: (
    file: File,
    onProgress?: (percent: number) => void,
  ): Promise<DocumentResponse> =>
    new Promise((resolve, reject) => {
      const xhr = new XMLHttpRequest();
      xhr.open('POST', `${API_BASE}/api/documents/upload`);

      xhr.upload.onprogress = (event) => {
        if (event.lengthComputable && onProgress) {
          onProgress(Math.round((event.loaded / event.total) * 100));
        }
      };

      xhr.onload = () => {
        if (xhr.status >= 200 && xhr.status < 300) {
          try {
            resolve(JSON.parse(xhr.responseText) as DocumentResponse);
          } catch {
            reject(new ApiError('Invalid JSON response from upload endpoint', xhr.status));
          }
          return;
        }
        try {
          const parsed = JSON.parse(xhr.responseText);
          const msg = parsed?.error?.message || parsed?.detail || `Upload failed (${xhr.status})`;
          const code = parsed?.error?.code || 'upload_error';
          reject(new ApiError(String(msg), xhr.status, String(code)));
        } catch {
          reject(new ApiError(`Upload failed with status ${xhr.status}`, xhr.status));
        }
      };

      xhr.onerror = () => {
        reject(new ApiError('Network error while uploading PDF to backend.', 0, 'network_error'));
      };

      const formData = new FormData();
      formData.append('file', file);
      xhr.send(formData);
    }),

  deleteDocument: (documentId: string): Promise<void> =>
    requestJson<void>(`/api/documents/${encodeURIComponent(documentId)}`, {
      method: 'DELETE',
    }),

  querySingle: (payload: {
    document_id: string;
    query: string;
    architecture: ArchitectureName;
  }): Promise<HistoryItemResponse> =>
    requestJson<HistoryItemResponse>('/api/query', {
      method: 'POST',
      body: JSON.stringify(payload),
    }),

  compareArchitectures: (payload: {
    document_id: string;
    query: string;
    architectures?: ArchitectureName[];
  }): Promise<CompareResponse> =>
    requestJson<CompareResponse>('/api/compare', {
      method: 'POST',
      body: JSON.stringify(payload),
    }),

  listHistory: (params?: {
    document_id?: string;
    limit?: number;
    offset?: number;
  }): Promise<HistoryItemResponse[]> => {
    const search = new URLSearchParams();
    if (params?.document_id) search.set('document_id', params.document_id);
    if (params?.limit !== undefined) search.set('limit', String(params.limit));
    if (params?.offset !== undefined) search.set('offset', String(params.offset));
    const qs = search.toString();
    return requestJson<HistoryItemResponse[]>(`/api/history${qs ? `?${qs}` : ''}`);
  },

  getHistoryItem: (queryId: string): Promise<HistoryItemResponse> =>
    requestJson<HistoryItemResponse>(`/api/history/${encodeURIComponent(queryId)}`),

  getDashboardMetrics: (params?: {
    document_id?: string;
    eval_run_id?: string;
  }): Promise<DashboardMetricsResponse> => {
    const search = new URLSearchParams();
    if (params?.document_id) search.set('document_id', params.document_id);
    if (params?.eval_run_id) search.set('eval_run_id', params.eval_run_id);
    const qs = search.toString();
    return requestJson<DashboardMetricsResponse>(`/api/dashboard/metrics${qs ? `?${qs}` : ''}`);
  },

  getAttentionBenchmark: (): Promise<BenchmarkCatalogResponse> =>
    requestJson<BenchmarkCatalogResponse>('/api/evaluations/benchmarks/attention-v1'),

  syncAttentionBenchmarkToLangSmith: (): Promise<{
    dataset_name: string;
    dataset_id: string;
    question_count: number;
    categories: string[];
  }> =>
    requestJson('/api/evaluations/benchmarks/attention-v1/sync-langsmith', {
      method: 'POST',
    }),

  runEvaluation: (payload: EvalRunRequest): Promise<EvalRunDetailResponse> =>
    requestJson<EvalRunDetailResponse>('/api/evaluations/run', {
      method: 'POST',
      body: JSON.stringify(payload),
    }),

  listEvaluations: (params?: { document_id?: string; limit?: number }): Promise<EvalRunRecord[]> => {
    const search = new URLSearchParams();
    if (params?.document_id) search.set('document_id', params.document_id);
    if (params?.limit !== undefined) search.set('limit', String(params.limit));
    const qs = search.toString();
    return requestJson<EvalRunRecord[]>(`/api/evaluations${qs ? `?${qs}` : ''}`);
  },

  getEvaluationDetail: (evalRunId: string): Promise<EvalRunDetailResponse> =>
    requestJson<EvalRunDetailResponse>(`/api/evaluations/${encodeURIComponent(evalRunId)}`),
};
