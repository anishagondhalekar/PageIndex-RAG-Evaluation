export type ArchitectureName = 'vector' | 'hierarchical' | 'pageindex';
export type QueryMode = 'single' | 'compare' | 'benchmark';
export type IndexStatus = 'queued' | 'processing' | 'completed' | 'failed';
export type DocumentStatus = 'uploaded' | 'indexed' | 'failed';

export interface HealthConfigSummary {
  app_name: string;
  app_env: string;
  log_level: string;
  groq_configured: boolean;
  pageindex_configured: boolean;
  langsmith_configured: boolean;
  groq_generation_model: string;
  groq_judge_model: string;
  embedding_model: string;
  max_context_tokens: number;
  generation_max_tokens: number;
  generation_temperature: number;
  request_timeout_seconds: number;
  max_upload_size_mb: number;
  max_upload_pages: number;
  pageindex_mode: string;
}

export interface HealthResponse {
  status: string;
  database: string;
  config: HealthConfigSummary;
}

export interface DocumentResponse {
  id: string;
  original_filename: string;
  sha256: string;
  file_size_bytes: number;
  page_count: number;
  status: DocumentStatus;
  error_message: string | null;
  created_at: string;
}

export interface PageContent {
  page_number: number;
  text: string;
  char_count: number;
}

export interface IndexRecord {
  id: string;
  document_id: string;
  architecture: ArchitectureName;
  status: IndexStatus;
  artifact_path: string | null;
  external_doc_id: string | null;
  metadata: Record<string, unknown>;
  build_time_ms: number | null;
  error_message: string | null;
  created_at: string;
  updated_at: string;
}

export interface QueryRecord {
  id: string;
  document_id: string;
  query_text: string;
  mode: QueryMode;
  created_at: string;
}

export interface AnswerRecord {
  id: string;
  query_id: string;
  architecture: ArchitectureName;
  status: 'success' | 'failed';
  answer_text: string | null;
  cited_pages: number[];
  retrieval_time_ms: number | null;
  generation_time_ms: number | null;
  total_time_ms: number | null;
  prompt_tokens: number | null;
  completion_tokens: number | null;
  total_tokens: number | null;
  context_tokens: number | null;
  model_name: string | null;
  error_message: string | null;
  metadata: Record<string, unknown>;
  created_at: string;
}

export interface ContextItemRecord {
  id: string;
  answer_id: string;
  rank: number;
  page_start: number;
  page_end: number;
  title: string | null;
  node_id: string | null;
  score: number | null;
  text: string;
  token_count: number;
}

export interface EvalScoreRecord {
  id: string;
  eval_run_id: string;
  question_id: string;
  category: string | null;
  repetition: number;
  question_text: string;
  reference_answer: string | null;
  expected_pages: number[];
  architecture: ArchitectureName;
  answer_id: string | null;
  status: 'success' | 'failed';
  correctness_score: number | null;
  relevance_score: number | null;
  faithfulness_score: number | null;
  context_relevance: number | null;
  citation_precision: number | null;
  citation_recall: number | null;
  page_f1: number | null;
  citation_accuracy: number | null;
  retrieval_latency_ms: number | null;
  latency_ms: number | null;
  prompt_tokens: number | null;
  completion_tokens: number | null;
  total_tokens: number | null;
  indexing_time_ms: number | null;
  storage_bytes: number | null;
  judge_reasoning: string | null;
  langsmith_experiment_name: string | null;
  langsmith_run_id: string | null;
  error_message: string | null;
  created_at: string;
}

export interface AnswerWithContexts {
  answer: AnswerRecord;
  contexts: ContextItemRecord[];
  eval_score: EvalScoreRecord | null;
}

export interface CompareResponse {
  query: QueryRecord;
  results: Partial<Record<ArchitectureName, AnswerWithContexts>>;
}

export interface HistoryItemResponse {
  query: QueryRecord;
  answers: AnswerWithContexts[];
}

export interface MetricStats {
  mean: number | null;
  std: number | null;
  count: number;
}

export interface CategoryArchitectureMetrics {
  category: string;
  architecture: ArchitectureName;
  sample_count: number;
  correctness: MetricStats;
  relevance: MetricStats;
  faithfulness: MetricStats;
  context_relevance: MetricStats;
  citation_precision: MetricStats;
  citation_recall: MetricStats;
  page_f1: MetricStats;
  citation_accuracy: MetricStats;
  retrieval_latency_ms: MetricStats;
  total_latency_ms: MetricStats;
  total_tokens: MetricStats;
}

export interface ArchitectureMetricsSummary {
  architecture: ArchitectureName;
  query_count: number;
  success_count: number;
  failure_count: number;
  avg_retrieval_time_ms: number | null;
  avg_generation_time_ms: number | null;
  avg_total_time_ms: number | null;
  avg_prompt_tokens: number | null;
  avg_completion_tokens: number | null;
  avg_total_tokens: number | null;
  avg_indexing_time_ms: number | null;
  avg_storage_bytes: number | null;
  eval_count: number;
  eval_success_count: number;
  eval_failure_count: number;
  avg_correctness: number | null;
  std_correctness: number | null;
  avg_relevance: number | null;
  std_relevance: number | null;
  avg_faithfulness: number | null;
  std_faithfulness: number | null;
  avg_context_relevance: number | null;
  std_context_relevance: number | null;
  avg_citation_precision: number | null;
  std_citation_precision: number | null;
  avg_citation_recall: number | null;
  std_citation_recall: number | null;
  avg_page_f1: number | null;
  std_page_f1: number | null;
  avg_citation_accuracy: number | null;
  std_citation_accuracy: number | null;
  avg_eval_retrieval_latency_ms: number | null;
  std_eval_retrieval_latency_ms: number | null;
  avg_eval_latency_ms: number | null;
  std_eval_latency_ms: number | null;
  avg_eval_prompt_tokens: number | null;
  avg_eval_completion_tokens: number | null;
  avg_eval_total_tokens: number | null;
}

export interface DashboardMetricsResponse {
  total_documents: number;
  total_queries: number;
  total_eval_runs: number;
  filtered_document_id: string | null;
  filtered_eval_run_id: string | null;
  architectures: ArchitectureMetricsSummary[];
  categories: CategoryArchitectureMetrics[];
  failure_examples: EvalScoreRecord[];
}

export interface EvalQuestionInput {
  question_id: string;
  category?: string;
  question: string;
  reference_answer: string;
  expected_pages: number[];
}

export interface EvalRunRequest {
  document_id: string;
  dataset_name: string;
  architectures?: ArchitectureName[];
  questions: EvalQuestionInput[];
  repetitions?: number;
  use_langsmith: boolean;
}

export interface BenchmarkCatalogResponse {
  dataset_name: string;
  description: string;
  categories: string[];
  question_count: number;
  questions: EvalQuestionInput[];
}

export interface EvalArchitectureSummary {
  completed_questions: number;
  failed_questions: number;
  avg_correctness: number | null;
  std_correctness?: number | null;
  avg_relevance?: number | null;
  std_relevance?: number | null;
  avg_faithfulness: number | null;
  std_faithfulness?: number | null;
  avg_context_relevance: number | null;
  std_context_relevance?: number | null;
  avg_citation_precision: number | null;
  std_citation_precision?: number | null;
  avg_citation_recall: number | null;
  std_citation_recall?: number | null;
  avg_page_f1?: number | null;
  std_page_f1?: number | null;
  avg_citation_accuracy?: number | null;
  std_citation_accuracy?: number | null;
  avg_retrieval_latency_ms?: number | null;
  avg_latency_ms: number | null;
  avg_total_tokens?: number | null;
}

export interface EvalRunRecord {
  id: string;
  document_id: string;
  dataset_name: string;
  architectures: ArchitectureName[];
  judge_model: string;
  generation_model: string;
  status: 'pending' | 'running' | 'completed' | 'failed';
  question_count: number;
  repetitions: number;
  experiment_group_id: string | null;
  langsmith_dataset_id: string | null;
  langsmith_experiment_prefix: string | null;
  summary: Partial<Record<ArchitectureName, EvalArchitectureSummary>>;
  error_message: string | null;
  started_at: string;
  completed_at: string | null;
}

export interface EvalRunDetailResponse {
  run: EvalRunRecord;
  scores: EvalScoreRecord[];
}
