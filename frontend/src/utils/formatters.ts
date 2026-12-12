import type { ArchitectureName, IndexStatus } from '../types/api';

export interface ArchitectureMeta {
  id: ArchitectureName;
  label: string;
  shortLabel: string;
  description: string;
  accentBg: string;
  accentText: string;
  accentBorder: string;
  dotColor: string;
  chartColor: string;
}

export const ARCHITECTURES: Record<ArchitectureName, ArchitectureMeta> = {
  vector: {
    id: 'vector',
    label: 'Vector RAG',
    shortLabel: 'Vector',
    description: 'Flat chunking + local sentence-transformers + FAISS IndexFlatIP',
    accentBg: 'bg-indigo-50',
    accentText: 'text-indigo-700',
    accentBorder: 'border-indigo-200',
    dotColor: 'bg-indigo-600',
    chartColor: '#4f46e5',
  },
  hierarchical: {
    id: 'hierarchical',
    label: 'Hierarchical RAG',
    shortLabel: 'Hierarchical',
    description: '2-stage section summary routing + paragraph leaf FAISS search',
    accentBg: 'bg-emerald-50',
    accentText: 'text-emerald-700',
    accentBorder: 'border-emerald-200',
    dotColor: 'bg-emerald-600',
    chartColor: '#059669',
  },
  pageindex: {
    id: 'pageindex',
    label: 'Page-Indexed RAG',
    shortLabel: 'PageIndex',
    description: 'Hosted PageIndex document tree + Groq JSON reasoning search',
    accentBg: 'bg-amber-50',
    accentText: 'text-amber-800',
    accentBorder: 'border-amber-200',
    dotColor: 'bg-amber-600',
    chartColor: '#d97706',
  },
};

export const ARCHITECTURE_ORDER: ArchitectureName[] = ['vector', 'hierarchical', 'pageindex'];

export function formatMs(ms: number | null | undefined): string {
  if (ms === null || ms === undefined || Number.isNaN(ms)) return '—';
  if (ms >= 1000) return `${(ms / 1000).toFixed(2)} s`;
  return `${Math.round(ms)} ms`;
}

export function formatNumber(val: number | null | undefined): string {
  if (val === null || val === undefined || Number.isNaN(val)) return '—';
  return Math.round(val).toLocaleString();
}

export function formatScore(val: number | null | undefined): string {
  if (val === null || val === undefined || Number.isNaN(val)) return '—';
  return `${(val * 100).toFixed(1)}%`;
}

export function formatBytes(bytes: number): string {
  if (!Number.isFinite(bytes) || bytes <= 0) return '0 B';
  const units = ['B', 'KB', 'MB', 'GB'];
  const idx = Math.min(units.length - 1, Math.floor(Math.log(bytes) / Math.log(1024)));
  const scaled = bytes / 1024 ** idx;
  return `${scaled >= 10 || idx === 0 ? scaled.toFixed(0) : scaled.toFixed(1)} ${units[idx]}`;
}

export function formatDateTime(iso: string | null | undefined): string {
  if (!iso) return '—';
  const date = new Date(iso);
  if (Number.isNaN(date.getTime())) return iso;
  return date.toLocaleString(undefined, {
    month: 'short',
    day: 'numeric',
    year: 'numeric',
    hour: '2-digit',
    minute: '2-digit',
  });
}

export function getIndexStatusStyle(status: IndexStatus | undefined): {
  label: string;
  classes: string;
} {
  switch (status) {
    case 'completed':
      return {
        label: 'Completed',
        classes: 'bg-emerald-50 text-emerald-700 border-emerald-200',
      };
    case 'processing':
      return {
        label: 'Processing',
        classes: 'bg-sky-50 text-sky-700 border-sky-200',
      };
    case 'failed':
      return {
        label: 'Failed',
        classes: 'bg-rose-50 text-rose-700 border-rose-200',
      };
    case 'queued':
    default:
      return {
        label: 'Queued',
        classes: 'bg-slate-100 text-slate-600 border-slate-200',
      };
  }
}

export function isInsufficientEvidenceAnswer(text: string | null | undefined): boolean {
  if (!text) return false;
  const lowered = text.toLowerCase();
  return (
    lowered.includes('does not contain enough information') ||
    lowered.includes('insufficient evidence') ||
    lowered.includes('not contain sufficient evidence') ||
    lowered.includes('cannot answer reliably')
  );
}
