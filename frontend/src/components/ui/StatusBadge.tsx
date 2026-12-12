import { AlertCircle, CheckCircle2, Clock, Loader2 } from 'lucide-react';
import type { ArchitectureName, IndexStatus } from '../../types/api';
import { ARCHITECTURES, getIndexStatusStyle } from '../../utils/formatters';

export function ArchitectureBadge({ architecture }: { architecture: ArchitectureName }) {
  const meta = ARCHITECTURES[architecture];
  return (
    <span
      className={`inline-flex items-center gap-1.5 rounded-full border px-2.5 py-0.5 text-xs font-medium ${meta.accentBg} ${meta.accentText} ${meta.accentBorder}`}
    >
      <span className={`h-1.5 w-1.5 rounded-full ${meta.dotColor}`} />
      {meta.label}
    </span>
  );
}

export function IndexStatusBadge({
  status,
  architecture,
  compact = false,
}: {
  status: IndexStatus | undefined;
  architecture?: ArchitectureName;
  compact?: boolean;
}) {
  const { label, classes } = getIndexStatusStyle(status);

  const Icon =
    status === 'completed'
      ? CheckCircle2
      : status === 'processing'
        ? Loader2
        : status === 'failed'
          ? AlertCircle
          : Clock;

  return (
    <span
      className={`inline-flex items-center gap-1.5 rounded-md border px-2 py-0.5 text-xs font-medium ${classes}`}
    >
      <Icon className={`h-3.5 w-3.5 ${status === 'processing' ? 'animate-spin' : ''}`} />
      {architecture && (
        <span className="font-semibold text-slate-700">
          {ARCHITECTURES[architecture].shortLabel}:
        </span>
      )}
      {!compact && <span>{label}</span>}
    </span>
  );
}
