import {
  BarChart3,
  FileText,
  FlaskConical,
  GitCompareArrows,
  History,
  Layers,
  Menu,
  X,
} from 'lucide-react';

export type NavSection = 'dashboard' | 'documents' | 'compare' | 'evaluation' | 'history';

export interface NavItem {
  id: NavSection;
  label: string;
  description: string;
  icon: typeof BarChart3;
}

export const NAV_ITEMS: NavItem[] = [
  {
    id: 'dashboard',
    label: 'Dashboard',
    description: 'Overview & metrics',
    icon: BarChart3,
  },
  {
    id: 'documents',
    label: 'Documents',
    description: 'PDF upload & indexing',
    icon: FileText,
  },
  {
    id: 'compare',
    label: 'Compare RAG',
    description: 'Single & side-by-side QA',
    icon: GitCompareArrows,
  },
  {
    id: 'evaluation',
    label: 'Evaluation',
    description: 'Benchmarks & LLM judge',
    icon: FlaskConical,
  },
  {
    id: 'history',
    label: 'History',
    description: 'Persisted query logs',
    icon: History,
  },
];

interface SidebarProps {
  activeSection: NavSection;
  onSelectSection: (section: NavSection) => void;
  mobileOpen: boolean;
  onCloseMobile: () => void;
  backendHealthy: boolean | null;
  generationModel?: string;
}

export function Sidebar({
  activeSection,
  onSelectSection,
  mobileOpen,
  onCloseMobile,
  backendHealthy,
  generationModel,
}: SidebarProps) {
  const navContent = (
    <div className="flex h-full flex-col justify-between bg-slate-950 text-slate-100">
      <div>
        <div className="flex items-center justify-between border-b border-slate-800/80 px-5 py-4">
          <div className="flex items-center gap-2.5">
            <div className="flex h-8 w-8 items-center justify-center rounded-lg bg-indigo-500/20 text-indigo-400 ring-1 ring-indigo-500/40">
              <Layers className="h-4 w-4" />
            </div>
            <div>
              <div className="text-sm font-semibold tracking-tight text-white">RAGLab</div>
              <div className="text-[11px] text-slate-400">Comparative Workbench</div>
            </div>
          </div>
          <button
            type="button"
            onClick={onCloseMobile}
            className="rounded-lg p-1 text-slate-400 hover:bg-slate-800 hover:text-white lg:hidden"
            aria-label="Close navigation"
          >
            <X className="h-5 w-5" />
          </button>
        </div>

        <nav className="space-y-1 p-3" aria-label="Primary navigation">
          {NAV_ITEMS.map((item) => {
            const Icon = item.icon;
            const active = activeSection === item.id;
            return (
              <button
                key={item.id}
                type="button"
                onClick={() => {
                  onSelectSection(item.id);
                  onCloseMobile();
                }}
                className={`flex w-full items-center gap-3 rounded-lg px-3 py-2.5 text-left transition ${
                  active
                    ? 'bg-indigo-600/20 text-white ring-1 ring-indigo-500/40'
                    : 'text-slate-400 hover:bg-slate-900 hover:text-slate-100'
                }`}
              >
                <Icon
                  className={`h-4 w-4 shrink-0 ${
                    active ? 'text-indigo-400' : 'text-slate-500'
                  }`}
                />
                <div className="min-w-0">
                  <div className="text-xs font-semibold">{item.label}</div>
                  <div className="truncate text-[11px] text-slate-400">{item.description}</div>
                </div>
              </button>
            );
          })}
        </nav>
      </div>

      <div className="border-t border-slate-800/80 p-4 text-xs">
        <div className="rounded-lg bg-slate-900/90 p-3 ring-1 ring-slate-800">
          <div className="flex items-center justify-between">
            <span className="text-[11px] font-medium text-slate-400">Backend API</span>
            <span className="inline-flex items-center gap-1.5 text-[11px] font-medium">
              <span
                className={`h-2 w-2 rounded-full ${
                  backendHealthy === true
                    ? 'bg-emerald-400'
                    : backendHealthy === false
                      ? 'bg-rose-400'
                      : 'bg-amber-400'
                }`}
              />
              {backendHealthy === true
                ? 'Connected'
                : backendHealthy === false
                  ? 'Offline'
                  : 'Checking'}
            </span>
          </div>
          {generationModel && (
            <div className="mt-2 truncate font-mono text-[10px] text-slate-400">
              LLM: {generationModel}
            </div>
          )}
        </div>
      </div>
    </div>
  );

  return (
    <>
      {/* Desktop sidebar */}
      <aside className="hidden w-64 shrink-0 border-r border-slate-200 lg:block">
        <div className="sticky top-0 h-screen">{navContent}</div>
      </aside>

      {/* Mobile drawer */}
      {mobileOpen && (
        <div className="fixed inset-0 z-50 flex lg:hidden">
          <div
            className="fixed inset-0 bg-slate-950/60 backdrop-blur-xs"
            onClick={onCloseMobile}
          />
          <div className="relative z-10 w-64 shrink-0">{navContent}</div>
        </div>
      )}
    </>
  );
}

export function MobileMenuButton({ onClick }: { onClick: () => void }) {
  return (
    <button
      type="button"
      onClick={onClick}
      className="inline-flex items-center justify-center rounded-lg border border-slate-200 bg-white p-2 text-slate-600 hover:bg-slate-50 lg:hidden"
      aria-label="Open navigation"
    >
      <Menu className="h-4 w-4" />
    </button>
  );
}
