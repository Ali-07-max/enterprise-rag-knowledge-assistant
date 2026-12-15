import { useState } from 'react'
import {
  Activity,
  ArrowRight,
  BookOpen,
  Bot,
  CheckCircle2,
  ChevronRight,
  CircleHelp,
  CloudUpload,
  Database,
  FileText,
  LayoutDashboard,
  Menu,
  MessageSquareText,
  Settings2,
  ShieldCheck,
  Sparkles,
  X,
} from 'lucide-react'

import ChatPage from './components/ChatPage'
import DocumentsPage from './components/DocumentsPage'

import type { DocumentRecord } from './types/api'
import { useWorkspaceData, type ApiStatus } from './hooks/useWorkspaceData'

type PageId = 'overview' | 'chat' | 'documents'

const navigation: {
  id: PageId
  label: string
  icon: typeof LayoutDashboard
}[] = [
  { id: 'overview', label: 'Overview', icon: LayoutDashboard },
  { id: 'chat', label: 'Knowledge Chat', icon: MessageSquareText },
  { id: 'documents', label: 'Documents', icon: FileText },
]

function App() {
  const [activePage, setActivePage] = useState<PageId>('overview')
  const [mobileNavOpen, setMobileNavOpen] = useState(false)

  const {
    documents,
    documentsLoading,
    documentsError,
    healthStatus,
    refreshDocuments,
  } = useWorkspaceData()

  const activeItem =
    navigation.find((item) => item.id === activePage) ?? navigation[0]
  const isChatPage = activePage === 'chat'
  function navigateTo(page: PageId) {
    setActivePage(page)
    setMobileNavOpen(false)
  }

  return (
    <div
    className={`bg-[#f7f8fc] text-slate-900 ${
      isChatPage ? 'h-dvh overflow-hidden' : 'min-h-screen'
      }`}
      >
        {mobileNavOpen && (
          <button
            type="button"
            aria-label="Close navigation overlay"
            className="fixed inset-0 z-30 bg-slate-950/40 lg:hidden"
            onClick={() => setMobileNavOpen(false)}
          />
        )}


      <aside
        className={`fixed inset-y-0 left-0 z-40 flex w-[264px] flex-col border-r border-slate-200 bg-white transition-transform duration-200 lg:translate-x-0 ${
          mobileNavOpen ? 'translate-x-0' : '-translate-x-full'
        }`}
      >
        <div className="flex h-[88px] items-center justify-between border-b border-slate-100 px-6">
          <div className="flex items-center gap-3">
            <div className="flex h-11 w-11 items-center justify-center rounded-2xl bg-slate-950 text-white shadow-sm">
              <Bot size={23} strokeWidth={1.8} />
            </div>
            <div>
              <p className="text-[15px] font-bold tracking-tight text-slate-900">
                RAG Workspace
              </p>
              <p className="mt-0.5 text-[11px] font-medium tracking-wide text-slate-400">
                ENTERPRISE KNOWLEDGE
              </p>
            </div>
          </div>

          <button
            type="button"
            aria-label="Close navigation"
            className="rounded-lg p-2 text-slate-400 hover:bg-slate-100 lg:hidden"
            onClick={() => setMobileNavOpen(false)}
          >
            <X size={19} />
          </button>
        </div>

        <div className="flex-1 px-4 py-7">
          <p className="mb-3 px-3 text-[10px] font-bold uppercase tracking-[0.16em] text-slate-400">
            Workspace
          </p>

          <nav className="space-y-1">
            {navigation.map((item) => {
              const Icon = item.icon
              const isActive = activePage === item.id

              return (
                <button
                  key={item.id}
                  type="button"
                  onClick={() => navigateTo(item.id)}
                  aria-current={isActive ? 'page' : undefined}
                  className={`flex w-full items-center gap-3 rounded-xl px-3 py-3 text-left text-[13px] font-semibold transition-colors ${
                    isActive
                      ? 'bg-slate-900 text-white shadow-sm'
                      : 'text-slate-500 hover:bg-slate-100 hover:text-slate-900'
                  }`}
                >
                  <Icon size={18} strokeWidth={1.9} />
                  <span>{item.label}</span>
                  {isActive && (
                    <ChevronRight size={15} className="ml-auto opacity-70" />
                  )}
                </button>
              )
            })}
          </nav>

          <div className="mt-9">
            <p className="mb-3 px-3 text-[10px] font-bold uppercase tracking-[0.16em] text-slate-400">
              Configuration
            </p>
            <div className="space-y-1">
              <div className="flex items-center gap-3 rounded-xl px-3 py-3 text-[13px] font-medium text-slate-400">
                <Settings2 size={18} />
                <span>Settings</span>
                <span className="ml-auto text-[10px]">Soon</span>
              </div>
              <div className="flex items-center gap-3 rounded-xl px-3 py-3 text-[13px] font-medium text-slate-400">
                <CircleHelp size={18} />
                <span>Help & documentation</span>
              </div>
            </div>
          </div>
        </div>

        <div className="border-t border-slate-100 p-4">
          <div className="rounded-2xl bg-slate-50 p-4">
            <div className="flex items-center gap-2">
              <span className="h-2 w-2 rounded-full bg-indigo-500" />
              <span className="text-xs font-semibold text-slate-700">
                {import.meta.env.DEV ? 'Local development' : 'Cloud deployment'}
              </span>
            </div>
            <p className="mt-2 text-[11px] leading-5 text-slate-500">
              {import.meta.env.DEV
                ? 'Running in your local development environment.'
                : 'Running in your deployed cloud environment.'}
            </p>
          </div>
          <p className="px-2 pt-4 text-[10px] text-slate-400">
            Enterprise RAG Knowledge Assistant
          </p>
        </div>
      </aside>

      <main
  className={isChatPage ? 'flex h-full min-h-0 flex-col overflow-hidden lg:pl-[264px]': 'min-h-screen lg:pl-[264px]'}>
        <header className={`z-20 flex h-[72px] shrink-0 items-center justify-between border-b border-slate-200/80 bg-white/90 px-3 backdrop-blur-md sm:px-7 lg:px-10 ${isChatPage ? 'relative' : 'sticky top-0'}`}>
          <div className="flex min-w-0 items-center gap-3">
            <button
              type="button"
              aria-label="Open navigation"
              className="rounded-xl border border-slate-200 p-2 text-slate-600 hover:bg-slate-50 lg:hidden"
              onClick={() => setMobileNavOpen(true)}
            >
              <Menu size={19} />
            </button>

            <div className="min-w-0">
              <p className="truncate text-[11px] font-medium text-slate-400">
                WORKSPACE
                <span className="px-2 text-slate-300">/</span>
                <span className="text-slate-600">
                  {activeItem.label.toUpperCase()}
                </span>
              </p>
              <p className="mt-0.5 truncate text-sm font-semibold text-slate-800">
                Enterprise Knowledge Assistant
              </p>
            </div>
          </div>

          <div className="ml-3 flex shrink-0 items-center gap-2 rounded-full border border-slate-200 bg-white px-3 py-1.5">
            <span
              className={`h-1.5 w-1.5 rounded-full ${
                healthStatus === 'online'
                  ? 'bg-emerald-500'
                  : healthStatus === 'offline'
                    ? 'bg-rose-500'
                    : 'bg-amber-500'
              }`}
            />
            <span className="hidden text-[11px] font-semibold text-slate-500 sm:inline">
              {healthStatus === 'online'
                ? 'Backend connected'
                : healthStatus === 'offline'
                  ? 'Backend unavailable'
                  : 'Checking backend'}
            </span>
          </div>
        </header>

        <div
        className={
          isChatPage
            ? 'mx-auto flex w-full max-w-[1440px] min-h-0 flex-1 flex-col px-3 py-3 sm:px-6 sm:py-4 lg:px-8'
            : 'mx-auto max-w-[1440px] px-4 py-8 sm:px-7 lg:px-10 lg:py-10'
        }
      >
          {activePage === 'overview' && (
            <OverviewPage
              onNavigate={navigateTo}
              documents={documents}
              documentsLoading={documentsLoading}
              healthStatus={healthStatus}
            />
          )}
          <div
            className={
              activePage === 'chat' ? 'flex min-h-0 flex-1 flex-col' : 'hidden'
            }
          >
            <ChatPage />
          </div>
          {activePage === 'documents' && (
            <DocumentsPage
              documents={documents}
              documentsLoading={documentsLoading}
              documentsError={documentsError}
              onRefresh={refreshDocuments}
            />
          )}
        </div>
      </main>
    </div>
  )
}

function OverviewPage({
  onNavigate,
  documents,
  documentsLoading,
  healthStatus,
}: {
  onNavigate: (page: PageId) => void
  documents: DocumentRecord[]
  documentsLoading: boolean
  healthStatus: ApiStatus
}) {
  const totalChunks = documents.reduce(
    (total, document) => total + document.chunk_count,
    0,
  )

  const metrics = [
    {
      label: 'Documents in library',
      value:
        documentsLoading && documents.length === 0
          ? '...'
          : String(documents.length),
      note: 'Documents registered in your backend',
      icon: FileText,
    },
    {
      label: 'Knowledge chunks',
      value:
        documentsLoading && documents.length === 0
          ? '...'
          : String(totalChunks),
      note: 'Chunks recorded across your documents',
      icon: Database,
    },
    {
      label: 'Backend API',
      value:
        healthStatus === 'online'
          ? 'Online'
          : healthStatus === 'offline'
            ? 'Offline'
            : 'Checking',
      note: 'FastAPI service health',
      icon: Activity,
    },
  ]

  const capabilities = [
    {
      title: 'Document ingestion',
      description: 'Extract, process, and index knowledge from your files.',
      icon: BookOpen,
    },
    {
      title: 'Hybrid retrieval',
      description: 'Combine semantic vector search and keyword retrieval.',
      icon: Database,
    },
    {
      title: 'Cross-encoder reranking',
      description: 'Improve the relevance of retrieved passages.',
      icon: ShieldCheck,
    },
    {
      title: 'Grounded answers',
      description: 'Generate answers supported by retrieved sources.',
      icon: Sparkles,
    },
  ]

  return (
    <div className="space-y-8">
      <section className="flex flex-col justify-between gap-5 sm:flex-row sm:items-end">
        <div>
          <p className="mb-2 text-xs font-bold uppercase tracking-[0.16em] text-indigo-600">
            YOUR WORKSPACE
          </p>
          <h1 className="text-3xl font-bold tracking-tight text-slate-950 sm:text-[34px]">
            Knowledge at your fingertips.
          </h1>
          <p className="mt-2 max-w-2xl text-sm leading-6 text-slate-500">
            Your enterprise knowledge assistant is taking shape. Manage your
            documents and ask questions across your knowledge base.
          </p>
        </div>

        <button
          type="button"
          onClick={() => onNavigate('chat')}
          className="inline-flex h-11 shrink-0 items-center justify-center gap-2 rounded-xl bg-slate-900 px-5 text-sm font-semibold text-white shadow-sm transition hover:bg-slate-700"
        >
          Open knowledge chat
          <ArrowRight size={16} />
        </button>
      </section>

      <section className="grid gap-4 sm:grid-cols-2 xl:grid-cols-3">
        {metrics.map((metric) => {
          const Icon = metric.icon

          return (
            <div
              key={metric.label}
              className="rounded-2xl border border-slate-200/80 bg-white p-5 shadow-[0_2px_8px_rgba(15,23,42,0.025)]"
            >
              <div className="flex items-center justify-between">
                <p className="text-[13px] font-medium text-slate-500">
                  {metric.label}
                </p>
                <div className="rounded-xl bg-slate-100 p-2.5 text-slate-600">
                  <Icon size={18} />
                </div>
              </div>
              <p className="mt-5 text-3xl font-bold tracking-tight text-slate-900">
                {metric.value}
              </p>
              <p className="mt-1.5 text-[11px] text-slate-400">
                {metric.note}
              </p>
            </div>
          )
        })}
      </section>

      <section className="grid gap-5 xl:grid-cols-[1.35fr_0.85fr]">
        <div className="rounded-2xl border border-slate-200/80 bg-white p-6 shadow-[0_2px_8px_rgba(15,23,42,0.025)] sm:p-7">
          <div className="flex items-start justify-between gap-3">
            <div>
              <p className="text-xs font-bold uppercase tracking-[0.14em] text-slate-400">
                PLATFORM CAPABILITIES
              </p>
              <h2 className="mt-2 text-lg font-bold text-slate-900">
                Your RAG pipeline
              </h2>
              <p className="mt-1 text-xs leading-5 text-slate-500">
                Core backend components implemented in this project.
              </p>
            </div>
            <div className="rounded-xl bg-emerald-50 p-2.5 text-emerald-600">
              <CheckCircle2 size={20} />
            </div>
          </div>

          <div className="mt-6 grid gap-3 sm:grid-cols-2">
            {capabilities.map((capability) => {
              const Icon = capability.icon

              return (
                <div
                  key={capability.title}
                  className="rounded-xl border border-slate-100 bg-slate-50/70 p-4"
                >
                  <div className="flex items-center gap-2.5">
                    <Icon size={17} className="text-indigo-600" />
                    <h3 className="text-[13px] font-semibold text-slate-800">
                      {capability.title}
                    </h3>
                  </div>
                  <p className="mt-2 text-xs leading-5 text-slate-500">
                    {capability.description}
                  </p>
                </div>
              )
            })}
          </div>
        </div>

        <div className="flex flex-col rounded-2xl bg-slate-900 p-6 text-white shadow-sm sm:p-7">
          <div className="flex h-11 w-11 items-center justify-center rounded-2xl bg-white/10 text-indigo-200">
            <Sparkles size={22} />
          </div>
          <p className="mt-6 text-xs font-bold uppercase tracking-[0.14em] text-slate-400">
            GET STARTED
          </p>
          <h2 className="mt-2 text-xl font-semibold tracking-tight">
            Ask your knowledge base.
          </h2>
          <p className="mt-2 text-sm leading-6 text-slate-300">
            Find information across your indexed documents using natural
            language questions and source-backed answers.
          </p>
          <button
            type="button"
            onClick={() => onNavigate('chat')}
            className="mt-auto inline-flex items-center gap-2 pt-7 text-sm font-semibold text-white transition hover:text-indigo-200"
          >
            Go to Knowledge Chat
            <ArrowRight size={16} />
          </button>
        </div>
      </section>

      <section className="rounded-2xl border border-indigo-100 bg-indigo-50/60 p-5 sm:flex sm:items-center sm:justify-between sm:gap-5">
        <div className="flex items-start gap-3">
          <div className="rounded-xl bg-white p-2.5 text-indigo-600 shadow-sm">
            <CloudUpload size={19} />
          </div>
          <div>
            <h2 className="text-sm font-semibold text-slate-900">
              Manage your knowledge sources
            </h2>
            <p className="mt-1 text-xs leading-5 text-slate-600">
              Your document library will be displayed here after we connect the
              frontend to the document APIs.
            </p>
          </div>
        </div>
        <button
          type="button"
          onClick={() => onNavigate('documents')}
          className="mt-4 inline-flex shrink-0 items-center gap-2 text-xs font-bold text-indigo-700 hover:text-indigo-900 sm:mt-0"
        >
          View documents
          <ArrowRight size={15} />
        </button>
      </section>
    </div>
  )
}


export default App
