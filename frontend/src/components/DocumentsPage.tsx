import { useRef, useState, type ChangeEvent } from 'react'
import {
  AlertCircle,
  CheckCircle2,
  CloudUpload,
  FileText,
  LoaderCircle,
  RefreshCw,
  Trash2,
} from 'lucide-react'

import { api } from '../lib/api'
import type { DocumentRecord } from '../types/api'

const MAX_FILE_BYTES = 20 * 1024 * 1024
const ALLOWED_EXTENSIONS = ['.pdf', '.docx', '.txt']

interface DocumentsPageProps {
  documents: DocumentRecord[]
  documentsLoading: boolean
  documentsError: string | null
  onRefresh: () => Promise<void>
}

function getErrorMessage(error: unknown): string {
  return error instanceof Error
    ? error.message
    : 'An unexpected error occurred.'
}

function formatDate(value: string): string {
  const date = new Date(value)

  if (Number.isNaN(date.getTime())) {
    return 'Unknown date'
  }

  return date.toLocaleDateString(undefined, {
    year: 'numeric',
    month: 'short',
    day: 'numeric',
  })
}

export default function DocumentsPage({
  documents,
  documentsLoading,
  documentsError,
  onRefresh,
}: DocumentsPageProps) {
  const fileInputRef = useRef<HTMLInputElement>(null)

  const [uploading, setUploading] = useState(false)
  const [deletingDocumentId, setDeletingDocumentId] = useState<string | null>(
    null,
  )
  const [operationError, setOperationError] = useState<string | null>(null)
  const [operationSuccess, setOperationSuccess] = useState<string | null>(null)

  const operationInProgress = uploading || deletingDocumentId !== null

  async function handleFileSelection(
    event: ChangeEvent<HTMLInputElement>,
  ) {
    const file = event.currentTarget.files?.[0]

    // Reset the input so that selecting the same file again triggers onChange.
    event.currentTarget.value = ''

    if (!file) {
      return
    }

    const extension = `.${file.name.split('.').pop()?.toLowerCase() ?? ''}`

    if (!ALLOWED_EXTENSIONS.includes(extension)) {
      setOperationError('Unsupported file type. Choose a PDF, DOCX, or TXT file.')
      setOperationSuccess(null)
      return
    }

    if (file.size === 0) {
      setOperationError('The selected file is empty.')
      setOperationSuccess(null)
      return
    }

    if (file.size > MAX_FILE_BYTES) {
      setOperationError('File exceeds the maximum allowed size of 20 MB.')
      setOperationSuccess(null)
      return
    }

    setOperationError(null)
    setOperationSuccess(null)
    setUploading(true)

    try {
      const uploadedDocument = await api.uploadDocument(file)

      await onRefresh()

      setOperationSuccess(
        `${uploadedDocument.filename} was uploaded and indexed successfully.`,
      )
    } catch (error) {
      setOperationError(getErrorMessage(error))
    } finally {
      setUploading(false)
    }
  }

  async function handleDelete(document: DocumentRecord) {
    const confirmed = window.confirm(
      `Delete "${document.filename}"?\n\nThis will remove the document and its indexed representations.`,
    )

    if (!confirmed) {
      return
    }

    setOperationError(null)
    setOperationSuccess(null)
    setDeletingDocumentId(document.id)

    try {
      const result = await api.deleteDocument(document.id)

      if (!result.deleted) {
        throw new Error('The backend did not confirm document deletion.')
      }

      await onRefresh()
      setOperationSuccess(`${document.filename} was deleted successfully.`)
    } catch (error) {
      setOperationError(getErrorMessage(error))
    } finally {
      setDeletingDocumentId(null)
    }
  }

  return (
    <div className="space-y-7">
      <section className="flex flex-col justify-between gap-4 sm:flex-row sm:items-end">
        <div>
          <p className="mb-2 text-xs font-bold uppercase tracking-[0.16em] text-indigo-600">
            KNOWLEDGE SOURCES
          </p>
          <h1 className="text-3xl font-bold tracking-tight text-slate-950">
            Documents
          </h1>
          <p className="mt-2 text-sm leading-6 text-slate-500">
            Upload and manage the documents used by your knowledge assistant.
          </p>
        </div>

        <div className="flex flex-wrap items-center gap-2">
          <button
            type="button"
            onClick={() => void onRefresh()}
            disabled={documentsLoading || operationInProgress}
            className="inline-flex h-10 items-center justify-center gap-2 rounded-xl border border-slate-200 bg-white px-4 text-xs font-semibold text-slate-700 transition hover:bg-slate-50 disabled:cursor-not-allowed disabled:opacity-50"
          >
            <RefreshCw
              size={15}
              className={documentsLoading ? 'animate-spin' : ''}
            />
            Refresh
          </button>

          <button
            type="button"
            onClick={() => fileInputRef.current?.click()}
            disabled={operationInProgress}
            className="inline-flex h-10 items-center justify-center gap-2 rounded-xl bg-slate-900 px-4 text-xs font-semibold text-white transition hover:bg-slate-700 disabled:cursor-not-allowed disabled:opacity-50"
          >
            {uploading ? (
              <LoaderCircle size={16} className="animate-spin" />
            ) : (
              <CloudUpload size={16} />
            )}
            {uploading ? 'Uploading and indexing...' : 'Upload document'}
          </button>

          <input
            ref={fileInputRef}
            type="file"
            accept=".pdf,.docx,.txt"
            className="hidden"
            onChange={(event) => void handleFileSelection(event)}
            disabled={operationInProgress}
          />
        </div>
      </section>

      <section className="rounded-2xl border border-dashed border-slate-300 bg-white px-5 py-5 sm:px-6">
        <div className="flex items-start gap-3">
          <div className="rounded-xl bg-indigo-50 p-2.5 text-indigo-600">
            <CloudUpload size={20} />
          </div>
          <div>
            <p className="text-sm font-semibold text-slate-800">
              Add documents to your knowledge base
            </p>
            <p className="mt-1 text-xs leading-5 text-slate-500">
              Supported formats: PDF, DOCX, and TXT. Maximum file size: 20 MB.
              Documents are indexed after upload.
            </p>
          </div>
        </div>
      </section>

      {uploading && (
        <div
          role="status"
          className="flex items-center gap-3 rounded-xl border border-indigo-100 bg-indigo-50 p-4 text-xs text-indigo-800"
        >
          <LoaderCircle size={17} className="shrink-0 animate-spin" />
          <span>
            Uploading and indexing your document. This may take a little while
            depending on the file and embedding workload.
          </span>
        </div>
      )}

      {operationError && (
        <div
          role="alert"
          className="flex items-start gap-3 rounded-xl border border-rose-200 bg-rose-50 p-4 text-xs text-rose-700"
        >
          <AlertCircle size={17} className="mt-0.5 shrink-0" />
          <span>{operationError}</span>
        </div>
      )}

      {operationSuccess && (
        <div
          role="status"
          className="flex items-start gap-3 rounded-xl border border-emerald-200 bg-emerald-50 p-4 text-xs text-emerald-800"
        >
          <CheckCircle2 size={17} className="mt-0.5 shrink-0" />
          <span>{operationSuccess}</span>
        </div>
      )}

      <section className="overflow-hidden rounded-2xl border border-slate-200/80 bg-white shadow-[0_2px_8px_rgba(15,23,42,0.025)]">
        <div className="flex items-center justify-between border-b border-slate-100 px-5 py-5 sm:px-6">
          <div>
            <h2 className="text-sm font-bold text-slate-900">
              Document library
            </h2>
            <p className="mt-1 text-xs text-slate-500">
              {documents.length} documents registered
            </p>
          </div>
          <span className="rounded-full bg-slate-100 px-3 py-1 text-[10px] font-semibold text-slate-500">
            Live registry
          </span>
        </div>

        <div className="overflow-x-auto">
          <div className="min-w-[620px]">
            <div className="grid grid-cols-[minmax(0,2fr)_0.8fr_0.5fr_0.5fr] items-center gap-3 border-b border-slate-100 bg-slate-50/70 px-5 py-3 text-[10px] font-bold uppercase tracking-[0.12em] text-slate-400 sm:px-6">
              <span>Document</span>
              <span>Status</span>
              <span className="text-right">Chunks</span>
              <span className="text-right">Action</span>
            </div>

            {documentsError && (
              <div className="m-5 rounded-xl border border-rose-200 bg-rose-50 p-4 text-xs text-rose-700">
                Could not load documents: {documentsError}
              </div>
            )}

            {documentsLoading && documents.length === 0 && (
              <div className="px-5 py-16 text-center text-sm text-slate-500">
                Loading documents...
              </div>
            )}

            {!documentsLoading &&
              !documentsError &&
              documents.length === 0 && (
                <div className="px-5 py-16 text-center">
                  <FileText
                    className="mx-auto text-slate-400"
                    size={28}
                  />
                  <p className="mt-4 text-sm font-semibold text-slate-800">
                    No documents found
                  </p>
                  <p className="mt-2 text-xs text-slate-500">
                    Upload a supported document to start building your
                    knowledge base.
                  </p>
                </div>
              )}

            {documents.map((document) => {
              const deleting = deletingDocumentId === document.id

              return (
                <div
                  key={document.id}
                  className="grid grid-cols-[minmax(0,2fr)_0.8fr_0.5fr_0.5fr] items-center gap-3 border-b border-slate-100 px-5 py-4 last:border-0 sm:px-6"
                >
                  <div className="flex min-w-0 items-center gap-3">
                    <div className="shrink-0 rounded-xl bg-indigo-50 p-2.5 text-indigo-600">
                      <FileText size={18} />
                    </div>
                    <div className="min-w-0">
                      <p className="truncate text-xs font-semibold text-slate-800">
                        {document.filename}
                      </p>
                      <p className="mt-1 truncate text-[10px] text-slate-400">
                        {document.content_type} · Updated{' '}
                        {formatDate(document.updated_at)}
                      </p>
                    </div>
                  </div>

                  <div>
                    <span
                      className={`inline-flex rounded-full px-2.5 py-1 text-[10px] font-semibold ${
                        document.status === 'ready'
                          ? 'bg-emerald-50 text-emerald-700'
                          : document.status === 'failed'
                            ? 'bg-rose-50 text-rose-700'
                            : 'bg-amber-50 text-amber-700'
                      }`}
                    >
                      {document.status}
                    </span>
                  </div>

                  <p className="text-right text-xs font-semibold tabular-nums text-slate-700">
                    {document.chunk_count}
                  </p>

                  <div className="flex justify-end">
                    <button
                      type="button"
                      aria-label={`Delete ${document.filename}`}
                      title={`Delete ${document.filename}`}
                      disabled={operationInProgress}
                      onClick={() => void handleDelete(document)}
                      className="rounded-lg p-2 text-slate-400 transition hover:bg-rose-50 hover:text-rose-600 disabled:cursor-not-allowed disabled:opacity-40"
                    >
                      {deleting ? (
                        <LoaderCircle
                          size={16}
                          className="animate-spin"
                        />
                      ) : (
                        <Trash2 size={16} />
                      )}
                    </button>
                  </div>
                </div>
              )
            })}
          </div>
        </div>
      </section>
    </div>
  )
}
