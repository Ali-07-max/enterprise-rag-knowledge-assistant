import MarkdownContent from './MarkdownContent'
import { useEffect, useRef, useState, type FormEvent, type KeyboardEvent } from 'react'
import {
  AlertCircle,
  ArrowUp,
  Bot,
  ChevronDown,
  FileText,
  LoaderCircle,
  Sparkles,
  Trash2
} from 'lucide-react'

import { api } from '../lib/api'
import type { Citation } from '../types/api'

type ChatMessage =
  | {
      id: string
      role: 'user'
      content: string
    }
  | {
      id: string
      role: 'assistant'
      content: string
      citations: Citation[]
      abstained: boolean
    }


function getErrorMessage(error: unknown): string {
  return error instanceof Error
    ? error.message
    : 'An unexpected error occurred.'
}

function CitationPanel({ citations }: { citations: Citation[] }) {
  const [expanded, setExpanded] = useState(false)

  return (
    <div className="mt-4 border-t border-slate-100 pt-3">
      <button
        type="button"
        onClick={() => setExpanded((current) => !current)}
        aria-expanded={expanded}
        className="flex items-center gap-2 text-xs font-semibold text-indigo-700 hover:text-indigo-900"
      >
        <FileText size={15} />
        {citations.length} {citations.length === 1 ? 'source' : 'sources'}
        <ChevronDown
          size={15}
          className={`transition-transform ${expanded ? 'rotate-180' : ''}`}
        />
      </button>

      {expanded && (
        <div className="mt-3 space-y-3">
          {citations.map((citation) => (
            <article
              key={citation.chunk_id}
              className="rounded-xl border border-slate-200 bg-slate-50 p-3"
            >
              <div className="flex flex-wrap items-center gap-2">
                <FileText size={14} className="text-indigo-600" />
                <span className="text-xs font-semibold text-slate-800">
                  {citation.filename}
                </span>

                {citation.page_number !== null && (
                  <span className="rounded-full bg-white px-2 py-0.5 text-[10px] font-medium text-slate-500">
                    Page {citation.page_number}
                  </span>
                )}
              </div>

              <p className="mt-2 whitespace-pre-wrap text-xs leading-5 text-slate-600">
                {citation.excerpt}
              </p>
            </article>
          ))}
        </div>
      )}
    </div>
  )
}

export default function ChatPage() {
  const [messages, setMessages] = useState<ChatMessage[]>([])
  const [question, setQuestion] = useState('')
  const [isSending, setIsSending] = useState(false)
  const [error, setError] = useState<string | null>(null)

  const messageSequence = useRef(0)
  const messagesEndRef = useRef<HTMLDivElement>(null)
  const questionInputRef = useRef<HTMLTextAreaElement>(null)
  function createMessageId() {
    messageSequence.current += 1
    return `message-${messageSequence.current}`
  }

  useEffect(() => {
    const textarea = questionInputRef.current

    if (!textarea) return

    textarea.style.height = 'auto'
    textarea.style.height = `${Math.min(textarea.scrollHeight, 160)}px`
  }, [question])

  async function sendQuestion(rawQuestion: string = question) {
    const submittedQuestion = rawQuestion.trim()

    if (isSending) {
      return
    }

    if (submittedQuestion.length < 3) {
      setError('Please enter a question containing at least 3 characters.')
      return
    }

    if (submittedQuestion.length > 4000) {
      setError('Your question exceeds the 4,000-character limit.')
      return
    }

    const userMessageId = createMessageId()

    setError(null)
    setQuestion('')
    setMessages((current) => [
      ...current,
      {
        id: userMessageId,
        role: 'user',
        content: submittedQuestion,
      },
    ])
    setIsSending(true)

    try {
      const response = await api.askQuestion(submittedQuestion)

      setMessages((current) => [
        ...current,
        {
          id: createMessageId(),
          role: 'assistant',
          content: response.answer,
          citations: response.citations,
          abstained: response.abstained,
        },
      ])
    } catch (requestError) {
      // Keep failed questions in the composer so the user can retry.
      setMessages((current) =>
        current.filter((message) => message.id !== userMessageId),
      )
      setQuestion(submittedQuestion)
      setError(getErrorMessage(requestError))
    } finally {
      setIsSending(false)
    }
  }

  function handleSubmit(event: FormEvent<HTMLFormElement>) {
    event.preventDefault()
    void sendQuestion()
  }

  function handleKeyDown(event: KeyboardEvent<HTMLTextAreaElement>) {
    if (event.key === 'Enter' && !event.shiftKey) {
      event.preventDefault()
      void sendQuestion()
    }
  }

  function clearConversation() {
    if (isSending) {
      return
    }

    setMessages([])
    setQuestion('')
    setError(null)
  }

  return (
    <div className="flex h-full min-h-0 w-full flex-col gap-3 sm:gap-4">

      {/* Separate assistant identity card */}
      <header className="flex shrink-0 items-center justify-between gap-3 rounded-2xl border border-slate-200 bg-white px-4 py-3 shadow-sm sm:px-5">
        <div className="flex min-w-0 items-center gap-3">
          <div className="flex h-10 w-10 shrink-0 items-center justify-center rounded-xl bg-indigo-50 text-indigo-600">
            <Bot size={22} />
          </div>

          <div className="min-w-0">
            <h1 className="truncate text-sm font-bold text-slate-900 sm:text-base">
              Enterprise Knowledge Assistant
            </h1>
            <p className="hidden text-xs text-slate-400 sm:block">
              Your organization's knowledge assistant
            </p>
          </div>
        </div>

        <div className="flex shrink-0 items-center gap-2">
          <button
            type="button"
            onClick={clearConversation}
            disabled={isSending || messages.length === 0}
            aria-label="Clear conversation"
            title="Clear conversation"
            className="flex h-9 w-9 items-center justify-center rounded-xl text-slate-500 transition hover:bg-slate-100 disabled:opacity-30"
          >
            <Trash2 size={17} />
          </button>

          <div className="flex items-center gap-1.5 rounded-full bg-emerald-50 px-2.5 py-1.5">
            <span className="h-1.5 w-1.5 rounded-full bg-emerald-500" />
            <span className="text-[10px] font-semibold text-emerald-700">
              Ready
            </span>
          </div>
        </div>
      </header>

      {/* Conversation area */}
      <section className="flex min-h-0 flex-1 flex-col overflow-hidden">

        <div
          className="min-h-0 flex-1 overflow-x-hidden overflow-y-auto overscroll-contain"
          role="log"
          aria-live="polite"
          aria-label="Conversation"
        >
          <div className="mx-auto flex w-full max-w-[820px] flex-col gap-8 px-3 py-5 sm:px-6 sm:py-8">

            {messages.length === 0 && (
              <div className="flex min-h-[40vh] flex-col items-center justify-center text-center">
                <div className="mb-5 flex h-14 w-14 items-center justify-center rounded-2xl bg-indigo-50 text-indigo-600">
                  <Sparkles size={27} />
                </div>

                <h2 className="text-xl font-semibold tracking-tight text-slate-900 sm:text-2xl">
                  What would you like to know?
                </h2>

                <p className="mt-2 max-w-md text-sm leading-6 text-slate-500">
                  Ask questions about your organization's documents.
                  Answers are grounded in the available evidence
                  and include supporting sources when applicable.
                </p>
              </div>
            )}

            {messages.map((message) => (
              message.role === 'user' ? (
                <div
                  key={message.id}
                  className="flex justify-end"
                >
                  <div className="max-w-[88%] rounded-3xl bg-[#f1f1f1] px-4 py-3 text-slate-900 sm:max-w-[75%] sm:px-5">
                    <p className="whitespace-pre-wrap break-words text-[15px] leading-7">
                      {message.content}
                    </p>
                  </div>
                </div>
              ) : (
                <article
                  key={message.id}
                  className="w-full min-w-0 text-slate-800"
                >
                  <div className="min-w-0 text-[15px] leading-7 sm:text-base">
                    <MarkdownContent content={message.content} />
                  </div>

                  {message.abstained && (
                    <div className="mt-3 rounded-xl border border-amber-200 bg-amber-50 p-3 text-sm leading-6 text-amber-800">
                      The assistant could not provide a sufficiently supported
                      answer from the available information.
                    </div>
                  )}

                  {message.citations.length > 0 && (
                    <CitationPanel citations={message.citations} />
                  )}
                </article>
              )
            ))}

            {isSending && (
              <div className="flex items-center gap-3 py-2 text-sm text-slate-500">
                <LoaderCircle size={17} className="animate-spin" />
                Searching your knowledge base...
              </div>
            )}

            <div ref={messagesEndRef} />
          </div>
        </div>
      </section>

      {/* Separate bottom composer */}
      <footer className="shrink-0 px-0 pb-[env(safe-area-inset-bottom)]">
        <div className="mx-auto w-full max-w-[820px]">

          {error && (
            <div
              role="alert"
              className="mb-3 flex items-start gap-2 rounded-xl border border-rose-200 bg-rose-50 p-3 text-xs leading-5 text-rose-700"
            >
              <AlertCircle size={16} className="mt-0.5 shrink-0" />
              <span>{error}</span>
            </div>
          )}

          <form
            onSubmit={handleSubmit}
            className="flex items-end gap-2 rounded-[28px] border border-slate-200 bg-white p-2 shadow-[0_2px_12px_rgba(15,23,42,0.06)] transition focus-within:border-slate-300 focus-within:shadow-md"
          >
            <textarea
              ref={questionInputRef}
              value={question}
              onChange={(event) => {
                setQuestion(event.target.value)
                if (error) setError(null)
              }}
              onKeyDown={handleKeyDown}
              placeholder="Ask anything about your documents..."
              rows={1}
              maxLength={4000}
              disabled={isSending}
              aria-label="Your question"
              className="max-h-40 min-h-11 min-w-0 flex-1 resize-none overflow-y-auto bg-transparent px-3 py-2.5 text-base leading-6 text-slate-800 outline-none placeholder:text-slate-400 disabled:opacity-50 sm:text-sm"
            />

            <button
              type="submit"
              disabled={isSending || question.trim().length < 3}
              aria-label="Send message"
              className="mb-0.5 flex h-10 w-10 shrink-0 items-center justify-center rounded-full bg-slate-900 text-white transition hover:bg-slate-700 disabled:cursor-not-allowed disabled:bg-slate-300"
            >
              {isSending ? (
                <LoaderCircle size={18} className="animate-spin" />
              ) : (
                <ArrowUp size={19} />
              )}
            </button>
          </form>

          <p className="mt-2 hidden text-center text-[10px] text-slate-400 sm:block">
            Each question is processed independently. Conversation history
            is available only during this application session.
          </p>
        </div>
      </footer>
    </div>
  )
}
