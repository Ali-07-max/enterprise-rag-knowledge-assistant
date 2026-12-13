import MarkdownContent from './MarkdownContent'
import { useEffect, useRef, useState, type FormEvent, type KeyboardEvent } from 'react'
import {
  AlertCircle,
  ArrowUp,
  Bot,
  ChevronDown,
  FileText,
  LoaderCircle,
  MessageSquareText,
  Sparkles,
  Trash2,
  User,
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

const suggestedQuestions = [
  'What does the RAG Ollama quick reference explain?',
  'Summarize the information in my documents.',
  'What information is available about the knowledge base?',
  'Show me the sources supporting your answer.',
]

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

  function createMessageId() {
    messageSequence.current += 1
    return `message-${messageSequence.current}`
  }

  useEffect(() => {
    messagesEndRef.current?.scrollIntoView({
      behavior: 'smooth',
      block: 'end',
    })
  }, [messages, isSending])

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
    <div className="space-y-7">
      <section className="flex flex-col justify-between gap-4 sm:flex-row sm:items-end">
        <div>
          <p className="mb-2 text-xs font-bold uppercase tracking-[0.16em] text-indigo-600">
            KNOWLEDGE ASSISTANT
          </p>
          <h1 className="text-3xl font-bold tracking-tight text-slate-950">
            Knowledge Chat
          </h1>
          <p className="mt-2 text-sm leading-6 text-slate-500">
            Ask questions and receive answers grounded in your indexed
            documents.
          </p>
        </div>

        <button
          type="button"
          onClick={clearConversation}
          disabled={isSending || messages.length === 0}
          className="inline-flex h-10 items-center justify-center gap-2 rounded-xl border border-slate-200 bg-white px-4 text-xs font-semibold text-slate-600 transition hover:bg-slate-50 disabled:cursor-not-allowed disabled:opacity-40"
        >
          <Trash2 size={15} />
          Clear conversation
        </button>
      </section>

      <section className="flex min-h-[620px] flex-col overflow-hidden rounded-2xl border border-slate-200/80 bg-white shadow-[0_2px_8px_rgba(15,23,42,0.025)]">
        <div className="flex items-center gap-3 border-b border-slate-100 px-5 py-4 sm:px-6">
          <div className="flex h-10 w-10 items-center justify-center rounded-xl bg-indigo-50 text-indigo-600">
            <Bot size={21} />
          </div>
          <div>
            <p className="text-sm font-bold text-slate-900">
              Enterprise RAG Assistant
            </p>
            <p className="mt-0.5 text-[11px] text-slate-400">
              Answers from your indexed knowledge base
            </p>
          </div>
          <div className="ml-auto flex items-center gap-1.5 rounded-full bg-emerald-50 px-2.5 py-1">
            <span className="h-1.5 w-1.5 rounded-full bg-emerald-500" />
            <span className="text-[10px] font-semibold text-emerald-700">
              Ready
            </span>
          </div>
        </div>

        <div className="flex-1 space-y-6 overflow-y-auto bg-slate-50/50 px-4 py-6 sm:px-6">
          {messages.length === 0 && (
            <div className="flex min-h-[390px] flex-col items-center justify-center text-center">
              <div className="flex h-16 w-16 items-center justify-center rounded-3xl bg-indigo-50 text-indigo-600">
                <Sparkles size={28} />
              </div>

              <h2 className="mt-5 text-xl font-bold tracking-tight text-slate-900">
                Ask your knowledge base
              </h2>

              <p className="mt-2 max-w-md text-sm leading-6 text-slate-500">
                Search your indexed documents using natural language. Answers
                can include supporting source excerpts.
              </p>

              <div className="mt-7 grid w-full max-w-2xl gap-2 sm:grid-cols-2">
                {suggestedQuestions.map((suggestion) => (
                  <button
                    key={suggestion}
                    type="button"
                    disabled={isSending}
                    onClick={() => void sendQuestion(suggestion)}
                    className="rounded-xl border border-slate-200 bg-white p-4 text-left text-xs font-medium leading-5 text-slate-600 transition hover:border-indigo-200 hover:bg-indigo-50/50 hover:text-indigo-800 disabled:opacity-50"
                  >
                    <MessageSquareText
                      size={16}
                      className="mb-2 text-indigo-500"
                    />
                    {suggestion}
                  </button>
                ))}
              </div>
            </div>
          )}

          {messages.map((message) => (
            <div
              key={message.id}
              className={`flex gap-3 ${
                message.role === 'user' ? 'justify-end' : 'justify-start'
              }`}
            >
              {message.role === 'assistant' && (
                <div className="mt-1 flex h-8 w-8 shrink-0 items-center justify-center rounded-xl bg-indigo-100 text-indigo-700">
                  <Bot size={17} />
                </div>
              )}

              <div
                className={`max-w-[88%] rounded-2xl p-4 sm:max-w-[78%] ${
                  message.role === 'user'
                    ? 'rounded-br-md bg-slate-900 text-white'
                    : 'rounded-bl-md border border-slate-200 bg-white text-slate-800 shadow-sm'
                }`}
              >
                <p className="mb-2 text-[10px] font-bold uppercase tracking-wide opacity-60">
                  {message.role === 'user' ? 'You' : 'Assistant'}
                </p>

                {message.role === 'assistant' ? (
                  <MarkdownContent content={message.content} />
                ) : (
                  <p className="whitespace-pre-wrap break-words text-sm leading-6">
                    {message.content}
                  </p>
                )}

                {message.role === 'assistant' && message.abstained && (
                  <div className="mt-3 rounded-xl border border-amber-200 bg-amber-50 p-3 text-xs leading-5 text-amber-800">
                    The assistant could not provide a sufficiently supported
                    answer from the available information.
                  </div>
                )}

                {message.role === 'assistant' &&
                  message.citations.length > 0 && (
                    <CitationPanel citations={message.citations} />
                  )}
              </div>

              {message.role === 'user' && (
                <div className="mt-1 flex h-8 w-8 shrink-0 items-center justify-center rounded-xl bg-slate-200 text-slate-600">
                  <User size={17} />
                </div>
              )}
            </div>
          ))}

          {isSending && (
            <div className="flex items-start gap-3">
              <div className="flex h-8 w-8 shrink-0 items-center justify-center rounded-xl bg-indigo-100 text-indigo-700">
                <Bot size={17} />
              </div>
              <div className="rounded-2xl rounded-bl-md border border-slate-200 bg-white p-4 shadow-sm">
                <div className="flex items-center gap-2 text-xs font-medium text-slate-500">
                  <LoaderCircle size={15} className="animate-spin" />
                  Searching knowledge base and generating an answer...
                </div>
              </div>
            </div>
          )}

          <div ref={messagesEndRef} />
        </div>

        {error && (
          <div
            role="alert"
            className="mx-4 mt-3 flex items-start gap-2 rounded-xl border border-rose-200 bg-rose-50 p-3 text-xs leading-5 text-rose-700 sm:mx-6"
          >
            <AlertCircle size={16} className="mt-0.5 shrink-0" />
            <span>{error}</span>
          </div>
        )}

        <div className="border-t border-slate-100 bg-white p-4 sm:p-5">
          <form
            onSubmit={handleSubmit}
            className="flex items-end gap-3 rounded-2xl border border-slate-200 bg-slate-50 p-2 focus-within:border-indigo-300 focus-within:ring-2 focus-within:ring-indigo-100"
          >
            <textarea
              value={question}
              onChange={(event) => {
                setQuestion(event.target.value)
                if (error) setError(null)
              }}
              onKeyDown={handleKeyDown}
              placeholder="Ask a question about your documents..."
              rows={2}
              maxLength={4000}
              disabled={isSending}
              aria-label="Your question"
              className="max-h-36 min-h-[48px] min-w-0 flex-1 resize-y bg-transparent px-3 py-2 text-sm leading-6 text-slate-800 outline-none placeholder:text-slate-400 disabled:opacity-50"
            />

            <button
              type="submit"
              disabled={isSending || question.trim().length < 3}
              aria-label="Send question"
              className="mb-1 flex h-10 w-10 shrink-0 items-center justify-center rounded-xl bg-slate-900 text-white transition hover:bg-slate-700 disabled:cursor-not-allowed disabled:bg-slate-300"
            >
              {isSending ? (
                <LoaderCircle size={18} className="animate-spin" />
              ) : (
                <ArrowUp size={19} />
              )}
            </button>
          </form>

          <div className="mt-2 flex flex-wrap justify-between gap-2 px-1 text-[10px] text-slate-400">
            <span>Enter to send · Shift + Enter for a new line</span>
            <span>{question.length}/4000</span>
          </div>

          <p className="mt-2 text-center text-[10px] leading-4 text-slate-400">
            Each question is processed independently by the current backend.
            This conversation transcript is held in the current application
            session only.
          </p>
        </div>
      </section>
    </div>
  )
}
