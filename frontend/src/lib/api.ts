import type {
  ChatRequest,
  ChatResponse,
  DeleteDocumentResponse,
  DocumentRecord,
  HealthResponse,
} from '../types/api'

const API_BASE_URL =
  (import.meta.env.VITE_API_BASE_URL ?? '').replace(/\/+$/, '')

const API_PREFIX = `${API_BASE_URL}/api/v1`

export class ApiError extends Error {
  readonly status: number

  constructor(message: string, status: number) {
    super(message)
    this.name = 'ApiError'
    this.status = status
  }
}

function extractErrorMessage(payload: unknown): string | undefined {
  if (
    typeof payload === 'object' &&
    payload !== null &&
    'detail' in payload
  ) {
    const detail = payload.detail

    if (typeof detail === 'string') {
      return detail
    }

    if (detail !== undefined) {
      return JSON.stringify(detail)
    }
  }

  if (typeof payload === 'string' && payload.length > 0) {
    return payload
  }

  return undefined
}

async function requestJson<T>(
  url: string,
  options: RequestInit = {},
): Promise<T> {
  const headers = new Headers(options.headers)
  headers.set('Accept', 'application/json')

  const response = await fetch(url, {
    ...options,
    headers,
  })

  const responseText = await response.text()
  let payload: unknown = null

  if (responseText) {
    try {
      payload = JSON.parse(responseText)
    } catch {
      payload = responseText
    }
  }

  if (!response.ok) {
    const message =
      extractErrorMessage(payload) ??
      `API request failed with status ${response.status}`

    throw new ApiError(message, response.status)
  }

  return payload as T
}

export const api = {
  getHealth(): Promise<HealthResponse> {
    return requestJson<HealthResponse>(`${API_BASE_URL}/healthz`)
  },

  getDocuments(): Promise<DocumentRecord[]> {
    return requestJson<DocumentRecord[]>(`${API_PREFIX}/documents`)
  },

  uploadDocument(file: File): Promise<DocumentRecord> {
    const formData = new FormData()
    formData.append('file', file)

    return requestJson<DocumentRecord>(`${API_PREFIX}/documents`, {
      method: 'POST',
      body: formData,
    })
  },

  deleteDocument(documentId: string): Promise<DeleteDocumentResponse> {
    return requestJson<DeleteDocumentResponse>(
      `${API_PREFIX}/documents/${encodeURIComponent(documentId)}`,
      { method: 'DELETE' },
    )
  },

  askQuestion(question: string): Promise<ChatResponse> {
    const body: ChatRequest = { question }

    return requestJson<ChatResponse>(`${API_PREFIX}/chat`, {
      method: 'POST',
      headers: {
        'Content-Type': 'application/json',
      },
      body: JSON.stringify(body),
    })
  },
}
