export interface HealthResponse {
  status: string
}

export interface DocumentRecord {
  id: string
  filename: string
  content_type: string
  status: string
  error_message: string | null
  chunk_count: number
  created_at: string
  updated_at: string
}

export interface Citation {
  source_id: string
  chunk_id: string
  document_id: string
  filename: string
  page_number: number | null
  excerpt: string
  rerank_score: number | null
}

export interface ChatRequest {
  question: string
}

export interface ChatResponse {
  answer: string
  citations: Citation[]
  abstained: boolean
}
export interface DeleteDocumentResponse {
  document_id: string
  deleted: boolean
}