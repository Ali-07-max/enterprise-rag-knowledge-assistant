import { useCallback, useEffect, useState } from 'react'
import { api } from '../lib/api'
import type { DocumentRecord } from '../types/api'

export type ApiStatus = 'checking' | 'online' | 'offline'

function getErrorMessage(error: unknown): string {
  if (error instanceof Error) {
    return error.message
  }

  return 'An unexpected error occurred.'
}

export function useWorkspaceData() {
  const [documents, setDocuments] = useState<DocumentRecord[]>([])
  const [documentsLoading, setDocumentsLoading] = useState(true)
  const [documentsError, setDocumentsError] = useState<string | null>(null)

  const [healthStatus, setHealthStatus] = useState<ApiStatus>('checking')

  // Used when the user manually refreshes the document library.
  const refreshDocuments = useCallback(async () => {
    setDocumentsLoading(true)
    setDocumentsError(null)

    try {
      const result = await api.getDocuments()
      setDocuments(result)
    } catch (error) {
      setDocumentsError(getErrorMessage(error))
    } finally {
      setDocumentsLoading(false)
    }
  }, [])

  // Used when the user manually checks backend health.
  const refreshHealth = useCallback(async () => {
    setHealthStatus('checking')

    try {
      const result = await api.getHealth()
      setHealthStatus(result.status === 'ok' ? 'online' : 'offline')
    } catch {
      setHealthStatus('offline')
    }
  }, [])

  // Initial data loading.
  // The initial loading states are already set through useState.
  useEffect(() => {
    let cancelled = false

    async function loadInitialData() {
      const [documentsResult, healthResult] = await Promise.allSettled([
        api.getDocuments(),
        api.getHealth(),
      ])

      // Prevent updating state if the component has unmounted.
      if (cancelled) {
        return
      }

      if (documentsResult.status === 'fulfilled') {
        setDocuments(documentsResult.value)
        setDocumentsError(null)
      } else {
        setDocumentsError(getErrorMessage(documentsResult.reason))
      }

      setDocumentsLoading(false)

      if (healthResult.status === 'fulfilled') {
        setHealthStatus(
          healthResult.value.status === 'ok' ? 'online' : 'offline',
        )
      } else {
        setHealthStatus('offline')
      }
    }

    void loadInitialData()

    return () => {
      cancelled = true
    }
  }, [])

  return {
    documents,
    documentsLoading,
    documentsError,
    healthStatus,
    refreshDocuments,
    refreshHealth,
  }
}
