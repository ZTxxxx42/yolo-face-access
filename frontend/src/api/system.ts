import type { SystemStatus } from '@/types/api'

import { apiRequest } from './client'

export function getSystemStatus(signal?: AbortSignal): Promise<SystemStatus> {
  return apiRequest<SystemStatus>('/api/system/status', { signal })
}
