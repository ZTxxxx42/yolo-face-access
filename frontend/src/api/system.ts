import type { RetentionRunResult, SystemStatus } from '@/types/api'

import { apiRequest } from './client'

export function getSystemStatus(signal?: AbortSignal): Promise<SystemStatus> {
  return apiRequest<SystemStatus>('/api/system/status', { signal })
}

/** 手动触发一次保留期清理；运行中后端返回 409 `retention_already_running`。 */
export function runRetention(signal?: AbortSignal): Promise<RetentionRunResult> {
  return apiRequest<RetentionRunResult>('/api/system/retention/run', {
    method: 'POST',
    signal,
  })
}
