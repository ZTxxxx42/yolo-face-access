import type { EventDetail, EventOrder, EventSummary, Page } from '@/types/api'
import type { QueryRecord } from '@/utils/query'

import { apiBlob, apiDownload, apiRequest } from './client'

export interface EventListQuery {
  from?: string
  to?: string
  person_id?: string
  decision?: string
  reason?: string[]
  /** 'true' | 'false'（不传表示全部） */
  is_stranger?: string
  query?: string
  page?: number
  page_size?: number
  order?: EventOrder | ''
}

export const EVENT_PAGE_SIZES = [20, 50, 100, 200] as const

/** 列表查询参数（不含分页以外的差异）。 */
export function eventFilterParams(query: EventListQuery): QueryRecord {
  return {
    from: query.from,
    to: query.to,
    person_id: query.person_id,
    decision: query.decision,
    reason: query.reason,
    is_stranger: query.is_stranger,
    query: query.query,
    order: query.order,
  }
}

export function listEvents(
  query: EventListQuery,
  signal?: AbortSignal,
): Promise<Page<EventSummary>> {
  return apiRequest<Page<EventSummary>>('/api/events', {
    query: { ...eventFilterParams(query), page: query.page, page_size: query.page_size },
    signal,
  })
}

export function getEvent(id: string, signal?: AbortSignal): Promise<EventDetail> {
  return apiRequest<EventDetail>(`/api/events/${encodeURIComponent(id)}`, { signal })
}

/** 导出 CSV：带当前筛选条件（忽略分页），由调用方解析文件名并保存 blob。 */
export async function exportEvents(
  query: EventListQuery,
): Promise<{ blob: Blob; disposition: string | null }> {
  return apiDownload('/api/events/export.csv', eventFilterParams(query))
}

/** 抓拍图内容（用于区分 404 snapshot_unavailable 并优雅占位）。 */
export function fetchSnapshot(url: string, signal?: AbortSignal): Promise<Blob> {
  return apiBlob(url, { signal })
}
