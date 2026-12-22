import type {
  Page,
  PersonCreatePayload,
  PersonDetail,
  PersonListItem,
  PersonUpdatePayload,
} from '@/types/api'

import { apiRequest } from './client'

export interface PersonListQuery {
  query?: string
  status?: string
  page?: number
  page_size?: number
}

function personPath(id: string): string {
  return `/api/persons/${encodeURIComponent(id)}`
}

export function listPersons(
  query: PersonListQuery,
  signal?: AbortSignal,
): Promise<Page<PersonListItem>> {
  return apiRequest<Page<PersonListItem>>('/api/persons', {
    query: {
      query: query.query,
      status: query.status,
      page: query.page,
      page_size: query.page_size,
    },
    signal,
  })
}

export function getPerson(id: string, signal?: AbortSignal): Promise<PersonDetail> {
  return apiRequest<PersonDetail>(personPath(id), { signal })
}

export function createPerson(payload: PersonCreatePayload): Promise<PersonDetail> {
  return apiRequest<PersonDetail>('/api/persons', { method: 'POST', json: payload })
}

/** PATCH 仅提交可编辑字段（person_no 不可修改，不发送）。schedules 出现即整体替换。 */
export function updatePerson(id: string, payload: PersonUpdatePayload): Promise<PersonDetail> {
  return apiRequest<PersonDetail>(personPath(id), { method: 'PATCH', json: payload })
}

export function enablePerson(id: string): Promise<PersonDetail> {
  return apiRequest<PersonDetail>(`${personPath(id)}/enable`, { method: 'POST' })
}

export function disablePerson(id: string): Promise<PersonDetail> {
  return apiRequest<PersonDetail>(`${personPath(id)}/disable`, { method: 'POST' })
}
