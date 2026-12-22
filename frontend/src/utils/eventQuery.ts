/**
 * 通行记录筛选状态：路由 query ↔ 页面筛选 ↔ 后端 API 查询参数之间的纯函数转换。
 * 路由 query 是筛选条件的单一事实源，刷新/前进后退/分享链接都能还原筛选。
 */
import type { EventListQuery } from '@/api/events'
import type { EventOrder } from '@/types/api'

import { REASON_LABELS, REASON_OPTIONS } from './labels'
import { buildSearchParams, type QueryRecord } from './query'

export const EVENT_PAGE_SIZES = [20, 50, 100, 200] as const
export const DEFAULT_EVENT_PAGE_SIZE = 20
export const EVENT_ORDER_DESC: EventOrder = 'occurred_at_desc'
export const EVENT_ORDER_ASC: EventOrder = 'occurred_at_asc'

const DECISIONS = new Set(['allowed', 'denied'])
const DATE_TIME_RE = /^\d{4}-\d{2}-\d{2}T\d{2}:\d{2}:\d{2}$/

export interface EventFilterState {
  /** 本地时间 `YYYY-MM-DDTHH:mm:ss`，空串表示不限 */
  from: string
  to: string
  decision: '' | 'allowed' | 'denied'
  reasons: string[]
  /** '' 表示全部；'true' 仅陌生人；'false' 仅已登记人员 */
  isStranger: '' | 'true' | 'false'
  query: string
  personId: string
  order: EventOrder
}

export function defaultEventFilters(): EventFilterState {
  return {
    from: '',
    to: '',
    decision: '',
    reasons: [],
    isStranger: '',
    query: '',
    personId: '',
    order: EVENT_ORDER_DESC,
  }
}

function firstString(query: Record<string, unknown> | undefined | null, key: string): string {
  if (!query) return ''
  const raw = query[key]
  const value = Array.isArray(raw) ? raw[0] : raw
  return typeof value === 'string' ? value.trim() : ''
}

export function isValidDateTimeParam(value: string): boolean {
  return DATE_TIME_RE.test(value)
}

/** 路由 query → 筛选状态（非法值静默回退默认，保证页面健壮）。 */
export function routeQueryToEventFilters(
  query: Record<string, unknown> | undefined | null,
): EventFilterState {
  const defaults = defaultEventFilters()
  const from = firstString(query, 'from')
  const to = firstString(query, 'to')
  const decision = firstString(query, 'decision')
  const isStranger = firstString(query, 'is_stranger')
  const order = firstString(query, 'order')

  let rawReasons: string[] = []
  if (query && 'reason' in query) {
    const raw = query.reason
    const list = Array.isArray(raw) ? raw : [raw]
    rawReasons = list.filter((item): item is string => typeof item === 'string')
  }
  const picked = new Set(rawReasons.map((item) => item.trim()))
  // 按 REASON_OPTIONS 的固定顺序归一化，保证同一组原因生成稳定 URL
  const reasons = REASON_OPTIONS.map((option) => option.value).filter(
    (code) => picked.has(code) && code in REASON_LABELS,
  )

  return {
    from: isValidDateTimeParam(from) ? from : '',
    to: isValidDateTimeParam(to) ? to : '',
    decision: DECISIONS.has(decision) ? (decision as EventFilterState['decision']) : '',
    reasons,
    isStranger: isStranger === 'true' || isStranger === 'false' ? isStranger : '',
    query: firstString(query, 'query'),
    personId: firstString(query, 'person_id'),
    order: order === EVENT_ORDER_ASC ? EVENT_ORDER_ASC : defaults.order,
  }
}

/** 筛选状态 → 路由 query（省略空值；reasons 为空数组时省略）。 */
export function eventFiltersToRouteQuery(filters: EventFilterState): Record<string, string | string[]> {
  const result: Record<string, string | string[]> = {}
  if (filters.from) result.from = filters.from
  if (filters.to) result.to = filters.to
  if (filters.decision) result.decision = filters.decision
  if (filters.reasons.length > 0) result.reason = [...filters.reasons]
  if (filters.isStranger) result.is_stranger = filters.isStranger
  if (filters.query.trim()) result.query = filters.query.trim()
  if (filters.personId) result.person_id = filters.personId
  if (filters.order === EVENT_ORDER_ASC) result.order = EVENT_ORDER_ASC
  return result
}

export function routeQueryToEventPage(query: Record<string, unknown> | undefined | null): {
  page: number
  pageSize: number
} {
  const rawPage = Number(firstString(query, 'page'))
  const rawSize = Number(firstString(query, 'page_size'))
  const page = Number.isInteger(rawPage) && rawPage >= 1 ? rawPage : 1
  const pageSize = (EVENT_PAGE_SIZES as readonly number[]).includes(rawSize)
    ? rawSize
    : DEFAULT_EVENT_PAGE_SIZE
  return { page, pageSize }
}

/** 筛选状态 + 分页 → 后端列表/导出查询参数。 */
export function eventFiltersToApiQuery(
  filters: EventFilterState,
  page?: number,
  pageSize?: number,
): EventListQuery {
  return {
    from: filters.from || undefined,
    to: filters.to || undefined,
    person_id: filters.personId || undefined,
    decision: filters.decision || undefined,
    reason: filters.reasons.length > 0 ? filters.reasons : undefined,
    is_stranger: filters.isStranger || undefined,
    query: filters.query.trim() || undefined,
    order: filters.order,
    page,
    page_size: pageSize,
  }
}

/** 起止时间校验：格式合法且 from ≤ to（字符串字典序与时间序一致）。 */
export function validateEventTimeRange(from: string, to: string): string | null {
  if (from && !isValidDateTimeParam(from)) return '开始时间格式无效'
  if (to && !isValidDateTimeParam(to)) return '结束时间格式无效'
  if (from && to && from > to) return '开始时间不能晚于结束时间'
  return null
}

/** 筛选状态 → 规则查询串（保留多值 reason；页面跳转与导出共用同一份参数）。 */
export function eventFiltersToSearch(filters: EventFilterState, page?: number, pageSize?: number): string {
  const record = eventFiltersToRouteQuery(filters) as QueryRecord
  if (page !== undefined && page > 1) record.page = page
  if (pageSize !== undefined) record.page_size = pageSize
  const text = buildSearchParams(record).toString()
  return text ? `?${text}` : ''
}

/** 是否存在任一有效筛选（用于空态文案区分与导出按钮提示）。 */
export function hasActiveEventFilters(filters: EventFilterState): boolean {
  return Boolean(
    filters.from ||
      filters.to ||
      filters.decision ||
      filters.reasons.length > 0 ||
      filters.isStranger ||
      filters.query.trim() ||
      filters.personId,
  )
}
