import { describe, expect, it } from 'vitest'

import {
  DEFAULT_EVENT_PAGE_SIZE,
  EVENT_ORDER_ASC,
  EVENT_ORDER_DESC,
  EVENT_PAGE_SIZES,
  defaultEventFilters,
  eventFiltersToApiQuery,
  eventFiltersToRouteQuery,
  eventFiltersToSearch,
  hasActiveEventFilters,
  isValidDateTimeParam,
  routeQueryToEventFilters,
  routeQueryToEventPage,
  validateEventTimeRange,
  type EventFilterState,
} from './eventQuery'

function filters(overrides: Partial<EventFilterState> = {}): EventFilterState {
  return { ...defaultEventFilters(), ...overrides }
}

describe('defaultEventFilters', () => {
  it('默认无筛选、按发生时间倒序', () => {
    expect(defaultEventFilters()).toEqual({
      from: '',
      to: '',
      decision: '',
      reasons: [],
      isStranger: '',
      query: '',
      personId: '',
      order: EVENT_ORDER_DESC,
    })
    expect(EVENT_PAGE_SIZES).toEqual([20, 50, 100, 200])
    expect(DEFAULT_EVENT_PAGE_SIZE).toBe(20)
  })
})

describe('isValidDateTimeParam / validateEventTimeRange', () => {
  it('只接受 YYYY-MM-DDTHH:mm:ss', () => {
    expect(isValidDateTimeParam('2025-03-04T09:05:07')).toBe(true)
    expect(isValidDateTimeParam('2025-03-04 09:05:07')).toBe(false)
    expect(isValidDateTimeParam('2025-03-04')).toBe(false)
    expect(isValidDateTimeParam('')).toBe(false)
  })

  it('起止时间校验', () => {
    expect(validateEventTimeRange('', '')).toBeNull()
    expect(validateEventTimeRange('2025-03-04T09:00:00', '2025-03-04T18:00:00')).toBeNull()
    expect(validateEventTimeRange('2025-03-04T09:00:00', '2025-03-04T09:00:00')).toBeNull()
    expect(validateEventTimeRange('bad', '')).toBe('开始时间格式无效')
    expect(validateEventTimeRange('', 'bad')).toBe('结束时间格式无效')
    expect(validateEventTimeRange('2025-03-04T18:00:00', '2025-03-04T09:00:00')).toBe(
      '开始时间不能晚于结束时间',
    )
  })
})

describe('routeQueryToEventFilters', () => {
  it('解析完整合法的 query', () => {
    const result = routeQueryToEventFilters({
      from: '2025-03-01T00:00:00',
      to: '2025-03-02T23:59:59',
      decision: 'denied',
      reason: ['out_of_schedule', 'stranger'],
      is_stranger: 'true',
      query: ' 张三 ',
      person_id: 'p-1',
      order: EVENT_ORDER_ASC,
    })
    expect(result).toEqual({
      from: '2025-03-01T00:00:00',
      to: '2025-03-02T23:59:59',
      decision: 'denied',
      reasons: ['stranger', 'out_of_schedule'],
      isStranger: 'true',
      query: '张三',
      personId: 'p-1',
      order: EVENT_ORDER_ASC,
    })
  })

  it('reason 支持单值 / 数组 / 去重，按固定顺序归一化并丢弃未知码', () => {
    expect(routeQueryToEventFilters({ reason: 'stranger' }).reasons).toEqual(['stranger'])
    expect(
      routeQueryToEventFilters({
        reason: ['liveness_failed', 'stranger', 'stranger', 'unknown_code', 'allowed', 'multiple_faces'],
      }).reasons,
    ).toEqual(['allowed', 'stranger', 'multiple_faces', 'liveness_failed'])
    expect(routeQueryToEventFilters({ reason: [1, 'stranger', null] }).reasons).toEqual(['stranger'])
  })

  it('非法值静默回退默认', () => {
    const result = routeQueryToEventFilters({
      from: '2025-03-01',
      to: 'yesterday',
      decision: 'maybe',
      is_stranger: '1',
      order: 'occurred_at_asc; drop table',
      query: ['first', 'second'],
      person_id: 42,
    })
    expect(result).toEqual({
      ...defaultEventFilters(),
      query: 'first',
    })
  })

  it('空 / 缺失 query 返回默认', () => {
    expect(routeQueryToEventFilters(undefined)).toEqual(defaultEventFilters())
    expect(routeQueryToEventFilters(null)).toEqual(defaultEventFilters())
    expect(routeQueryToEventFilters({})).toEqual(defaultEventFilters())
  })
})

describe('eventFiltersToRouteQuery', () => {
  it('默认筛选生成空对象', () => {
    expect(eventFiltersToRouteQuery(defaultEventFilters())).toEqual({})
  })

  it('省略空值，order 仅升序时写入，query 去空白', () => {
    expect(
      eventFiltersToRouteQuery(
        filters({
          from: '2025-03-01T00:00:00',
          decision: 'allowed',
          reasons: ['allowed'],
          isStranger: 'false',
          query: '  李四  ',
          personId: 'p-2',
          order: EVENT_ORDER_ASC,
        }),
      ),
    ).toEqual({
      from: '2025-03-01T00:00:00',
      decision: 'allowed',
      reason: ['allowed'],
      is_stranger: 'false',
      query: '李四',
      person_id: 'p-2',
      order: EVENT_ORDER_ASC,
    })
  })

  it('与 routeQueryToEventFilters 互为逆运算（归一化数据）', () => {
    const original = filters({
      from: '2025-03-01T00:00:00',
      to: '2025-03-02T23:59:59',
      decision: 'denied',
      reasons: ['allowed', 'out_of_schedule'],
      isStranger: 'true',
      query: '王五',
      personId: 'p-3',
      order: EVENT_ORDER_ASC,
    })
    const routeQuery = eventFiltersToRouteQuery(original)
    expect(routeQueryToEventFilters(routeQuery)).toEqual(original)
  })
})

describe('routeQueryToEventPage', () => {
  it('解析合法分页参数', () => {
    expect(routeQueryToEventPage({ page: '3', page_size: '100' })).toEqual({ page: 3, pageSize: 100 })
    expect(routeQueryToEventPage({ page: ['2', '9'], page_size: ['50'] })).toEqual({
      page: 2,
      pageSize: 50,
    })
  })

  it('非法值回退默认', () => {
    expect(routeQueryToEventPage(undefined)).toEqual({ page: 1, pageSize: 20 })
    expect(routeQueryToEventPage({ page: '0', page_size: '30' })).toEqual({ page: 1, pageSize: 20 })
    expect(routeQueryToEventPage({ page: '-1', page_size: '25' })).toEqual({ page: 1, pageSize: 20 })
    expect(routeQueryToEventPage({ page: '1.5', page_size: 'abc' })).toEqual({ page: 1, pageSize: 20 })
    expect(routeQueryToEventPage({ page: 'abc', page_size: '200' })).toEqual({ page: 1, pageSize: 200 })
  })
})

describe('eventFiltersToApiQuery', () => {
  it('空筛选只带排序与分页', () => {
    expect(eventFiltersToApiQuery(defaultEventFilters())).toEqual({
      from: undefined,
      to: undefined,
      person_id: undefined,
      decision: undefined,
      reason: undefined,
      is_stranger: undefined,
      query: undefined,
      order: EVENT_ORDER_DESC,
      page: undefined,
      page_size: undefined,
    })
  })

  it('完整筛选映射为后端参数名', () => {
    expect(
      eventFiltersToApiQuery(
        filters({
          from: '2025-03-01T00:00:00',
          to: '2025-03-02T23:59:59',
          personId: 'p-1',
          decision: 'denied',
          reasons: ['stranger', 'out_of_schedule'],
          isStranger: 'true',
          query: ' 张三 ',
          order: EVENT_ORDER_ASC,
        }),
        2,
        50,
      ),
    ).toEqual({
      from: '2025-03-01T00:00:00',
      to: '2025-03-02T23:59:59',
      person_id: 'p-1',
      decision: 'denied',
      reason: ['stranger', 'out_of_schedule'],
      is_stranger: 'true',
      query: '张三',
      order: EVENT_ORDER_ASC,
      page: 2,
      page_size: 50,
    })
  })
})

describe('eventFiltersToSearch', () => {
  it('无筛选且默认分页时返回空串', () => {
    expect(eventFiltersToSearch(defaultEventFilters())).toBe('')
    expect(eventFiltersToSearch(defaultEventFilters(), 1, 20)).toBe('?page_size=20')
  })

  it('保留多值 reason 并按固定顺序输出', () => {
    // 页面中 filters 始终由 routeQueryToEventFilters 归一化得到，这里走同一路径验证输出顺序
    const normalized = routeQueryToEventFilters({
      decision: 'denied',
      reason: ['out_of_schedule', 'stranger'],
      person_id: 'p 1',
    })
    const search = eventFiltersToSearch(normalized, 3, 100)
    expect(search).toBe(
      '?decision=denied&reason=stranger&reason=out_of_schedule&person_id=p+1&page=3&page_size=100',
    )
  })

  it('页码 1 不写入 page', () => {
    expect(eventFiltersToSearch(filters({ order: EVENT_ORDER_ASC }), 1)).toBe(
      `?order=${encodeURIComponent(EVENT_ORDER_ASC)}`,
    )
  })
})

describe('hasActiveEventFilters', () => {
  it('默认状态无筛选', () => {
    expect(hasActiveEventFilters(defaultEventFilters())).toBe(false)
    expect(hasActiveEventFilters(filters({ query: '   ' }))).toBe(false)
  })

  it('任一筛选条件生效即为 true', () => {
    expect(hasActiveEventFilters(filters({ from: '2025-03-01T00:00:00' }))).toBe(true)
    expect(hasActiveEventFilters(filters({ to: '2025-03-01T00:00:00' }))).toBe(true)
    expect(hasActiveEventFilters(filters({ decision: 'allowed' }))).toBe(true)
    expect(hasActiveEventFilters(filters({ reasons: ['stranger'] }))).toBe(true)
    expect(hasActiveEventFilters(filters({ isStranger: 'false' }))).toBe(true)
    expect(hasActiveEventFilters(filters({ query: '张三' }))).toBe(true)
    expect(hasActiveEventFilters(filters({ personId: 'p-1' }))).toBe(true)
  })

  it('仅改变排序不算筛选', () => {
    expect(hasActiveEventFilters(filters({ order: EVENT_ORDER_ASC }))).toBe(false)
  })
})
