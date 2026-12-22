import { describe, expect, it } from 'vitest'

import type { Schedule } from '@/types/api'

import {
  MAX_SCHEDULES,
  describeSchedule,
  formatWeekdays,
  formatWeekdaysShort,
  isOvernight,
  isValidTime,
  mapScheduleFieldErrors,
  normalizeSchedule,
  normalizeSchedules,
  normalizeWeekdays,
  schedulesToPayload,
  timeToMinutes,
  validateSchedules,
} from './schedules'

describe('时间校验与跨午夜判断', () => {
  it('isValidTime 只接受 24 小时制 HH:MM', () => {
    expect(isValidTime('00:00')).toBe(true)
    expect(isValidTime('09:30')).toBe(true)
    expect(isValidTime('23:59')).toBe(true)
    expect(isValidTime('24:00')).toBe(false)
    expect(isValidTime('9:30')).toBe(false)
    expect(isValidTime('09:60')).toBe(false)
    expect(isValidTime('')).toBe(false)
    expect(isValidTime(null)).toBe(false)
  })

  it('timeToMinutes 转换', () => {
    expect(timeToMinutes('00:00')).toBe(0)
    expect(timeToMinutes('09:30')).toBe(570)
    expect(timeToMinutes('23:59')).toBe(1439)
    expect(timeToMinutes('bad')).toBeNull()
  })

  it('isOvernight 判断结束早于开始', () => {
    expect(isOvernight('22:00', '06:00')).toBe(true)
    expect(isOvernight('09:00', '18:00')).toBe(false)
    expect(isOvernight('09:00', '09:00')).toBe(false)
    expect(isOvernight('bad', '06:00')).toBe(false)
  })
})

describe('normalizeWeekdays', () => {
  it('接受数组并去重排序，过滤越界值', () => {
    expect(normalizeWeekdays([5, 1, 3, 3, 0, 8, 2.5, '2'])).toEqual([1, 2, 3, 5])
  })

  it('读取对象中的 weekdays（ISO 1..7）', () => {
    expect(normalizeWeekdays({ weekdays: [6, 7], start: '09:00', end: '18:00' })).toEqual([6, 7])
  })

  it('兼容旧契约 days（0=周一…6=周日）并转换为 ISO 1..7', () => {
    expect(normalizeWeekdays({ days: [0, 4, 6] })).toEqual([1, 5, 7])
  })

  it('weekdays 优先于 days', () => {
    expect(normalizeWeekdays({ weekdays: [2], days: [0, 1] })).toEqual([2])
  })

  it('非法输入返回空数组', () => {
    expect(normalizeWeekdays(null)).toEqual([])
    expect(normalizeWeekdays('1,2')).toEqual([])
    expect(normalizeWeekdays({})).toEqual([])
  })
})

describe('normalizeSchedule / normalizeSchedules', () => {
  it('规范为可编辑结构，缺失字段置空', () => {
    expect(normalizeSchedule({ days: [0, 1], start: '08:00', end: '12:00' })).toEqual({
      weekdays: [1, 2],
      start: '08:00',
      end: '12:00',
    })
    expect(normalizeSchedule(null)).toEqual({ weekdays: [], start: '', end: '' })
  })

  it('非数组返回空列表', () => {
    expect(normalizeSchedules(null)).toEqual([])
    expect(normalizeSchedules('x')).toEqual([])
    expect(normalizeSchedules([{ weekdays: [1], start: '09:00', end: '18:00' }])).toHaveLength(1)
  })
})

describe('星期格式化', () => {
  it('完整 / 连续区间 / 离散组合', () => {
    expect(formatWeekdays([])).toBe('未选择')
    expect(formatWeekdays([1, 2, 3, 4, 5, 6, 7])).toBe('每天')
    expect(formatWeekdays([1, 2, 3, 4, 5])).toBe('周一至周五')
    expect(formatWeekdays([1, 3, 5])).toBe('周一、周三、周五')
    expect(formatWeekdays([6, 7, 1])).toBe('周一、周六、周日')
    expect(formatWeekdays([1, 2, 4, 5])).toBe('周一、周二、周四、周五')
  })

  it('紧凑展示去掉“周”字', () => {
    expect(formatWeekdaysShort([1, 2, 3, 4, 5])).toBe('一至五')
    expect(formatWeekdaysShort([1, 2, 3, 4, 5, 6, 7])).toBe('每天')
    expect(formatWeekdaysShort([1, 3])).toBe('一、三')
    expect(formatWeekdaysShort([])).toBe('未选择')
  })

  it('describeSchedule 标注跨午夜', () => {
    expect(describeSchedule({ weekdays: [1, 2, 3, 4, 5], start: '09:00', end: '18:00' })).toBe(
      '周一至周五 09:00–18:00',
    )
    expect(describeSchedule({ weekdays: [6, 7], start: '22:00', end: '06:00' })).toBe(
      '周六、周日 22:00–06:00（跨午夜）',
    )
  })
})

describe('validateSchedules', () => {
  it('空数组表示全天允许，校验通过', () => {
    const result = validateSchedules([])
    expect(result.ok).toBe(true)
    expect(result.hasErrors).toBe(false)
    expect(result.rows).toEqual([])
  })

  it('合法行通过', () => {
    const rows: Schedule[] = [
      { weekdays: [1, 2, 3, 4, 5], start: '09:00', end: '18:00' },
      { weekdays: [6, 7], start: '22:00', end: '06:00' },
    ]
    const result = validateSchedules(rows)
    expect(result.ok).toBe(true)
    expect(result.rows).toEqual([null, null])
  })

  it('未选星期、非法时间、起止相同分别报错', () => {
    const result = validateSchedules([
      { weekdays: [], start: '09:00', end: '18:00' },
      { weekdays: [1], start: '9:00', end: '18:00' },
      { weekdays: [1], start: '09:00', end: '09:00' },
    ])
    expect(result.ok).toBe(false)
    expect(result.hasErrors).toBe(true)
    expect(result.rows[0]?.weekdays).toBeTruthy()
    expect(result.rows[1]?.start).toBeTruthy()
    expect(result.rows[2]?.end).toBeTruthy()
  })

  it('超过 50 条给出整体错误', () => {
    const rows: Schedule[] = Array.from({ length: MAX_SCHEDULES + 1 }, () => ({
      weekdays: [1],
      start: '09:00',
      end: '18:00',
    }))
    const result = validateSchedules(rows)
    expect(result.ok).toBe(false)
    expect(result.formError).toContain(String(MAX_SCHEDULES))
  })
})

describe('schedulesToPayload', () => {
  it('星期排序去重、时间去空白', () => {
    expect(schedulesToPayload([{ weekdays: [5, 1, 1], start: ' 09:00 ', end: ' 18:00' }])).toEqual([
      { weekdays: [1, 5], start: '09:00', end: '18:00' },
    ])
  })
})

describe('mapScheduleFieldErrors', () => {
  it('映射行级字段并收集整体错误', () => {
    const mapped = mapScheduleFieldErrors(
      {
        schedules: '通行时段最多 50 条',
        'schedules[1].weekdays': '至少选择一天',
        'schedules[1].start': '时间格式非法',
        'schedules[5].end': '越界行',
        name: '与时段无关',
      },
      2,
    )
    expect(mapped.rows[1]).toEqual({ weekdays: '至少选择一天', start: '时间格式非法' })
    expect(mapped.rows[0]).toBeUndefined()
    expect(mapped.formErrors).toEqual(['通行时段最多 50 条', '越界行'])
  })
})
