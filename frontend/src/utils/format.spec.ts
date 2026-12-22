import { describe, expect, it } from 'vitest'

import {
  formatByteSize,
  formatClock,
  formatDateTime,
  formatDurationMs,
  formatLocalDate,
  formatMetric,
  formatPercent,
  formatScalar,
  formatSimilarity,
  formatUptime,
  formatValidity,
  parseIso,
  toDateTimeParam,
} from './format'

describe('parseIso / 本地时间格式化', () => {
  it('无效值返回 null', () => {
    expect(parseIso(null)).toBeNull()
    expect(parseIso('')).toBeNull()
    expect(parseIso('not-a-date')).toBeNull()
  })

  it('formatDateTime 输出本地时间 YYYY-MM-DD HH:mm:ss', () => {
    expect(formatDateTime('2025-03-04T09:05:07')).toBe('2025-03-04 09:05:07')
    expect(formatDateTime('2025-03-04T09:05:07', '未知')).toBe('2025-03-04 09:05:07')
    expect(formatDateTime('bad')).toBe('—')
    expect(formatDateTime(null, '无')).toBe('无')
  })

  it('formatClock / formatLocalDate / toDateTimeParam 使用本地时间', () => {
    const date = new Date(2025, 0, 9, 7, 8, 9)
    expect(formatClock(date)).toBe('07:08:09')
    expect(formatLocalDate(date)).toBe('2025-01-09')
    expect(toDateTimeParam(date)).toBe('2025-01-09T07:08:09')
  })
})

describe('formatValidity', () => {
  it('两端 / 仅起始 / 仅截止 / 都空', () => {
    expect(formatValidity('2025-01-01', '2025-12-31')).toBe('2025-01-01 至 2025-12-31')
    expect(formatValidity('2025-01-01', null)).toBe('2025-01-01 起')
    expect(formatValidity('', '2025-12-31')).toBe('至 2025-12-31')
    expect(formatValidity(null, undefined)).toBe('长期有效')
  })
})

describe('数值格式化', () => {
  it('formatSimilarity 固定 4 位小数，空值占位', () => {
    expect(formatSimilarity(0.87321)).toBe('0.8732')
    expect(formatSimilarity(1)).toBe('1.0000')
    expect(formatSimilarity(null)).toBe('—')
    expect(formatSimilarity(Number.NaN)).toBe('—')
  })

  it('formatMetric 可指定精度与兜底', () => {
    expect(formatMetric(0.12345)).toBe('0.123')
    expect(formatMetric(12.3456, 1)).toBe('12.3')
    expect(formatMetric(undefined, 2, 'N/A')).toBe('N/A')
    expect(formatMetric(Number.POSITIVE_INFINITY)).toBe('—')
  })

  it('formatPercent 乘以 100 并带百分号', () => {
    expect(formatPercent(0.5)).toBe('50.0%')
    expect(formatPercent(0.12345, 2)).toBe('12.35%')
    expect(formatPercent(null)).toBe('—')
  })

  it('formatDurationMs 按毫秒 / 秒 / 分钟展示', () => {
    expect(formatDurationMs(0)).toBe('0 ms')
    expect(formatDurationMs(999.4)).toBe('999 ms')
    expect(formatDurationMs(1500)).toBe('1.50 s')
    expect(formatDurationMs(60_000)).toBe('1 分 0 秒')
    expect(formatDurationMs(65_000)).toBe('1 分 5 秒')
    expect(formatDurationMs(-1)).toBe('-1 ms')
    expect(formatDurationMs(null)).toBe('—')
  })

  it('formatUptime 按天 / 小时 / 分 / 秒展示', () => {
    expect(formatUptime(0)).toBe('0 秒')
    expect(formatUptime(59.9)).toBe('59 秒')
    expect(formatUptime(60)).toBe('1 分 0 秒')
    expect(formatUptime(3599)).toBe('59 分 59 秒')
    expect(formatUptime(3600)).toBe('1 小时 0 分')
    expect(formatUptime(86_400 + 3600 + 120)).toBe('1 天 1 小时 2 分')
    expect(formatUptime(-5)).toBe('—')
    expect(formatUptime(undefined)).toBe('—')
  })

  it('formatByteSize 按 B / KB / MB 展示', () => {
    expect(formatByteSize(0)).toBe('0 B')
    expect(formatByteSize(512)).toBe('512 B')
    expect(formatByteSize(1536)).toBe('1.5 KB')
    expect(formatByteSize(5 * 1024 * 1024)).toBe('5.00 MB')
    expect(formatByteSize(-1)).toBe('—')
    expect(formatByteSize(null)).toBe('—')
  })

  it('formatScalar 处理动态字段', () => {
    expect(formatScalar(null)).toBe('—')
    expect(formatScalar(undefined)).toBe('—')
    expect(formatScalar(true)).toBe('是')
    expect(formatScalar(false)).toBe('否')
    expect(formatScalar(12)).toBe('12')
    expect(formatScalar(Number.NaN)).toBe('—')
    expect(formatScalar('ok')).toBe('ok')
    expect(formatScalar({})).toBe('')
  })
})
