import { describe, expect, it } from 'vitest'

import {
  RETENTION_SUMMARY_FIELDS,
  asRecord,
  cameraStateLabel,
  cameraStateTone,
  extraRetentionSummary,
  extractWarnings,
  getArray,
  getBoolean,
  getNumber,
  getRecord,
  getString,
  isRecord,
  normalizeVersion,
  pickRetentionSummary,
  summarizeInference,
} from './status'

describe('防御性 getter', () => {
  it('isRecord 排除 null / 数组 / 原始值', () => {
    expect(isRecord({})).toBe(true)
    expect(isRecord([])).toBe(false)
    expect(isRecord(null)).toBe(false)
    expect(isRecord('x')).toBe(false)
  })

  it('非对象输入一律返回 null，不抛错', () => {
    for (const source of [null, undefined, 'str', 42, []]) {
      expect(getRecord(source, 'a')).toBeNull()
      expect(getString(source, 'a')).toBeNull()
      expect(getNumber(source, 'a')).toBeNull()
      expect(getBoolean(source, 'a')).toBeNull()
      expect(getArray(source, 'a')).toBeNull()
    }
    expect(asRecord('x')).toBeNull()
  })

  it('类型不符返回 null，空白字符串视为缺失', () => {
    const source = { s: 'x', blank: '   ', n: 1.5, nan: Number.NaN, inf: Number.POSITIVE_INFINITY, b: false, arr: [1], obj: { k: 1 } }
    expect(getString(source, 's')).toBe('x')
    expect(getString(source, 'blank')).toBeNull()
    expect(getString(source, 'n')).toBeNull()
    expect(getNumber(source, 'n')).toBe(1.5)
    expect(getNumber(source, 'nan')).toBeNull()
    expect(getNumber(source, 'inf')).toBeNull()
    expect(getBoolean(source, 'b')).toBe(false)
    expect(getBoolean(source, 's')).toBeNull()
    expect(getArray(source, 'arr')).toEqual([1])
    expect(getArray(source, 'obj')).toBeNull()
    expect(getRecord(source, 'obj')).toEqual({ k: 1 })
    expect(getRecord(source, 'arr')).toBeNull()
  })
})

describe('摄像头状态', () => {
  it('已知状态标签', () => {
    expect(cameraStateLabel('streaming')).toBe('采集中')
    expect(cameraStateLabel('connecting')).toBe('连接中')
    expect(cameraStateLabel('reconnecting')).toBe('重连中')
    expect(cameraStateLabel('idle')).toBe('空闲')
  })

  it('空值与未知状态回退', () => {
    expect(cameraStateLabel(null)).toBe('—')
    expect(cameraStateLabel('')).toBe('—')
    expect(cameraStateLabel('paused')).toBe('paused')
  })

  it('状态色调', () => {
    expect(cameraStateTone('streaming')).toBe('ok')
    expect(cameraStateTone('reconnecting')).toBe('bad')
    expect(cameraStateTone('connecting')).toBe('warn')
    expect(cameraStateTone('idle')).toBe('warn')
    expect(cameraStateTone('unknown')).toBe('neutral')
    expect(cameraStateTone(null)).toBe('neutral')
  })
})

describe('summarizeInference', () => {
  it('缺失或非对象时为未知', () => {
    const missing = summarizeInference(undefined)
    expect(missing.reachable).toBeNull()
    expect(missing.tone).toBe('neutral')
    expect(missing.label).toBe('推理状态未知')
    expect(summarizeInference(null).label).toBe('推理状态未知')
    expect(summarizeInference('offline').tone).toBe('neutral')
  })

  it('reachable=false 为离线并带出错误文案', () => {
    const summary = summarizeInference({ reachable: false, error: '推理服务暂不可用' })
    expect(summary.reachable).toBe(false)
    expect(summary.tone).toBe('bad')
    expect(summary.label).toBe('推理离线')
    expect(summary.detail).toContain('推理服务暂不可用')
    const withoutError = summarizeInference({ reachable: false })
    expect(withoutError.tone).toBe('bad')
    expect(withoutError.detail.length).toBeGreaterThan(0)
  })

  it('缺少 reachable 布尔值时为未知', () => {
    const summary = summarizeInference({ status: 'ok' })
    expect(summary.reachable).toBeNull()
    expect(summary.tone).toBe('neutral')
    expect(summary.label).toBe('推理状态未知')
  })

  it('reachable=true 且 degraded 为降级', () => {
    const summary = summarizeInference({ reachable: true, status: 'degraded' })
    expect(summary.reachable).toBe(true)
    expect(summary.tone).toBe('warn')
    expect(summary.label).toBe('推理降级')
  })

  it('reachable=true 且正常为在线', () => {
    const summary = summarizeInference({ reachable: true, status: 'ok' })
    expect(summary.reachable).toBe(true)
    expect(summary.tone).toBe('ok')
    expect(summary.label).toBe('在线')
    expect(summarizeInference({ reachable: true }).tone).toBe('ok')
  })
})

describe('保留期清理摘要', () => {
  it('pickRetentionSummary 只返回实际存在的已知字段并保持展示顺序', () => {
    const picks = pickRetentionSummary({
      errors: 0,
      snapshots_expired: 12,
      started_at: '2025-03-04T03:00:00+08:00',
      unknown_field: 'x',
    })
    expect(picks.map((item) => item.key)).toEqual(['started_at', 'snapshots_expired', 'errors'])
    expect(picks[1]).toMatchObject({ label: '过期清理抓拍（条）', kind: 'count', value: 12 })
    expect(picks[2]?.value).toBe(0)
    expect(RETENTION_SUMMARY_FIELDS.length).toBe(8)
  })

  it('非对象返回空数组', () => {
    expect(pickRetentionSummary(null)).toEqual([])
    expect(pickRetentionSummary([])).toEqual([])
    expect(pickRetentionSummary('summary')).toEqual([])
  })

  it('extraRetentionSummary 返回未知字段，没有则返回 null', () => {
    expect(
      extraRetentionSummary({ started_at: 'x', unknown_field: 'x', extra_count: 2 }),
    ).toEqual({ unknown_field: 'x', extra_count: 2 })
    expect(extraRetentionSummary({ started_at: 'x', errors: 0 })).toBeNull()
    expect(extraRetentionSummary(null)).toBeNull()
  })
})

describe('extractWarnings', () => {
  it('仅保留非空字符串消息', () => {
    expect(
      extractWarnings({
        warnings: [' 底库版本落后 ', '', '   ', { message: '帧源断开' }, { code: 'x' }, 42, null],
      }),
    ).toEqual(['底库版本落后', '帧源断开'])
  })

  it('无 warnings 或类型不符返回空数组', () => {
    expect(extractWarnings(null)).toEqual([])
    expect(extractWarnings({ warnings: 'oops' })).toEqual([])
    expect(extractWarnings({})).toEqual([])
  })
})

describe('normalizeVersion', () => {
  it('去除 v / V 前缀并裁剪空白', () => {
    expect(normalizeVersion('v1.2.0')).toBe('1.2.0')
    expect(normalizeVersion('V0.1.0-rc1')).toBe('0.1.0-rc1')
    expect(normalizeVersion(' 2.0.0 ')).toBe('2.0.0')
  })

  it('空值返回 null', () => {
    expect(normalizeVersion(null)).toBeNull()
    expect(normalizeVersion(undefined)).toBeNull()
    expect(normalizeVersion('   ')).toBeNull()
  })
})
