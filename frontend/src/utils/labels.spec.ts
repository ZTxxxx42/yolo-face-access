import { describe, expect, it } from 'vitest'

import {
  DECISION_LABELS,
  PERSON_STATUS_OPTIONS,
  QUALITY_ERROR_HINTS,
  REASON_LABELS,
  REASON_OPTIONS,
  decisionLabel,
  decisionTone,
  faceSourceLabel,
  personStatusLabel,
  qualityErrorHint,
  reasonLabel,
  reasonTone,
  snapshotStatusLabel,
} from './labels'

const EXPECTED_REASONS = [
  'allowed',
  'stranger',
  'ambiguous_match',
  'person_disabled',
  'permission_not_yet_valid',
  'permission_expired',
  'out_of_schedule',
  'multiple_faces',
  'liveness_failed',
]

const EXPECTED_QUALITY_CODES = [
  'no_face',
  'multiple_faces',
  'face_too_small',
  'face_ratio_too_small',
  'blurry',
  'low_detection_score',
  'invalid_image',
]

describe('决策标签', () => {
  it('允许 / 拒绝映射与色调', () => {
    expect(DECISION_LABELS).toEqual({ allowed: '允许', denied: '拒绝' })
    expect(decisionLabel('allowed')).toBe('允许')
    expect(decisionLabel('denied')).toBe('拒绝')
    expect(decisionTone('allowed')).toBe('ok')
    expect(decisionTone('denied')).toBe('bad')
  })

  it('空值与未知值安全回退', () => {
    expect(decisionLabel(null)).toBe('—')
    expect(decisionLabel('future_decision')).toBe('future_decision')
    expect(decisionTone('future_decision')).toBe('neutral')
  })
})

describe('原因码标签', () => {
  it('覆盖后端全部 9 个原因码且均有中文标签', () => {
    expect(REASON_OPTIONS.map((item) => item.value)).toEqual(EXPECTED_REASONS)
    for (const code of EXPECTED_REASONS) {
      expect(REASON_LABELS[code]).toBeTruthy()
      expect(reasonLabel(code)).toBe(REASON_LABELS[code])
    }
  })

  it('原因色调：允许为 ok，陌生人/不明确/多人/活体失败为 bad，权限类为 warn', () => {
    expect(reasonTone('allowed')).toBe('ok')
    expect(reasonTone('stranger')).toBe('bad')
    expect(reasonTone('ambiguous_match')).toBe('bad')
    expect(reasonTone('multiple_faces')).toBe('bad')
    expect(reasonTone('liveness_failed')).toBe('bad')
    expect(reasonTone('person_disabled')).toBe('warn')
    expect(reasonTone('out_of_schedule')).toBe('warn')
    expect(reasonTone(null)).toBe('neutral')
    expect(reasonTone('unknown_reason')).toBe('neutral')
  })

  it('未知原因码回退为原始码', () => {
    expect(reasonLabel('new_reason')).toBe('new_reason')
    expect(reasonLabel('')).toBe('—')
  })
})

describe('人员状态 / 抓拍状态 / 模板来源', () => {
  it('人员状态', () => {
    expect(PERSON_STATUS_OPTIONS).toEqual([
      { value: 'active', label: '启用' },
      { value: 'disabled', label: '停用' },
    ])
    expect(personStatusLabel('active')).toBe('启用')
    expect(personStatusLabel('disabled')).toBe('停用')
    expect(personStatusLabel(null)).toBe('—')
  })

  it('抓拍状态', () => {
    expect(snapshotStatusLabel('stored')).toBe('已保存')
    expect(snapshotStatusLabel('expired')).toBe('已过期清理')
    expect(snapshotStatusLabel('missing')).toBe('文件缺失')
    expect(snapshotStatusLabel('none')).toBe('未配置抓拍')
    expect(snapshotStatusLabel('weird')).toBe('weird')
  })

  it('模板来源', () => {
    expect(faceSourceLabel('upload')).toBe('上传注册')
    expect(faceSourceLabel('camera_capture')).toBe('摄像头抓拍')
    expect(faceSourceLabel(null)).toBe('—')
  })
})

describe('人脸质量错误提示', () => {
  it('7 个质量码均有中文说明', () => {
    expect(Object.keys(QUALITY_ERROR_HINTS).sort()).toEqual([...EXPECTED_QUALITY_CODES].sort())
    for (const code of EXPECTED_QUALITY_CODES) {
      expect(qualityErrorHint(code)).toBe(QUALITY_ERROR_HINTS[code])
      expect(qualityErrorHint(code).length).toBeGreaterThan(4)
    }
  })

  it('未知码回退到 fallback 或空串', () => {
    expect(qualityErrorHint('unknown_code', '兜底')).toBe('兜底')
    expect(qualityErrorHint('unknown_code')).toBe('')
  })
})
