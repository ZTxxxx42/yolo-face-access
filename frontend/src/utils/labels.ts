/** 业务枚举 → 中文标签映射（与后端 event_service / enums 定义保持一致）。 */

export type Tone = 'ok' | 'bad' | 'warn' | 'neutral'

export const DECISION_LABELS: Readonly<Record<string, string>> = {
  allowed: '允许',
  denied: '拒绝',
}

export function decisionLabel(code: string | null | undefined): string {
  if (!code) return '—'
  return DECISION_LABELS[code] ?? code
}

export function decisionTone(code: string | null | undefined): Tone {
  if (code === 'allowed') return 'ok'
  if (code === 'denied') return 'bad'
  return 'neutral'
}

export interface ReasonOption {
  value: string
  label: string
}

/** 9 个原因码（筛选下拉与标签共用同一份数据源）。 */
export const REASON_OPTIONS: readonly ReasonOption[] = [
  { value: 'allowed', label: '允许通行' },
  { value: 'stranger', label: '未登记陌生人' },
  { value: 'ambiguous_match', label: '人脸匹配结果不明确' },
  { value: 'person_disabled', label: '人员已停用' },
  { value: 'permission_not_yet_valid', label: '通行权限尚未生效' },
  { value: 'permission_expired', label: '通行权限已过期' },
  { value: 'out_of_schedule', label: '不在允许通行时段' },
  { value: 'multiple_faces', label: '画面内有多人' },
  { value: 'liveness_failed', label: '活体检测未通过' },
]

export const REASON_LABELS: Readonly<Record<string, string>> = Object.fromEntries(
  REASON_OPTIONS.map((item) => [item.value, item.label]),
)

/** 未知原因码回退为原始码，避免空白。 */
export function reasonLabel(code: string | null | undefined): string {
  if (!code) return '—'
  return REASON_LABELS[code] ?? code
}

export function reasonTone(code: string | null | undefined): Tone {
  if (!code) return 'neutral'
  if (code === 'allowed') return 'ok'
  if (code === 'stranger' || code === 'ambiguous_match' || code === 'multiple_faces' || code === 'liveness_failed') {
    return 'bad'
  }
  if (code in REASON_LABELS) return 'warn'
  return 'neutral'
}

/* ---------- 人员状态 ---------- */

export const PERSON_STATUS_OPTIONS: ReadonlyArray<{ value: PersonStatusValue; label: string }> = [
  { value: 'active', label: '启用' },
  { value: 'disabled', label: '停用' },
]

export type PersonStatusValue = 'active' | 'disabled'

export function personStatusLabel(status: string | null | undefined): string {
  if (status === 'active') return '启用'
  if (status === 'disabled') return '停用'
  return status || '—'
}

/* ---------- 抓拍状态 / 模板来源 ---------- */

export function snapshotStatusLabel(status: string | null | undefined): string {
  switch (status) {
    case 'stored':
      return '已保存'
    case 'expired':
      return '已过期清理'
    case 'missing':
      return '文件缺失'
    case 'none':
      return '未配置抓拍'
    default:
      return status || '未知'
  }
}

export function faceSourceLabel(source: string | null | undefined): string {
  switch (source) {
    case 'upload':
      return '上传注册'
    case 'camera_capture':
      return '摄像头抓拍'
    default:
      return source || '—'
  }
}

/* ---------- 人脸注册质量错误 ---------- */

export const QUALITY_ERROR_HINTS: Readonly<Record<string, string>> = {
  no_face: '未检测到人脸。请使用清晰、正对镜头的单人照片。',
  multiple_faces: '检测到多张人脸。请仅使用单人照片。',
  face_too_small: '人脸尺寸过小。请靠近拍摄或使用分辨率更高的照片。',
  face_ratio_too_small: '人脸占画面比例过小。请裁剪后再上传。',
  blurry: '人脸图像过于模糊。请保持对焦清晰、避免抖动。',
  low_detection_score: '人脸检测置信度过低。请改善光照并正对镜头。',
  invalid_image: '无效的图片文件。仅支持 JPEG、PNG、WebP 格式。',
}

export function qualityErrorHint(code: string, fallback?: string): string {
  return QUALITY_ERROR_HINTS[code] ?? fallback ?? ''
}
