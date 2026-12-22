/**
 * 系统状态防御性读取工具。
 * `/api/system/status` 中推理服务的字段会随推理服务版本增减，这里只做“有则友好展示”的已知字段提取，
 * 缺失或类型不符一律安全降级（不抛错），其余字段由 JsonTree 通用折叠展示。
 */

export type StatusTone = 'ok' | 'bad' | 'warn' | 'neutral' | 'info'

export function isRecord(value: unknown): value is Record<string, unknown> {
  return Boolean(value) && typeof value === 'object' && !Array.isArray(value)
}

export function asRecord(value: unknown): Record<string, unknown> | null {
  return isRecord(value) ? value : null
}

export function getRecord(source: unknown, key: string): Record<string, unknown> | null {
  return isRecord(source) ? asRecord(source[key]) : null
}

export function getString(source: unknown, key: string): string | null {
  if (!isRecord(source)) return null
  const raw = source[key]
  return typeof raw === 'string' && raw.trim() !== '' ? raw : null
}

export function getNumber(source: unknown, key: string): number | null {
  if (!isRecord(source)) return null
  const raw = source[key]
  return typeof raw === 'number' && Number.isFinite(raw) ? raw : null
}

export function getBoolean(source: unknown, key: string): boolean | null {
  if (!isRecord(source)) return null
  const raw = source[key]
  return typeof raw === 'boolean' ? raw : null
}

export function getArray(source: unknown, key: string): unknown[] | null {
  if (!isRecord(source)) return null
  const raw = source[key]
  return Array.isArray(raw) ? raw : null
}

/* ---------- 摄像头 / 帧源状态 ---------- */

const CAMERA_STATE_LABELS: Readonly<Record<string, string>> = {
  streaming: '采集中',
  connecting: '连接中',
  reconnecting: '重连中',
  idle: '空闲',
}

export function cameraStateLabel(state: string | null | undefined): string {
  if (!state) return '—'
  return CAMERA_STATE_LABELS[state] ?? state
}

export function cameraStateTone(state: string | null | undefined): StatusTone {
  if (state === 'streaming') return 'ok'
  if (state === 'reconnecting') return 'bad'
  if (state === 'connecting' || state === 'idle') return 'warn'
  return 'neutral'
}

/* ---------- 推理健康摘要（顶栏与状态页共用） ---------- */

export interface InferenceSummary {
  reachable: boolean | null
  tone: StatusTone
  label: string
  detail: string
}

export function summarizeInference(inference: unknown): InferenceSummary {
  const node = asRecord(inference)
  if (!node) {
    return {
      reachable: null,
      tone: 'neutral',
      label: '推理状态未知',
      detail: '尚未获取到推理服务的健康信息。',
    }
  }
  const reachable = getBoolean(node, 'reachable')
  if (reachable === false) {
    const error = getString(node, 'error')
    return {
      reachable: false,
      tone: 'bad',
      label: '推理离线',
      detail: error ? `推理服务暂不可用：${error}` : '推理服务暂不可用，通行判定与抓拍注册等依赖推理的功能可能受影响。',
    }
  }
  if (reachable !== true) {
    return {
      reachable: null,
      tone: 'neutral',
      label: '推理状态未知',
      detail: '推理服务未返回可达状态。',
    }
  }
  const rawStatus = getString(node, 'status')
  if (rawStatus === 'degraded') {
    return {
      reachable: true,
      tone: 'warn',
      label: '推理降级',
      detail: '推理服务可达，但处于降级状态（帧源异常、底库未就绪或流水线出错），请查看下方告警与明细。',
    }
  }
  return {
    reachable: true,
    tone: 'ok',
    label: '在线',
    detail: '推理服务可达，运行状态正常。',
  }
}

/* ---------- 保留期清理摘要（已知字段友好展示） ---------- */

export interface SummaryField {
  key: string
  label: string
  kind: 'datetime' | 'duration' | 'count' | 'other'
}

export const RETENTION_SUMMARY_FIELDS: readonly SummaryField[] = [
  { key: 'started_at', label: '开始时间', kind: 'datetime' },
  { key: 'finished_at', label: '结束时间', kind: 'datetime' },
  { key: 'duration_ms', label: '耗时', kind: 'duration' },
  { key: 'snapshots_expired', label: '过期清理抓拍（条）', kind: 'count' },
  { key: 'orphan_files_deleted', label: '清理孤立文件（个）', kind: 'count' },
  { key: 'events_deleted', label: '清理过期事件（条）', kind: 'count' },
  { key: 'sessions_deleted', label: '清理过期会话（条）', kind: 'count' },
  { key: 'errors', label: '错误数', kind: 'count' },
]

const KNOWN_SUMMARY_KEYS = new Set(RETENTION_SUMMARY_FIELDS.map((field) => field.key))

export interface KnownSummaryEntry extends SummaryField {
  value: unknown
}

/** 返回实际存在的已知字段（按展示顺序）。 */
export function pickRetentionSummary(summary: unknown): KnownSummaryEntry[] {
  const node = asRecord(summary)
  if (!node) return []
  const result: KnownSummaryEntry[] = []
  for (const field of RETENTION_SUMMARY_FIELDS) {
    if (Object.prototype.hasOwnProperty.call(node, field.key)) {
      result.push({ ...field, value: node[field.key] })
    }
  }
  return result
}

/** 摘要中除已知字段外的其他键（交给 JsonTree 折叠展示）。 */
export function extraRetentionSummary(summary: unknown): Record<string, unknown> | null {
  const node = asRecord(summary)
  if (!node) return null
  const extra: Record<string, unknown> = {}
  for (const [key, value] of Object.entries(node)) {
    if (!KNOWN_SUMMARY_KEYS.has(key)) extra[key] = value
  }
  return Object.keys(extra).length > 0 ? extra : null
}

/** 告警列表：仅保留字符串项，兼容推理服务直接返回字符串或数组。 */
export function extractWarnings(inference: unknown): string[] {
  const raw = getArray(inference, 'warnings')
  if (!raw) return []
  return raw
    .map((item) => (typeof item === 'string' ? item.trim() : isRecord(item) ? getString(item, 'message') ?? '' : ''))
    .filter((item) => item !== '')
}

/** 去除版本号前缀 `v`（如 `v1.2.0` → `1.2.0`），空值返回 null。 */
export function normalizeVersion(version: string | null | undefined): string | null {
  if (!version) return null
  const trimmed = version.trim()
  if (!trimmed) return null
  return trimmed.replace(/^v/i, '')
}
