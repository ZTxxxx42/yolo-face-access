/** 展示格式化纯函数：时间、有效期、相似度、时长、字节等。 */

const pad2 = (value: number): string => String(value).padStart(2, '0')

export function parseIso(value: string | null | undefined): Date | null {
  if (!value) return null
  const date = new Date(value)
  return Number.isNaN(date.getTime()) ? null : date
}

/** ISO 时间 → 本地时间 `YYYY-MM-DD HH:mm:ss`；无效值返回占位符。 */
export function formatDateTime(value: string | null | undefined, fallback = '—'): string {
  const date = parseIso(value)
  if (!date) return fallback
  return (
    `${date.getFullYear()}-${pad2(date.getMonth() + 1)}-${pad2(date.getDate())} ` +
    `${pad2(date.getHours())}:${pad2(date.getMinutes())}:${pad2(date.getSeconds())}`
  )
}

/** 本地时间 `HH:mm:ss`。 */
export function formatClock(value: Date): string {
  return `${pad2(value.getHours())}:${pad2(value.getMinutes())}:${pad2(value.getSeconds())}`
}

/** 本地时间 `YYYY-MM-DD`。 */
export function formatLocalDate(value: Date): string {
  return `${value.getFullYear()}-${pad2(value.getMonth() + 1)}-${pad2(value.getDate())}`
}

/** Date → 后端查询参数格式 `YYYY-MM-DDTHH:mm:ss`（不带偏移，后端按本地时区解释）。 */
export function toDateTimeParam(value: Date): string {
  return (
    `${value.getFullYear()}-${pad2(value.getMonth() + 1)}-${pad2(value.getDate())}` +
    `T${pad2(value.getHours())}:${pad2(value.getMinutes())}:${pad2(value.getSeconds())}`
  )
}

export function formatValidity(
  validFrom: string | null | undefined,
  validUntil: string | null | undefined,
): string {
  const from = validFrom || null
  const until = validUntil || null
  if (!from && !until) return '长期有效'
  if (from && until) return `${from} 至 ${until}`
  if (from) return `${from} 起`
  return `至 ${until}`
}

/** 相似度：固定 4 位小数；null/NaN 用占位符（陌生人事件可能为 null）。 */
export function formatSimilarity(value: number | null | undefined): string {
  if (typeof value !== 'number' || !Number.isFinite(value)) return '—'
  return value.toFixed(4)
}

export function formatMetric(
  value: number | null | undefined,
  digits = 3,
  fallback = '—',
): string {
  if (typeof value !== 'number' || !Number.isFinite(value)) return fallback
  return value.toFixed(digits)
}

export function formatPercent(value: number | null | undefined, digits = 1): string {
  if (typeof value !== 'number' || !Number.isFinite(value)) return '—'
  return `${(value * 100).toFixed(digits)}%`
}

export function formatDurationMs(value: number | null | undefined): string {
  if (typeof value !== 'number' || !Number.isFinite(value)) return '—'
  if (value < 1000) return `${Math.round(value)} ms`
  if (value < 60_000) return `${(value / 1000).toFixed(2)} s`
  const minutes = Math.floor(value / 60_000)
  const seconds = Math.round((value % 60_000) / 1000)
  return `${minutes} 分 ${seconds} 秒`
}

export function formatUptime(seconds: number | null | undefined): string {
  if (typeof seconds !== 'number' || !Number.isFinite(seconds) || seconds < 0) return '—'
  const total = Math.floor(seconds)
  const days = Math.floor(total / 86_400)
  const hours = Math.floor((total % 86_400) / 3600)
  const minutes = Math.floor((total % 3600) / 60)
  const secs = total % 60
  if (days > 0) return `${days} 天 ${hours} 小时 ${minutes} 分`
  if (hours > 0) return `${hours} 小时 ${minutes} 分`
  if (minutes > 0) return `${minutes} 分 ${secs} 秒`
  return `${secs} 秒`
}

export function formatByteSize(bytes: number | null | undefined): string {
  if (typeof bytes !== 'number' || !Number.isFinite(bytes) || bytes < 0) return '—'
  if (bytes < 1024) return `${bytes} B`
  if (bytes < 1024 * 1024) return `${(bytes / 1024).toFixed(1)} KB`
  return `${(bytes / (1024 * 1024)).toFixed(2)} MB`
}

/** 通用可读文本：数字/字符串/布尔/null。用于系统状态等动态字段。 */
export function formatScalar(value: unknown): string {
  if (value === null || value === undefined) return '—'
  if (typeof value === 'boolean') return value ? '是' : '否'
  if (typeof value === 'number') return Number.isFinite(value) ? String(value) : '—'
  if (typeof value === 'string') return value
  return ''
}
