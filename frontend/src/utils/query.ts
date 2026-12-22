/** 查询参数构建与重定向安全校验。 */

export type QueryValue = string | number | boolean | null | undefined
export type QueryRecord = Record<string, QueryValue | QueryValue[]>

/** 跳过 null/undefined/空串；数组按重复键追加（后端 getlist 读取）。 */
export function buildSearchParams(query?: QueryRecord | null): URLSearchParams {
  const params = new URLSearchParams()
  if (!query) return params
  for (const [key, raw] of Object.entries(query)) {
    const values: QueryValue[] = Array.isArray(raw) ? raw : [raw]
    for (const value of values) {
      if (value === null || value === undefined) continue
      const text = typeof value === 'string' ? value : String(value)
      if (text === '') continue
      params.append(key, text)
    }
  }
  return params
}

/**
 * 登录后的跳转目标必须站内相对路径，防止开放重定向与跳回登录/改密页造成循环。
 */
export function safeRedirect(raw: unknown, fallback = '/preview'): string {
  if (typeof raw !== 'string') return fallback
  const value = raw.trim()
  if (!value.startsWith('/')) return fallback
  if (value.startsWith('//') || value.startsWith('/\\')) return fallback
  // 反斜杠在部分浏览器会被规范化为 `/`，连同控制字符一并拒绝
  if (value.includes('\\') || /[\u0000-\u001f\u007f]/.test(value)) return fallback
  const pathOnly = value.split(/[?#]/, 1)[0]
  if (pathOnly === '/login' || pathOnly === '/change-password') return fallback
  return value
}

/** 读取路由 query 中的单值字符串。 */
export function queryString(
  query: Record<string, unknown> | undefined,
  key: string,
  fallback = '',
): string {
  if (!query) return fallback
  const raw = query[key]
  const value = Array.isArray(raw) ? raw[0] : raw
  return typeof value === 'string' ? value : fallback
}
