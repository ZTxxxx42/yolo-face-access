/** 统一错误信封解析与用户可读文案。纯函数，便于单测。 */

export type ErrorDetails = Record<string, unknown> | null

export interface ParsedApiError {
  status: number
  code: string
  message: string
  details: ErrorDetails
  requestId: string | null
}

const HTTP_FALLBACKS: Readonly<Record<number, { code: string; message: string }>> = {
  400: { code: 'bad_request', message: '请求格式有误' },
  401: { code: 'unauthorized', message: '登录状态已失效，请重新登录' },
  403: { code: 'forbidden', message: '没有权限执行此操作' },
  404: { code: 'not_found', message: '请求的资源不存在' },
  405: { code: 'method_not_allowed', message: '该操作不被允许' },
  409: { code: 'conflict', message: '操作与当前数据状态冲突' },
  413: { code: 'payload_too_large', message: '上传内容过大' },
  415: { code: 'unsupported_media_type', message: '不支持的内容类型' },
  422: { code: 'validation_error', message: '请求参数校验失败' },
  429: { code: 'too_many_requests', message: '请求过于频繁，请稍后重试' },
  502: { code: 'bad_gateway', message: '网关异常，服务暂时不可用' },
  503: { code: 'service_unavailable', message: '服务暂时不可用，请稍后重试' },
  504: { code: 'gateway_timeout', message: '服务响应超时，请稍后重试' },
}

function fallbackForStatus(status: number): { code: string; message: string } {
  const known = HTTP_FALLBACKS[status]
  if (known) return known
  if (status >= 500) return { code: 'server_error', message: '服务暂时不可用，请稍后重试' }
  return { code: 'http_error', message: `请求失败（HTTP ${status}）` }
}

/**
 * 解析后端错误信封 `{"error": {code, message, details, request_id}}`。
 * 非 JSON 或结构不符（例如反向代理返回的 HTML 502）时按 HTTP 状态码兜底。
 */
export function parseErrorEnvelope(payload: unknown, status: number): ParsedApiError {
  const fallback = fallbackForStatus(status)
  const outer = payload && typeof payload === 'object' ? (payload as Record<string, unknown>) : null
  const inner =
    outer && outer.error && typeof outer.error === 'object'
      ? (outer.error as Record<string, unknown>)
      : null
  if (!inner) {
    return { status, code: fallback.code, message: fallback.message, details: null, requestId: null }
  }
  const code = typeof inner.code === 'string' && inner.code.trim() ? inner.code : fallback.code
  const message =
    typeof inner.message === 'string' && inner.message.trim() ? inner.message : fallback.message
  const details =
    inner.details && typeof inner.details === 'object' && !Array.isArray(inner.details)
      ? (inner.details as Record<string, unknown>)
      : null
  const requestId =
    typeof inner.request_id === 'string' && inner.request_id.trim() ? inner.request_id : null
  return { status, code, message, details, requestId }
}

export function networkError(): ParsedApiError {
  return {
    status: 0,
    code: 'network_error',
    message: '无法连接服务器，请检查网络连接或确认服务已启动',
    details: null,
    requestId: null,
  }
}

export function abortedError(): ParsedApiError {
  return { status: 0, code: 'aborted', message: '请求已取消', details: null, requestId: null }
}

export class ApiError extends Error {
  readonly status: number
  readonly code: string
  readonly details: ErrorDetails
  readonly requestId: string | null

  constructor(init: ParsedApiError) {
    super(init.message)
    this.name = 'ApiError'
    this.status = init.status
    this.code = init.code
    this.details = init.details
    this.requestId = init.requestId
  }

  /** `details.fields` 字段级错误（服务端校验信息）。 */
  get fields(): Record<string, string> {
    return extractFieldErrors(this.details)
  }

  get aborted(): boolean {
    return this.code === 'aborted'
  }

  get isNetworkError(): boolean {
    return this.code === 'network_error'
  }
}

export function isApiError(error: unknown): error is ApiError {
  return error instanceof ApiError
}

export function extractFieldErrors(details: unknown): Record<string, string> {
  if (!details || typeof details !== 'object') return {}
  const raw = (details as Record<string, unknown>).fields
  if (!raw || typeof raw !== 'object' || Array.isArray(raw)) return {}
  const fields: Record<string, string> = {}
  for (const [key, value] of Object.entries(raw as Record<string, unknown>)) {
    if (typeof value === 'string' && value.trim()) fields[key] = value
  }
  return fields
}

/** 登录限流重试秒数（`details.retry_after_seconds`）。 */
export function retryAfterSeconds(error: ApiError): number | null {
  const raw = error.details?.retry_after_seconds
  if (typeof raw === 'number' && Number.isFinite(raw) && raw > 0) return Math.ceil(raw)
  if (typeof raw === 'string' && raw.trim() !== '') {
    const num = Number(raw)
    if (Number.isFinite(num) && num > 0) return Math.ceil(num)
  }
  return null
}

/** 把已知错误码转换为可理解的中文提示；其余情况优先使用后端中文 message。 */
export function friendlyMessage(error: ApiError): string {
  switch (error.code) {
    case 'origin_check_failed':
      return '请求被同源校验拦截：请通过系统正式地址访问，不要从其他站点提交，也不要使用改写 Host 的反向代理。'
    case 'unsupported_content_type':
      return '请求内容类型不受支持：接口仅接受 application/json 或 multipart/form-data。'
    case 'password_change_required':
      return '首次登录或口令已被重置，请先修改口令后再继续。'
    case 'camera_unavailable':
      return error.message && !/unavailable|不可用/i.test(error.message)
        ? error.message
        : '摄像头当前不可用，请确认摄像头已连接且未被其他程序占用后重试。'
    case 'inference_unavailable':
      return '推理服务暂不可用，请稍后重试。'
    case 'retention_already_running':
      return '保留期清理正在执行中，请稍后再试'
    case 'snapshot_unavailable':
      return '抓拍图不可用，可能已过期清理或文件缺失。'
    case 'too_many_login_attempts': {
      const seconds = retryAfterSeconds(error)
      if (seconds !== null) return `登录失败次数过多，请在 ${seconds} 秒后重试`
      return error.message || '登录失败次数过多，请稍后重试'
    }
    case 'network_error':
      return error.message
    default:
      return error.message || '操作失败，请稍后重试'
  }
}

export function describeError(error: unknown, fallback = '操作失败，请稍后重试'): string {
  if (error instanceof ApiError) return friendlyMessage(error)
  if (error instanceof Error && error.message) return error.message
  return fallback
}

export function isAbortError(error: unknown): boolean {
  return error instanceof ApiError
    ? error.aborted
    : Boolean(error && typeof error === 'object' && (error as { name?: unknown }).name === 'AbortError')
}
