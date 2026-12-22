/**
 * 统一 API 封装：
 * - 同源 Cookie（credentials: 'same-origin'）；
 * - 自动附加查询参数；JSON 请求自动设置 Content-Type（FormData 由浏览器生成 boundary）；
 * - 非 2xx 解析后端错误信封为 ApiError，并触发 401 / 403 password_change_required 全局钩子。
 */
import { abortedError, ApiError, isAbortError, networkError, parseErrorEnvelope } from '@/utils/errors'
import { buildSearchParams, type QueryRecord } from '@/utils/query'

export type HttpMethod = 'GET' | 'POST' | 'PATCH' | 'PUT' | 'DELETE'

export interface RequestOptions {
  method?: HttpMethod
  query?: QueryRecord
  /** 以 application/json 提交的对象（自动序列化并设置 Content-Type） */
  json?: unknown
  /** 原始请求体（如 FormData） */
  body?: BodyInit | null
  signal?: AbortSignal
  headers?: Record<string, string>
}

export interface ApiHooks {
  onUnauthorized?: (error: ApiError) => void
  onPasswordChangeRequired?: (error: ApiError) => void
}

let hooks: ApiHooks = {}

export function setApiHooks(next: ApiHooks): void {
  hooks = next
}

export function buildApiUrl(path: string, query?: QueryRecord): string {
  const qs = buildSearchParams(query).toString()
  if (!qs) return path
  return `${path}${path.includes('?') ? '&' : '?'}${qs}`
}

function buildInit(options: RequestOptions): RequestInit {
  const headers = new Headers(options.headers)
  headers.set('Accept', 'application/json')
  const init: RequestInit = {
    method: options.method ?? 'GET',
    credentials: 'same-origin',
    cache: 'no-store',
    headers,
    signal: options.signal,
  }
  if (options.json !== undefined) {
    headers.set('Content-Type', 'application/json')
    init.body = JSON.stringify(options.json)
  } else if (options.body !== undefined) {
    init.body = options.body
  }
  return init
}

async function readErrorResponse(response: Response): Promise<ApiError> {
  let payload: unknown = null
  try {
    const text = await response.text()
    if (text) {
      try {
        payload = JSON.parse(text)
      } catch {
        payload = null
      }
    }
  } catch {
    payload = null
  }
  const error = new ApiError(parseErrorEnvelope(payload, response.status))
  if (response.status === 401) {
    hooks.onUnauthorized?.(error)
  } else if (response.status === 403 && error.code === 'password_change_required') {
    hooks.onPasswordChangeRequired?.(error)
  }
  return error
}

/** 发起请求并返回原始 Response；非 2xx 抛出 ApiError，网络故障抛 network_error。 */
export async function apiFetch(path: string, options: RequestOptions = {}): Promise<Response> {
  let response: Response
  try {
    response = await fetch(buildApiUrl(path, options.query), buildInit(options))
  } catch (error) {
    if (isAbortError(error) || options.signal?.aborted) throw new ApiError(abortedError())
    throw new ApiError(networkError())
  }
  if (!response.ok) throw await readErrorResponse(response)
  return response
}

async function parseSuccessBody<T>(response: Response): Promise<T> {
  if (response.status === 204 || response.status === 205) return undefined as T
  let text = ''
  try {
    text = await response.text()
  } catch (error) {
    if (isAbortError(error)) throw new ApiError(abortedError())
    throw new ApiError(networkError())
  }
  if (!text) return undefined as T
  try {
    return JSON.parse(text) as T
  } catch {
    throw new ApiError({
      status: response.status,
      code: 'invalid_response',
      message: '服务端返回了无法解析的数据',
      details: null,
      requestId: response.headers.get('X-Request-ID'),
    })
  }
}

export async function apiRequest<T>(path: string, options: RequestOptions = {}): Promise<T> {
  const response = await apiFetch(path, options)
  return parseSuccessBody<T>(response)
}

export interface RequestResult<T> {
  data: T
  response: Response
}

/** 需要读取响应头（如 X-Gallery-Reloaded）时使用。 */
export async function apiRequestWithMeta<T>(
  path: string,
  options: RequestOptions = {},
): Promise<RequestResult<T>> {
  const response = await apiFetch(path, options)
  const data = await parseSuccessBody<T>(response)
  return { data, response }
}

/** 探测型请求：成功即丢弃响应体，失败按统一错误信封抛出。 */
export async function apiProbe(path: string, options: RequestOptions = {}): Promise<void> {
  const response = await apiFetch(path, options)
  try {
    await response.body?.cancel()
  } catch {
    /* 忽略取消响应体时的异常 */
  }
}

/** 拉取二进制（抓拍图/人脸缩略图）；404 snapshot_unavailable 等按 ApiError 抛出。 */
export async function apiBlob(path: string, options: RequestOptions = {}): Promise<Blob> {
  const response = await apiFetch(path, options)
  try {
    return await response.blob()
  } catch (error) {
    if (isAbortError(error)) throw new ApiError(abortedError())
    throw new ApiError(networkError())
  }
}

export async function apiDownload(
  path: string,
  query?: QueryRecord,
): Promise<{ blob: Blob; disposition: string | null }> {
  const response = await apiFetch(path, { query })
  const disposition = response.headers.get('Content-Disposition')
  let blob: Blob
  try {
    blob = await response.blob()
  } catch (error) {
    if (isAbortError(error)) throw new ApiError(abortedError())
    throw new ApiError(networkError())
  }
  return { blob, disposition }
}
