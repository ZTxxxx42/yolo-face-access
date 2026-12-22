/**
 * 系统状态共享 store：布局层 5 秒轮询，供顶栏/侧栏状态灯与 `/status` 页面共用。
 * 轮询失败不打断值守操作（不弹全局 toast），仅记录错误供页面展示。
 */
import { reactive } from 'vue'

import { getSystemStatus } from '@/api/system'
import type { SystemStatus } from '@/types/api'
import { ApiError, friendlyMessage, isAbortError } from '@/utils/errors'

export const SYSTEM_POLL_INTERVAL_MS = 5000
export const SYSTEM_STALE_AFTER_MS = 15_000

export interface SystemState {
  status: SystemStatus | null
  loading: boolean
  refreshing: boolean
  error: string | null
  errorCode: string | null
  lastUpdatedAt: number | null
  lastAttemptAt: number | null
}

export const systemState = reactive<SystemState>({
  status: null,
  loading: false,
  refreshing: false,
  error: null,
  errorCode: null,
  lastUpdatedAt: null,
  lastAttemptAt: null,
})

let inflight: Promise<void> | null = null

export function resetSystemState(): void {
  systemState.status = null
  systemState.loading = false
  systemState.refreshing = false
  systemState.error = null
  systemState.errorCode = null
  systemState.lastUpdatedAt = null
  systemState.lastAttemptAt = null
  inflight = null
}

/**
 * 拉取最新系统状态。manual=true 时展示刷新中状态但不置空已有数据。
 * 并发调用复用同一请求。
 */
export async function refreshSystemStatus(options: { manual?: boolean } = {}): Promise<void> {
  if (inflight) return inflight
  if (options.manual) {
    systemState.refreshing = true
  } else if (systemState.status === null) {
    systemState.loading = true
  }
  const task = (async (): Promise<void> => {
    systemState.lastAttemptAt = Date.now()
    try {
      const data = await getSystemStatus()
      systemState.status = data && typeof data === 'object' ? data : null
      systemState.error = null
      systemState.errorCode = null
      systemState.lastUpdatedAt = Date.now()
    } catch (error) {
      if (isAbortError(error)) return
      systemState.error =
        error instanceof ApiError ? friendlyMessage(error) : '获取系统状态失败，请稍后重试'
      systemState.errorCode = error instanceof ApiError ? error.code : 'unknown_error'
    } finally {
      systemState.loading = false
      systemState.refreshing = false
      inflight = null
    }
  })()
  inflight = task
  return task
}

/**
 * 启动轮询（仅布局挂载期间运行）。页面隐藏时暂停定时器，恢复可见时立即补拉一次。
 * 返回停止函数。
 */
export function startSystemPolling(intervalMs: number = SYSTEM_POLL_INTERVAL_MS): () => void {
  let timer: number | null = null
  let stopped = false

  const tick = (): void => {
    if (stopped) return
    if (typeof document !== 'undefined' && document.hidden) return
    void refreshSystemStatus()
  }
  const startTimer = (): void => {
    if (stopped || timer !== null) return
    timer = window.setInterval(tick, intervalMs)
  }
  const stopTimer = (): void => {
    if (timer !== null) {
      window.clearInterval(timer)
      timer = null
    }
  }
  const onVisibility = (): void => {
    if (typeof document === 'undefined') return
    if (document.hidden) {
      stopTimer()
    } else {
      startTimer()
      tick()
    }
  }

  startTimer()
  tick()
  if (typeof document !== 'undefined') {
    document.addEventListener('visibilitychange', onVisibility)
  }
  return () => {
    stopped = true
    stopTimer()
    if (typeof document !== 'undefined') {
      document.removeEventListener('visibilitychange', onVisibility)
    }
  }
}
