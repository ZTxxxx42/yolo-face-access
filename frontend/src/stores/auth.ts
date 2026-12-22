/**
 * 认证状态：仅保存在内存（不写入 localStorage/sessionStorage）。
 * 刷新页面时由路由守卫调用 `refreshMe()` → `GET /api/auth/me` 恢复；会话 Cookie 由浏览器 HttpOnly 管理。
 */
import { reactive } from 'vue'

import * as authApi from '@/api/auth'
import type { AuthUser } from '@/types/api'
import { isApiError } from '@/utils/errors'

export interface AuthState {
  user: AuthUser | null
  /** 是否已向 /api/auth/me 确认过登录态 */
  resolved: boolean
  loading: boolean
}

export const authState = reactive<AuthState>({
  user: null,
  resolved: false,
  loading: false,
})

let inflight: Promise<AuthUser | null> | null = null

export function setUser(user: AuthUser): void {
  authState.user = user
  authState.resolved = true
}

export function clearUser(): void {
  authState.user = null
}

/** 恢复/刷新当前登录用户。401/403 视为未登录返回 null；网络类错误向上抛出。 */
export async function refreshMe(options: { force?: boolean } = {}): Promise<AuthUser | null> {
  if (inflight) return inflight
  if (authState.resolved && !options.force && authState.user) return authState.user
  authState.loading = true
  const task = (async (): Promise<AuthUser | null> => {
    try {
      const user = await authApi.fetchMe()
      authState.user = user
      return user
    } catch (error) {
      authState.user = null
      if (isApiError(error) && (error.status === 401 || error.status === 403)) return null
      throw error
    } finally {
      authState.resolved = true
      authState.loading = false
      inflight = null
    }
  })()
  inflight = task
  return task
}

export async function login(username: string, password: string): Promise<AuthUser> {
  const result = await authApi.login(username, password)
  const user: AuthUser = {
    username: result.username,
    must_change_password: Boolean(result.must_change_password),
  }
  authState.user = user
  authState.resolved = true
  return user
}

/** 退出登录：无论后端是否可达都清除本地状态；网络异常由调用方决定如何提示。 */
export async function logout(): Promise<void> {
  try {
    await authApi.logout()
  } finally {
    authState.user = null
    authState.resolved = true
  }
}

/**
 * 修改口令：成功后后端保留当前会话并撤销其他会话。
 * 随后刷新 /api/auth/me 以同步 must_change_password；若刷新失败则乐观清除该标志。
 */
export async function changePassword(oldPassword: string, newPassword: string): Promise<void> {
  await authApi.changePassword(oldPassword, newPassword)
  try {
    await refreshMe({ force: true })
  } catch {
    if (authState.user) {
      authState.user = { ...authState.user, must_change_password: false }
    }
  }
}
