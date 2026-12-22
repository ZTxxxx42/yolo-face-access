import type { AuthUser, LoginResult } from '@/types/api'

import { apiRequest } from './client'

export function login(username: string, password: string): Promise<LoginResult> {
  return apiRequest<LoginResult>('/api/auth/login', {
    method: 'POST',
    json: { username, password },
  })
}

/** 退出登录（无请求体，后端返回 204）。 */
export function logout(): Promise<void> {
  return apiRequest<void>('/api/auth/logout', { method: 'POST' })
}

export async function fetchMe(signal?: AbortSignal): Promise<AuthUser> {
  const data = await apiRequest<AuthUser>('/api/auth/me', { signal })
  return {
    username: data?.username ?? '',
    must_change_password: Boolean(data?.must_change_password),
    last_login_at: data?.last_login_at ?? null,
  }
}

export function changePassword(oldPassword: string, newPassword: string): Promise<void> {
  return apiRequest<void>('/api/auth/password', {
    method: 'POST',
    json: { old_password: oldPassword, new_password: newPassword },
  })
}
