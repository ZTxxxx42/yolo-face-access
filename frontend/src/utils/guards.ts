/** 路由守卫纯函数：与 vue-router 解耦，便于单元测试。 */

export interface GuardUser {
  must_change_password: boolean
}

export interface GuardRouteMeta {
  /** 无需登录即可访问（仅登录页） */
  public?: boolean
  /** 强制改密期间仍允许访问（改密页） */
  passwordChangeAllowed?: boolean
}

export interface GuardLocation {
  path: string
  fullPath: string
  meta: GuardRouteMeta
}

export type GuardDecision = true | { path: string; query?: Record<string, string> }

/** 登录成功后的默认落点。 */
export function defaultPathFor(user: GuardUser | null): string {
  if (!user) return '/login'
  return user.must_change_password ? '/change-password' : '/preview'
}

/**
 * 导航决策：
 * - 未登录：仅 public 路由放行，其余跳 `/login?redirect=<原地址>`；
 * - 已登录且 must_change_password：仅改密页放行，其余（含首页、登录页）一律回改密页；
 * - 已登录且无需改密：登录页/改密页重定向到首页 `/preview`。
 */
export function resolveNavigation(to: GuardLocation, user: GuardUser | null): GuardDecision {
  if (!user) {
    if (to.meta.public) return true
    if (!to.fullPath || to.fullPath === '/' || to.path === '/') return { path: '/login' }
    return { path: '/login', query: { redirect: to.fullPath } }
  }
  if (user.must_change_password) {
    if (to.meta.passwordChangeAllowed) return true
    return { path: '/change-password' }
  }
  if (to.meta.public || to.meta.passwordChangeAllowed) {
    return { path: '/preview' }
  }
  return true
}
