import {
  createRouter,
  createWebHistory,
  type RouteLocationNormalized,
  type RouteRecordRaw,
} from 'vue-router'

import { authState, clearUser, refreshMe } from '@/stores/auth'
import { resolveNavigation } from '@/utils/guards'

declare module 'vue-router' {
  interface RouteMeta {
    title?: string
    /** 无需登录即可访问（仅登录页） */
    public?: boolean
    /** 强制改密期间仍可访问（仅改密页） */
    passwordChangeAllowed?: boolean
  }
}

const routes: RouteRecordRaw[] = [
  {
    path: '/login',
    name: 'login',
    component: () => import('@/views/LoginView.vue'),
    meta: { title: '登录', public: true },
  },
  {
    path: '/change-password',
    name: 'change-password',
    component: () => import('@/views/ChangePasswordView.vue'),
    meta: { title: '修改口令', passwordChangeAllowed: true },
  },
  {
    path: '/',
    component: () => import('@/layouts/AppLayout.vue'),
    redirect: '/preview',
    children: [
      {
        path: 'preview',
        name: 'preview',
        component: () => import('@/views/PreviewView.vue'),
        meta: { title: '实时预览' },
      },
      {
        path: 'persons',
        name: 'persons',
        component: () => import('@/views/PersonsView.vue'),
        meta: { title: '人员管理' },
      },
      {
        path: 'persons/:id',
        name: 'person-detail',
        component: () => import('@/views/PersonDetailView.vue'),
        meta: { title: '人员详情' },
      },
      {
        path: 'events',
        name: 'events',
        component: () => import('@/views/EventsView.vue'),
        meta: { title: '通行记录' },
      },
      {
        path: 'status',
        name: 'status',
        component: () => import('@/views/SystemStatusView.vue'),
        meta: { title: '系统状态' },
      },
    ],
  },
  {
    path: '/:pathMatch(.*)*',
    name: 'not-found',
    component: () => import('@/views/NotFoundView.vue'),
    meta: { title: '页面不存在' },
  },
]

const router = createRouter({
  history: createWebHistory(),
  routes,
  scrollBehavior(_to, _from, savedPosition) {
    return savedPosition ?? { top: 0 }
  },
})

function toGuardLocation(to: RouteLocationNormalized) {
  return {
    path: to.path,
    fullPath: to.fullPath,
    meta: {
      public: Boolean(to.meta.public),
      passwordChangeAllowed: Boolean(to.meta.passwordChangeAllowed),
    },
  }
}

router.beforeEach(async (to) => {
  if (!authState.resolved) {
    try {
      await refreshMe()
    } catch {
      // 后端不可达或网络异常：按未登录处理，登录页会在提交时给出网络错误提示
      clearUser()
    }
  }
  return resolveNavigation(toGuardLocation(to), authState.user)
})

router.afterEach((to) => {
  const base = '门禁值守台'
  document.title = to.meta.title ? `${to.meta.title} · ${base}` : base
})

export default router
