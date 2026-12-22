import { createApp } from 'vue'

import { setApiHooks } from '@/api/client'
import App from './App.vue'
// 注意顺序：App.vue 会按需引入 Element Plus 基础样式（内含默认 :root 主题变量），
// 因此主题覆盖 tokens.css 必须放在 App 之后，保证自定义色板最终生效。
import '@/styles/tokens.css'
import '@/styles/base.css'
import router from './router'
import { authState, clearUser } from '@/stores/auth'
import { resetSystemState } from '@/stores/system'

// 全局 API 钩子：401 清状态回登录页；403 password_change_required 强制跳改密页。
setApiHooks({
  onUnauthorized: () => {
    const current = router.currentRoute.value
    const hadUser = authState.user !== null
    clearUser()
    resetSystemState()
    // 登录页上的 401（如口令错误）由页面自行提示，不触发跳转
    if (current.meta.public) return
    // 首次恢复登录态时的 401 由路由守卫负责重定向
    if (!hadUser) {
      if (!authState.resolved) return
      void router.replace({ path: '/login' })
      return
    }
    const redirect = current.fullPath && current.fullPath !== '/' ? current.fullPath : undefined
    void router.replace({ path: '/login', query: redirect ? { redirect } : {} })
  },
  onPasswordChangeRequired: () => {
    if (authState.user) authState.user.must_change_password = true
    if (router.currentRoute.value.path !== '/change-password') {
      void router.replace({ path: '/change-password' })
    }
  },
})

// Element Plus 组件与 API 由 Vite 插件按需自动引入（见 vite.config.ts），
// 不再全量 app.use(ElementPlus) / 引入 index.css；中文 locale 由 App.vue 的 el-config-provider 提供。
const app = createApp(App)
app.use(router)
app.mount('#app')
