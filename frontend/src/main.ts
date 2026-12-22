import ElementPlus from 'element-plus'
import zhCn from 'element-plus/es/locale/lang/zh-cn'
import { createApp } from 'vue'

import 'element-plus/dist/index.css'
import '@/styles/tokens.css'
import '@/styles/base.css'

import { setApiHooks } from '@/api/client'
import App from './App.vue'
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

const app = createApp(App)
app.use(ElementPlus, { locale: zhCn })
app.use(router)
app.mount('#app')
