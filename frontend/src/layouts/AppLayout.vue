<script setup lang="ts">
/**
 * 主布局：左侧深青导航栏 + 顶栏（页面标题、推理健康状态、当前用户、修改口令、退出登录）。
 * 挂载期间以 5s 间隔轮询系统状态（页面隐藏时暂停），用于顶栏推理健康指示。
 */
import { Odometer, SwitchButton, Tickets, User, VideoCamera } from '@element-plus/icons-vue'
import { ElMessage, ElMessageBox } from 'element-plus'
import { computed, onBeforeUnmount, onMounted, ref } from 'vue'
import { useRoute, useRouter } from 'vue-router'

import PasswordDialog from '@/components/PasswordDialog.vue'
import StatusPill from '@/components/StatusPill.vue'
import { authState, logout } from '@/stores/auth'
import { resetSystemState, startSystemPolling, systemState } from '@/stores/system'
import { describeError } from '@/utils/errors'

const route = useRoute()
const router = useRouter()

const NAV_ITEMS = [
  { to: '/preview', label: '实时预览', icon: VideoCamera },
  { to: '/persons', label: '人员管理', icon: User },
  { to: '/events', label: '通行记录', icon: Tickets },
  { to: '/status', label: '系统状态', icon: Odometer },
] as const

const passwordDialogVisible = ref(false)
const loggingOut = ref(false)

let stopPolling: (() => void) | null = null

const pageTitle = computed(() => route.meta.title ?? '门禁值守台')
const username = computed(() => authState.user?.username ?? '—')

const inference = computed(() => {
  const status = systemState.status
  if (!status || !status.inference) return { tone: 'neutral' as const, label: '推理状态未知', dot: false }
  if (status.inference.reachable) return { tone: 'ok' as const, label: '推理在线', dot: true }
  return { tone: 'bad' as const, label: '推理离线', dot: true }
})

const webVersion = computed(() => {
  const version = systemState.status?.web?.version
  return typeof version === 'string' && version ? `v${version.replace(/^v/i, '')}` : ''
})

function isActive(to: string): boolean {
  return route.path === to || route.path.startsWith(`${to}/`)
}

async function handleLogout(): Promise<void> {
  if (loggingOut.value) return
  try {
    await ElMessageBox.confirm('退出后需要重新输入用户名和口令登录，确定退出吗？', '退出登录', {
      confirmButtonText: '退出登录',
      cancelButtonText: '取消',
      type: 'warning',
      distinguishCancelAndClose: true,
    })
  } catch {
    return
  }
  loggingOut.value = true
  let networkWarning = ''
  try {
    await logout()
  } catch (error) {
    networkWarning = describeError(error, '网络异常')
  } finally {
    loggingOut.value = false
  }
  stopPolling?.()
  stopPolling = null
  resetSystemState()
  if (networkWarning) {
    ElMessage.warning(`已在本机退出登录（${networkWarning}，服务端会话可能仍有效）`)
  } else {
    ElMessage.success('已退出登录')
  }
  await router.replace('/login')
}

onMounted(() => {
  stopPolling = startSystemPolling()
})

onBeforeUnmount(() => {
  stopPolling?.()
  stopPolling = null
})
</script>

<template>
  <div class="layout">
    <aside class="sidebar" aria-label="主导航">
      <div class="sidebar__brand">
        <span class="sidebar__logo" aria-hidden="true">
          <svg viewBox="0 0 40 40" width="30" height="30">
            <rect width="40" height="40" rx="9" fill="#123A42" />
            <g fill="none" stroke="#7CC4C8" stroke-width="2.2" stroke-linecap="round">
              <path d="M10 15v-3.5A1.5 1.5 0 0 1 11.5 10H15" />
              <path d="M25 10h3.5a1.5 1.5 0 0 1 1.5 1.5V15" />
              <path d="M30 25v3.5a1.5 1.5 0 0 1-1.5 1.5H25" />
              <path d="M15 30h-3.5A1.5 1.5 0 0 1 10 28.5V25" />
            </g>
            <circle cx="20" cy="18" r="4.2" fill="#D98E2B" />
            <path
              d="M13.2 29c1-3.8 3.6-5.7 6.8-5.7s5.8 1.9 6.8 5.7"
              fill="none"
              stroke="#D98E2B"
              stroke-width="2.6"
              stroke-linecap="round"
            />
          </svg>
        </span>
        <div class="sidebar__brand-text">
          <span class="sidebar__name">门禁值守台</span>
          <span class="sidebar__sub">FACE ACCESS</span>
        </div>
      </div>

      <nav class="sidebar__nav">
        <RouterLink
          v-for="item in NAV_ITEMS"
          :key="item.to"
          :to="item.to"
          class="nav-item"
          :class="{ 'is-active': isActive(item.to) }"
          :aria-current="isActive(item.to) ? 'page' : undefined"
        >
          <el-icon class="nav-item__icon" :size="17">
            <component :is="item.icon" />
          </el-icon>
          <span class="nav-item__label">{{ item.label }}</span>
          <span class="nav-item__marker" aria-hidden="true" />
        </RouterLink>
      </nav>

      <div class="sidebar__foot">
        <span class="sidebar__status-dot" aria-hidden="true" />
        <span>本机部署</span>
        <span v-if="webVersion" class="sidebar__version mono">{{ webVersion }}</span>
      </div>
    </aside>

    <div class="main">
      <header class="topbar">
        <div class="topbar__title-wrap">
          <h1 class="topbar__title">{{ pageTitle }}</h1>
        </div>

        <div class="topbar__right">
          <RouterLink to="/status" class="topbar__health" title="查看系统状态">
            <StatusPill :tone="inference.tone" :dot="inference.dot" size="sm">
              {{ inference.label }}
            </StatusPill>
          </RouterLink>

          <span class="topbar__divider" aria-hidden="true" />

          <span class="topbar__user" :title="`当前用户：${username}`">
            <span class="topbar__avatar" aria-hidden="true">{{ username.slice(0, 1).toUpperCase() }}</span>
            <span class="topbar__username">{{ username }}</span>
          </span>

          <el-button text size="small" class="topbar__btn" @click="passwordDialogVisible = true">
            <el-icon :size="14"><Key /></el-icon>
            <span>修改口令</span>
          </el-button>
          <el-button
            text
            size="small"
            class="topbar__btn topbar__btn--danger"
            :loading="loggingOut"
            @click="handleLogout"
          >
            <el-icon v-if="!loggingOut" :size="14"><SwitchButton /></el-icon>
            <span>退出登录</span>
          </el-button>
        </div>
      </header>

      <main class="content">
        <RouterView v-slot="{ Component, route: childRoute }">
          <component :is="Component" :key="childRoute.path" />
        </RouterView>
      </main>
    </div>

    <PasswordDialog v-model="passwordDialogVisible" />
  </div>
</template>

<style scoped>
.layout {
  display: flex;
  height: 100vh;
  min-width: 1024px;
  background: var(--fa-paper);
  overflow: hidden;
}

/* ---------- 侧栏 ---------- */
.sidebar {
  width: var(--fa-sidebar-width);
  flex: none;
  display: flex;
  flex-direction: column;
  background: linear-gradient(180deg, var(--fa-teal-900) 0%, var(--fa-teal-950) 100%);
  color: var(--fa-sidebar-text);
  border-right: 1px solid rgba(0, 0, 0, 0.25);
}

.sidebar__brand {
  display: flex;
  align-items: center;
  gap: 10px;
  height: var(--fa-topbar-height);
  padding: 0 16px;
  border-bottom: 1px solid rgba(124, 196, 200, 0.1);
  flex: none;
}

.sidebar__logo {
  display: inline-flex;
  flex: none;
}

.sidebar__brand-text {
  display: flex;
  flex-direction: column;
  line-height: 1.2;
  min-width: 0;
}

.sidebar__name {
  font-size: 15px;
  font-weight: 700;
  letter-spacing: 0.08em;
  color: #f1faf9;
  white-space: nowrap;
}

.sidebar__sub {
  font-family: var(--fa-font-mono);
  font-size: 9px;
  letter-spacing: 0.2em;
  color: var(--fa-teal-300);
  margin-top: 2px;
}

.sidebar__nav {
  display: flex;
  flex-direction: column;
  gap: 2px;
  padding: 14px 10px;
  flex: 1;
  overflow-y: auto;
}

.nav-item {
  position: relative;
  display: flex;
  align-items: center;
  gap: 10px;
  height: 40px;
  padding: 0 12px;
  border-radius: 6px;
  color: var(--fa-sidebar-text);
  font-size: 14px;
  font-weight: 500;
  text-decoration: none;
  transition:
    background var(--fa-dur) var(--fa-ease),
    color var(--fa-dur) var(--fa-ease);
}

.nav-item:hover {
  background: rgba(124, 196, 200, 0.1);
  color: #ffffff;
}

.nav-item.is-active {
  background: rgba(95, 194, 199, 0.18);
  color: #ffffff;
  font-weight: 600;
}

.nav-item.is-active .nav-item__icon {
  color: var(--fa-teal-300);
}

.nav-item__marker {
  position: absolute;
  left: 0;
  top: 10px;
  bottom: 10px;
  width: 3px;
  border-radius: 0 2px 2px 0;
  background: var(--fa-amber-500);
  opacity: 0;
  transition: opacity var(--fa-dur) var(--fa-ease);
}

.nav-item.is-active .nav-item__marker {
  opacity: 1;
}

.nav-item__icon {
  flex: none;
  color: var(--fa-sidebar-text-dim);
}

.nav-item__label {
  letter-spacing: 0.04em;
}

.sidebar__foot {
  display: flex;
  align-items: center;
  gap: 6px;
  padding: 12px 16px;
  border-top: 1px solid rgba(124, 196, 200, 0.1);
  font-size: 12px;
  color: var(--fa-sidebar-text-dim);
  flex: none;
}

.sidebar__status-dot {
  width: 6px;
  height: 6px;
  border-radius: 50%;
  background: var(--fa-teal-300);
  flex: none;
}

.sidebar__version {
  margin-left: auto;
  font-size: 11px;
  color: var(--fa-teal-300);
}

/* ---------- 主区 ---------- */
.main {
  flex: 1;
  min-width: 0;
  display: flex;
  flex-direction: column;
}

.topbar {
  height: var(--fa-topbar-height);
  flex: none;
  display: flex;
  align-items: center;
  justify-content: space-between;
  gap: 16px;
  padding: 0 22px;
  background: var(--fa-surface);
  border-bottom: 1px solid var(--fa-border);
}

.topbar__title-wrap {
  min-width: 0;
}

.topbar__title {
  margin: 0;
  font-size: 17px;
  font-weight: 700;
  letter-spacing: 0.03em;
  color: var(--fa-ink-900);
  white-space: nowrap;
}

.topbar__right {
  display: flex;
  align-items: center;
  gap: 8px;
  flex: none;
}

.topbar__health {
  text-decoration: none;
  border-radius: 999px;
}

.topbar__divider {
  width: 1px;
  height: 18px;
  background: var(--fa-border);
  margin: 0 4px;
}

.topbar__user {
  display: inline-flex;
  align-items: center;
  gap: 7px;
  max-width: 180px;
  margin-right: 2px;
}

.topbar__avatar {
  width: 26px;
  height: 26px;
  border-radius: 50%;
  background: var(--fa-teal-050);
  border: 1px solid rgba(31, 111, 120, 0.25);
  color: var(--fa-teal-700);
  font-size: 12px;
  font-weight: 700;
  display: inline-flex;
  align-items: center;
  justify-content: center;
  flex: none;
}

.topbar__username {
  font-size: 13px;
  font-weight: 600;
  color: var(--fa-ink-900);
  overflow: hidden;
  text-overflow: ellipsis;
  white-space: nowrap;
}

.topbar__btn {
  color: var(--fa-ink-700);
  font-weight: 500;
  height: 30px;
  padding: 0 8px;
  gap: 4px;
}

.topbar__btn:hover {
  color: var(--fa-teal-600);
  background: var(--fa-teal-050);
}

.topbar__btn--danger:hover {
  color: var(--fa-red-600);
  background: var(--fa-red-100);
}

.content {
  flex: 1;
  min-height: 0;
  overflow: auto;
  padding: 20px 24px 28px;
}

@media (prefers-reduced-motion: reduce) {
  .nav-item,
  .nav-item__marker {
    transition: none;
  }
}
</style>
