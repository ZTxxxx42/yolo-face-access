<script setup lang="ts">
/**
 * 强制改密页：must_change_password=true 时，除本页与退出登录外不可访问其他页面（由全局守卫保证）。
 * 改密成功后刷新 /api/auth/me 状态并进入主界面。
 */
import { ElMessage } from 'element-plus'
import { computed, ref } from 'vue'
import { useRouter } from 'vue-router'

import AuthShell from '@/components/AuthShell.vue'
import PasswordForm from '@/components/PasswordForm.vue'
import { authState, logout } from '@/stores/auth'
import { resetSystemState } from '@/stores/system'
import { describeError } from '@/utils/errors'

const router = useRouter()

const username = computed(() => authState.user?.username ?? '—')
const mustChange = computed(() => authState.user?.must_change_password !== false)
const loggingOut = ref(false)

function onSuccess(): void {
  ElMessage.success('口令已修改，请使用新口令继续操作')
  void router.replace('/preview')
}

async function handleLogout(): Promise<void> {
  if (loggingOut.value) return
  loggingOut.value = true
  let warn = ''
  try {
    await logout()
  } catch (error) {
    warn = describeError(error, '网络异常')
  } finally {
    loggingOut.value = false
  }
  resetSystemState()
  if (warn) ElMessage.warning('已在本机退出登录')
  await router.replace('/login')
}
</script>

<template>
  <AuthShell>
    <div class="cp">
      <div class="cp__head">
        <p class="cp__eyebrow">账号安全</p>
        <h2 class="cp__title">修改口令</h2>
        <p class="cp__desc">
          当前账号 <span class="mono cp__user">{{ username }}</span>
        </p>
      </div>

      <div v-if="mustChange" class="cp__notice" role="status">
        <svg viewBox="0 0 20 20" width="16" height="16" aria-hidden="true">
          <path
            d="M10 2.8 17.2 15.6a1 1 0 0 1-.87 1.5H3.67a1 1 0 0 1-.87-1.5L10 2.8Z"
            fill="none"
            stroke="currentColor"
            stroke-width="1.6"
            stroke-linejoin="round"
          />
          <path d="M10 8v3.6" stroke="currentColor" stroke-width="1.8" stroke-linecap="round" />
          <circle cx="10" cy="14.1" r="1" fill="currentColor" />
        </svg>
        <span>首次登录或口令已被重置，必须修改口令后才能继续使用系统。</span>
      </div>

      <PasswordForm submit-label="修改口令并进入系统" @success="onSuccess" />

      <div class="cp__foot">
        <span>不是你本人的账号？</span>
        <el-button text size="small" :loading="loggingOut" class="cp__logout" @click="handleLogout">
          退出登录
        </el-button>
      </div>
    </div>
  </AuthShell>
</template>

<style scoped>
.cp {
  background: var(--fa-surface);
  border: 1px solid var(--fa-border);
  border-radius: var(--fa-radius-lg);
  padding: 30px 30px 22px;
  box-shadow: var(--fa-shadow-md);
}

.cp__head {
  margin-bottom: 18px;
}

.cp__eyebrow {
  margin: 0 0 6px;
  font-family: var(--fa-font-mono);
  font-size: 11px;
  letter-spacing: 0.18em;
  color: var(--fa-teal-600);
  font-weight: 600;
}

.cp__title {
  margin: 0;
  font-size: 23px;
  font-weight: 700;
  color: var(--fa-ink-900);
  letter-spacing: 0.02em;
}

.cp__desc {
  margin: 6px 0 0;
  font-size: 13px;
  color: var(--fa-ink-500);
}

.cp__user {
  color: var(--fa-ink-900);
  font-weight: 600;
}

.cp__notice {
  display: flex;
  align-items: flex-start;
  gap: 8px;
  margin-bottom: 18px;
  padding: 10px 12px;
  border-radius: var(--fa-radius);
  border: 1px solid rgba(217, 142, 43, 0.36);
  background: var(--fa-amber-100);
  color: var(--fa-amber-700);
  font-size: 13px;
  line-height: 1.5;
}

.cp__notice svg {
  flex: none;
  margin-top: 1px;
}

.cp__foot {
  display: flex;
  align-items: center;
  justify-content: center;
  gap: 4px;
  margin-top: 16px;
  padding-top: 14px;
  border-top: 1px solid var(--fa-border);
  font-size: 12px;
  color: var(--fa-ink-400);
}

.cp__logout {
  font-size: 12px;
}
</style>
