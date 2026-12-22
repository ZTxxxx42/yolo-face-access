<script setup lang="ts">
/**
 * 登录页：用户名/口令登录。
 * - 成功后按 must_change_password 决定进入强制改密页或 redirect 目标；
 * - invalid_credentials、too_many_login_attempts（倒计时）友好提示。
 */
import { ElMessage } from 'element-plus'
import { computed, onBeforeUnmount, reactive, ref } from 'vue'
import { useRoute, useRouter } from 'vue-router'

import AuthShell from '@/components/AuthShell.vue'
import { login } from '@/stores/auth'
import { describeError, friendlyMessage, isApiError, retryAfterSeconds } from '@/utils/errors'
import { safeRedirect } from '@/utils/query'

const route = useRoute()
const router = useRouter()

const form = reactive({
  username: '',
  password: '',
})

const errors = reactive({
  username: '',
  password: '',
})

const formError = ref('')
const submitting = ref(false)
const lockedSeconds = ref(0)
let lockTimer: ReturnType<typeof setInterval> | null = null

const lockMessage = computed(() =>
  lockedSeconds.value > 0 ? `登录失败次数过多，请在 ${lockedSeconds.value} 秒后重试` : '',
)

const submitDisabled = computed(() => submitting.value || lockedSeconds.value > 0)

function clearLockTimer(): void {
  if (lockTimer !== null) {
    clearInterval(lockTimer)
    lockTimer = null
  }
}

function startLock(seconds: number): void {
  clearLockTimer()
  lockedSeconds.value = Math.max(1, Math.ceil(seconds))
  lockTimer = setInterval(() => {
    lockedSeconds.value -= 1
    if (lockedSeconds.value <= 0) {
      lockedSeconds.value = 0
      clearLockTimer()
      formError.value = ''
    }
  }, 1000)
}

function validate(): boolean {
  errors.username = form.username.trim() ? '' : '请输入用户名'
  errors.password = form.password ? '' : '请输入口令'
  return !errors.username && !errors.password
}

async function submit(): Promise<void> {
  if (submitDisabled.value) return
  formError.value = ''
  if (!validate()) return
  submitting.value = true
  try {
    const user = await login(form.username.trim(), form.password)
    form.password = ''
    if (user.must_change_password) {
      ElMessage.warning('首次登录或口令已被重置，请先修改口令')
      await router.replace('/change-password')
    } else {
      await router.replace(safeRedirect(route.query.redirect))
    }
  } catch (error) {
    if (isApiError(error)) {
      if (error.code === 'too_many_login_attempts') {
        const seconds = retryAfterSeconds(error)
        if (seconds !== null) {
          startLock(seconds)
          formError.value = ''
        } else {
          formError.value = friendlyMessage(error)
        }
      } else if (error.code === 'invalid_credentials') {
        formError.value = '用户名或口令错误，请检查后重试'
        form.password = ''
      } else {
        formError.value = describeError(error, '登录失败，请稍后重试')
      }
    } else {
      formError.value = describeError(error, '登录失败，请稍后重试')
    }
  } finally {
    submitting.value = false
  }
}

onBeforeUnmount(clearLockTimer)
</script>

<template>
  <AuthShell>
    <div class="login">
      <div class="login__head">
        <p class="login__eyebrow">管理员登录</p>
        <h2 class="login__title">欢迎回来</h2>
        <p class="login__desc">请使用管理员账号登录门禁值守台。</p>
      </div>

      <form class="login__form" novalidate @submit.prevent="submit">
        <div class="lfield">
          <label class="lfield__label" for="login-username">用户名</label>
          <el-input
            id="login-username"
            v-model="form.username"
            size="large"
            autocomplete="username"
            placeholder="请输入用户名"
            :disabled="submitting || lockedSeconds > 0"
            :class="{ 'is-invalid': errors.username }"
            @input="errors.username = ''; formError = ''"
          />
          <p v-if="errors.username" class="lfield__error" role="alert">{{ errors.username }}</p>
        </div>

        <div class="lfield">
          <label class="lfield__label" for="login-password">口令</label>
          <el-input
            id="login-password"
            v-model="form.password"
            type="password"
            show-password
            size="large"
            autocomplete="current-password"
            placeholder="请输入口令"
            :disabled="submitting || lockedSeconds > 0"
            :class="{ 'is-invalid': errors.password }"
            @input="errors.password = ''; formError = ''"
          />
          <p v-if="errors.password" class="lfield__error" role="alert">{{ errors.password }}</p>
        </div>

        <div v-if="lockMessage" class="login__alert login__alert--locked" role="alert" aria-live="polite">
          <svg viewBox="0 0 20 20" width="16" height="16" aria-hidden="true">
            <rect x="4.5" y="9" width="11" height="8" rx="1.6" fill="none" stroke="currentColor" stroke-width="1.6" />
            <path d="M7 9V6.8a3 3 0 0 1 6 0V9" fill="none" stroke="currentColor" stroke-width="1.6" />
            <circle cx="10" cy="13" r="1.1" fill="currentColor" />
          </svg>
          <span>
            {{ lockMessage }}
            <span class="login__count mono">{{ lockedSeconds }}s</span>
          </span>
        </div>
        <div v-else-if="formError" class="login__alert" role="alert">
          <svg viewBox="0 0 20 20" width="16" height="16" aria-hidden="true">
            <circle cx="10" cy="10" r="8" fill="none" stroke="currentColor" stroke-width="1.6" />
            <path d="M10 6v5" stroke="currentColor" stroke-width="1.8" stroke-linecap="round" />
            <circle cx="10" cy="14" r="1" fill="currentColor" />
          </svg>
          <span>{{ formError }}</span>
        </div>

        <el-button
          type="primary"
          size="large"
          native-type="submit"
          class="login__submit"
          :loading="submitting"
          :disabled="submitDisabled"
        >
          {{ lockedSeconds > 0 ? `${lockedSeconds} 秒后可重试` : submitting ? '正在登录…' : '登录' }}
        </el-button>
      </form>

      <div class="login__tips">
        <span class="login__tips-dot" aria-hidden="true" />
        <span>连续登录失败会触发临时锁定；首次登录或口令被重置后需先修改口令。</span>
      </div>
    </div>
  </AuthShell>
</template>

<style scoped>
.login {
  background: var(--fa-surface);
  border: 1px solid var(--fa-border);
  border-radius: var(--fa-radius-lg);
  padding: 30px 30px 24px;
  box-shadow: var(--fa-shadow-md);
}

.login__head {
  margin-bottom: 22px;
}

.login__eyebrow {
  margin: 0 0 6px;
  font-family: var(--fa-font-mono);
  font-size: 11px;
  letter-spacing: 0.18em;
  color: var(--fa-teal-600);
  font-weight: 600;
}

.login__title {
  margin: 0;
  font-size: 23px;
  font-weight: 700;
  color: var(--fa-ink-900);
  letter-spacing: 0.02em;
}

.login__desc {
  margin: 6px 0 0;
  font-size: 13px;
  color: var(--fa-ink-500);
}

.login__form {
  display: flex;
  flex-direction: column;
  gap: 14px;
}

.lfield {
  display: flex;
  flex-direction: column;
  gap: 6px;
}

.lfield__label {
  font-size: 13px;
  font-weight: 600;
  color: var(--fa-ink-700);
}

.lfield__error {
  margin: 0;
  font-size: 12px;
  color: var(--fa-red-600);
}

.lfield :deep(.is-invalid .el-input__wrapper) {
  box-shadow: 0 0 0 1px var(--fa-red-500) inset;
}

.login__alert {
  display: flex;
  align-items: flex-start;
  gap: 8px;
  padding: 10px 12px;
  border-radius: var(--fa-radius);
  border: 1px solid rgba(184, 58, 51, 0.28);
  background: var(--fa-red-100);
  color: var(--fa-red-700);
  font-size: 13px;
  line-height: 1.5;
}

.login__alert svg {
  flex: none;
  margin-top: 1px;
}

.login__alert--locked {
  border-color: rgba(217, 142, 43, 0.36);
  background: var(--fa-amber-100);
  color: var(--fa-amber-700);
  align-items: center;
}

.login__count {
  display: inline-block;
  min-width: 30px;
  margin-left: 4px;
  font-weight: 700;
  font-variant-numeric: tabular-nums;
}

.login__submit {
  width: 100%;
  margin-top: 4px;
  height: 42px;
  font-size: 15px;
  letter-spacing: 0.1em;
}

.login__tips {
  display: flex;
  align-items: flex-start;
  gap: 8px;
  margin-top: 18px;
  padding-top: 14px;
  border-top: 1px solid var(--fa-border);
  font-size: 12px;
  color: var(--fa-ink-400);
  line-height: 1.5;
}

.login__tips-dot {
  width: 6px;
  height: 6px;
  border-radius: 50%;
  background: var(--fa-teal-500);
  flex: none;
  margin-top: 5px;
}
</style>
