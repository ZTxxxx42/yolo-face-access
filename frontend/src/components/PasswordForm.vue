<script setup lang="ts">
/**
 * 修改口令表单（强制改密页与顶栏「修改口令」弹窗共用）。
 * 客户端前置校验：旧口令必填、新口令 ≥10 字符、不得与旧口令相同、两次输入一致；
 * 服务端字段错误（invalid_old_password / password_too_short / password_unchanged）映射回对应输入框。
 */
import { reactive, ref } from 'vue'

import { changePassword } from '@/stores/auth'
import { ApiError, describeError, isApiError } from '@/utils/errors'

const props = withDefaults(
  defineProps<{
    submitLabel?: string
    showCancel?: boolean
    disabled?: boolean
  }>(),
  { submitLabel: '保存新口令', showCancel: false, disabled: false },
)

const emit = defineEmits<{
  success: []
  cancel: []
}>()

const MIN_LENGTH = 10

const form = reactive({
  oldPassword: '',
  newPassword: '',
  confirmPassword: '',
})

const errors = reactive({
  oldPassword: '',
  newPassword: '',
  confirmPassword: '',
})

const formError = ref('')
const submitting = ref(false)
const oldInput = ref<{ focus: () => void } | null>(null)

function clearErrors(): void {
  errors.oldPassword = ''
  errors.newPassword = ''
  errors.confirmPassword = ''
  formError.value = ''
}

function validate(): boolean {
  clearErrors()
  if (!form.oldPassword) errors.oldPassword = '请输入当前口令'
  if (!form.newPassword) {
    errors.newPassword = '请输入新口令'
  } else if (form.newPassword.length < MIN_LENGTH) {
    errors.newPassword = `新口令长度不能少于 ${MIN_LENGTH} 个字符`
  } else if (form.oldPassword && form.newPassword === form.oldPassword) {
    errors.newPassword = '新口令不能与旧口令相同'
  }
  if (!form.confirmPassword) {
    errors.confirmPassword = '请再次输入新口令'
  } else if (form.confirmPassword !== form.newPassword) {
    errors.confirmPassword = '两次输入的新口令不一致'
  }
  return !errors.oldPassword && !errors.newPassword && !errors.confirmPassword
}

function applyServerFields(error: ApiError): void {
  const fields = error.fields
  if (fields.old_password) errors.oldPassword = fields.old_password
  if (fields.new_password) errors.newPassword = fields.new_password
  for (const [key, message] of Object.entries(fields)) {
    if (key === 'old_password' || key === 'new_password') continue
    formError.value = formError.value || message
  }
  if (error.code === 'password_too_short' && !errors.newPassword) {
    const minLength = error.details?.min_length
    errors.newPassword =
      typeof minLength === 'number'
        ? `新口令长度不能少于 ${minLength} 个字符`
        : `新口令长度不能少于 ${MIN_LENGTH} 个字符`
  }
  if (error.code === 'password_unchanged' && !errors.newPassword) {
    errors.newPassword = '新口令不能与旧口令相同'
  }
}

async function submit(): Promise<void> {
  if (submitting.value) return
  if (!validate()) return
  submitting.value = true
  try {
    await changePassword(form.oldPassword, form.newPassword)
    form.oldPassword = ''
    form.newPassword = ''
    form.confirmPassword = ''
    emit('success')
  } catch (error) {
    if (isApiError(error)) {
      if (error.code === 'invalid_old_password' || error.fields.old_password) {
        applyServerFields(error)
        oldInput.value?.focus()
      } else if (
        error.code === 'password_too_short' ||
        error.code === 'password_unchanged' ||
        error.fields.new_password
      ) {
        applyServerFields(error)
      } else {
        formError.value = describeError(error, '修改口令失败，请稍后重试')
      }
    } else {
      formError.value = describeError(error, '修改口令失败，请稍后重试')
    }
  } finally {
    submitting.value = false
  }
}

defineExpose({ submit })
</script>

<template>
  <form class="pwd-form" novalidate @submit.prevent="submit">
    <div class="field">
      <label class="field__label" for="pwd-old">当前口令</label>
      <el-input
        id="pwd-old"
        ref="oldInput"
        v-model="form.oldPassword"
        type="password"
        show-password
        autocomplete="current-password"
        placeholder="请输入当前口令"
        size="large"
        :disabled="submitting || props.disabled"
        :class="{ 'is-invalid': errors.oldPassword }"
        @input="errors.oldPassword = ''; formError = ''"
      />
      <p v-if="errors.oldPassword" class="field__error" role="alert">{{ errors.oldPassword }}</p>
    </div>

    <div class="field">
      <label class="field__label" for="pwd-new">新口令</label>
      <el-input
        id="pwd-new"
        v-model="form.newPassword"
        type="password"
        show-password
        autocomplete="new-password"
        :placeholder="`至少 ${MIN_LENGTH} 个字符，且不能与当前口令相同`"
        size="large"
        :disabled="submitting || props.disabled"
        :class="{ 'is-invalid': errors.newPassword }"
        @input="errors.newPassword = ''; formError = ''"
      />
      <p v-if="errors.newPassword" class="field__error" role="alert">{{ errors.newPassword }}</p>
      <p v-else class="field__hint">
        已输入 {{ form.newPassword.length }} / {{ MIN_LENGTH }} 个字符
      </p>
    </div>

    <div class="field">
      <label class="field__label" for="pwd-confirm">确认新口令</label>
      <el-input
        id="pwd-confirm"
        v-model="form.confirmPassword"
        type="password"
        show-password
        autocomplete="new-password"
        placeholder="请再次输入新口令"
        size="large"
        :disabled="submitting || props.disabled"
        :class="{ 'is-invalid': errors.confirmPassword }"
        @input="errors.confirmPassword = ''; formError = ''"
        @keyup.enter="submit"
      />
      <p v-if="errors.confirmPassword" class="field__error" role="alert">
        {{ errors.confirmPassword }}
      </p>
    </div>

    <div v-if="formError" class="form-alert" role="alert">
      <svg viewBox="0 0 20 20" width="16" height="16" aria-hidden="true" class="form-alert__icon">
        <circle cx="10" cy="10" r="8" fill="none" stroke="currentColor" stroke-width="1.6" />
        <path d="M10 6v5" stroke="currentColor" stroke-width="1.8" stroke-linecap="round" />
        <circle cx="10" cy="14" r="1" fill="currentColor" />
      </svg>
      <span>{{ formError }}</span>
    </div>

    <div class="pwd-form__actions">
      <el-button
        v-if="props.showCancel"
        size="large"
        :disabled="submitting"
        @click="emit('cancel')"
      >
        取消
      </el-button>
      <el-button
        type="primary"
        size="large"
        native-type="submit"
        :loading="submitting"
        :disabled="props.disabled"
        class="pwd-form__submit"
      >
        {{ submitting ? '正在保存…' : props.submitLabel }}
      </el-button>
    </div>
    <p class="pwd-form__foot">修改成功后，其他已登录会话将被撤销。</p>
  </form>
</template>

<style scoped>
.pwd-form {
  display: flex;
  flex-direction: column;
  gap: 16px;
}

.field {
  display: flex;
  flex-direction: column;
  gap: 6px;
}

.field__label {
  font-size: 13px;
  font-weight: 600;
  color: var(--fa-ink-700);
}

.field__error {
  margin: 0;
  font-size: 12px;
  color: var(--fa-red-600);
  line-height: 1.4;
}

.field__hint {
  margin: 0;
  font-size: 12px;
  color: var(--fa-ink-400);
}

.field :deep(.is-invalid .el-input__wrapper) {
  box-shadow: 0 0 0 1px var(--fa-red-500) inset;
}

.form-alert {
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

.form-alert__icon {
  flex: none;
  margin-top: 1px;
}

.pwd-form__actions {
  display: flex;
  justify-content: flex-end;
  gap: 10px;
  margin-top: 4px;
}

.pwd-form__actions :deep(.el-button + .el-button) {
  margin-left: 0;
}

.pwd-form__submit {
  flex: 1;
}

.pwd-form__actions:has(> :first-child:nth-last-child(2)) .pwd-form__submit {
  flex: none;
  min-width: 132px;
}

.pwd-form__foot {
  margin: -4px 0 0;
  font-size: 12px;
  color: var(--fa-ink-400);
  text-align: center;
}
</style>
