<script setup lang="ts">
/** 顶栏「修改口令」弹窗：包裹 PasswordForm（关闭时销毁，避免残留输入）。 */
import { ElMessage } from 'element-plus'

import { authState } from '@/stores/auth'

import PasswordForm from './PasswordForm.vue'

const visible = defineModel<boolean>({ default: false })

function onSuccess(): void {
  visible.value = false
  ElMessage.success('口令已修改')
}
</script>

<template>
  <el-dialog
    v-model="visible"
    title="修改口令"
    width="440px"
    :close-on-click-modal="false"
    destroy-on-close
    append-to-body
  >
    <p class="pwd-dialog__desc">
      当前账号：<span class="mono pwd-dialog__user">{{ authState.user?.username ?? '—' }}</span>
    </p>
    <PasswordForm show-cancel submit-label="确认修改" @success="onSuccess" @cancel="visible = false" />
  </el-dialog>
</template>

<style scoped>
.pwd-dialog__desc {
  margin: 0 0 14px;
  font-size: 13px;
  color: var(--fa-ink-500);
}

.pwd-dialog__user {
  color: var(--fa-ink-900);
  font-weight: 600;
}
</style>
