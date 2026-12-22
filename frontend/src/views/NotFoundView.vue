<script setup lang="ts">
import { Back, House } from '@element-plus/icons-vue'
import { useRoute, useRouter } from 'vue-router'

const route = useRoute()
const router = useRouter()

function goHome(): void {
  void router.replace('/preview')
}

function goBack(): void {
  if (window.history.length > 1) {
    router.back()
  } else {
    goHome()
  }
}
</script>

<template>
  <div class="notfound">
    <div class="notfound__card">
      <div class="notfound__code mono" aria-hidden="true">404</div>
      <h1 class="notfound__title">页面不存在</h1>
      <p class="notfound__desc">
        未找到地址 <code class="mono">{{ route.fullPath }}</code> 对应的页面。可能是链接已失效或输入有误。
      </p>
      <div class="notfound__actions">
        <el-button :icon="Back" @click="goBack">返回上一页</el-button>
        <el-button type="primary" :icon="House" @click="goHome">回到实时预览</el-button>
      </div>
    </div>
  </div>
</template>

<style scoped>
.notfound {
  min-height: 100vh;
  display: flex;
  align-items: center;
  justify-content: center;
  padding: 24px;
  background:
    radial-gradient(900px 520px at 12% -10%, rgba(31, 111, 120, 0.14), transparent 62%),
    var(--fa-paper);
}

.notfound__card {
  width: 100%;
  max-width: 520px;
  padding: 36px 32px 32px;
  border-radius: var(--fa-radius-lg);
  background: var(--fa-surface);
  border: 1px solid var(--fa-border);
  box-shadow: var(--fa-shadow-md);
  text-align: center;
}

.notfound__code {
  font-size: 54px;
  font-weight: 700;
  letter-spacing: 0.08em;
  color: var(--fa-teal-600);
  line-height: 1;
}

.notfound__title {
  margin: 14px 0 6px;
  font-size: 19px;
  font-weight: 700;
  color: var(--fa-ink-900);
}

.notfound__desc {
  margin: 0 auto 20px;
  max-width: 420px;
  font-size: 13px;
  line-height: 1.65;
  color: var(--fa-ink-500);
  word-break: break-all;
}

.notfound__desc code {
  padding: 1px 5px;
  border-radius: 4px;
  background: var(--fa-surface-sunken);
  color: var(--fa-ink-700);
  font-size: 12px;
}

.notfound__actions {
  display: flex;
  justify-content: center;
  gap: 10px;
  flex-wrap: wrap;
}

.notfound__actions :deep(.el-button + .el-button) {
  margin-left: 0;
}
</style>
