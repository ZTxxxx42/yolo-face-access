<script setup lang="ts">
/**
 * 抓拍图加载组件：通过同源 fetch（携带 Cookie）拉取 blob，以区分 404 snapshot_unavailable
 * 并展示优雅占位；blob URL 符合 CSP `img-src 'self' data: blob:`。
 */
import { onBeforeUnmount, ref, watch } from 'vue'

import { fetchSnapshot } from '@/api/events'
import { isApiError, isAbortError } from '@/utils/errors'
import { snapshotStatusLabel } from '@/utils/labels'

const props = withDefaults(
  defineProps<{
    url: string
    alt?: string
    /** 事件 summary/detail 的 snapshot_status，用于 404 时的更准确文案 */
    status?: string
    variant?: 'thumb' | 'full'
  }>(),
  { alt: '通行抓拍画面', status: '', variant: 'thumb' },
)

const objectUrl = ref('')
const phase = ref<'loading' | 'ready' | 'missing' | 'error'>('loading')
const message = ref('')

let controller: AbortController | null = null
let generation = 0

function revoke(): void {
  if (objectUrl.value) {
    URL.revokeObjectURL(objectUrl.value)
    objectUrl.value = ''
  }
}

async function load(): Promise<void> {
  const current = ++generation
  controller?.abort()
  controller = new AbortController()
  revoke()
  phase.value = 'loading'
  message.value = ''
  try {
    const blob = await fetchSnapshot(props.url, controller.signal)
    if (current !== generation) return
    objectUrl.value = URL.createObjectURL(blob)
    phase.value = 'ready'
  } catch (error) {
    if (current !== generation || isAbortError(error)) return
    if (isApiError(error) && error.status === 404) {
      phase.value = 'missing'
      const label = snapshotStatusLabel(props.status)
      message.value =
        props.status === 'expired'
          ? '抓拍图已过期清理'
          : props.status === 'missing'
            ? '抓拍文件缺失'
            : `抓拍图不可用${label && label !== '未知' ? `（${label}）` : ''}`
      return
    }
    phase.value = 'error'
    message.value =
      isApiError(error) && error.isNetworkError ? '网络异常，抓拍图加载失败' : '抓拍图加载失败'
  }
}

watch(
  () => props.url,
  () => {
    void load()
  },
  { immediate: true },
)

onBeforeUnmount(() => {
  generation += 1
  controller?.abort()
  revoke()
})
</script>

<template>
  <div class="snap" :class="[`snap--${variant}`, `snap--${phase}`]">
    <template v-if="phase === 'ready'">
      <img :src="objectUrl" :alt="alt" class="snap__img" draggable="false" />
    </template>
    <div v-else-if="phase === 'loading'" class="snap__state" role="status" aria-label="抓拍图加载中">
      <span class="snap__shimmer" aria-hidden="true" />
    </div>
    <div v-else class="snap__state snap__state--empty" role="img" :aria-label="message">
      <svg viewBox="0 0 24 24" width="22" height="22" aria-hidden="true" class="snap__icon">
        <path
          d="M4 7.5A2.5 2.5 0 0 1 6.5 5h1.6l.9-1.4h6l.9 1.4h1.6A2.5 2.5 0 0 1 20 7.5v9A2.5 2.5 0 0 1 17.5 19h-11A2.5 2.5 0 0 1 4 16.5v-9Z"
          fill="none"
          stroke="currentColor"
          stroke-width="1.6"
          stroke-linejoin="round"
        />
        <path d="M6.5 12.5 15 9M18 14.5 9 18" stroke="currentColor" stroke-width="1.6" stroke-linecap="round" />
      </svg>
      <span v-if="variant === 'full'" class="snap__msg">{{ message }}</span>
    </div>
  </div>
</template>

<style scoped>
.snap {
  position: relative;
  overflow: hidden;
  background: var(--fa-teal-950);
  border-radius: var(--fa-radius);
  flex: none;
}

.snap--thumb {
  width: 64px;
  height: 44px;
  border-radius: 5px;
  border: 1px solid var(--fa-border);
}

.snap--full {
  width: 100%;
  aspect-ratio: 16 / 9;
  max-height: 46vh;
  display: flex;
  align-items: center;
  justify-content: center;
  border: 1px solid var(--fa-teal-800);
}

.snap__img {
  width: 100%;
  height: 100%;
  object-fit: cover;
  display: block;
}

.snap--full .snap__img {
  object-fit: contain;
  background: #071a1e;
}

.snap__state {
  position: absolute;
  inset: 0;
  display: flex;
  flex-direction: column;
  align-items: center;
  justify-content: center;
  gap: 8px;
  color: var(--fa-sidebar-text-dim);
  background: var(--fa-surface-sunken);
  text-align: center;
  padding: 8px;
}

.snap--full .snap__state {
  background: var(--fa-teal-950);
  color: var(--fa-sidebar-text-dim);
}

.snap__shimmer {
  position: absolute;
  inset: 0;
  background: linear-gradient(
    90deg,
    rgba(255, 255, 255, 0.04) 0%,
    rgba(255, 255, 255, 0.16) 45%,
    rgba(255, 255, 255, 0.04) 90%
  );
  background-size: 200% 100%;
  animation: snap-shimmer 1.3s linear infinite;
}

@keyframes snap-shimmer {
  from {
    background-position: 100% 0;
  }
  to {
    background-position: -100% 0;
  }
}

.snap__icon {
  opacity: 0.7;
}

.snap__msg {
  font-size: 13px;
  color: var(--fa-sidebar-text);
}
</style>
