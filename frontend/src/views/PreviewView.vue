<script setup lang="ts">
/**
 * 实时预览：<img> 直接加载 MJPEG 流（/api/preview/stream?annotated=1|0，同源携带 Cookie）。
 * - 断开后先以 /api/preview/frame 单帧探测诊断真实错误码，再按 1→2→4→8→10s 指数退避自动重连；
 * - 支持暂停/继续、切换标注（重建流）、手动重连与单帧探测；
 * - 连接看门狗：长时间未收到首帧时视为异常并触发诊断重连。
 */
import { RefreshRight, VideoPause, VideoPlay } from '@element-plus/icons-vue'
import { computed, nextTick, onBeforeUnmount, onMounted, ref, watch } from 'vue'

import {
  PREVIEW_STREAM_PATH,
  previewStreamUrl,
  probePreviewFrame,
} from '@/api/preview'
import StatusPill from '@/components/StatusPill.vue'
import { friendlyMessage, isAbortError, isApiError } from '@/utils/errors'
import { formatClock } from '@/utils/format'

type Phase = 'connecting' | 'live' | 'error' | 'paused'

interface ProbeResult {
  ok: boolean
  code: string
  message: string
  at: number
}

const BACKOFF_MS = [1000, 2000, 4000, 8000, 10000] as const
const STALL_MS = 9000

const annotated = ref(true)
const paused = ref(false)
const phase = ref<Phase>('connecting')
const streamUrl = ref('')
const cacheBust = ref(0)
const attempt = ref(0)
const errorCode = ref('')
const errorMessage = ref('')
const diagnosing = ref(false)
const countdown = ref(0)
const now = ref(Date.now())

const probing = ref(false)
const probeResult = ref<ProbeResult | null>(null)

let generation = 0
let retryTimer: ReturnType<typeof setTimeout> | null = null
let retryAt: number | null = null
let connectedAt: number | null = null
let tickTimer: ReturnType<typeof setInterval> | null = null
let probeController: AbortController | null = null

const statusMeta = computed(() => {
  switch (phase.value) {
    case 'live':
      return { tone: 'ok' as const, label: '实时流已连接', dot: true }
    case 'connecting':
      return { tone: 'info' as const, label: '正在连接视频流', dot: true }
    case 'error':
      return {
        tone: 'bad' as const,
        label: attempt.value > 1 ? `连接中断 · 重连中（第 ${attempt.value} 次）` : '视频流连接中断',
        dot: true,
      }
    case 'paused':
    default:
      return { tone: 'neutral' as const, label: '预览已暂停', dot: false }
  }
})

const backoffText = computed(() => {
  const delays = BACKOFF_MS.map((ms) => `${ms / 1000}s`).join(' → ')
  return `${delays}（上限 10s）`
})

const currentDelayText = computed(() => {
  if (phase.value !== 'error' || retryAt === null) return ''
  if (countdown.value > 0) return `${countdown.value} 秒后自动重连`
  return '正在重新连接…'
})

const clockText = computed(() => formatClock(new Date(now.value)))

function clearRetry(): void {
  if (retryTimer !== null) {
    clearTimeout(retryTimer)
    retryTimer = null
  }
  retryAt = null
  countdown.value = 0
}

function clearProbe(): void {
  probeController?.abort()
  probeController = null
  probing.value = false
}

function delayFor(nextAttempt: number): number {
  return BACKOFF_MS[Math.min(nextAttempt, BACKOFF_MS.length - 1)]
}

function scheduleReconnect(): void {
  if (paused.value) return
  clearRetry()
  const delay = delayFor(attempt.value)
  retryAt = Date.now() + delay
  countdown.value = Math.ceil(delay / 1000)
  attempt.value += 1
  const gen = generation
  retryTimer = setTimeout(() => {
    retryTimer = null
    retryAt = null
    countdown.value = 0
    if (gen !== generation || paused.value) return
    connect()
  }, delay)
}

function connect(): void {
  if (paused.value) return
  const gen = ++generation
  clearRetry()
  streamUrl.value = ''
  errorCode.value = ''
  errorMessage.value = ''
  diagnosing.value = false
  connectedAt = Date.now()
  phase.value = 'connecting'
  void nextTick(() => {
    if (gen !== generation || paused.value) return
    cacheBust.value += 1
    streamUrl.value = previewStreamUrl(annotated.value, cacheBust.value)
  })
}

async function diagnose(): Promise<{ ok: boolean; code: string; message: string }> {
  probeController?.abort()
  const controller = new AbortController()
  probeController = controller
  try {
    await probePreviewFrame(annotated.value, controller.signal)
    return { ok: true, code: '', message: '' }
  } catch (error) {
    if (isApiError(error)) {
      return { ok: false, code: error.code, message: friendlyMessage(error) }
    }
    return { ok: false, code: 'probe_failed', message: '预览源探测失败，请稍后重试。' }
  } finally {
    if (probeController === controller) probeController = null
  }
}

async function handleFailure(): Promise<void> {
  if (paused.value) return
  const gen = generation
  diagnosing.value = true
  const result = await diagnose()
  if (gen !== generation || paused.value) return
  diagnosing.value = false
  if (result.ok) {
    errorCode.value = 'stream_interrupted'
    errorMessage.value = '预览流连接中断，摄像头当前可用，正在自动重新连接。'
  } else {
    errorCode.value = result.code
    errorMessage.value = result.message
  }
  scheduleReconnect()
}

function onStreamLoad(): void {
  if (paused.value || !streamUrl.value) return
  phase.value = 'live'
  attempt.value = 0
  connectedAt = null
  errorCode.value = ''
  errorMessage.value = ''
  clearRetry()
}

function onStreamError(): void {
  if (paused.value) return
  if (retryTimer !== null || diagnosing.value) return
  generation += 1
  streamUrl.value = ''
  connectedAt = null
  phase.value = 'error'
  void handleFailure()
}

function pause(): void {
  if (paused.value) return
  paused.value = true
  generation += 1
  clearRetry()
  clearProbe()
  streamUrl.value = ''
  connectedAt = null
  diagnosing.value = false
  phase.value = 'paused'
}

function resume(): void {
  if (!paused.value) return
  paused.value = false
  attempt.value = 0
  errorCode.value = ''
  errorMessage.value = ''
  phase.value = 'connecting'
  connect()
}

function manualReconnect(): void {
  if (paused.value) {
    resume()
    return
  }
  generation += 1
  clearRetry()
  clearProbe()
  attempt.value = 0
  phase.value = 'connecting'
  connect()
}

function rebuildForAnnotated(): void {
  if (paused.value) return
  generation += 1
  clearRetry()
  attempt.value = 0
  phase.value = 'connecting'
  connect()
}

watch(annotated, () => {
  rebuildForAnnotated()
})

function tick(): void {
  now.value = Date.now()
  if (paused.value) return
  if (retryAt !== null) {
    countdown.value = Math.max(0, Math.ceil((retryAt - Date.now()) / 1000))
  }
  if (
    (phase.value === 'connecting' || phase.value === 'error') &&
    connectedAt !== null &&
    retryTimer === null &&
    !diagnosing.value &&
    Date.now() - connectedAt > STALL_MS
  ) {
    generation += 1
    streamUrl.value = ''
    connectedAt = null
    phase.value = 'error'
    void handleFailure()
  }
}

async function runManualProbe(): Promise<void> {
  if (probing.value) return
  probing.value = true
  probeResult.value = null
  const controller = new AbortController()
  probeController = controller
  const started = Date.now()
  try {
    await probePreviewFrame(annotated.value, controller.signal)
    const result: ProbeResult = {
      ok: true,
      code: '',
      message: '单帧探测成功：预览源已返回一帧画面（HTTP 200 · image/jpeg）。',
      at: started,
    }
    if (!controller.signal.aborted) probeResult.value = result
  } catch (error) {
    if (controller.signal.aborted || isAbortError(error)) return
    const code = isApiError(error) ? error.code : 'probe_failed'
    const message = isApiError(error) ? friendlyMessage(error) : '单帧探测失败，请稍后重试。'
    if (!controller.signal.aborted) probeResult.value = { ok: false, code, message, at: started }
  } finally {
    if (probeController === controller) probeController = null
    probing.value = false
  }
}

onMounted(() => {
  connect()
  tickTimer = setInterval(tick, 500)
})

onBeforeUnmount(() => {
  generation += 1
  clearRetry()
  clearProbe()
  if (tickTimer !== null) {
    clearInterval(tickTimer)
    tickTimer = null
  }
  streamUrl.value = ''
})
</script>

<template>
  <div class="page preview-page">
    <div class="pv-grid">
      <!-- 视频区 -->
      <section class="pv-stage fa-panel" aria-label="实时视频预览">
        <div class="pv-viewport" :class="{ 'is-paused': phase === 'paused', 'is-live': phase === 'live' }">
          <img
            v-if="streamUrl"
            :key="cacheBust"
            :src="streamUrl"
            class="pv-video"
            alt="实时视频预览画面"
            draggable="false"
            @load="onStreamLoad"
            @error="onStreamError"
          />

          <!-- 顶部 HUD -->
          <div class="pv-hud pv-hud--top">
            <span class="pv-hud__live" :class="{ 'is-on': phase === 'live' }">
              <span class="pv-hud__dot" aria-hidden="true" />
              {{ phase === 'live' ? 'LIVE' : phase === 'paused' ? 'PAUSED' : phase === 'error' ? 'OFFLINE' : 'CONNECTING' }}
            </span>
            <span class="pv-hud__meta">
              {{ annotated ? '标注已叠加' : '原始画面' }}
            </span>
          </div>

          <!-- 角标（纯装饰，取景框风格） -->
          <div class="pv-corners" aria-hidden="true">
            <span /><span /><span /><span />
          </div>

          <!-- 覆盖层：暂停 -->
          <div v-if="phase === 'paused'" class="pv-overlay">
            <div class="pv-overlay__box">
              <svg viewBox="0 0 48 48" width="44" height="44" aria-hidden="true">
                <circle cx="24" cy="24" r="21" fill="none" stroke="currentColor" stroke-width="2" opacity="0.4" />
                <rect x="17" y="15" width="5" height="18" rx="1.5" fill="currentColor" />
                <rect x="26" y="15" width="5" height="18" rx="1.5" fill="currentColor" />
              </svg>
              <p class="pv-overlay__title">预览已暂停</p>
              <p class="pv-overlay__desc">已断开视频流连接以节省带宽。</p>
              <el-button type="primary" @click="resume">继续预览</el-button>
            </div>
          </div>

          <!-- 覆盖层：连接中 -->
          <div v-else-if="phase === 'connecting'" class="pv-overlay">
            <div class="pv-overlay__box">
              <span class="pv-spinner" aria-hidden="true" />
              <p class="pv-overlay__title">正在连接视频流…</p>
              <p class="pv-overlay__desc">
                {{ attempt > 0 ? `第 ${attempt} 次重连` : '正在建立 MJPEG 实时流连接' }}
              </p>
            </div>
          </div>

          <!-- 覆盖层：错误 -->
          <div v-else-if="phase === 'error'" class="pv-overlay pv-overlay--error" role="alert">
            <div class="pv-overlay__box">
              <svg viewBox="0 0 48 48" width="44" height="44" aria-hidden="true">
                <circle cx="24" cy="24" r="21" fill="none" stroke="currentColor" stroke-width="2" opacity="0.45" />
                <path d="M17 17l14 14M31 17 17 31" stroke="currentColor" stroke-width="2.4" stroke-linecap="round" />
              </svg>
              <p class="pv-overlay__title">无法显示实时画面</p>
              <p class="pv-overlay__desc pv-overlay__desc--message">
                {{ diagnosing ? '正在诊断预览源状态…' : errorMessage || '视频流连接中断。' }}
              </p>
              <p v-if="errorCode && !diagnosing" class="pv-overlay__code mono">错误码：{{ errorCode }}</p>
              <p v-if="currentDelayText" class="pv-overlay__retry">{{ currentDelayText }}</p>
              <el-button type="primary" plain @click="manualReconnect">立即重连</el-button>
            </div>
          </div>
        </div>

        <div class="pv-stage__bar">
          <div class="pv-stage__bar-left">
            <StatusPill :tone="statusMeta.tone" :dot="statusMeta.dot">{{ statusMeta.label }}</StatusPill>
            <span class="pv-stage__path mono">{{ PREVIEW_STREAM_PATH }}</span>
          </div>
          <div class="pv-stage__bar-right">
            <span class="pv-stage__clock mono" aria-label="本地当前时间">{{ clockText }}</span>
          </div>
        </div>
      </section>

      <!-- 控制面板 -->
      <aside class="pv-side">
        <section class="fa-panel pv-card">
          <header class="fa-panel__head">
            <h2 class="fa-panel__title">预览控制</h2>
          </header>
          <div class="fa-panel__body pv-controls">
            <div class="pv-actions">
              <el-button v-if="phase === 'paused'" type="primary" @click="resume">
                <el-icon class="pv-btn-icon"><VideoPlay /></el-icon>
                继续预览
              </el-button>
              <el-button v-else @click="pause">
                <el-icon class="pv-btn-icon"><VideoPause /></el-icon>
                暂停预览
              </el-button>
              <el-button :disabled="paused" @click="manualReconnect">
                <el-icon class="pv-btn-icon"><RefreshRight /></el-icon>
                重新连接
              </el-button>
            </div>

            <div class="pv-toggle">
              <div class="pv-toggle__text">
                <span class="pv-toggle__label">叠加检测标注</span>
                <span class="pv-toggle__desc">切换后自动重建视频流</span>
              </div>
              <el-switch
                v-model="annotated"
                :disabled="paused"
                aria-label="叠加检测标注"
                active-text="标注"
                inactive-text="原始"
                inline-prompt
              />
            </div>

            <div class="pv-toggle pv-toggle--plain">
              <div class="pv-toggle__text">
                <span class="pv-toggle__label">单帧探测</span>
                <span class="pv-toggle__desc">请求 /api/preview/frame 诊断预览源</span>
              </div>
              <el-button size="small" :loading="probing" @click="runManualProbe">
                {{ probing ? '探测中…' : '探测' }}
              </el-button>
            </div>

            <div v-if="probeResult" class="pv-probe" :class="probeResult.ok ? 'is-ok' : 'is-bad'" role="status">
              <div class="pv-probe__head">
                <StatusPill :tone="probeResult.ok ? 'ok' : 'bad'" size="sm">
                  {{ probeResult.ok ? '探测成功' : '探测失败' }}
                </StatusPill>
                <span class="pv-probe__time mono">{{ formatClock(new Date(probeResult.at)) }}</span>
              </div>
              <p class="pv-probe__msg">{{ probeResult.message }}</p>
              <p v-if="!probeResult.ok && probeResult.code" class="pv-probe__code mono">
                错误码：{{ probeResult.code }}
              </p>
            </div>
          </div>
        </section>

        <section class="fa-panel pv-card">
          <header class="fa-panel__head">
            <h2 class="fa-panel__title">连接说明</h2>
          </header>
          <div class="fa-panel__body">
            <dl class="pv-info">
              <div class="pv-info__row">
                <dt>视频流</dt>
                <dd class="mono">MJPEG · {{ annotated ? 'annotated=1' : 'annotated=0' }}</dd>
              </div>
              <div class="pv-info__row">
                <dt>当前模式</dt>
                <dd>{{ annotated ? '叠加检测框与识别标注' : '原始摄像头画面' }}</dd>
              </div>
              <div class="pv-info__row">
                <dt>重连策略</dt>
                <dd class="mono">{{ backoffText }}</dd>
              </div>
              <div class="pv-info__row">
                <dt>看门狗</dt>
                <dd>超过 {{ STALL_MS / 1000 }} 秒未建立画面即诊断并重连</dd>
              </div>
            </dl>
            <p class="pv-note">
              视频流通过同源 &lt;img&gt; 加载，自动携带会话 Cookie；断开后会自动探测并重连，无需手动刷新页面。
            </p>
          </div>
        </section>
      </aside>
    </div>
  </div>
</template>

<style scoped>
.pv-grid {
  display: grid;
  grid-template-columns: minmax(0, 1fr) 300px;
  gap: 16px;
  align-items: start;
}

/* ---------- 视频区 ---------- */
.pv-stage {
  overflow: hidden;
  padding: 0;
}

.pv-viewport {
  position: relative;
  width: 100%;
  aspect-ratio: 16 / 9;
  max-height: calc(100vh - 240px);
  min-height: 320px;
  background:
    radial-gradient(circle at 50% 45%, rgba(31, 111, 120, 0.28), transparent 62%),
    #071a1e;
  overflow: hidden;
  display: flex;
  align-items: center;
  justify-content: center;
}

.pv-video {
  width: 100%;
  height: 100%;
  object-fit: contain;
  display: block;
}

.pv-hud {
  position: absolute;
  left: 12px;
  right: 12px;
  top: 12px;
  display: flex;
  align-items: center;
  justify-content: space-between;
  pointer-events: none;
  z-index: 2;
}

.pv-hud__live {
  display: inline-flex;
  align-items: center;
  gap: 6px;
  height: 24px;
  padding: 0 9px;
  border-radius: 4px;
  background: rgba(7, 26, 30, 0.72);
  border: 1px solid rgba(124, 196, 200, 0.24);
  color: #cfe3e2;
  font-family: var(--fa-font-mono);
  font-size: 11px;
  font-weight: 700;
  letter-spacing: 0.1em;
  backdrop-filter: blur(4px);
}

.pv-hud__dot {
  width: 7px;
  height: 7px;
  border-radius: 50%;
  background: #7d9496;
}

.pv-hud__live.is-on {
  color: #fff;
  border-color: rgba(255, 107, 99, 0.5);
}

.pv-hud__live.is-on .pv-hud__dot {
  background: #ff5a50;
  box-shadow: 0 0 0 3px rgba(255, 90, 80, 0.25);
  animation: live-pulse 1.6s ease-in-out infinite;
}

@keyframes live-pulse {
  0%,
  100% {
    opacity: 1;
  }
  50% {
    opacity: 0.45;
  }
}

.pv-hud__meta {
  font-size: 11px;
  color: #cfe3e2;
  background: rgba(7, 26, 30, 0.72);
  border: 1px solid rgba(124, 196, 200, 0.24);
  border-radius: 4px;
  padding: 3px 8px;
  backdrop-filter: blur(4px);
}

.pv-corners {
  position: absolute;
  inset: 10px;
  pointer-events: none;
  z-index: 1;
}

.pv-corners span {
  position: absolute;
  width: 18px;
  height: 18px;
  border: 2px solid rgba(124, 196, 200, 0.45);
}

.pv-corners span:nth-child(1) {
  left: 0;
  top: 0;
  border-right: none;
  border-bottom: none;
  border-top-left-radius: 3px;
}

.pv-corners span:nth-child(2) {
  right: 0;
  top: 0;
  border-left: none;
  border-bottom: none;
  border-top-right-radius: 3px;
}

.pv-corners span:nth-child(3) {
  right: 0;
  bottom: 0;
  border-left: none;
  border-top: none;
  border-bottom-right-radius: 3px;
}

.pv-corners span:nth-child(4) {
  left: 0;
  bottom: 0;
  border-right: none;
  border-top: none;
  border-bottom-left-radius: 3px;
}

.pv-overlay {
  position: absolute;
  inset: 0;
  z-index: 3;
  display: flex;
  align-items: center;
  justify-content: center;
  padding: 24px;
  background: rgba(7, 26, 30, 0.78);
  backdrop-filter: blur(2px);
  color: #e6f1f0;
}

.pv-overlay--error {
  background: rgba(7, 26, 30, 0.86);
}

.pv-overlay__box {
  display: flex;
  flex-direction: column;
  align-items: center;
  text-align: center;
  gap: 8px;
  max-width: 380px;
}

.pv-overlay__title {
  margin: 4px 0 0;
  font-size: 16px;
  font-weight: 700;
  letter-spacing: 0.03em;
}

.pv-overlay__desc {
  margin: 0;
  font-size: 13px;
  color: #a9c3c3;
  line-height: 1.5;
}

.pv-overlay__desc--message {
  color: #d5e4e3;
}

.pv-overlay__code {
  margin: 0;
  font-size: 11px;
  color: #89a5a5;
  background: rgba(124, 196, 200, 0.1);
  border-radius: 3px;
  padding: 1px 6px;
}

.pv-overlay__retry {
  margin: 0 0 4px;
  font-size: 12px;
  color: #f0b25c;
}

.pv-spinner {
  width: 34px;
  height: 34px;
  border-radius: 50%;
  border: 3px solid rgba(124, 196, 200, 0.22);
  border-top-color: #5fc2c7;
  animation: pv-spin 0.9s linear infinite;
}

@keyframes pv-spin {
  to {
    transform: rotate(360deg);
  }
}

.pv-stage__bar {
  display: flex;
  align-items: center;
  justify-content: space-between;
  gap: 12px;
  padding: 9px 14px;
  border-top: 1px solid var(--fa-border);
  background: var(--fa-surface);
}

.pv-stage__bar-left {
  display: flex;
  align-items: center;
  gap: 10px;
  min-width: 0;
}

.pv-stage__path {
  font-size: 12px;
  color: var(--fa-ink-400);
  overflow: hidden;
  text-overflow: ellipsis;
  white-space: nowrap;
}

.pv-stage__clock {
  font-size: 12px;
  color: var(--fa-ink-500);
  font-variant-numeric: tabular-nums;
}

/* ---------- 侧栏 ---------- */
.pv-side {
  display: flex;
  flex-direction: column;
  gap: 14px;
  min-width: 0;
}

.pv-card {
  overflow: hidden;
}

.pv-controls {
  display: flex;
  flex-direction: column;
  gap: 12px;
}

.pv-actions {
  display: flex;
  gap: 8px;
  flex-wrap: wrap;
}

.pv-actions :deep(.el-button) {
  flex: 1;
  margin-left: 0;
  min-width: 104px;
}

.pv-btn-icon {
  margin-right: 4px;
}

.pv-toggle {
  display: flex;
  align-items: center;
  justify-content: space-between;
  gap: 10px;
  padding: 10px 12px;
  border-radius: var(--fa-radius);
  background: var(--fa-surface-sunken);
  border: 1px solid var(--fa-border);
}

.pv-toggle--plain {
  background: transparent;
}

.pv-toggle__text {
  display: flex;
  flex-direction: column;
  gap: 2px;
  min-width: 0;
}

.pv-toggle__label {
  font-size: 13px;
  font-weight: 600;
  color: var(--fa-ink-900);
}

.pv-toggle__desc {
  font-size: 12px;
  color: var(--fa-ink-400);
}

.pv-probe {
  border-radius: var(--fa-radius);
  border: 1px solid var(--fa-border);
  padding: 9px 11px;
  font-size: 12px;
  display: flex;
  flex-direction: column;
  gap: 5px;
}

.pv-probe.is-ok {
  border-color: rgba(31, 122, 85, 0.28);
  background: var(--fa-green-100);
}

.pv-probe.is-bad {
  border-color: rgba(184, 58, 51, 0.28);
  background: var(--fa-red-100);
}

.pv-probe__head {
  display: flex;
  align-items: center;
  justify-content: space-between;
}

.pv-probe__time {
  font-size: 11px;
  color: var(--fa-ink-400);
}

.pv-probe__msg {
  margin: 0;
  color: var(--fa-ink-700);
  line-height: 1.5;
}

.pv-probe__code {
  margin: 0;
  font-size: 11px;
  color: var(--fa-red-700);
}

.pv-info {
  margin: 0;
  display: flex;
  flex-direction: column;
  gap: 8px;
}

.pv-info__row {
  display: grid;
  grid-template-columns: 68px minmax(0, 1fr);
  gap: 8px;
  font-size: 12px;
  line-height: 1.5;
}

.pv-info__row dt {
  color: var(--fa-ink-400);
}

.pv-info__row dd {
  margin: 0;
  color: var(--fa-ink-900);
  word-break: break-word;
}

.pv-note {
  margin: 12px 0 0;
  padding-top: 10px;
  border-top: 1px dashed var(--fa-border);
  font-size: 12px;
  color: var(--fa-ink-400);
  line-height: 1.6;
}

@media (max-width: 1180px) {
  .pv-grid {
    grid-template-columns: 1fr;
  }

  .pv-side {
    display: grid;
    grid-template-columns: 1fr 1fr;
  }
}

@media (prefers-reduced-motion: reduce) {
  .pv-spinner,
  .pv-hud__live.is-on .pv-hud__dot {
    animation: none;
  }
}
</style>
