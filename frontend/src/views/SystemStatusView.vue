<script setup lang="ts">
/**
 * 系统状态：展示 `GET /api/system/status` 的 Web 版本/时间/保留期清理摘要与推理健康信息。
 * - 数据来自共享 store（布局层每 5 秒轮询，本页挂载时立即补拉，并支持手动刷新）；
 * - 保留期区域支持手动触发一次清理（`POST /api/system/retention/run`），成功后刷新状态；
 * - 已知字段做友好展示，全部字段额外用 JsonTree 通用折叠展示，未知/新增字段不会导致报错。
 */
import { Delete, Odometer, Refresh, Warning } from '@element-plus/icons-vue'
import { computed, onBeforeUnmount, onMounted, ref } from 'vue'

import { runRetention } from '@/api/system'
import JsonTree from '@/components/JsonTree.vue'
import StatusPill from '@/components/StatusPill.vue'
import { refreshSystemStatus, SYSTEM_POLL_INTERVAL_MS, systemState } from '@/stores/system'
import type { RetentionRunResult } from '@/types/api'
import { describeError } from '@/utils/errors'
import {
  formatClock,
  formatDateTime,
  formatDurationMs,
  formatMetric,
  formatScalar,
  formatUptime,
} from '@/utils/format'
import {
  cameraStateLabel,
  cameraStateTone,
  extractWarnings,
  extraRetentionSummary,
  getBoolean,
  getNumber,
  getRecord,
  getString,
  normalizeVersion,
  pickRetentionSummary,
  summarizeInference,
  type KnownSummaryEntry,
} from '@/utils/status'

const status = computed(() => systemState.status)
const webNode = computed(() => getRecord(status.value, 'web'))
const inferenceNode = computed(() => getRecord(status.value, 'inference'))
const inferenceSummary = computed(() => summarizeInference(inferenceNode.value))
const pipelineNode = computed(() => getRecord(inferenceNode.value, 'pipeline'))
const cameraNode = computed(() => getRecord(inferenceNode.value, 'camera'))
const galleryNode = computed(() => getRecord(inferenceNode.value, 'gallery'))
const modelsNode = computed(() => getRecord(inferenceNode.value, 'models'))
const warnings = computed(() => extractWarnings(inferenceNode.value))

const webVersion = computed(() => normalizeVersion(getString(webNode.value, 'version')))
const webTime = computed(() => getString(webNode.value, 'time'))
const retentionNode = computed(() => getRecord(webNode.value, 'retention'))
const lastRunAt = computed(() => getString(retentionNode.value, 'last_run_at'))
const lastSummaryNode = computed(() => getRecord(retentionNode.value, 'last_summary'))
const lastSummaryEntries = computed<KnownSummaryEntry[]>(() => pickRetentionSummary(lastSummaryNode.value))
const lastSummaryExtra = computed(() => extraRetentionSummary(lastSummaryNode.value))
const retentionExtra = computed(() => {
  const node = retentionNode.value
  if (!node) return null
  const extra: Record<string, unknown> = {}
  for (const [key, value] of Object.entries(node)) {
    if (key !== 'last_run_at' && key !== 'last_summary') extra[key] = value
  }
  return Object.keys(extra).length > 0 ? extra : null
})

const cameraState = computed(() => getString(cameraNode.value, 'state'))
const galleryStale = computed(() => getBoolean(galleryNode.value, 'stale'))
const galleryInitialized = computed(() => getBoolean(galleryNode.value, 'initialized'))

const noStatusYet = computed(() => status.value === null && !systemState.loading && !systemState.refreshing)

/* ---------- 本地时钟与刷新时间 ---------- */
const now = ref(Date.now())
let clockTimer: number | null = null

onMounted(() => {
  clockTimer = window.setInterval(() => {
    now.value = Date.now()
  }, 1000)
  void refreshSystemStatus({ manual: systemState.status === null })
})

onBeforeUnmount(() => {
  if (clockTimer !== null) {
    window.clearInterval(clockTimer)
    clockTimer = null
  }
})

const localClock = computed(() => formatClock(new Date(now.value)))

const lastUpdatedText = computed(() => {
  const at = systemState.lastUpdatedAt
  if (!at) return '尚未成功获取'
  const seconds = Math.max(0, Math.floor((now.value - at) / 1000))
  if (seconds < 2) return '刚刚'
  if (seconds < 60) return `${seconds} 秒前`
  const minutes = Math.floor(seconds / 60)
  if (minutes < 60) return `${minutes} 分钟前`
  return formatDateTime(new Date(at).toISOString())
})

const pollIntervalText = computed(() => `${Math.round(SYSTEM_POLL_INTERVAL_MS / 1000)} 秒`)

function manualRefresh(): void {
  void refreshSystemStatus({ manual: true })
}

/* ---------- 手动触发保留期清理 ---------- */
const retentionRunning = ref(false)

function retentionSummaryText(summary: RetentionRunResult): string {
  const events = getNumber(summary, 'events_deleted') ?? 0
  const snapshots = getNumber(summary, 'snapshots_expired') ?? 0
  const orphans = getNumber(summary, 'orphan_files_deleted') ?? 0
  const sessions = getNumber(summary, 'sessions_deleted') ?? 0
  const errors = getNumber(summary, 'errors') ?? 0
  const duration = getNumber(summary, 'duration_ms')
  const parts = [
    `过期事件 ${events} 条`,
    `过期抓拍 ${snapshots} 条`,
    `孤立文件 ${orphans} 个`,
    `过期会话 ${sessions} 条`,
  ]
  if (duration !== null) parts.push(`耗时 ${formatDurationMs(duration)}`)
  const suffix = errors > 0 ? `，其中 ${errors} 个环节出错` : ''
  return `保留期清理完成：${parts.join('、')}${suffix}`
}

async function runRetentionNow(): Promise<void> {
  if (retentionRunning.value) return
  try {
    await ElMessageBox.confirm(
      '将立即执行一次保留期清理：删除已过期的通行事件、抓拍图片、孤立文件与过期会话。此操作不可撤销，确定继续吗？',
      '立即清理保留期数据',
      {
        confirmButtonText: '确认清理',
        cancelButtonText: '取消',
        type: 'warning',
        distinguishCancelAndClose: true,
      },
    )
  } catch {
    return
  }
  retentionRunning.value = true
  try {
    const summary = await runRetention()
    const text = retentionSummaryText(summary)
    if ((getNumber(summary, 'errors') ?? 0) > 0) {
      ElMessage.warning(text)
    } else {
      ElMessage.success(text)
    }
    // 复用页面已有刷新逻辑，让最近清理摘要与布局层状态灯同步更新。
    await refreshSystemStatus({ manual: true })
  } catch (error) {
    ElMessage.error(describeError(error, '触发保留期清理失败，请稍后重试'))
  } finally {
    retentionRunning.value = false
  }
}

function formatSummaryValue(entry: KnownSummaryEntry): string {
  const value = entry.value
  if (value === null || value === undefined) return '—'
  switch (entry.kind) {
    case 'datetime':
      return typeof value === 'string' ? formatDateTime(value, value) : formatScalar(value)
    case 'duration':
      return typeof value === 'number' ? formatDurationMs(value) : formatScalar(value)
    case 'count':
      return typeof value === 'number' ? String(value) : formatScalar(value)
    default: {
      const text = formatScalar(value)
      if (text) return text
      try {
        return JSON.stringify(value)
      } catch {
        return String(value)
      }
    }
  }
}

function boolText(value: boolean | null): string {
  if (value === null) return '—'
  return value ? '是' : '否'
}
</script>

<template>
  <div class="page status-page">
    <!-- 顶部状态条 -->
    <section class="status-bar">
      <div class="status-bar__left">
        <span class="status-bar__beat" :class="`status-bar__beat--${inferenceSummary.tone}`" aria-hidden="true" />
        <div class="status-bar__text">
          <p class="status-bar__title">系统运行状态</p>
          <p class="status-bar__sub">
            每 {{ pollIntervalText }}自动刷新 · 上次更新：{{ lastUpdatedText }}
            <template v-if="webVersion"> · Web 版本 <span class="mono">v{{ webVersion }}</span></template>
          </p>
        </div>
      </div>
      <div class="status-bar__right">
        <span class="status-bar__clock">
          本机时钟 <span class="mono">{{ localClock }}</span>
        </span>
        <el-button :icon="Refresh" :loading="systemState.refreshing" @click="manualRefresh">
          {{ systemState.refreshing ? '刷新中…' : '立即刷新' }}
        </el-button>
      </div>
    </section>

    <!-- 刷新失败但仍有旧数据 -->
    <div v-if="systemState.error && status" class="status-banner status-banner--warn" role="alert">
      <el-icon :size="15"><Warning /></el-icon>
      <span>最近一次刷新失败：{{ systemState.error }}。下方显示的是上一次成功获取的数据（{{ lastUpdatedText }}）。</span>
      <el-button size="small" link type="primary" @click="manualRefresh">重试</el-button>
    </div>

    <!-- 首次加载骨架 -->
    <div v-if="systemState.loading && !status" class="status-skeleton" role="status" aria-label="系统状态加载中">
      <div class="status-skeleton__grid">
        <div v-for="n in 4" :key="n" class="fa-panel status-skeleton__card">
          <div class="fa-skel status-skeleton__line status-skeleton__line--title" />
          <div class="fa-skel status-skeleton__line" />
          <div class="fa-skel status-skeleton__line status-skeleton__line--short" />
        </div>
      </div>
      <div class="fa-panel status-skeleton__card">
        <div v-for="n in 4" :key="n" class="fa-skel status-skeleton__line" />
      </div>
    </div>

    <!-- 无数据且失败 -->
    <section v-else-if="noStatusYet && systemState.error" class="fa-panel status-error" role="alert">
      <el-icon :size="34"><Odometer /></el-icon>
      <p class="status-error__title">系统状态获取失败</p>
      <p class="status-error__desc">{{ systemState.error }}</p>
      <p v-if="systemState.errorCode" class="status-error__code mono">错误码：{{ systemState.errorCode }}</p>
      <el-button type="primary" plain :icon="Refresh" @click="manualRefresh">重新获取</el-button>
    </section>

    <template v-else-if="status">
      <div class="status-grid">
        <!-- Web 服务 -->
        <section class="fa-panel card">
          <header class="fa-panel__head">
            <h2 class="fa-panel__title">Web 服务</h2>
            <StatusPill tone="ok" size="sm" dot>运行中</StatusPill>
          </header>
          <dl class="kv">
            <div class="kv__row">
              <dt>Web 版本</dt>
              <dd class="mono">{{ webVersion ? `v${webVersion}` : '—' }}</dd>
            </div>
            <div class="kv__row">
              <dt>当前本地时间</dt>
              <dd class="mono">{{ formatDateTime(webTime) }}</dd>
            </div>
            <div class="kv__row">
              <dt>本机时钟</dt>
              <dd class="mono">{{ localClock }}</dd>
            </div>
          </dl>
        </section>

        <!-- 推理服务 -->
        <section class="fa-panel card">
          <header class="fa-panel__head">
            <h2 class="fa-panel__title">推理服务</h2>
            <StatusPill :tone="inferenceSummary.tone" size="sm" dot>{{ inferenceSummary.label }}</StatusPill>
          </header>
          <div class="fa-panel__body card__body">
            <p class="lead" :class="`lead--${inferenceSummary.tone}`">{{ inferenceSummary.detail }}</p>
            <dl v-if="inferenceSummary.reachable" class="kv">
              <div class="kv__row">
                <dt>推理版本</dt>
                <dd class="mono">{{ normalizeVersion(getString(inferenceNode, 'version')) ?? '—' }}</dd>
              </div>
              <div class="kv__row">
                <dt>运行时长</dt>
                <dd class="mono">{{ formatUptime(getNumber(inferenceNode, 'uptime_s')) }}</dd>
              </div>
              <div class="kv__row">
                <dt>流水线状态</dt>
                <dd>
                  <StatusPill
                    :tone="getString(inferenceNode, 'status') === 'degraded' ? 'warn' : 'ok'"
                    size="sm"
                  >
                    {{
                      getString(inferenceNode, 'status') === 'degraded'
                        ? '降级运行（degraded）'
                        : getString(inferenceNode, 'status') === 'ok'
                          ? '正常（ok）'
                          : getString(inferenceNode, 'status') ?? '—'
                    }}
                  </StatusPill>
                </dd>
              </div>
              <div class="kv__row">
                <dt>目标检测帧率</dt>
                <dd class="mono">
                  {{ formatMetric(getNumber(pipelineNode, 'detect_fps_target'), 1) }} fps
                </dd>
              </div>
              <div class="kv__row">
                <dt>平均检测 / 特征耗时</dt>
                <dd class="mono">
                  {{ formatDurationMs(getNumber(pipelineNode, 'avg_detect_ms')) }} /
                  {{ formatDurationMs(getNumber(pipelineNode, 'avg_embed_ms')) }}
                </dd>
              </div>
              <div class="kv__row">
                <dt>已处理 / 丢弃帧</dt>
                <dd class="mono">
                  {{ getNumber(pipelineNode, 'frames_processed') ?? '—' }} /
                  {{ getNumber(pipelineNode, 'dropped_frames') ?? '—' }}
                </dd>
              </div>
              <div class="kv__row">
                <dt>连续错误</dt>
                <dd class="mono">{{ getNumber(pipelineNode, 'consecutive_errors') ?? '—' }}</dd>
              </div>
            </dl>
          </div>
        </section>

        <!-- 帧源（摄像头） -->
        <section class="fa-panel card">
          <header class="fa-panel__head">
            <h2 class="fa-panel__title">帧源状态</h2>
            <StatusPill v-if="cameraState" :tone="cameraStateTone(cameraState)" size="sm" dot>
              {{ cameraStateLabel(cameraState) }}
            </StatusPill>
            <StatusPill v-else tone="neutral" size="sm">未知</StatusPill>
          </header>
          <div class="fa-panel__body card__body">
            <dl v-if="cameraNode" class="kv">
              <div class="kv__row">
                <dt>采集状态</dt>
                <dd>
                  <span class="mono">{{ cameraState ?? '—' }}</span>
                  <span class="kv__hint">{{ cameraStateLabel(cameraState) }}</span>
                </dd>
              </div>
              <div class="kv__row">
                <dt>帧源类型</dt>
                <dd class="mono">{{ getString(cameraNode, 'source_type') ?? '—' }}</dd>
              </div>
              <div class="kv__row">
                <dt>实时帧率</dt>
                <dd class="mono">{{ formatMetric(getNumber(cameraNode, 'fps_est'), 1) }} fps</dd>
              </div>
              <div class="kv__row">
                <dt>最近一帧时间</dt>
                <dd class="mono">{{ formatDateTime(getString(cameraNode, 'last_frame_at')) }}</dd>
              </div>
              <div class="kv__row">
                <dt>停滞时长</dt>
                <dd class="mono">{{ formatMetric(getNumber(cameraNode, 'stall_seconds'), 2) }} s</dd>
              </div>
              <div class="kv__row">
                <dt>累计重连次数</dt>
                <dd class="mono">{{ getNumber(cameraNode, 'reconnects_total') ?? '—' }}</dd>
              </div>
            </dl>
            <p v-else class="muted empty-hint">
              {{ inferenceSummary.reachable === false ? '推理服务不可达，无法获取帧源状态。' : '推理服务未返回帧源状态。' }}
            </p>
          </div>
        </section>

        <!-- 底库 -->
        <section class="fa-panel card">
          <header class="fa-panel__head">
            <h2 class="fa-panel__title">人脸底库</h2>
            <StatusPill
              v-if="galleryStale !== null"
              :tone="galleryStale ? 'warn' : 'ok'"
              size="sm"
              dot
            >
              {{ galleryStale ? '底库待刷新（stale）' : '底库已同步' }}
            </StatusPill>
            <StatusPill v-else tone="neutral" size="sm">未知</StatusPill>
          </header>
          <div class="fa-panel__body card__body">
            <dl v-if="galleryNode" class="kv">
              <div class="kv__row">
                <dt>底库版本</dt>
                <dd class="mono">v{{ getNumber(galleryNode, 'version') ?? '—' }}</dd>
              </div>
              <div class="kv__row">
                <dt>已加载人员 / 模板</dt>
                <dd class="mono">
                  {{ getNumber(galleryNode, 'persons') ?? '—' }} 人 /
                  {{ getNumber(galleryNode, 'templates') ?? '—' }} 个
                </dd>
              </div>
              <div class="kv__row">
                <dt>可用模板</dt>
                <dd class="mono">{{ getNumber(galleryNode, 'usable_templates') ?? '—' }} 个</dd>
              </div>
              <div class="kv__row">
                <dt>已初始化</dt>
                <dd>
                  {{ boolText(galleryInitialized) }}
                  <span v-if="galleryInitialized === false" class="kv__hint kv__hint--warn">底库尚未完成首次加载</span>
                </dd>
              </div>
              <div class="kv__row">
                <dt>跳过（模型不匹配）</dt>
                <dd class="mono">{{ getNumber(galleryNode, 'skipped_model_mismatch') ?? '—' }}</dd>
              </div>
              <div class="kv__row">
                <dt>加载时间</dt>
                <dd class="mono">{{ formatDateTime(getString(galleryNode, 'loaded_at')) }}</dd>
              </div>
            </dl>
            <p v-else class="muted empty-hint">
              {{ inferenceSummary.reachable === false ? '推理服务不可达，无法获取底库状态。' : '推理服务未返回底库状态。' }}
            </p>
            <p v-if="getString(galleryNode, 'last_error')" class="mini-alert" role="alert">
              最近一次底库重载错误：{{ getString(galleryNode, 'last_error') }}
            </p>
          </div>
        </section>
      </div>

      <!-- 告警 -->
      <section v-if="warnings.length > 0" class="fa-panel warnings" role="alert">
        <header class="fa-panel__head">
          <h2 class="fa-panel__title">
            <el-icon :size="15" class="warnings__icon"><Warning /></el-icon>
            运行告警
          </h2>
          <span class="fa-panel__meta">{{ warnings.length }} 条</span>
        </header>
        <ul class="warnings__list">
          <li v-for="(item, index) in warnings" :key="index">{{ item }}</li>
        </ul>
      </section>

      <!-- 保留期清理 -->
      <section class="fa-panel">
        <header class="fa-panel__head retention__head">
          <div class="retention__heading">
            <h2 class="fa-panel__title">最近保留期清理</h2>
            <span class="fa-panel__meta">定时清理过期抓拍文件与历史记录，也可手动立即执行</span>
          </div>
          <el-button
            class="retention__run"
            type="warning"
            plain
            :icon="Delete"
            :loading="retentionRunning"
            :disabled="retentionRunning"
            @click="runRetentionNow"
          >
            {{ retentionRunning ? '清理中…' : '立即清理' }}
          </el-button>
        </header>
        <div class="fa-panel__body retention">
          <template v-if="!lastRunAt">
            <div class="retention__idle">
              <StatusPill tone="info" size="sm">尚未运行</StatusPill>
              <span>系统尚未执行过保留期清理任务，将在下一次计划时间自动运行。</span>
            </div>
          </template>
          <template v-else>
            <dl class="kv kv--inline">
              <div class="kv__row">
                <dt>最近运行时间</dt>
                <dd class="mono">{{ formatDateTime(lastRunAt) }}</dd>
              </div>
            </dl>
            <template v-if="lastSummaryEntries.length > 0">
              <div class="retention__stats">
                <div v-for="entry in lastSummaryEntries" :key="entry.key" class="retention-stat">
                  <span class="retention-stat__label">{{ entry.label }}</span>
                  <span
                    class="retention-stat__value mono"
                    :class="{ 'retention-stat__value--bad': entry.key === 'errors' && Number(entry.value) > 0 }"
                  >
                    {{ formatSummaryValue(entry) }}
                  </span>
                </div>
              </div>
            </template>
            <p v-else-if="!lastSummaryNode" class="muted empty-hint">本次运行未生成清理摘要。</p>
            <JsonTree
              v-if="lastSummaryExtra"
              :data="lastSummaryExtra"
              label="其他摘要字段"
              :depth="1"
              :default-open="true"
            />
            <JsonTree
              v-if="lastSummaryNode"
              :data="lastSummaryNode"
              label="完整清理摘要（原始数据）"
              :depth="1"
              :default-open="false"
            />
            <JsonTree
              v-if="retentionExtra"
              :data="retentionExtra"
              label="其他保留期字段"
              :depth="1"
              :default-open="true"
            />
          </template>
        </div>
      </section>

      <!-- 模型信息 -->
      <section v-if="modelsNode" class="fa-panel">
        <header class="fa-panel__head">
          <h2 class="fa-panel__title">模型与推理环境</h2>
          <span class="fa-panel__meta">检测器 / 特征提取器 / 执行后端（EP）</span>
        </header>
        <div class="fa-panel__body">
          <JsonTree :data="modelsNode" label="models" :depth="1" :default-open="true" />
        </div>
      </section>

      <!-- 原始响应 -->
      <section class="fa-panel">
        <header class="fa-panel__head">
          <h2 class="fa-panel__title">系统状态原始数据</h2>
          <span class="fa-panel__meta mono">GET /api/system/status</span>
        </header>
        <div class="fa-panel__body">
          <JsonTree :data="status" label="响应 JSON" :depth="0" />
          <p class="raw-note">
            以上为后端返回的完整字段；未在友好卡片中展示的新增或未知字段（如推理服务升级后新增的指标）也会在此处自动列出。
          </p>
        </div>
      </section>
    </template>
  </div>
</template>

<style scoped>
.status-page {
  display: flex;
  flex-direction: column;
  gap: 14px;
}

/* ---- 顶部状态条 ---- */
.status-bar {
  display: flex;
  align-items: center;
  justify-content: space-between;
  flex-wrap: wrap;
  gap: 10px 16px;
  padding: 12px 16px;
  border-radius: var(--fa-radius-lg);
  background: linear-gradient(120deg, var(--fa-teal-900), var(--fa-teal-800));
  color: #fff;
  box-shadow: var(--fa-shadow-md);
}

.status-bar__left {
  display: flex;
  align-items: center;
  gap: 12px;
  min-width: 0;
}

.status-bar__beat {
  width: 10px;
  height: 10px;
  border-radius: 50%;
  flex: none;
  background: var(--fa-ink-300);
  box-shadow: 0 0 0 4px rgba(255, 255, 255, 0.12);
}

.status-bar__beat--ok {
  background: #4fd1a5;
}

.status-bar__beat--warn {
  background: var(--fa-amber-500);
}

.status-bar__beat--bad {
  background: #ff7b72;
}

.status-bar__text {
  min-width: 0;
}

.status-bar__title {
  margin: 0;
  font-size: 15px;
  font-weight: 700;
  letter-spacing: 0.02em;
}

.status-bar__sub {
  margin: 2px 0 0;
  font-size: 12px;
  color: var(--fa-sidebar-text);
}

.status-bar__right {
  display: flex;
  align-items: center;
  gap: 12px;
}

.status-bar__clock {
  font-size: 12px;
  color: var(--fa-sidebar-text);
}

.status-bar__clock .mono {
  color: #fff;
  font-size: 13px;
  margin-left: 4px;
}

.status-bar__right :deep(.el-button) {
  background: rgba(255, 255, 255, 0.1);
  border-color: rgba(255, 255, 255, 0.26);
  color: #fff;
}

.status-bar__right :deep(.el-button:hover) {
  background: rgba(255, 255, 255, 0.18);
  border-color: rgba(255, 255, 255, 0.4);
  color: #fff;
}

.status-banner {
  display: flex;
  align-items: center;
  gap: 8px;
  padding: 8px 12px;
  border-radius: var(--fa-radius);
  font-size: 12.5px;
  line-height: 1.5;
}

.status-banner--warn {
  color: var(--fa-amber-700);
  background: var(--fa-amber-100);
  border: 1px solid rgba(217, 142, 43, 0.3);
}

.status-banner .el-button {
  margin-left: auto;
}

/* ---- 骨架 / 错误 ---- */
.status-skeleton {
  display: flex;
  flex-direction: column;
  gap: 14px;
}

.status-skeleton__grid {
  display: grid;
  grid-template-columns: repeat(2, minmax(0, 1fr));
  gap: 14px;
}

.status-skeleton__card {
  padding: 18px;
  display: flex;
  flex-direction: column;
  gap: 10px;
}

.status-skeleton__line {
  height: 14px;
  width: 100%;
}

.status-skeleton__line--title {
  width: 34%;
  height: 18px;
}

.status-skeleton__line--short {
  width: 58%;
}

.status-error {
  display: flex;
  flex-direction: column;
  align-items: center;
  gap: 6px;
  padding: 48px 16px;
  text-align: center;
  color: var(--fa-red-600);
}

.status-error__title {
  margin: 6px 0 0;
  font-size: 16px;
  font-weight: 700;
  color: var(--fa-ink-900);
}

.status-error__desc {
  margin: 0;
  font-size: 13px;
  color: var(--fa-ink-500);
  max-width: 480px;
}

.status-error__code {
  margin: 0 0 6px;
  font-size: 12px;
  color: var(--fa-ink-400);
}

/* ---- 卡片网格 ---- */
.status-grid {
  display: grid;
  grid-template-columns: repeat(2, minmax(0, 1fr));
  gap: 14px;
  align-items: start;
}

.card__body {
  display: flex;
  flex-direction: column;
  gap: 10px;
}

.lead {
  margin: 0;
  font-size: 12.5px;
  line-height: 1.55;
  padding: 7px 10px;
  border-radius: 5px;
}

.lead--ok {
  color: var(--fa-green-700);
  background: var(--fa-green-100);
}

.lead--warn {
  color: var(--fa-amber-700);
  background: var(--fa-amber-100);
}

.lead--bad {
  color: var(--fa-red-700);
  background: var(--fa-red-100);
}

.lead--neutral {
  color: var(--fa-ink-500);
  background: var(--fa-surface-sunken);
}

.kv {
  margin: 0;
  display: flex;
  flex-direction: column;
}

.kv__row {
  display: flex;
  align-items: baseline;
  justify-content: space-between;
  gap: 12px;
  padding: 6px 0;
  border-bottom: 1px solid var(--fa-border);
  font-size: 13px;
}

.kv__row:last-child {
  border-bottom: none;
  padding-bottom: 0;
}

.kv__row:first-child {
  padding-top: 0;
}

.kv dt {
  color: var(--fa-ink-500);
  font-size: 12.5px;
  flex: none;
}

.kv dd {
  margin: 0;
  color: var(--fa-ink-900);
  font-weight: 500;
  text-align: right;
  min-width: 0;
  word-break: break-word;
  display: flex;
  align-items: center;
  justify-content: flex-end;
  flex-wrap: wrap;
  gap: 4px 6px;
}

.kv--inline {
  margin-bottom: 2px;
}

.kv__hint {
  font-size: 11.5px;
  color: var(--fa-ink-400);
  font-weight: 400;
}

.kv__hint--warn {
  color: var(--fa-amber-700);
}

.empty-hint {
  margin: 0;
  font-size: 12.5px;
  line-height: 1.55;
}

.mini-alert {
  margin: 0;
  padding: 6px 9px;
  border-radius: 5px;
  font-size: 12px;
  line-height: 1.5;
  color: var(--fa-red-700);
  background: var(--fa-red-100);
  border: 1px solid rgba(184, 58, 51, 0.2);
  word-break: break-word;
}

/* ---- 告警 ---- */
.warnings__icon {
  color: var(--fa-amber-700);
  margin-right: 4px;
  vertical-align: -2px;
}

.warnings__list {
  margin: 0;
  padding: 10px 16px 12px 32px;
  display: flex;
  flex-direction: column;
  gap: 4px;
  font-size: 13px;
  color: var(--fa-amber-700);
  line-height: 1.55;
}

/* ---- 保留期 ---- */
.retention__head {
  flex-wrap: wrap;
}

.retention__heading {
  display: flex;
  align-items: baseline;
  flex-wrap: wrap;
  gap: 4px 10px;
  min-width: 0;
}

.retention__run {
  flex: none;
}

.retention {
  display: flex;
  flex-direction: column;
  gap: 10px;
}

.retention__idle {
  display: flex;
  align-items: center;
  gap: 10px;
  font-size: 13px;
  color: var(--fa-ink-500);
  line-height: 1.5;
}

.retention__stats {
  display: grid;
  grid-template-columns: repeat(auto-fill, minmax(168px, 1fr));
  gap: 8px;
}

.retention-stat {
  display: flex;
  flex-direction: column;
  gap: 2px;
  padding: 8px 10px;
  border-radius: var(--fa-radius);
  background: var(--fa-surface-sunken);
  border: 1px solid var(--fa-border);
  min-width: 0;
}

.retention-stat__label {
  font-size: 11.5px;
  color: var(--fa-ink-500);
}

.retention-stat__value {
  font-size: 14px;
  font-weight: 600;
  color: var(--fa-ink-900);
  white-space: nowrap;
  overflow: hidden;
  text-overflow: ellipsis;
}

.retention-stat__value--bad {
  color: var(--fa-red-600);
}

.raw-note {
  margin: 8px 0 0;
  font-size: 12px;
  color: var(--fa-ink-400);
  line-height: 1.55;
}

.fa-panel__meta {
  font-size: 12px;
  color: var(--fa-ink-400);
}

@media (max-width: 1180px) {
  .status-grid,
  .status-skeleton__grid {
    grid-template-columns: 1fr;
  }
}
</style>
