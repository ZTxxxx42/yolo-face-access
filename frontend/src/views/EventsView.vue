<script setup lang="ts">
/**
 * 通行记录：筛选（时间范围 / 决策 / 原因码多选 / 是否陌生人 / 人员搜索 / 排序）、分页、详情弹窗、抓拍大图、导出 CSV。
 * 路由 query 为筛选与分页的单一事实源，刷新与前进后退均可还原。
 */
import { Download, Refresh, Search, View } from '@element-plus/icons-vue'
import { computed, onBeforeUnmount, reactive, ref, watch } from 'vue'
import { useRoute, useRouter } from 'vue-router'

import { exportEvents, listEvents, eventFilterParams, EVENT_PAGE_SIZES } from '@/api/events'
import EventDetailDialog from '@/components/EventDetailDialog.vue'
import SnapshotImage from '@/components/SnapshotImage.vue'
import StatusPill from '@/components/StatusPill.vue'
import type { EventSummary } from '@/types/api'
import { filenameFromContentDisposition, saveBlob } from '@/utils/download'
import { describeError, isAbortError } from '@/utils/errors'
import {
  DEFAULT_EVENT_PAGE_SIZE,
  EVENT_ORDER_ASC,
  EVENT_ORDER_DESC,
  eventFiltersToApiQuery,
  eventFiltersToRouteQuery,
  hasActiveEventFilters,
  routeQueryToEventFilters,
  routeQueryToEventPage,
  validateEventTimeRange,
  type EventFilterState,
} from '@/utils/eventQuery'
import { formatDateTime, formatSimilarity } from '@/utils/format'
import {
  DECISION_LABELS,
  REASON_OPTIONS,
  decisionLabel,
  decisionTone,
  reasonLabel,
  reasonTone,
  snapshotStatusLabel,
} from '@/utils/labels'

const route = useRoute()
const router = useRouter()

const filters = computed<EventFilterState>(() => routeQueryToEventFilters(route.query))
const paging = computed(() => routeQueryToEventPage(route.query))
const hasFilters = computed(() => hasActiveEventFilters(filters.value))

/* ---------- 筛选表单草稿 ---------- */
interface FilterDraft {
  from: string
  to: string
  decision: '' | 'allowed' | 'denied'
  reasons: string[]
  isStranger: '' | 'true' | 'false'
  query: string
}

const draft = reactive<FilterDraft>({
  from: '',
  to: '',
  decision: '',
  reasons: [],
  isStranger: '',
  query: '',
})
const formError = ref('')

function syncDraft(source: EventFilterState): void {
  draft.from = source.from
  draft.to = source.to
  draft.decision = source.decision
  draft.reasons = [...source.reasons]
  draft.isStranger = source.isStranger
  draft.query = source.query
  formError.value = ''
}

watch(filters, syncDraft, { immediate: true, deep: true })

const START_DEFAULT_TIME = new Date(2000, 0, 1, 0, 0, 0)
const END_DEFAULT_TIME = new Date(2000, 0, 1, 23, 59, 59)

const DECISION_FILTER_OPTIONS = [
  { value: 'allowed', label: DECISION_LABELS.allowed },
  { value: 'denied', label: DECISION_LABELS.denied },
]

const STRANGER_FILTER_OPTIONS = [
  { value: 'true', label: '仅陌生人（未登记）' },
  { value: 'false', label: '仅已登记人员' },
]

const ORDER_OPTIONS = [
  { value: EVENT_ORDER_DESC, label: '发生时间：新 → 旧' },
  { value: EVENT_ORDER_ASC, label: '发生时间：旧 → 新' },
]

/** 把筛选状态写回路由；page 为 1 且 page_size 为默认时不写入 query，保持地址简洁。 */
function commit(next: EventFilterState, page = 1, pageSize = paging.value.pageSize): void {
  const query: Record<string, string | string[]> = eventFiltersToRouteQuery(next)
  if (page > 1) query.page = String(page)
  if (pageSize !== DEFAULT_EVENT_PAGE_SIZE) query.page_size = String(pageSize)
  void router.replace({ path: '/events', query })
}

function applyFilters(): void {
  const rangeError = validateEventTimeRange(draft.from || '', draft.to || '')
  if (rangeError) {
    formError.value = rangeError
    return
  }
  formError.value = ''
  commit(
    {
      ...filters.value,
      from: draft.from || '',
      to: draft.to || '',
      decision: draft.decision || '',
      reasons: [...draft.reasons],
      isStranger: draft.isStranger || '',
      query: draft.query.trim(),
    },
    1,
  )
}

function resetFilters(): void {
  formError.value = ''
  commit(
    {
      from: '',
      to: '',
      decision: '',
      reasons: [],
      isStranger: '',
      query: '',
      personId: '',
      order: filters.value.order,
    },
    1,
  )
}

function clearPersonFilter(): void {
  commit({ ...filters.value, personId: '' }, 1)
}

function onOrderChange(): void {
  commit(filters.value, 1)
}

function onPageChange(page: number): void {
  commit(filters.value, page, paging.value.pageSize)
}

function onPageSizeChange(pageSize: number): void {
  commit(filters.value, 1, pageSize)
}

/* ---------- 列表加载 ---------- */
const rows = ref<EventSummary[]>([])
const total = ref(0)
const loading = ref(false)
const loadedOnce = ref(false)
const errorMessage = ref('')

let controller: AbortController | null = null
let requestSeq = 0

async function load(): Promise<void> {
  const seq = ++requestSeq
  controller?.abort()
  controller = new AbortController()
  loading.value = true
  errorMessage.value = ''
  const { page, pageSize } = paging.value
  try {
    const data = await listEvents(
      eventFiltersToApiQuery(filters.value, page, pageSize),
      controller.signal,
    )
    if (seq !== requestSeq) return
    const items = Array.isArray(data.items) ? data.items : []
    const maxPage = Math.max(1, Math.ceil((data.total ?? 0) / (data.page_size || pageSize)))
    if (page > maxPage && data.total > 0) {
      // 页码越界（例如筛选后总数变少）：纠正到最后一页
      commit(filters.value, maxPage, pageSize)
      return
    }
    rows.value = items
    total.value = data.total ?? items.length
  } catch (error) {
    if (seq !== requestSeq || isAbortError(error)) return
    errorMessage.value = describeError(error, '加载通行记录失败，请稍后重试')
    if (!loadedOnce.value) {
      rows.value = []
      total.value = 0
    }
  } finally {
    if (seq === requestSeq) {
      loading.value = false
      loadedOnce.value = true
    }
  }
}

watch(
  () => [
    filters.value.from,
    filters.value.to,
    filters.value.decision,
    filters.value.reasons.join(','),
    filters.value.isStranger,
    filters.value.query,
    filters.value.personId,
    filters.value.order,
    paging.value.page,
    paging.value.pageSize,
  ],
  () => {
    void load()
  },
  { immediate: true },
)

function retry(): void {
  void load()
}

/* ---------- 导出 CSV ---------- */
const exporting = ref(false)

async function handleExport(): Promise<void> {
  if (exporting.value) return
  exporting.value = true
  try {
    const { blob, disposition } = await exportEvents(eventFilterParams(eventFiltersToApiQuery(filters.value)))
    const filename = filenameFromContentDisposition(disposition, 'events.csv')
    saveBlob(blob, filename)
    ElMessage.success(`已导出当前筛选条件下的通行记录：${filename}`)
  } catch (error) {
    ElMessage.error(describeError(error, '导出通行记录失败，请稍后重试'))
  } finally {
    exporting.value = false
  }
}

/* ---------- 详情弹窗 ---------- */
const detailVisible = ref(false)
const detailId = ref<string | null>(null)

function openDetail(row: EventSummary): void {
  detailId.value = row.id
  detailVisible.value = true
}

/* ---------- 抓拍大图弹窗 ---------- */
const lightboxVisible = ref(false)
const lightboxRow = ref<EventSummary | null>(null)

function openLightbox(row: EventSummary): void {
  if (!row.snapshot_url) return
  lightboxRow.value = row
  lightboxVisible.value = true
}

function openDetailFromLightbox(): void {
  const row = lightboxRow.value
  lightboxVisible.value = false
  if (row) openDetail(row)
}

/* ---------- 展示辅助 ---------- */
function rowKey(row: EventSummary): string {
  return row.id
}

function rowNo(row: EventSummary): string {
  return row.person_no || '—'
}

function rowName(row: EventSummary): string {
  if (row.person_name) return row.person_name
  return row.is_stranger ? '未登记人员' : '—'
}

function reasonsSummary(): string {
  if (filters.value.reasons.length === 0) return ''
  return filters.value.reasons.map((code) => reasonLabel(code)).join('、')
}

onBeforeUnmount(() => {
  requestSeq += 1
  controller?.abort()
})
</script>

<template>
  <div class="page events-page">
    <!-- 筛选面板 -->
    <section class="fa-panel filter-panel">
      <div class="filter-grid">
        <div class="field field--range">
          <label class="field__label">发生时间范围</label>
          <div class="range-row">
            <el-date-picker
              v-model="draft.from"
              type="datetime"
              value-format="YYYY-MM-DDTHH:mm:ss"
              format="YYYY-MM-DD HH:mm"
              placeholder="开始时间"
              :default-time="START_DEFAULT_TIME"
              :clearable="true"
              class="range-picker"
              aria-label="开始时间"
            />
            <span class="range-sep">至</span>
            <el-date-picker
              v-model="draft.to"
              type="datetime"
              value-format="YYYY-MM-DDTHH:mm:ss"
              format="YYYY-MM-DD HH:mm"
              placeholder="结束时间"
              :default-time="END_DEFAULT_TIME"
              :clearable="true"
              class="range-picker"
              aria-label="结束时间"
            />
          </div>
        </div>

        <div class="field">
          <label class="field__label">人员搜索</label>
          <el-input
            v-model="draft.query"
            placeholder="姓名 / 人员编号"
            :prefix-icon="Search"
            clearable
            maxlength="64"
            class="field-control"
            aria-label="人员搜索"
            @keyup.enter="applyFilters"
            @clear="applyFilters"
          />
        </div>

        <div class="field">
          <label class="field__label">通行决策</label>
          <el-select
            v-model="draft.decision"
            placeholder="全部决策"
            clearable
            class="field-control"
            aria-label="通行决策"
            @change="applyFilters"
          >
            <el-option
              v-for="item in DECISION_FILTER_OPTIONS"
              :key="item.value"
              :label="item.label"
              :value="item.value"
            />
          </el-select>
        </div>

        <div class="field">
          <label class="field__label">是否陌生人</label>
          <el-select
            v-model="draft.isStranger"
            placeholder="全部"
            clearable
            class="field-control"
            aria-label="是否陌生人"
            @change="applyFilters"
          >
            <el-option
              v-for="item in STRANGER_FILTER_OPTIONS"
              :key="item.value"
              :label="item.label"
              :value="item.value"
            />
          </el-select>
        </div>

        <div class="field field--reasons">
          <label class="field__label">原因码（可多选）</label>
          <el-select
            v-model="draft.reasons"
            multiple
            collapse-tags
            collapse-tags-tooltip
            :max-collapse-tags="2"
            placeholder="全部原因"
            clearable
            class="field-control"
            aria-label="原因码"
            @change="applyFilters"
          >
            <el-option
              v-for="item in REASON_OPTIONS"
              :key="item.value"
              :label="item.label"
              :value="item.value"
            >
              <span class="reason-option">
                <span>{{ item.label }}</span>
                <span class="reason-option__code mono">{{ item.value }}</span>
              </span>
            </el-option>
          </el-select>
        </div>

        <div class="field">
          <label class="field__label">排序</label>
          <el-select
            :model-value="filters.order"
            class="field-control"
            aria-label="排序方式"
            @change="onOrderChange"
          >
            <el-option
              v-for="item in ORDER_OPTIONS"
              :key="item.value"
              :label="item.label"
              :value="item.value"
            />
          </el-select>
        </div>

        <div class="filter-actions">
          <el-button type="primary" :icon="Search" @click="applyFilters">查询</el-button>
          <el-button :icon="Refresh" @click="resetFilters">重置</el-button>
          <el-button :icon="Download" :loading="exporting" @click="handleExport">
            {{ exporting ? '正在导出…' : '导出 CSV' }}
          </el-button>
        </div>
      </div>

      <p v-if="formError" class="filter-error" role="alert">{{ formError }}</p>

      <div v-if="hasFilters || filters.personId" class="filter-chips">
        <span class="filter-chips__label">当前筛选</span>
        <span v-if="filters.from || filters.to" class="chip">
          时间：<span class="mono">{{ filters.from ? formatDateTime(filters.from) : '不限' }}</span>
          ~
          <span class="mono">{{ filters.to ? formatDateTime(filters.to) : '不限' }}</span>
        </span>
        <span v-if="filters.decision" class="chip">决策：{{ decisionLabel(filters.decision) }}</span>
        <span v-if="filters.reasons.length > 0" class="chip">原因：{{ reasonsSummary() }}</span>
        <span v-if="filters.isStranger" class="chip">
          {{ filters.isStranger === 'true' ? '仅陌生人' : '仅已登记人员' }}
        </span>
        <span v-if="filters.query" class="chip">搜索：{{ filters.query }}</span>
        <span v-if="filters.personId" class="chip chip--closable">
          仅显示人员 ID：<span class="mono">{{ filters.personId }}</span>
          <button type="button" class="chip__close" aria-label="清除人员筛选" @click="clearPersonFilter">
            ×
          </button>
        </span>
        <button type="button" class="chip-clear" @click="resetFilters">清空全部</button>
      </div>
    </section>

    <!-- 列表 -->
    <section class="fa-panel list-panel">
      <header class="fa-panel__head list-head">
        <div class="list-head__left">
          <h2 class="fa-panel__title">通行记录</h2>
          <span v-if="loadedOnce" class="list-head__count">
            共 <b class="mono">{{ total }}</b> 条
            <template v-if="hasFilters">（已应用筛选）</template>
          </span>
        </div>
        <el-button size="small" :icon="Refresh" :loading="loading && loadedOnce" @click="retry">
          刷新
        </el-button>
      </header>

      <div v-if="errorMessage && rows.length > 0" class="inline-error" role="alert">
        <span>刷新失败：{{ errorMessage }}（当前显示上一次加载的数据）</span>
        <el-button size="small" link type="primary" @click="retry">重试</el-button>
      </div>

      <!-- 首次加载骨架 -->
      <div v-if="!loadedOnce" class="table-skeleton" role="status" aria-label="通行记录加载中">
        <div v-for="n in 8" :key="n" class="table-skeleton__row">
          <div class="fa-skel table-skeleton__cell table-skeleton__cell--wide" />
          <div class="fa-skel table-skeleton__cell" />
          <div class="fa-skel table-skeleton__cell" />
          <div class="fa-skel table-skeleton__cell" />
          <div class="fa-skel table-skeleton__cell table-skeleton__cell--sm" />
          <div class="fa-skel table-skeleton__cell" />
          <div class="fa-skel table-skeleton__cell table-skeleton__cell--sm" />
        </div>
      </div>

      <!-- 加载失败且无数据 -->
      <div v-else-if="errorMessage && rows.length === 0" class="panel-error" role="alert">
        <p class="panel-error__title">通行记录加载失败</p>
        <p class="panel-error__desc">{{ errorMessage }}</p>
        <el-button type="primary" plain :icon="Refresh" @click="retry">重新加载</el-button>
      </div>

      <template v-else>
        <el-table
          v-loading="loading"
          :data="rows"
          :row-key="rowKey"
          class="events-table"
          size="small"
          stripe
          table-layout="fixed"
        >
          <el-table-column label="发生时间" width="150" fixed="left">
            <template #default="{ row }">
              <span class="mono cell-time">{{ formatDateTime(row.occurred_at) }}</span>
            </template>
          </el-table-column>

          <el-table-column label="人员编号" width="104">
            <template #default="{ row }">
              <span class="mono">{{ rowNo(row as EventSummary) }}</span>
            </template>
          </el-table-column>

          <el-table-column label="姓名" min-width="100" show-overflow-tooltip>
            <template #default="{ row }">
              <span :class="{ 'cell-dim': !row.person_name }">{{ rowName(row as EventSummary) }}</span>
            </template>
          </el-table-column>

          <el-table-column label="陌生人" width="84" align="center">
            <template #default="{ row }">
              <StatusPill v-if="row.is_stranger" tone="warn" size="sm">陌生人</StatusPill>
              <StatusPill v-else tone="neutral" size="sm">已登记</StatusPill>
            </template>
          </el-table-column>

          <el-table-column label="决策" width="78" align="center">
            <template #default="{ row }">
              <StatusPill :tone="decisionTone(row.decision)" size="sm" dot>
                {{ decisionLabel(row.decision) }}
              </StatusPill>
            </template>
          </el-table-column>

          <el-table-column label="原因" min-width="150" show-overflow-tooltip>
            <template #default="{ row }">
              <span class="reason-text" :class="`reason-text--${reasonTone(row.decision_reason)}`">
                {{ reasonLabel(row.decision_reason) }}
              </span>
            </template>
          </el-table-column>

          <el-table-column label="相似度" width="86" align="right">
            <template #default="{ row }">
              <span class="mono">{{ formatSimilarity(row.similarity) }}</span>
            </template>
          </el-table-column>

          <el-table-column label="画面人数" width="80" align="center">
            <template #default="{ row }">
              <span class="mono">{{ row.face_count }}</span>
            </template>
          </el-table-column>

          <el-table-column label="抓拍" width="92" align="center">
            <template #default="{ row }">
              <button
                v-if="row.snapshot_url"
                type="button"
                class="thumb-btn"
                :aria-label="`查看 ${formatDateTime(row.occurred_at)} 的抓拍大图`"
                @click="openLightbox(row as EventSummary)"
              >
                <SnapshotImage
                  :url="row.snapshot_url"
                  :status="row.snapshot_status"
                  :alt="`${formatDateTime(row.occurred_at)} 抓拍缩略图`"
                  variant="thumb"
                />
              </button>
              <span v-else class="cell-dim" :title="`抓拍状态：${snapshotStatusLabel(row.snapshot_status)}`">—</span>
            </template>
          </el-table-column>

          <el-table-column label="操作" width="76" align="center" fixed="right">
            <template #default="{ row }">
              <el-button link type="primary" size="small" :icon="View" @click="openDetail(row as EventSummary)">
                详情
              </el-button>
            </template>
          </el-table-column>

          <template #empty>
            <div class="table-empty">
              <div class="table-empty__icon" aria-hidden="true">
                <el-icon :size="24"><Search /></el-icon>
              </div>
              <p class="table-empty__title">
                {{ hasFilters ? '没有符合条件的通行记录' : '暂无通行记录' }}
              </p>
              <p class="table-empty__desc">
                {{
                  hasFilters
                    ? '请尝试放宽时间范围、减少原因码或清空搜索关键词后重新查询。'
                    : '系统产生通行判定后，记录会自动出现在这里。'
                }}
              </p>
              <el-button v-if="hasFilters" size="small" @click="resetFilters">清空筛选条件</el-button>
            </div>
          </template>
        </el-table>

        <footer class="list-foot">
          <span class="list-foot__summary">
            第 <span class="mono">{{ paging.page }}</span> 页 · 每页
            <span class="mono">{{ paging.pageSize }}</span> 条 · 共
            <span class="mono">{{ total }}</span> 条
          </span>
          <el-pagination
            :current-page="paging.page"
            :page-size="paging.pageSize"
            :page-sizes="[...EVENT_PAGE_SIZES]"
            :total="total"
            background
            layout="sizes, prev, pager, next, jumper"
            @current-change="onPageChange"
            @size-change="onPageSizeChange"
          />
        </footer>
      </template>
    </section>

    <!-- 详情弹窗 -->
    <EventDetailDialog v-model="detailVisible" :event-id="detailId" />

    <!-- 抓拍大图弹窗 -->
    <el-dialog
      v-model="lightboxVisible"
      title="抓拍画面"
      width="760px"
      append-to-body
      destroy-on-close
      class="lightbox-dialog"
    >
      <template v-if="lightboxRow">
        <div class="lightbox-meta">
          <StatusPill :tone="decisionTone(lightboxRow.decision)" size="sm" dot>
            {{ decisionLabel(lightboxRow.decision) }}
          </StatusPill>
          <span class="lightbox-meta__reason">{{ reasonLabel(lightboxRow.decision_reason) }}</span>
          <span class="lightbox-meta__time mono">{{ formatDateTime(lightboxRow.occurred_at) }}</span>
        </div>
        <div class="lightbox-stage">
          <SnapshotImage
            v-if="lightboxRow.snapshot_url"
            :url="lightboxRow.snapshot_url"
            :status="lightboxRow.snapshot_status"
            :alt="`${formatDateTime(lightboxRow.occurred_at)} 抓拍大图`"
            variant="full"
          />
        </div>
        <dl class="lightbox-info">
          <div>
            <dt>人员</dt>
            <dd>
              <span v-if="lightboxRow.person_no" class="mono">{{ lightboxRow.person_no }}</span>
              <span v-if="lightboxRow.person_name"> · {{ lightboxRow.person_name }}</span>
              <span v-if="!lightboxRow.person_no && !lightboxRow.person_name" class="muted">未登记人员</span>
            </dd>
          </div>
          <div>
            <dt>相似度</dt>
            <dd class="mono">{{ formatSimilarity(lightboxRow.similarity) }}</dd>
          </div>
          <div>
            <dt>抓拍状态</dt>
            <dd>{{ snapshotStatusLabel(lightboxRow.snapshot_status) }}</dd>
          </div>
        </dl>
      </template>
      <template #footer>
        <el-button @click="lightboxVisible = false">关闭</el-button>
        <el-button type="primary" plain :icon="View" @click="openDetailFromLightbox">
          查看事件详情
        </el-button>
      </template>
    </el-dialog>
  </div>
</template>

<style scoped>
.events-page {
  display: flex;
  flex-direction: column;
  gap: 14px;
}

/* ---- 筛选区 ---- */
.filter-panel {
  padding: 14px 16px 12px;
}

.filter-grid {
  display: flex;
  flex-wrap: wrap;
  align-items: flex-end;
  gap: 10px 12px;
}

.field {
  display: flex;
  flex-direction: column;
  gap: 4px;
  min-width: 0;
}

.field--range {
  flex: 1 1 380px;
  max-width: 420px;
}

.field--reasons {
  width: 240px;
}

.field__label {
  font-size: 11.5px;
  color: var(--fa-ink-500);
  font-weight: 500;
  letter-spacing: 0.02em;
}

.field-control {
  width: 100%;
  min-width: 132px;
}

.field:not(.field--range):not(.field--reasons) .field-control {
  width: 150px;
}

.range-row {
  display: flex;
  align-items: center;
  gap: 6px;
}

.range-picker {
  flex: 1;
  min-width: 0;
}

.range-sep {
  font-size: 12px;
  color: var(--fa-ink-400);
  flex: none;
}

.filter-actions {
  display: flex;
  gap: 8px;
  margin-left: auto;
  padding-bottom: 1px;
}

.filter-actions :deep(.el-button + .el-button) {
  margin-left: 0;
}

.filter-error {
  margin: 8px 0 0;
  font-size: 12.5px;
  color: var(--fa-red-600);
}

.filter-chips {
  display: flex;
  align-items: center;
  flex-wrap: wrap;
  gap: 6px;
  margin-top: 10px;
  padding-top: 10px;
  border-top: 1px dashed var(--fa-border);
}

.filter-chips__label {
  font-size: 11.5px;
  color: var(--fa-ink-400);
  margin-right: 2px;
}

.chip {
  display: inline-flex;
  align-items: center;
  gap: 4px;
  font-size: 12px;
  color: var(--fa-teal-700);
  background: var(--fa-teal-050);
  border: 1px solid rgba(31, 111, 120, 0.2);
  border-radius: 12px;
  padding: 1px 9px;
  line-height: 1.6;
  max-width: 100%;
}

.chip .mono {
  font-size: 11.5px;
}

.chip__close {
  border: none;
  background: none;
  color: inherit;
  cursor: pointer;
  font-size: 14px;
  line-height: 1;
  padding: 0 1px;
}

.chip-clear {
  border: none;
  background: none;
  font-size: 12px;
  color: var(--fa-ink-500);
  cursor: pointer;
  text-decoration: underline;
  padding: 2px 4px;
}

.chip-clear:hover {
  color: var(--fa-teal-600);
}

.reason-option {
  display: flex;
  align-items: center;
  justify-content: space-between;
  gap: 12px;
}

.reason-option__code {
  font-size: 11px;
  color: var(--fa-ink-400);
}

/* ---- 列表区 ---- */
.list-panel {
  display: flex;
  flex-direction: column;
  min-height: 0;
}

.list-head {
  padding: 0 14px 0 16px;
  gap: 8px;
}

.list-head__left {
  display: flex;
  align-items: baseline;
  gap: 10px;
}

.list-head__count {
  font-size: 12px;
  color: var(--fa-ink-400);
}

.list-head__count b {
  color: var(--fa-ink-900);
  font-weight: 700;
}

.inline-error {
  display: flex;
  align-items: center;
  justify-content: space-between;
  gap: 8px;
  margin: 0 14px 8px;
  padding: 6px 10px;
  font-size: 12.5px;
  border-radius: 5px;
  color: var(--fa-red-700);
  background: var(--fa-red-100);
  border: 1px solid rgba(184, 58, 51, 0.22);
}

.panel-error {
  display: flex;
  flex-direction: column;
  align-items: center;
  gap: 6px;
  padding: 48px 16px 54px;
  text-align: center;
}

.panel-error__title {
  margin: 0;
  font-size: 15px;
  font-weight: 700;
  color: var(--fa-ink-900);
}

.panel-error__desc {
  margin: 0 0 8px;
  font-size: 13px;
  color: var(--fa-ink-500);
}

.table-skeleton {
  padding: 8px 14px 14px;
  display: flex;
  flex-direction: column;
  gap: 10px;
}

.table-skeleton__row {
  display: flex;
  align-items: center;
  gap: 12px;
}

.table-skeleton__cell {
  flex: 1;
  height: 16px;
}

.table-skeleton__cell--wide {
  flex: 1.6;
}

.table-skeleton__cell--sm {
  flex: 0.5;
}

.events-table {
  width: 100%;
}

.cell-time {
  font-size: 12px;
  white-space: nowrap;
}

.cell-dim {
  color: var(--fa-ink-400);
}

.reason-text {
  font-size: 12.5px;
  font-weight: 500;
}

.reason-text--ok {
  color: var(--fa-green-700);
}

.reason-text--bad {
  color: var(--fa-red-600);
}

.reason-text--warn {
  color: var(--fa-amber-700);
}

.reason-text--neutral {
  color: var(--fa-ink-700);
}

.thumb-btn {
  display: inline-flex;
  padding: 0;
  border: 1px solid var(--fa-border);
  border-radius: 5px;
  background: var(--fa-surface-sunken);
  cursor: zoom-in;
  overflow: hidden;
  line-height: 0;
  transition: border-color var(--fa-dur) var(--fa-ease), box-shadow var(--fa-dur) var(--fa-ease);
}

.thumb-btn:hover,
.thumb-btn:focus-visible {
  border-color: var(--fa-teal-500);
  box-shadow: 0 0 0 2px rgba(31, 111, 120, 0.16);
  outline: none;
}

.thumb-btn :deep(.snap--thumb) {
  width: 64px;
  height: 44px;
}

.table-empty {
  display: flex;
  flex-direction: column;
  align-items: center;
  gap: 6px;
  padding: 40px 12px 44px;
  line-height: 1.5;
}

.table-empty__icon {
  width: 46px;
  height: 46px;
  border-radius: 50%;
  background: var(--fa-surface-sunken);
  border: 1px solid var(--fa-border);
  color: var(--fa-ink-400);
  display: inline-flex;
  align-items: center;
  justify-content: center;
}

.table-empty__title {
  margin: 4px 0 0;
  font-size: 14px;
  font-weight: 700;
  color: var(--fa-ink-700);
}

.table-empty__desc {
  margin: 0 0 6px;
  font-size: 13px;
  color: var(--fa-ink-400);
  max-width: 420px;
}

.list-foot {
  display: flex;
  align-items: center;
  justify-content: space-between;
  flex-wrap: wrap;
  gap: 8px 12px;
  padding: 10px 14px 12px;
  border-top: 1px solid var(--fa-border);
}

.list-foot__summary {
  font-size: 12px;
  color: var(--fa-ink-400);
}

.list-foot__summary .mono {
  color: var(--fa-ink-700);
  font-weight: 600;
}

/* ---- 抓拍大图 ---- */
.lightbox-meta {
  display: flex;
  align-items: center;
  flex-wrap: wrap;
  gap: 8px;
  margin-bottom: 10px;
}

.lightbox-meta__reason {
  font-size: 13px;
  font-weight: 600;
  color: var(--fa-ink-900);
}

.lightbox-meta__time {
  margin-left: auto;
  font-size: 12px;
  color: var(--fa-ink-500);
}

.lightbox-stage {
  border-radius: var(--fa-radius);
  overflow: hidden;
  background: var(--fa-teal-950);
}

.lightbox-stage :deep(.snap--full) {
  max-height: 62vh;
}

.lightbox-info {
  margin: 12px 0 0;
  display: grid;
  grid-template-columns: repeat(3, minmax(0, 1fr));
  gap: 8px 16px;
}

.lightbox-info dt {
  font-size: 11px;
  color: var(--fa-ink-400);
  margin-bottom: 2px;
}

.lightbox-info dd {
  margin: 0;
  font-size: 13px;
  color: var(--fa-ink-900);
}

@media (max-width: 1180px) {
  .filter-actions {
    margin-left: 0;
  }

  .field--range {
    flex-basis: 100%;
    max-width: none;
  }
}

@media (prefers-reduced-motion: reduce) {
  .thumb-btn {
    transition: none;
  }
}
</style>
