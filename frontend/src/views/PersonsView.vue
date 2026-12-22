<script setup lang="ts">
/**
 * 人员管理：搜索 / 状态筛选 / 分页，URL query 为筛选单一事实源。
 * 列表提供查看详情、编辑（先取详情）、启用/停用；按业务规则不提供删除入口（DELETE 返回 405）。
 */
import { Plus, Refresh, Search } from '@element-plus/icons-vue'
import { ElMessage, ElMessageBox } from 'element-plus'
import { computed, onBeforeUnmount, reactive, ref, watch } from 'vue'
import { useRoute, useRouter } from 'vue-router'

import { disablePerson, enablePerson, getPerson, listPersons } from '@/api/persons'
import PersonFormDrawer from '@/components/PersonFormDrawer.vue'
import StatusPill from '@/components/StatusPill.vue'
import type { Page, PersonDetail, PersonListItem } from '@/types/api'
import { describeError, isAbortError } from '@/utils/errors'
import { formatDateTime, formatValidity } from '@/utils/format'
import { PERSON_STATUS_OPTIONS, personStatusLabel } from '@/utils/labels'

const route = useRoute()
const router = useRouter()

const PAGE_SIZES = [10, 20, 50, 100] as const

/* ---------- 从 URL query 派生筛选条件 ---------- */
function queryText(raw: unknown): string {
  return typeof raw === 'string' ? raw.trim() : ''
}

const applied = computed(() => {
  const q = route.query
  const status = queryText(q.status)
  const pageRaw = Number(queryText(q.page))
  const sizeRaw = Number(queryText(q.page_size))
  return {
    query: queryText(q.query),
    status: status === 'active' || status === 'disabled' ? status : '',
    page: Number.isInteger(pageRaw) && pageRaw >= 1 ? pageRaw : 1,
    pageSize: (PAGE_SIZES as readonly number[]).includes(sizeRaw) ? sizeRaw : 20,
  }
})

const hasFilters = computed(() => Boolean(applied.value.query || applied.value.status))

/* ---------- 草稿（输入框未提交的值） ---------- */
const draft = reactive({ query: '', status: '' })

watch(
  applied,
  (value) => {
    draft.query = value.query
    draft.status = value.status
  },
  { immediate: true },
)

/* ---------- 列表状态 ---------- */
const loading = ref(false)
const loadedOnce = ref(false)
const errorMessage = ref('')
const rows = ref<PersonListItem[]>([])
const total = ref(0)
const page = ref(1)
const pageSize = ref(20)

let controller: AbortController | null = null
let requestSeq = 0

async function load(): Promise<void> {
  const seq = ++requestSeq
  controller?.abort()
  controller = new AbortController()
  const current = applied.value
  loading.value = true
  errorMessage.value = ''
  try {
    const data: Page<PersonListItem> = await listPersons(
      {
        query: current.query || undefined,
        status: current.status || undefined,
        page: current.page,
        page_size: current.pageSize,
      },
      controller.signal,
    )
    if (seq !== requestSeq) return
    rows.value = Array.isArray(data.items) ? data.items : []
    total.value = typeof data.total === 'number' ? data.total : 0
    page.value = typeof data.page === 'number' ? data.page : current.page
    pageSize.value = typeof data.page_size === 'number' ? data.page_size : current.pageSize
    const maxPage = Math.max(1, Math.ceil(total.value / pageSize.value))
    if (total.value > 0 && current.page > maxPage) {
      void replaceQuery({ page: maxPage })
      return
    }
  } catch (error) {
    if (seq !== requestSeq || isAbortError(error)) return
    errorMessage.value = describeError(error, '加载人员列表失败')
    rows.value = []
    total.value = 0
  } finally {
    if (seq === requestSeq) {
      loading.value = false
      loadedOnce.value = true
    }
  }
}

watch(
  applied,
  () => {
    void load()
  },
  { immediate: true },
)

function replaceQuery(patch: Record<string, string | number | undefined>): void {
  const base: Record<string, string> = {}
  for (const [key, value] of Object.entries(route.query)) {
    if (typeof value === 'string') base[key] = value
  }
  for (const [key, value] of Object.entries(patch)) {
    if (value === undefined || value === '') delete base[key]
    else base[key] = String(value)
  }
  void router.replace({ path: '/persons', query: base })
}

function applyFilters(): void {
  replaceQuery({
    query: draft.query.trim(),
    status: draft.status,
    page: undefined,
  })
}

function resetFilters(): void {
  draft.query = ''
  draft.status = ''
  void router.replace({ path: '/persons', query: {} })
}

function onPageChange(next: number): void {
  replaceQuery({ page: next === 1 ? undefined : next })
}

function onPageSizeChange(next: number): void {
  replaceQuery({ page_size: next === 20 ? undefined : next, page: undefined })
}

/* ---------- 抽屉（新建 / 编辑） ---------- */
const drawerVisible = ref(false)
const drawerMode = ref<'create' | 'edit'>('create')
const editPerson = ref<PersonDetail | null>(null)
const editLoadingId = ref<string | null>(null)

function openCreate(): void {
  drawerMode.value = 'create'
  editPerson.value = null
  drawerVisible.value = true
}

async function openEdit(row: PersonListItem): Promise<void> {
  if (editLoadingId.value) return
  editLoadingId.value = row.id
  try {
    const detail = await getPerson(row.id)
    editPerson.value = detail
    drawerMode.value = 'edit'
    drawerVisible.value = true
  } catch (error) {
    ElMessage.error(describeError(error, '加载人员详情失败，无法编辑'))
  } finally {
    editLoadingId.value = null
  }
}

function onSaved(): void {
  void load()
}

/* ---------- 启用 / 停用 ---------- */
const togglingId = ref<string | null>(null)

async function toggleStatus(row: PersonListItem): Promise<void> {
  if (togglingId.value) return
  const disabling = row.status === 'active'
  const actionText = disabling ? '停用' : '启用'
  try {
    await ElMessageBox.confirm(
      disabling
        ? `停用后「${row.name}（${row.person_no}）」将无法通过人脸识别通行，历史记录保留。确定停用吗？`
        : `启用后「${row.name}（${row.person_no}）」将恢复按有效期与通行时段判定。确定启用吗？`,
      `${actionText}人员`,
      {
        confirmButtonText: `确认${actionText}`,
        cancelButtonText: '取消',
        type: disabling ? 'warning' : 'info',
        distinguishCancelAndClose: true,
      },
    )
  } catch {
    return
  }
  togglingId.value = row.id
  try {
    const result = disabling ? await disablePerson(row.id) : await enablePerson(row.id)
    if (result.gallery_reloaded === false) {
      ElMessage.warning(
        `已${actionText}人员 ${row.person_no}，但底库重载未确认生效，如通行异常请稍后重试或重启推理服务`,
      )
    } else {
      ElMessage.success(`已${actionText}人员 ${row.person_no}`)
    }
    await load()
  } catch (error) {
    ElMessage.error(describeError(error, `${actionText}失败，请稍后重试`))
  } finally {
    togglingId.value = null
  }
}

function statusTone(status: string): 'ok' | 'bad' | 'neutral' {
  if (status === 'active') return 'ok'
  if (status === 'disabled') return 'bad'
  return 'neutral'
}

function templateTone(row: PersonListItem): 'ok' | 'warn' | 'neutral' {
  if (row.usable_template_count > 0) return 'ok'
  if (row.template_count > 0) return 'warn'
  return 'neutral'
}

onBeforeUnmount(() => {
  requestSeq += 1
  controller?.abort()
})
</script>

<template>
  <div class="page persons-page">
    <!-- 筛选工具栏 -->
    <section class="fa-panel toolbar-panel">
      <form class="toolbar" novalidate @submit.prevent="applyFilters">
        <div class="toolbar__field toolbar__field--search">
          <label class="sr-only" for="persons-query">搜索人员</label>
          <el-input
            id="persons-query"
            v-model="draft.query"
            :prefix-icon="Search"
            placeholder="搜索人员编号、姓名或备注"
            clearable
            @clear="applyFilters"
          />
        </div>
        <div class="toolbar__field">
          <label class="sr-only" for="persons-status">状态筛选</label>
          <el-select
            id="persons-status"
            v-model="draft.status"
            placeholder="全部状态"
            clearable
            class="toolbar__select"
            @change="applyFilters"
          >
            <el-option
              v-for="opt in PERSON_STATUS_OPTIONS"
              :key="opt.value"
              :label="opt.label"
              :value="opt.value"
            />
          </el-select>
        </div>
        <el-button type="primary" native-type="submit" :icon="Search">查询</el-button>
        <el-button :disabled="!hasFilters && !draft.query && !draft.status" @click="resetFilters">
          重置
        </el-button>
        <span class="toolbar__spacer" />
        <el-button type="primary" plain :icon="Plus" class="toolbar__new" @click="openCreate">
          新建人员
        </el-button>
      </form>
      <div v-if="hasFilters" class="toolbar__active">
        <span class="toolbar__active-label">当前筛选：</span>
        <span v-if="applied.query" class="filter-chip">
          关键词：<b class="mono">{{ applied.query }}</b>
        </span>
        <span v-if="applied.status" class="filter-chip">
          状态：<b>{{ personStatusLabel(applied.status) }}</b>
        </span>
        <span class="toolbar__count">共 {{ total }} 人</span>
      </div>
    </section>

    <!-- 列表 -->
    <section class="fa-panel list-panel">
      <!-- 错误态 -->
      <div v-if="errorMessage && !loading" class="state-box state-box--error" role="alert">
        <svg viewBox="0 0 48 48" width="42" height="42" aria-hidden="true">
          <circle cx="24" cy="24" r="20" fill="none" stroke="currentColor" stroke-width="2" opacity="0.4" />
          <path d="M24 14v12" stroke="currentColor" stroke-width="2.6" stroke-linecap="round" />
          <circle cx="24" cy="32" r="1.6" fill="currentColor" />
        </svg>
        <p class="state-box__title">人员列表加载失败</p>
        <p class="state-box__desc">{{ errorMessage }}</p>
        <el-button type="primary" plain :icon="Refresh" @click="load">重新加载</el-button>
      </div>

      <!-- 首次加载骨架 -->
      <div v-else-if="!loadedOnce" class="table-skeleton" role="status" aria-label="人员列表加载中">
        <div class="table-skeleton__head fa-skel" />
        <div v-for="n in 6" :key="n" class="table-skeleton__row">
          <div class="fa-skel table-skeleton__cell table-skeleton__cell--sm" />
          <div class="fa-skel table-skeleton__cell table-skeleton__cell--md" />
          <div class="fa-skel table-skeleton__cell table-skeleton__cell--xs" />
          <div class="fa-skel table-skeleton__cell table-skeleton__cell--md" />
          <div class="fa-skel table-skeleton__cell table-skeleton__cell--md" />
          <div class="fa-skel table-skeleton__cell table-skeleton__cell--sm" />
          <div class="fa-skel table-skeleton__cell table-skeleton__cell--lg" />
        </div>
      </div>

      <template v-else>
        <el-table
          v-loading="loading"
          :data="rows"
          row-key="id"
          class="persons-table"
          :empty-text="hasFilters ? '没有符合筛选条件的人员' : '还没有登记任何人员'"
        >
          <el-table-column label="编号" min-width="128" prop="person_no">
            <template #default="{ row }">
              <RouterLink :to="`/persons/${encodeURIComponent(row.id)}`" class="cell-link mono">
                {{ row.person_no }}
              </RouterLink>
            </template>
          </el-table-column>

          <el-table-column label="姓名" min-width="110" prop="name">
            <template #default="{ row }">
              <span class="cell-name">{{ row.name }}</span>
            </template>
          </el-table-column>

          <el-table-column label="状态" width="88">
            <template #default="{ row }">
              <StatusPill :tone="statusTone(row.status)" dot>
                {{ personStatusLabel(row.status) }}
              </StatusPill>
            </template>
          </el-table-column>

          <el-table-column label="有效期" min-width="170">
            <template #default="{ row }">
              <span class="cell-validity">{{ formatValidity(row.valid_from, row.valid_until) }}</span>
            </template>
          </el-table-column>

          <el-table-column label="模板数 / 可用" width="122" align="center">
            <template #default="{ row }">
              <span class="cell-tpl">
                <span class="mono cell-tpl__total">{{ row.template_count }}</span>
                <span class="cell-tpl__sep">/</span>
                <span class="mono cell-tpl__usable" :class="`is-${templateTone(row)}`">
                  {{ row.usable_template_count }}
                </span>
              </span>
            </template>
          </el-table-column>

          <el-table-column label="创建时间" min-width="158">
            <template #default="{ row }">
              <span class="mono cell-time">{{ formatDateTime(row.created_at) }}</span>
            </template>
          </el-table-column>

          <el-table-column label="操作" width="226" fixed="right">
            <template #default="{ row }">
              <div class="row-actions">
                <RouterLink :to="`/persons/${encodeURIComponent(row.id)}`" class="row-actions__link">
                  查看详情
                </RouterLink>
                <el-button
                  link
                  type="primary"
                  size="small"
                  :loading="editLoadingId === row.id"
                  :disabled="togglingId === row.id"
                  @click="openEdit(row)"
                >
                  编辑
                </el-button>
                <el-button
                  link
                  :type="row.status === 'active' ? 'danger' : 'success'"
                  size="small"
                  :loading="togglingId === row.id"
                  :disabled="editLoadingId === row.id"
                  @click="toggleStatus(row)"
                >
                  {{ row.status === 'active' ? '停用' : '启用' }}
                </el-button>
              </div>
            </template>
          </el-table-column>

          <template #empty>
            <div class="empty-box">
              <svg viewBox="0 0 48 48" width="44" height="44" aria-hidden="true">
                <rect x="8" y="12" width="32" height="26" rx="5" fill="none" stroke="currentColor" stroke-width="2" />
                <circle cx="19" cy="24" r="4" fill="none" stroke="currentColor" stroke-width="2" />
                <path d="M12.5 33c1.2-3.4 3.6-5.2 6.5-5.2s5.3 1.8 6.5 5.2" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" />
                <path d="M29 21h6M29 26h6" stroke="currentColor" stroke-width="2" stroke-linecap="round" opacity="0.6" />
              </svg>
              <p class="empty-box__title">
                {{ hasFilters ? '没有符合条件的人员' : '尚未登记人员' }}
              </p>
              <p class="empty-box__desc">
                {{ hasFilters ? '请调整关键词或状态筛选后重试。' : '点击「新建人员」登记第一位人员，再为其录入人脸模板。' }}
              </p>
              <div class="empty-box__actions">
                <el-button v-if="hasFilters" @click="resetFilters">清空筛选</el-button>
                <el-button v-else type="primary" :icon="Plus" @click="openCreate">新建人员</el-button>
              </div>
            </div>
          </template>
        </el-table>

        <div v-if="total > 0" class="pager">
          <span class="pager__summary">
            共 <b class="mono">{{ total }}</b> 条 · 第 <b class="mono">{{ page }}</b> /
            <b class="mono">{{ Math.max(1, Math.ceil(total / pageSize)) }}</b> 页
          </span>
          <el-pagination
            :current-page="page"
            :page-size="pageSize"
            :page-sizes="[...PAGE_SIZES]"
            :total="total"
            background
            layout="sizes, prev, pager, next, jumper"
            @current-change="onPageChange"
            @size-change="onPageSizeChange"
          />
        </div>
      </template>
    </section>

    <PersonFormDrawer
      v-model="drawerVisible"
      :mode="drawerMode"
      :person="editPerson"
      @saved="onSaved"
    />
  </div>
</template>

<style scoped>
.persons-page {
  display: flex;
  flex-direction: column;
  gap: 14px;
}

.toolbar-panel {
  padding: 12px 14px;
}

.toolbar {
  display: flex;
  align-items: center;
  flex-wrap: wrap;
  gap: 8px;
}

.toolbar :deep(.el-button + .el-button) {
  margin-left: 0;
}

.toolbar__field--search {
  width: 280px;
}

.toolbar__select {
  width: 140px;
}

.toolbar__spacer {
  flex: 1;
  min-width: 8px;
}

.toolbar__new {
  font-weight: 600;
}

.toolbar__active {
  display: flex;
  align-items: center;
  flex-wrap: wrap;
  gap: 8px;
  margin-top: 10px;
  padding-top: 10px;
  border-top: 1px dashed var(--fa-border);
  font-size: 12px;
  color: var(--fa-ink-500);
}

.toolbar__active-label {
  color: var(--fa-ink-400);
}

.filter-chip {
  display: inline-flex;
  align-items: center;
  gap: 4px;
  padding: 2px 8px;
  border-radius: 4px;
  background: var(--fa-teal-050);
  border: 1px solid rgba(31, 111, 120, 0.18);
  color: var(--fa-teal-700);
}

.filter-chip b {
  font-weight: 600;
  color: var(--fa-ink-900);
}

.toolbar__count {
  margin-left: auto;
  color: var(--fa-ink-400);
}

/* ---- 面板 ---- */
.list-panel {
  overflow: hidden;
}

.persons-table {
  width: 100%;
}

.cell-link {
  color: var(--fa-teal-600);
  font-weight: 600;
  text-decoration: none;
  border-bottom: 1px solid transparent;
}

.cell-link:hover {
  color: var(--fa-teal-700);
  border-bottom-color: rgba(31, 111, 120, 0.4);
}

.cell-name {
  font-weight: 600;
  color: var(--fa-ink-900);
}

.cell-validity {
  font-size: 13px;
  color: var(--fa-ink-700);
}

.cell-tpl {
  display: inline-flex;
  align-items: baseline;
  gap: 3px;
  font-size: 13px;
}

.cell-tpl__total {
  font-weight: 600;
  color: var(--fa-ink-900);
}

.cell-tpl__sep {
  color: var(--fa-ink-300);
}

.cell-tpl__usable.is-ok {
  color: var(--fa-green-700);
  font-weight: 600;
}

.cell-tpl__usable.is-warn {
  color: var(--fa-amber-700);
  font-weight: 600;
}

.cell-tpl__usable.is-neutral {
  color: var(--fa-ink-400);
}

.cell-time {
  font-size: 12.5px;
  color: var(--fa-ink-500);
}

.row-actions {
  display: flex;
  align-items: center;
  gap: 4px;
  white-space: nowrap;
}

.row-actions :deep(.el-button + .el-button) {
  margin-left: 4px;
}

.row-actions__link {
  font-size: 12px;
  font-weight: 600;
  color: var(--fa-teal-600);
  text-decoration: none;
  padding: 0 4px;
  line-height: 1;
  border-right: 1px solid var(--fa-border);
  margin-right: 2px;
}

.row-actions__link:hover {
  color: var(--fa-teal-700);
  text-decoration: underline;
}

/* ---- 状态 ---- */
.table-skeleton {
  padding: 0 14px 14px;
}

.table-skeleton__head {
  height: 40px;
  margin: 0 -14px;
  border-radius: 0;
}

.table-skeleton__row {
  display: flex;
  align-items: center;
  gap: 18px;
  height: 52px;
  border-bottom: 1px solid var(--fa-border);
}

.table-skeleton__cell {
  height: 14px;
}

.table-skeleton__cell--xs {
  width: 44px;
}

.table-skeleton__cell--sm {
  width: 76px;
}

.table-skeleton__cell--md {
  width: 120px;
}

.table-skeleton__cell--lg {
  width: 180px;
  margin-left: auto;
}

.state-box {
  display: flex;
  flex-direction: column;
  align-items: center;
  gap: 8px;
  padding: 46px 20px;
  text-align: center;
}

.state-box--error {
  color: var(--fa-red-600);
}

.state-box__title {
  margin: 4px 0 0;
  font-size: 15px;
  font-weight: 700;
  color: var(--fa-ink-900);
}

.state-box__desc {
  margin: 0 0 6px;
  font-size: 13px;
  color: var(--fa-ink-500);
  max-width: 420px;
}

.empty-box {
  display: flex;
  flex-direction: column;
  align-items: center;
  gap: 6px;
  padding: 40px 16px;
  color: var(--fa-ink-300);
  line-height: 1.5;
}

.empty-box__title {
  margin: 6px 0 0;
  font-size: 14px;
  font-weight: 700;
  color: var(--fa-ink-700);
}

.empty-box__desc {
  margin: 0;
  font-size: 13px;
  color: var(--fa-ink-400);
}

.empty-box__actions {
  margin-top: 8px;
}

.pager {
  display: flex;
  align-items: center;
  justify-content: space-between;
  flex-wrap: wrap;
  gap: 10px;
  padding: 12px 16px;
  border-top: 1px solid var(--fa-border);
  background: var(--fa-surface);
}

.pager__summary {
  font-size: 12px;
  color: var(--fa-ink-500);
}

.pager__summary b {
  color: var(--fa-ink-900);
  font-weight: 600;
}

@media (max-width: 1100px) {
  .toolbar__spacer {
    display: none;
  }
}
</style>
