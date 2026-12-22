<script setup lang="ts">
/** 通行事件详情弹窗：按需拉取 GET /api/events/{id}，展示全部字段与抓拍大图。 */
import { ref, watch } from 'vue'
import { useRouter } from 'vue-router'

import { getEvent } from '@/api/events'
import type { EventDetail } from '@/types/api'
import { describeError, isAbortError, isApiError } from '@/utils/errors'
import { formatDateTime, formatMetric, formatSimilarity } from '@/utils/format'
import { decisionLabel, decisionTone, reasonLabel, snapshotStatusLabel } from '@/utils/labels'

import SnapshotImage from './SnapshotImage.vue'
import StatusPill from './StatusPill.vue'

const props = defineProps<{
  eventId: string | null
}>()

const visible = defineModel<boolean>({ default: false })
const router = useRouter()

const detail = ref<EventDetail | null>(null)
const loading = ref(false)
const errorMessage = ref('')
const errorCode = ref('')

let controller: AbortController | null = null
let requestSeq = 0

async function load(id: string): Promise<void> {
  const seq = ++requestSeq
  controller?.abort()
  controller = new AbortController()
  loading.value = true
  errorMessage.value = ''
  errorCode.value = ''
  detail.value = null
  try {
    const data = await getEvent(id, controller.signal)
    if (seq !== requestSeq) return
    detail.value = data
  } catch (error) {
    if (seq !== requestSeq || isAbortError(error)) return
    errorCode.value = isApiError(error) ? error.code : ''
    errorMessage.value = describeError(error, '加载事件详情失败')
  } finally {
    if (seq === requestSeq) loading.value = false
  }
}

watch(
  () => [visible.value, props.eventId] as const,
  ([open, id]) => {
    if (open && id) {
      void load(id)
    } else if (!open) {
      requestSeq += 1
      controller?.abort()
      loading.value = false
    }
  },
  { immediate: true },
)

function retry(): void {
  if (props.eventId) void load(props.eventId)
}

function goPerson(): void {
  if (detail.value?.person_id) {
    visible.value = false
    void router.push(`/persons/${encodeURIComponent(detail.value.person_id)}`)
  }
}

function toneOfDecision(code: string): 'ok' | 'bad' | 'warn' | 'neutral' {
  return decisionTone(code)
}
</script>

<template>
  <el-dialog
    v-model="visible"
    title="通行事件详情"
    width="760px"
    top="5vh"
    destroy-on-close
    append-to-body
    class="event-dialog"
  >
    <div v-if="loading" class="ed-skeleton" role="status" aria-label="正在加载事件详情">
      <div class="ed-skeleton__grid">
        <div v-for="n in 8" :key="n" class="fa-skel ed-skeleton__cell" />
      </div>
      <div class="fa-skel ed-skeleton__image" />
    </div>

    <div v-else-if="errorMessage" class="ed-error" role="alert">
      <p class="ed-error__title">无法加载事件详情</p>
      <p class="ed-error__msg">{{ errorMessage }}</p>
      <p v-if="errorCode" class="ed-error__code mono">错误码：{{ errorCode }}</p>
      <el-button type="primary" plain size="small" @click="retry">重试</el-button>
    </div>

    <div v-else-if="detail" class="ed">
      <div class="ed__head">
        <StatusPill :tone="toneOfDecision(detail.decision)" dot>
          {{ decisionLabel(detail.decision) }}
        </StatusPill>
        <span class="ed__reason">{{ reasonLabel(detail.decision_reason) }}</span>
        <span v-if="detail.is_stranger" class="ed__stranger">未登记陌生人</span>
        <span class="ed__time mono">{{ formatDateTime(detail.occurred_at) }}</span>
      </div>

      <div class="ed__body">
        <dl class="ed__grid">
          <div class="ed__item">
            <dt>事件 ID</dt>
            <dd class="mono ed__break">{{ detail.id }}</dd>
          </div>
          <div class="ed__item">
            <dt>发生时间</dt>
            <dd class="mono">{{ formatDateTime(detail.occurred_at) }}</dd>
          </div>
          <div class="ed__item">
            <dt>决策</dt>
            <dd>
              <StatusPill :tone="toneOfDecision(detail.decision)">
                {{ decisionLabel(detail.decision) }}
              </StatusPill>
              <span class="ed__code mono">{{ detail.decision }}</span>
            </dd>
          </div>
          <div class="ed__item">
            <dt>原因</dt>
            <dd>
              {{ reasonLabel(detail.decision_reason) }}
              <span class="ed__code mono">{{ detail.decision_reason }}</span>
            </dd>
          </div>
          <div class="ed__item">
            <dt>是否陌生人</dt>
            <dd>{{ detail.is_stranger ? '是（未匹配到已登记人员）' : '否' }}</dd>
          </div>
          <div class="ed__item">
            <dt>人员编号</dt>
            <dd class="mono">{{ detail.person_no ?? '—' }}</dd>
          </div>
          <div class="ed__item">
            <dt>姓名</dt>
            <dd>
              <template v-if="detail.person_id">
                <button type="button" class="ed__link" @click="goPerson">
                  {{ detail.person_name ?? '（未知姓名）' }}
                </button>
                <span class="ed__hint">查看人员</span>
              </template>
              <template v-else>—</template>
            </dd>
          </div>
          <div class="ed__item">
            <dt>相似度</dt>
            <dd class="mono">
              {{ formatSimilarity(detail.similarity) }}
              <span v-if="detail.similarity === null" class="ed__code">无匹配得分</span>
            </dd>
          </div>
          <div class="ed__item">
            <dt>判定阈值快照</dt>
            <dd class="mono">{{ formatMetric(detail.threshold_snapshot, 4) }}</dd>
          </div>
          <div class="ed__item">
            <dt>画面人数</dt>
            <dd class="mono">{{ detail.face_count }}</dd>
          </div>
          <div class="ed__item">
            <dt>跟踪 ID</dt>
            <dd class="mono">{{ detail.track_id ?? '—' }}</dd>
          </div>
          <div class="ed__item">
            <dt>抓拍状态</dt>
            <dd>
              {{ snapshotStatusLabel(detail.snapshot_status) }}
              <span class="ed__code mono">{{ detail.snapshot_status }}</span>
            </dd>
          </div>
          <div class="ed__item">
            <dt>入库时间</dt>
            <dd class="mono">{{ formatDateTime(detail.created_at) }}</dd>
          </div>
          <div class="ed__item">
            <dt>人员 ID</dt>
            <dd class="mono ed__break">{{ detail.person_id ?? '—' }}</dd>
          </div>
        </dl>

        <div class="ed__snap">
          <div class="ed__snap-head">
            <span class="ed__snap-title">抓拍画面</span>
            <span v-if="detail.snapshot_url" class="ed__snap-note mono">{{ detail.snapshot_status }}</span>
          </div>
          <SnapshotImage
            v-if="detail.snapshot_url"
            :url="detail.snapshot_url"
            :status="detail.snapshot_status"
            variant="full"
            :alt="`事件 ${detail.id} 抓拍画面`"
          />
          <div v-else class="ed__snap-none">
            <p>该事件未关联抓拍画面</p>
            <p class="ed__snap-none-sub">抓拍状态：{{ snapshotStatusLabel(detail.snapshot_status) }}</p>
          </div>
        </div>
      </div>
    </div>
  </el-dialog>
</template>

<style scoped>
.ed-skeleton__grid {
  display: grid;
  grid-template-columns: repeat(4, minmax(0, 1fr));
  gap: 10px;
  margin-bottom: 14px;
}

.ed-skeleton__cell {
  height: 44px;
}

.ed-skeleton__image {
  width: 100%;
  aspect-ratio: 16 / 9;
  border-radius: var(--fa-radius);
}

.ed-error {
  display: flex;
  flex-direction: column;
  align-items: flex-start;
  gap: 6px;
  padding: 16px;
  border-radius: var(--fa-radius);
  border: 1px solid rgba(184, 58, 51, 0.28);
  background: var(--fa-red-100);
  color: var(--fa-red-700);
}

.ed-error__title {
  margin: 0;
  font-weight: 700;
}

.ed-error__msg {
  margin: 0;
  font-size: 13px;
}

.ed-error__code {
  margin: 0 0 4px;
  font-size: 12px;
  opacity: 0.8;
}

.ed {
  display: flex;
  flex-direction: column;
  gap: 14px;
}

.ed__head {
  display: flex;
  align-items: center;
  flex-wrap: wrap;
  gap: 8px;
  padding-bottom: 12px;
  border-bottom: 1px solid var(--fa-border);
}

.ed__reason {
  font-weight: 600;
  color: var(--fa-ink-900);
  font-size: 14px;
}

.ed__stranger {
  font-size: 12px;
  color: var(--fa-amber-700);
  background: var(--fa-amber-100);
  padding: 1px 7px;
  border-radius: 4px;
  font-weight: 600;
}

.ed__time {
  margin-left: auto;
  font-size: 13px;
  color: var(--fa-ink-500);
}

.ed__body {
  display: grid;
  grid-template-columns: minmax(0, 1.15fr) minmax(0, 1fr);
  gap: 18px;
  align-items: start;
}

.ed__grid {
  margin: 0;
  display: grid;
  grid-template-columns: 1fr 1fr;
  gap: 0 14px;
}

.ed__item {
  padding: 7px 0;
  border-bottom: 1px dashed var(--fa-border);
  min-width: 0;
}

.ed__item dt {
  font-size: 11px;
  color: var(--fa-ink-400);
  letter-spacing: 0.04em;
  margin-bottom: 2px;
}

.ed__item dd {
  margin: 0;
  font-size: 13px;
  color: var(--fa-ink-900);
  display: flex;
  align-items: center;
  flex-wrap: wrap;
  gap: 4px 6px;
  min-height: 20px;
}

.ed__code {
  font-size: 11px;
  color: var(--fa-ink-400);
  background: var(--fa-surface-sunken);
  border-radius: 3px;
  padding: 0 4px;
  line-height: 1.6;
}

.ed__break {
  word-break: break-all;
}

.ed__link {
  border: none;
  background: none;
  padding: 0;
  color: var(--fa-teal-600);
  font-size: 13px;
  font-weight: 600;
  cursor: pointer;
  text-decoration: underline;
  text-decoration-color: rgba(31, 111, 120, 0.35);
  text-underline-offset: 2px;
}

.ed__link:hover {
  color: var(--fa-teal-700);
  text-decoration-color: currentColor;
}

.ed__hint {
  font-size: 11px;
  color: var(--fa-ink-400);
}

.ed__snap {
  display: flex;
  flex-direction: column;
  gap: 6px;
  position: sticky;
  top: 0;
}

.ed__snap-head {
  display: flex;
  align-items: center;
  justify-content: space-between;
}

.ed__snap-title {
  font-size: 12px;
  font-weight: 700;
  color: var(--fa-ink-500);
  letter-spacing: 0.04em;
}

.ed__snap-note {
  font-size: 11px;
  color: var(--fa-ink-400);
}

.ed__snap-none {
  display: flex;
  flex-direction: column;
  align-items: center;
  justify-content: center;
  gap: 4px;
  min-height: 180px;
  padding: 20px;
  border: 1px dashed var(--fa-border-strong);
  border-radius: var(--fa-radius);
  background: var(--fa-surface-sunken);
  color: var(--fa-ink-500);
  font-size: 13px;
  text-align: center;
}

.ed__snap-none p {
  margin: 0;
}

.ed__snap-none-sub {
  font-size: 12px;
  color: var(--fa-ink-400);
}

@media (max-width: 720px) {
  .ed__body {
    grid-template-columns: 1fr;
  }

  .ed__grid {
    grid-template-columns: 1fr;
  }

  .ed-skeleton__grid {
    grid-template-columns: repeat(2, minmax(0, 1fr));
  }
}
</style>
