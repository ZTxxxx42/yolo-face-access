<script setup lang="ts">
/**
 * 人员详情：基础信息、通行时段、人脸模板管理（上传注册 / 摄像头抓拍注册 / 删除模板）。
 * - 上传：multipart 字段 file，JPEG/PNG/WebP（提交前做类型与大小初筛）；
 * - 422 质量码展示中文说明并对比 details.metrics 与 details.thresholds；
 * - 409 template_limit_reached / 413 / 415 / 503 camera_unavailable|inference_unavailable 分别给出可理解提示；
 * - 删除模板读取 X-Gallery-Reloaded 响应头，未重载时给出警告。
 */
import { ArrowLeft, Camera, Delete, Edit, Picture, Refresh, Upload } from '@element-plus/icons-vue'
import { computed, onBeforeUnmount, reactive, ref, watch } from 'vue'
import { useRoute, useRouter } from 'vue-router'

import { captureFace, deleteFace, faceImageUrl, uploadFace } from '@/api/faces'
import { disablePerson, enablePerson, getPerson } from '@/api/persons'
import PersonFormDrawer from '@/components/PersonFormDrawer.vue'
import StatusPill from '@/components/StatusPill.vue'
import type { FaceRegistrationResult, FaceTemplate, PersonDetail } from '@/types/api'
import { describeError, friendlyMessage, isAbortError, isApiError } from '@/utils/errors'
import {
  formatByteSize,
  formatDateTime,
  formatMetric,
  formatSimilarity,
  formatValidity,
} from '@/utils/format'
import {
  faceSourceLabel,
  personStatusLabel,
  QUALITY_ERROR_HINTS,
  qualityErrorHint,
} from '@/utils/labels'
import { describeSchedule, normalizeSchedules } from '@/utils/schedules'

const route = useRoute()
const router = useRouter()

const ACCEPTED_TYPES = ['image/jpeg', 'image/png', 'image/webp'] as const
const ACCEPT_ATTR = ACCEPTED_TYPES.join(',')

/* ---------- 详情加载 ---------- */
const personId = computed(() => String(route.params.id ?? ''))
const detail = ref<PersonDetail | null>(null)
const loading = ref(false)
const loadedOnce = ref(false)
const errorMessage = ref('')
const errorStatus = ref(0)
const errorCode = ref('')

// 注册状态需在下方 immediate watch 之前声明：watch 回调在 setup 期间同步执行，
// 若声明在后会触发 TDZ（Cannot access 'regError' before initialization）。
const regError = ref<RegErrorState | null>(null)
const regResult = ref<FaceRegistrationResult | null>(null)

let controller: AbortController | null = null
let requestSeq = 0

async function load(options: { silent?: boolean } = {}): Promise<void> {
  const seq = ++requestSeq
  controller?.abort()
  controller = new AbortController()
  if (!options.silent) {
    loading.value = true
    errorMessage.value = ''
    errorStatus.value = 0
    errorCode.value = ''
  }
  try {
    const data = await getPerson(personId.value, controller.signal)
    if (seq !== requestSeq) return
    detail.value = data
    errorMessage.value = ''
  } catch (error) {
    if (seq !== requestSeq || isAbortError(error)) return
    errorMessage.value = describeError(error, '加载人员详情失败')
    errorStatus.value = isApiError(error) ? error.status : 0
    errorCode.value = isApiError(error) ? error.code : ''
    if (!options.silent) detail.value = null
  } finally {
    if (seq === requestSeq) {
      loading.value = false
      loadedOnce.value = true
    }
  }
}

watch(
  personId,
  () => {
    regError.value = null
    regResult.value = null
    void load()
  },
  { immediate: true },
)

const schedules = computed(() => normalizeSchedules(detail.value?.schedules))
const faces = computed<FaceTemplate[]>(() => (Array.isArray(detail.value?.faces) ? detail.value.faces : []))
const isNotFound = computed(() => errorStatus.value === 404)

const statusTone = computed<'ok' | 'bad' | 'neutral'>(() => {
  const status = detail.value?.status
  if (status === 'active') return 'ok'
  if (status === 'disabled') return 'bad'
  return 'neutral'
})

/* ---------- 编辑 / 启停 ---------- */
const drawerVisible = ref(false)
const toggling = ref(false)

function openEdit(): void {
  if (!detail.value) return
  drawerVisible.value = true
}

function onSaved(): void {
  void load({ silent: true })
}

async function toggleStatus(): Promise<void> {
  const current = detail.value
  if (!current || toggling.value) return
  const disabling = current.status === 'active'
  const actionText = disabling ? '停用' : '启用'
  try {
    await ElMessageBox.confirm(
      disabling
        ? `停用后「${current.name}（${current.person_no}）」将无法通过人脸识别通行，历史记录保留。确定停用吗？`
        : `启用后「${current.name}（${current.person_no}）」将恢复按有效期与通行时段判定。确定启用吗？`,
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
  toggling.value = true
  try {
    const updated = disabling ? await disablePerson(current.id) : await enablePerson(current.id)
    if (updated.gallery_reloaded === false) {
      ElMessage.warning(`已${actionText}人员，但底库重载未确认生效，如通行异常请稍后重试或重启推理服务`)
    } else {
      ElMessage.success(`已${actionText}人员 ${current.person_no}`)
    }
    await load({ silent: true })
  } catch (error) {
    ElMessage.error(describeError(error, `${actionText}失败，请稍后重试`))
  } finally {
    toggling.value = false
  }
}

/* ---------- 人脸注册（上传 / 抓拍） ---------- */
interface QualityRow {
  label: string
  metricKey: string
  metricValue: number | null
  thresholdKey: string
  thresholdValue: number | null
  better: 'higher' | 'lower'
  digits: number
}

interface RegErrorState {
  code: string
  title: string
  message: string
  hint: string
  techCode: string
  faceCount: number | null
  qualityRows: QualityRow[]
  maxBytes: number | null
  limit: number | null
}

const uploading = ref(false)
const capturing = ref(false)
const fileInput = ref<HTMLInputElement | null>(null)

const regBusy = computed(() => uploading.value || capturing.value)

function asRecord(value: unknown): Record<string, unknown> | null {
  return value && typeof value === 'object' && !Array.isArray(value)
    ? (value as Record<string, unknown>)
    : null
}

function numOf(record: Record<string, unknown> | null, key: string): number | null {
  if (!record) return null
  const raw = record[key]
  return typeof raw === 'number' && Number.isFinite(raw) ? raw : null
}

function buildQualityRows(details: Record<string, unknown> | null): QualityRow[] {
  const metrics = asRecord(details?.metrics)
  const thresholds = asRecord(details?.thresholds)
  if (!metrics && !thresholds) return []
  return [
    {
      label: '检测置信度',
      metricKey: 'det_score',
      metricValue: numOf(metrics, 'det_score'),
      thresholdKey: 'min_det_score',
      thresholdValue: numOf(thresholds, 'min_det_score'),
      better: 'higher',
      digits: 2,
    },
    {
      label: '清晰度（模糊分）',
      metricKey: 'blur_score',
      metricValue: numOf(metrics, 'blur_score'),
      thresholdKey: 'min_blur_score',
      thresholdValue: numOf(thresholds, 'min_blur_score'),
      better: 'higher',
      digits: 2,
    },
    {
      label: '人脸尺寸',
      metricKey: 'face_size_px',
      metricValue: numOf(metrics, 'face_size_px'),
      thresholdKey: 'min_face_size_px',
      thresholdValue: numOf(thresholds, 'min_face_size_px'),
      better: 'higher',
      digits: 0,
    },
    {
      label: '人脸占比',
      metricKey: 'face_ratio',
      metricValue: numOf(metrics, 'face_ratio'),
      thresholdKey: 'min_face_ratio',
      thresholdValue: numOf(thresholds, 'min_face_ratio'),
      better: 'higher',
      digits: 4,
    },
  ]
}

function formatQualityValue(value: number | null, digits: number): string {
  if (value === null) return '—'
  return digits === 0 ? `${Math.round(value)} px` : formatMetric(value, digits)
}

function describeRegError(error: unknown): RegErrorState {
  if (!isApiError(error)) {
    return {
      code: 'unknown',
      title: '人脸注册失败',
      message: describeError(error, '人脸注册失败，请稍后重试'),
      hint: '',
      techCode: '',
      faceCount: null,
      qualityRows: [],
      maxBytes: null,
      limit: null,
    }
  }
  const code = error.code
  const details = asRecord(error.details)
  const base: RegErrorState = {
    code,
    title: '人脸注册失败',
    message: describeError(error, '人脸注册失败，请稍后重试'),
    hint: '',
    techCode: code,
    faceCount: numOf(details, 'face_count'),
    qualityRows: [],
    maxBytes: numOf(details, 'max_bytes'),
    limit: numOf(details, 'limit'),
  }

  if (code in QUALITY_ERROR_HINTS) {
    const hint = qualityErrorHint(code, error.message)
    const serverMessage = error.fields.file || error.message
    return {
      ...base,
      title: '人脸质量校验未通过',
      message: serverMessage || hint,
      hint,
      qualityRows: buildQualityRows(details),
    }
  }
  if (code === 'template_limit_reached') {
    const limit = base.limit
    return {
      ...base,
      title: '人脸模板数量已达上限',
      message:
        limit !== null
          ? `该人员的人脸模板数量已达上限（最多 ${limit} 个），请先删除不再使用的模板后再注册。`
          : `${error.message || '该人员的人脸模板数量已达上限'}，请先删除不再使用的模板后再注册。`,
    }
  }
  if (code === 'payload_too_large' || error.status === 413) {
    const maxBytes = base.maxBytes
    return {
      ...base,
      title: '图片文件过大',
      message:
        maxBytes !== null
          ? `图片大小超过服务器上限 ${formatByteSize(maxBytes)}，请压缩或裁剪后重新上传。`
          : `${error.message || '图片文件过大'}，请压缩或裁剪后重新上传。`,
      maxBytes,
    }
  }
  if (code === 'unsupported_media_type' || error.status === 415) {
    return {
      ...base,
      title: '图片格式不受支持',
      message: error.message || '仅支持 JPEG / PNG / WebP 图片',
      hint: '请将图片转换为 JPEG、PNG 或 WebP 格式后重新上传。',
    }
  }
  if (code === 'camera_unavailable' || code === 'inference_unavailable') {
    return {
      ...base,
      title: code === 'camera_unavailable' ? '摄像头暂不可用' : '推理服务暂不可用',
      message: friendlyMessage(error),
      hint:
        code === 'camera_unavailable'
          ? '请确认摄像头已连接且未被其他程序占用；也可改用「上传图片」注册。'
          : '抓拍注册依赖推理服务，可稍后重试或改用「上传图片」注册。',
    }
  }
  return base
}

function applyClientError(code: string, title: string, message: string, hint = ''): void {
  regResult.value = null
  regError.value = {
    code,
    title,
    message,
    hint,
    techCode: code,
    faceCount: null,
    qualityRows: [],
    maxBytes: null,
    limit: null,
  }
}

function handleRegistrationSuccess(result: FaceRegistrationResult, via: 'upload' | 'capture'): void {
  regError.value = null
  regResult.value = result
  if (result.gallery_reloaded === false) {
    ElMessage.warning(
      `已${via === 'upload' ? '上传' : '抓拍'}注册人脸模板，但底库重载未确认生效，可能暂不可用于通行判定`,
    )
  } else {
    ElMessage.success(
      `人脸模板已注册${via === 'upload' ? '（上传）' : '（摄像头抓拍）'}，底库已刷新`,
    )
  }
  void load({ silent: true })
}

async function handleRegistrationFailure(error: unknown): Promise<void> {
  regResult.value = null
  regError.value = describeRegError(error)
}

function triggerUpload(): void {
  if (regBusy.value) return
  regError.value = null
  fileInput.value?.click()
}

async function onFilePicked(event: Event): Promise<void> {
  const input = event.target as HTMLInputElement
  const file = input.files?.[0]
  input.value = ''
  if (!file) return
  if (!(ACCEPTED_TYPES as readonly string[]).includes(file.type)) {
    applyClientError(
      'unsupported_media_type',
      '图片格式不受支持',
      `仅支持 JPEG / PNG / WebP 图片（当前文件类型：${file.type || '未知'}）`,
      '若文件扩展名为 .jpg/.jpeg/.png/.webp 仍无法识别，请重新导出或转换格式后再上传。',
    )
    return
  }
  if (file.size === 0) {
    applyClientError('invalid_image', '无效的图片文件', '所选文件为空（0 字节），请重新选择。')
    return
  }
  uploading.value = true
  regError.value = null
  try {
    const result = await uploadFace(personId.value, file)
    handleRegistrationSuccess(result, 'upload')
  } catch (error) {
    await handleRegistrationFailure(error)
  } finally {
    uploading.value = false
  }
}

async function handleCapture(): Promise<void> {
  if (regBusy.value) return
  capturing.value = true
  regError.value = null
  try {
    const result = await captureFace(personId.value)
    handleRegistrationSuccess(result, 'capture')
  } catch (error) {
    await handleRegistrationFailure(error)
  } finally {
    capturing.value = false
  }
}

/* ---------- 模板删除 ---------- */
const deletingId = ref<string | null>(null)
const brokenThumbs = reactive<Record<string, boolean>>({})

async function removeFace(face: FaceTemplate): Promise<void> {
  if (deletingId.value || regBusy.value) return
  try {
    await ElMessageBox.confirm(
      '删除后该人脸模板将不再参与识别，且无法恢复；如该人员没有其他可用模板，将无法通过人脸识别通行。确定删除吗？',
      '删除人脸模板',
      {
        confirmButtonText: '确认删除',
        cancelButtonText: '取消',
        type: 'warning',
        distinguishCancelAndClose: true,
      },
    )
  } catch {
    return
  }
  deletingId.value = face.id
  try {
    const { galleryReloaded } = await deleteFace(personId.value, face.id)
    if (galleryReloaded === false) {
      ElMessage.warning('人脸模板已删除，但底库重载未确认生效，旧模板可能仍短暂参与识别')
    } else if (galleryReloaded === null) {
      ElMessage.success('人脸模板已删除')
    } else {
      ElMessage.success('人脸模板已删除，底库已刷新')
    }
    if (regResult.value?.id === face.id) regResult.value = null
    await load({ silent: true })
  } catch (error) {
    ElMessage.error(describeError(error, '删除人脸模板失败，请稍后重试'))
  } finally {
    deletingId.value = null
  }
}

function onThumbError(faceId: string): void {
  brokenThumbs[faceId] = true
}

function compareRow(row: QualityRow): 'pass' | 'fail' | 'unknown' {
  if (row.metricValue === null || row.thresholdValue === null) return 'unknown'
  return row.metricValue >= row.thresholdValue ? 'pass' : 'fail'
}

function goBack(): void {
  void router.push('/persons')
}

function retryLoad(): void {
  void load()
}

onBeforeUnmount(() => {
  requestSeq += 1
  controller?.abort()
})
</script>

<template>
  <div class="page detail-page">
    <!-- 顶部导航 -->
    <div class="detail-nav">
      <button type="button" class="back-link" @click="goBack">
        <el-icon :size="14"><ArrowLeft /></el-icon>
        <span>返回人员列表</span>
      </button>
      <el-button :icon="Refresh" size="small" :loading="loading" @click="retryLoad">刷新</el-button>
    </div>

    <!-- 首次加载骨架 -->
    <div v-if="!loadedOnce" class="detail-skeleton" role="status" aria-label="人员详情加载中">
      <div class="fa-panel detail-skeleton__hero">
        <div class="fa-skel detail-skeleton__line detail-skeleton__line--lg" />
        <div class="fa-skel detail-skeleton__line detail-skeleton__line--sm" />
      </div>
      <div class="detail-skeleton__grid">
        <div class="fa-panel detail-skeleton__card">
          <div v-for="n in 6" :key="n" class="fa-skel detail-skeleton__line" />
        </div>
        <div class="fa-panel detail-skeleton__card">
          <div v-for="n in 3" :key="n" class="fa-skel detail-skeleton__line" />
        </div>
      </div>
    </div>

    <!-- 错误态 -->
    <section v-else-if="errorMessage && !detail" class="fa-panel detail-error" role="alert">
      <svg viewBox="0 0 48 48" width="46" height="46" aria-hidden="true">
        <circle cx="24" cy="24" r="20" fill="none" stroke="currentColor" stroke-width="2" opacity="0.4" />
        <path d="M24 14v12" stroke="currentColor" stroke-width="2.6" stroke-linecap="round" />
        <circle cx="24" cy="32" r="1.6" fill="currentColor" />
      </svg>
      <p class="detail-error__title">
        {{ isNotFound ? '未找到该人员' : '人员详情加载失败' }}
      </p>
      <p class="detail-error__desc">
        {{ isNotFound ? '该人员可能不存在或已被移除，请返回列表重新选择。' : errorMessage }}
      </p>
      <p v-if="errorCode && !isNotFound" class="detail-error__code mono">错误码：{{ errorCode }}</p>
      <div class="detail-error__actions">
        <el-button @click="goBack">返回列表</el-button>
        <el-button v-if="!isNotFound" type="primary" plain :icon="Refresh" @click="retryLoad">
          重新加载
        </el-button>
      </div>
    </section>

    <template v-else-if="detail">
      <!-- 基本信息 -->
      <section class="fa-panel hero">
        <div class="hero__main">
          <div class="hero__identity">
            <span class="hero__no mono">{{ detail.person_no }}</span>
            <h2 class="hero__name">{{ detail.name }}</h2>
            <StatusPill :tone="statusTone" dot>{{ personStatusLabel(detail.status) }}</StatusPill>
          </div>
          <div class="hero__meta">
            <el-button
              :icon="Edit"
              :disabled="toggling || regBusy"
              @click="openEdit"
            >
              编辑
            </el-button>
            <el-button
              :type="detail.status === 'active' ? 'danger' : 'success'"
              plain
              :loading="toggling"
              :disabled="regBusy"
              @click="toggleStatus"
            >
              {{ detail.status === 'active' ? '停用人员' : '启用人员' }}
            </el-button>
          </div>
        </div>

        <dl class="info-grid">
          <div class="info-grid__item">
            <dt>人员编号</dt>
            <dd class="mono">{{ detail.person_no }}</dd>
          </div>
          <div class="info-grid__item">
            <dt>姓名</dt>
            <dd>{{ detail.name }}</dd>
          </div>
          <div class="info-grid__item">
            <dt>状态</dt>
            <dd>
              <StatusPill :tone="statusTone">{{ personStatusLabel(detail.status) }}</StatusPill>
              <span v-if="detail.disabled_at" class="info-grid__sub mono">
                停用于 {{ formatDateTime(detail.disabled_at) }}
              </span>
            </dd>
          </div>
          <div class="info-grid__item">
            <dt>有效期</dt>
            <dd>{{ formatValidity(detail.valid_from, detail.valid_until) }}</dd>
          </div>
          <div class="info-grid__item">
            <dt>人脸模板</dt>
            <dd>
              <span class="mono">{{ detail.template_count }}</span> 个，可用
              <span class="mono" :class="detail.usable_template_count > 0 ? 'txt-ok' : 'txt-warn'">
                {{ detail.usable_template_count }}
              </span>
              个
            </dd>
          </div>
          <div class="info-grid__item">
            <dt>创建时间</dt>
            <dd class="mono">{{ formatDateTime(detail.created_at) }}</dd>
          </div>
          <div class="info-grid__item">
            <dt>最近更新</dt>
            <dd class="mono">{{ formatDateTime(detail.updated_at) }}</dd>
          </div>
          <div class="info-grid__item info-grid__item--wide">
            <dt>备注</dt>
            <dd class="info-grid__note">{{ detail.note || '—' }}</dd>
          </div>
        </dl>
      </section>

      <!-- 通行时段 -->
      <section class="fa-panel">
        <header class="fa-panel__head">
          <h2 class="fa-panel__title">通行时段</h2>
          <span class="fa-panel__meta">
            {{ schedules.length === 0 ? '未设置（全天允许）' : `共 ${schedules.length} 条规则` }}
          </span>
        </header>
        <div class="fa-panel__body">
          <div v-if="schedules.length === 0" class="sched-empty">
            <StatusPill tone="info" size="sm">全天允许通行</StatusPill>
            <span>未设置通行时段限制，该人员在有效期内任意时间均可通行（仍需人脸识别通过）。</span>
          </div>
          <ul v-else class="sched-list">
            <li v-for="(item, index) in schedules" :key="index" class="sched-item">
              <span class="sched-item__index mono">{{ String(index + 1).padStart(2, '0') }}</span>
              <span class="sched-item__text">{{ describeSchedule(item) }}</span>
            </li>
          </ul>
        </div>
      </section>

      <!-- 人脸模板 -->
      <section class="fa-panel">
        <header class="fa-panel__head faces-head">
          <div class="faces-head__left">
            <h2 class="fa-panel__title">人脸模板</h2>
            <span class="fa-panel__meta">
              共 {{ faces.length }} 个 · 可用 {{ faces.filter((f) => f.is_usable).length }} 个
            </span>
          </div>
          <div class="faces-head__actions">
            <input
              ref="fileInput"
              type="file"
              class="sr-only"
              :accept="ACCEPT_ATTR"
              tabindex="-1"
              aria-hidden="true"
              @change="onFilePicked"
            />
            <el-button
              type="primary"
              :icon="Upload"
              :loading="uploading"
              :disabled="capturing || toggling"
              @click="triggerUpload"
            >
              {{ uploading ? '正在上传注册…' : '上传图片注册' }}
            </el-button>
            <el-button
              :icon="Camera"
              :loading="capturing"
              :disabled="uploading || toggling"
              @click="handleCapture"
            >
              {{ capturing ? '正在抓拍注册…' : '摄像头抓拍注册' }}
            </el-button>
          </div>
        </header>

        <div class="fa-panel__body faces-body">
          <p class="faces-tip">
            支持 JPEG / PNG / WebP 单人正面照片；抓拍注册会从当前摄像头画面中截取一帧并进行质量校验。新注册的模板经底库刷新后生效。
          </p>

          <!-- 注册成功结果 -->
          <div v-if="regResult" class="reg-result" role="status">
            <div class="reg-result__head">
              <StatusPill tone="ok" size="sm" dot>注册成功</StatusPill>
              <span class="reg-result__title">
                已通过{{ faceSourceLabel(regResult.source) }}注册人脸模板
              </span>
              <span class="reg-result__time mono">{{ formatDateTime(regResult.created_at) }}</span>
            </div>
            <div class="reg-result__stats">
              <div class="reg-stat">
                <span class="reg-stat__label">自相似度</span>
                <span class="reg-stat__value mono">{{ formatSimilarity(regResult.similarity_to_self) }}</span>
              </div>
              <div class="reg-stat">
                <span class="reg-stat__label">检测置信度</span>
                <span class="reg-stat__value mono">{{ formatMetric(regResult.metrics?.det_score, 2) }}</span>
              </div>
              <div class="reg-stat">
                <span class="reg-stat__label">清晰度</span>
                <span class="reg-stat__value mono">{{ formatMetric(regResult.metrics?.blur_score, 2) }}</span>
              </div>
              <div class="reg-stat">
                <span class="reg-stat__label">人脸尺寸</span>
                <span class="reg-stat__value mono">
                  {{ regResult.metrics?.face_size_px != null ? `${Math.round(regResult.metrics.face_size_px)} px` : '—' }}
                </span>
              </div>
              <div class="reg-stat">
                <span class="reg-stat__label">人脸占比</span>
                <span class="reg-stat__value mono">{{ formatMetric(regResult.metrics?.face_ratio, 4) }}</span>
              </div>
              <div class="reg-stat">
                <span class="reg-stat__label">底库刷新</span>
                <span class="reg-stat__value">
                  <StatusPill :tone="regResult.gallery_reloaded ? 'ok' : 'warn'" size="sm">
                    {{ regResult.gallery_reloaded ? '已刷新' : '未确认生效' }}
                  </StatusPill>
                </span>
              </div>
            </div>
          </div>

          <!-- 注册失败（质量 / 上限 / 413 / 415 / 503 等） -->
          <div v-if="regError" class="reg-error" role="alert">
            <div class="reg-error__head">
              <svg viewBox="0 0 20 20" width="18" height="18" aria-hidden="true">
                <circle cx="10" cy="10" r="8" fill="none" stroke="currentColor" stroke-width="1.6" />
                <path d="M10 6v5" stroke="currentColor" stroke-width="1.8" stroke-linecap="round" />
                <circle cx="10" cy="14" r="1" fill="currentColor" />
              </svg>
              <div class="reg-error__titles">
                <p class="reg-error__title">{{ regError.title }}</p>
                <p class="reg-error__msg">{{ regError.message }}</p>
              </div>
              <span v-if="regError.techCode" class="reg-error__code mono">{{ regError.techCode }}</span>
            </div>
            <p v-if="regError.hint && regError.hint !== regError.message" class="reg-error__hint">
              {{ regError.hint }}
            </p>
            <p v-if="regError.faceCount !== null" class="reg-error__meta">
              画面中检测到人脸数量：<b class="mono">{{ regError.faceCount }}</b>
            </p>
            <div v-if="regError.qualityRows.length > 0" class="quality-table-wrap">
              <table class="quality-table">
                <thead>
                  <tr>
                    <th scope="col">质量指标</th>
                    <th scope="col">本次实测</th>
                    <th scope="col">最低阈值</th>
                    <th scope="col">判定</th>
                  </tr>
                </thead>
                <tbody>
                  <tr v-for="row in regError.qualityRows" :key="row.metricKey">
                    <td>{{ row.label }} <span class="mono quality-table__key">{{ row.metricKey }}</span></td>
                    <td class="mono">{{ formatQualityValue(row.metricValue, row.digits) }}</td>
                    <td class="mono quality-table__threshold">
                      ≥ {{ formatQualityValue(row.thresholdValue, row.digits) }}
                    </td>
                    <td>
                      <StatusPill
                        v-if="compareRow(row) !== 'unknown'"
                        :tone="compareRow(row) === 'pass' ? 'ok' : 'bad'"
                        size="sm"
                      >
                        {{ compareRow(row) === 'pass' ? '达标' : '未达标' }}
                      </StatusPill>
                      <span v-else class="muted">—</span>
                    </td>
                  </tr>
                </tbody>
              </table>
            </div>
            <button type="button" class="reg-error__close" aria-label="关闭错误提示" @click="regError = null">
              知道了
            </button>
          </div>

          <!-- 空态 -->
          <div v-if="faces.length === 0 && !loading" class="faces-empty">
            <span class="faces-empty__icon" aria-hidden="true">
              <el-icon :size="26"><Picture /></el-icon>
            </span>
            <p class="faces-empty__title">尚未录入人脸模板</p>
            <p class="faces-empty__desc">
              没有可用人脸模板时，该人员无法通过人脸识别通行。请点击右上角「上传图片注册」或「摄像头抓拍注册」。
            </p>
          </div>

          <!-- 模板列表 -->
          <div v-else v-loading="loading" class="face-grid">
            <article v-for="face in faces" :key="face.id" class="face-card" :class="{ 'is-unusable': !face.is_usable }">
              <div class="face-card__thumb">
                <img
                  v-if="!brokenThumbs[face.id]"
                  :src="faceImageUrl(face)"
                  :alt="`人脸模板 ${face.id} 缩略图`"
                  loading="lazy"
                  draggable="false"
                  @error="onThumbError(face.id)"
                />
                <div v-else class="face-card__thumb-fallback">
                  <el-icon :size="22"><Picture /></el-icon>
                  <span>缩略图不可用</span>
                </div>
                <StatusPill
                  class="face-card__state"
                  :tone="face.is_usable ? 'ok' : 'warn'"
                  size="sm"
                  dot
                >
                  {{ face.is_usable ? '可用' : '不可用' }}
                </StatusPill>
              </div>

              <div class="face-card__body">
                <div class="face-card__row">
                  <span class="face-card__source">{{ faceSourceLabel(face.source) }}</span>
                  <span class="face-card__time mono">{{ formatDateTime(face.created_at) }}</span>
                </div>
                <dl class="face-metrics">
                  <div class="face-metrics__item">
                    <dt>检测置信度</dt>
                    <dd class="mono">{{ formatMetric(face.det_score, 2) }}</dd>
                  </div>
                  <div class="face-metrics__item">
                    <dt>清晰度</dt>
                    <dd class="mono">{{ formatMetric(face.blur_score, 2) }}</dd>
                  </div>
                  <div class="face-metrics__item">
                    <dt>人脸尺寸</dt>
                    <dd class="mono">
                      {{ face.face_size_px !== null ? `${Math.round(face.face_size_px)} px` : '—' }}
                    </dd>
                  </div>
                </dl>
                <div class="face-card__foot">
                  <span class="face-card__embedder mono" :title="`embedder_version：${face.embedder_version}`">
                    embedder {{ face.embedder_version || '—' }}
                  </span>
                  <el-button
                    link
                    type="danger"
                    size="small"
                    :icon="Delete"
                    :loading="deletingId === face.id"
                    :disabled="regBusy || (deletingId !== null && deletingId !== face.id)"
                    @click="removeFace(face)"
                  >
                    删除
                  </el-button>
                </div>
              </div>
            </article>
          </div>
        </div>
      </section>
    </template>

    <PersonFormDrawer
      v-model="drawerVisible"
      mode="edit"
      :person="detail"
      @saved="onSaved"
    />
  </div>
</template>

<style scoped>
.detail-page {
  display: flex;
  flex-direction: column;
  gap: 14px;
}

.detail-nav {
  display: flex;
  align-items: center;
  justify-content: space-between;
}

.back-link {
  display: inline-flex;
  align-items: center;
  gap: 5px;
  border: none;
  background: none;
  padding: 4px 6px 4px 2px;
  border-radius: 4px;
  color: var(--fa-ink-500);
  font-size: 13px;
  font-weight: 500;
  cursor: pointer;
  transition: color var(--fa-dur) var(--fa-ease);
}

.back-link:hover {
  color: var(--fa-teal-600);
}

/* ---- 骨架 ---- */
.detail-skeleton {
  display: flex;
  flex-direction: column;
  gap: 14px;
}

.detail-skeleton__hero {
  padding: 20px;
  display: flex;
  flex-direction: column;
  gap: 12px;
}

.detail-skeleton__grid {
  display: grid;
  grid-template-columns: 1.4fr 1fr;
  gap: 14px;
}

.detail-skeleton__card {
  padding: 20px;
  display: flex;
  flex-direction: column;
  gap: 12px;
}

.detail-skeleton__line {
  height: 14px;
  width: 100%;
}

.detail-skeleton__line--lg {
  height: 22px;
  width: 36%;
}

.detail-skeleton__line--sm {
  width: 22%;
}

/* ---- 错误 ---- */
.detail-error {
  display: flex;
  flex-direction: column;
  align-items: center;
  gap: 8px;
  padding: 52px 20px;
  text-align: center;
  color: var(--fa-red-600);
}

.detail-error__title {
  margin: 6px 0 0;
  font-size: 16px;
  font-weight: 700;
  color: var(--fa-ink-900);
}

.detail-error__desc {
  margin: 0;
  font-size: 13px;
  color: var(--fa-ink-500);
  max-width: 420px;
}

.detail-error__code {
  margin: 0 0 4px;
  font-size: 12px;
  color: var(--fa-ink-400);
}

.detail-error__actions {
  display: flex;
  gap: 8px;
  margin-top: 6px;
}

.detail-error__actions :deep(.el-button + .el-button) {
  margin-left: 0;
}

/* ---- Hero ---- */
.hero {
  padding: 16px 18px 14px;
}

.hero__main {
  display: flex;
  align-items: center;
  justify-content: space-between;
  gap: 12px;
  flex-wrap: wrap;
  padding-bottom: 12px;
  border-bottom: 1px solid var(--fa-border);
}

.hero__identity {
  display: flex;
  align-items: center;
  flex-wrap: wrap;
  gap: 10px;
  min-width: 0;
}

.hero__no {
  font-size: 12px;
  font-weight: 700;
  letter-spacing: 0.04em;
  color: var(--fa-teal-700);
  background: var(--fa-teal-050);
  border: 1px solid rgba(31, 111, 120, 0.2);
  border-radius: 4px;
  padding: 2px 8px;
}

.hero__name {
  margin: 0;
  font-size: 20px;
  font-weight: 700;
  color: var(--fa-ink-900);
  letter-spacing: 0.02em;
}

.hero__meta {
  display: flex;
  gap: 8px;
}

.hero__meta :deep(.el-button + .el-button) {
  margin-left: 0;
}

.info-grid {
  margin: 12px 0 0;
  display: grid;
  grid-template-columns: repeat(4, minmax(0, 1fr));
  gap: 12px 18px;
}

.info-grid__item {
  min-width: 0;
}

.info-grid__item--wide {
  grid-column: 1 / -1;
}

.info-grid__item dt {
  font-size: 11px;
  color: var(--fa-ink-400);
  letter-spacing: 0.04em;
  margin-bottom: 3px;
}

.info-grid__item dd {
  margin: 0;
  font-size: 13px;
  color: var(--fa-ink-900);
  display: flex;
  align-items: center;
  flex-wrap: wrap;
  gap: 4px 6px;
  min-height: 22px;
  word-break: break-word;
}

.info-grid__sub {
  font-size: 11px;
  color: var(--fa-ink-400);
}

.info-grid__note {
  white-space: pre-wrap;
  line-height: 1.55;
  color: var(--fa-ink-700);
}

.txt-ok {
  color: var(--fa-green-700);
  font-weight: 600;
}

.txt-warn {
  color: var(--fa-amber-700);
  font-weight: 600;
}

.fa-panel__meta {
  font-size: 12px;
  color: var(--fa-ink-400);
}

/* ---- 时段 ---- */
.sched-empty {
  display: flex;
  align-items: center;
  gap: 10px;
  font-size: 13px;
  color: var(--fa-ink-500);
  line-height: 1.5;
}

.sched-list {
  list-style: none;
  margin: 0;
  padding: 0;
  display: flex;
  flex-direction: column;
  gap: 6px;
}

.sched-item {
  display: flex;
  align-items: center;
  gap: 10px;
  padding: 7px 10px;
  border-radius: var(--fa-radius);
  background: var(--fa-surface-sunken);
  border: 1px solid var(--fa-border);
  font-size: 13px;
}

.sched-item__index {
  font-size: 11px;
  font-weight: 700;
  color: var(--fa-teal-600);
}

.sched-item__text {
  font-weight: 500;
  color: var(--fa-ink-900);
}

/* ---- 人脸模板 ---- */
.faces-head {
  gap: 10px;
  flex-wrap: wrap;
  height: auto;
  min-height: 52px;
  padding-top: 8px;
  padding-bottom: 8px;
}

.faces-head__left {
  display: flex;
  align-items: baseline;
  gap: 10px;
}

.faces-head__actions {
  display: flex;
  gap: 8px;
  flex-wrap: wrap;
}

.faces-head__actions :deep(.el-button + .el-button) {
  margin-left: 0;
}

.faces-body {
  display: flex;
  flex-direction: column;
  gap: 12px;
}

.faces-tip {
  margin: 0;
  font-size: 12px;
  color: var(--fa-ink-400);
  line-height: 1.6;
}

.reg-result {
  border-radius: var(--fa-radius);
  border: 1px solid rgba(31, 122, 85, 0.28);
  background: var(--fa-green-100);
  padding: 10px 12px;
  display: flex;
  flex-direction: column;
  gap: 8px;
}

.reg-result__head {
  display: flex;
  align-items: center;
  flex-wrap: wrap;
  gap: 8px;
}

.reg-result__title {
  font-size: 13px;
  font-weight: 600;
  color: var(--fa-green-700);
}

.reg-result__time {
  margin-left: auto;
  font-size: 11px;
  color: var(--fa-green-700);
  opacity: 0.75;
}

.reg-result__stats {
  display: grid;
  grid-template-columns: repeat(6, minmax(0, 1fr));
  gap: 8px;
}

.reg-stat {
  display: flex;
  flex-direction: column;
  gap: 2px;
  padding: 6px 8px;
  border-radius: 5px;
  background: rgba(255, 255, 255, 0.66);
  min-width: 0;
}

.reg-stat__label {
  font-size: 11px;
  color: var(--fa-ink-500);
}

.reg-stat__value {
  font-size: 13px;
  font-weight: 600;
  color: var(--fa-ink-900);
  white-space: nowrap;
}

.reg-error {
  position: relative;
  border-radius: var(--fa-radius);
  border: 1px solid rgba(184, 58, 51, 0.3);
  background: var(--fa-red-100);
  padding: 11px 12px 10px;
  display: flex;
  flex-direction: column;
  gap: 8px;
  color: var(--fa-red-700);
}

.reg-error__head {
  display: flex;
  align-items: flex-start;
  gap: 8px;
}

.reg-error__head > svg {
  flex: none;
  margin-top: 2px;
}

.reg-error__titles {
  min-width: 0;
  flex: 1;
}

.reg-error__title {
  margin: 0;
  font-size: 14px;
  font-weight: 700;
  color: var(--fa-red-700);
}

.reg-error__msg {
  margin: 2px 0 0;
  font-size: 13px;
  line-height: 1.5;
  color: var(--fa-ink-900);
}

.reg-error__code {
  flex: none;
  font-size: 11px;
  padding: 1px 6px;
  border-radius: 3px;
  background: rgba(184, 58, 51, 0.12);
  color: var(--fa-red-700);
  margin-top: 2px;
}

.reg-error__hint {
  margin: 0;
  font-size: 12.5px;
  line-height: 1.55;
  color: var(--fa-red-700);
}

.reg-error__meta {
  margin: 0;
  font-size: 12.5px;
  color: var(--fa-ink-700);
}

.reg-error__meta b {
  color: var(--fa-ink-900);
}

.quality-table-wrap {
  overflow-x: auto;
  border-radius: 5px;
  border: 1px solid rgba(184, 58, 51, 0.18);
  background: var(--fa-surface);
}

.quality-table {
  width: 100%;
  border-collapse: collapse;
  font-size: 12.5px;
  color: var(--fa-ink-900);
}

.quality-table th {
  text-align: left;
  font-weight: 600;
  font-size: 11px;
  color: var(--fa-ink-500);
  padding: 6px 10px;
  background: var(--fa-surface-sunken);
  border-bottom: 1px solid var(--fa-border);
  white-space: nowrap;
}

.quality-table td {
  padding: 6px 10px;
  border-bottom: 1px solid var(--fa-border);
  white-space: nowrap;
}

.quality-table tr:last-child td {
  border-bottom: none;
}

.quality-table__key {
  font-size: 11px;
  color: var(--fa-ink-400);
  margin-left: 2px;
}

.quality-table__threshold {
  color: var(--fa-ink-500);
}

.reg-error__close {
  align-self: flex-end;
  border: 1px solid rgba(184, 58, 51, 0.35);
  background: transparent;
  color: var(--fa-red-700);
  border-radius: 5px;
  padding: 3px 12px;
  font-size: 12px;
  font-weight: 600;
  cursor: pointer;
}

.reg-error__close:hover {
  background: rgba(184, 58, 51, 0.1);
}

.faces-empty {
  display: flex;
  flex-direction: column;
  align-items: center;
  gap: 6px;
  padding: 34px 16px 38px;
  border: 1px dashed var(--fa-border-strong);
  border-radius: var(--fa-radius);
  background: var(--fa-surface-sunken);
  text-align: center;
}

.faces-empty__icon {
  width: 48px;
  height: 48px;
  border-radius: 50%;
  background: var(--fa-surface);
  border: 1px solid var(--fa-border);
  color: var(--fa-ink-400);
  display: inline-flex;
  align-items: center;
  justify-content: center;
}

.faces-empty__title {
  margin: 6px 0 0;
  font-size: 14px;
  font-weight: 700;
  color: var(--fa-ink-700);
}

.faces-empty__desc {
  margin: 0;
  font-size: 13px;
  color: var(--fa-ink-400);
  max-width: 460px;
  line-height: 1.6;
}

.face-grid {
  display: grid;
  grid-template-columns: repeat(auto-fill, minmax(228px, 1fr));
  gap: 12px;
  min-height: 80px;
}

.face-card {
  border: 1px solid var(--fa-border);
  border-radius: var(--fa-radius);
  background: var(--fa-surface);
  overflow: hidden;
  display: flex;
  flex-direction: column;
  transition: box-shadow var(--fa-dur) var(--fa-ease), border-color var(--fa-dur) var(--fa-ease);
}

.face-card:hover {
  border-color: var(--fa-border-strong);
  box-shadow: var(--fa-shadow-sm);
}

.face-card.is-unusable {
  border-color: rgba(217, 142, 43, 0.4);
}

.face-card__thumb {
  position: relative;
  aspect-ratio: 4 / 3;
  background: var(--fa-teal-950);
  overflow: hidden;
}

.face-card__thumb img {
  width: 100%;
  height: 100%;
  object-fit: cover;
  display: block;
}

.face-card.is-unusable .face-card__thumb img {
  filter: grayscale(0.5) brightness(0.9);
}

.face-card__thumb-fallback {
  position: absolute;
  inset: 0;
  display: flex;
  flex-direction: column;
  align-items: center;
  justify-content: center;
  gap: 4px;
  color: var(--fa-sidebar-text-dim);
  font-size: 12px;
  background: var(--fa-teal-950);
}

.face-card__state {
  position: absolute;
  left: 8px;
  top: 8px;
  box-shadow: 0 1px 4px rgba(0, 0, 0, 0.28);
}

.face-card__body {
  padding: 9px 10px 8px;
  display: flex;
  flex-direction: column;
  gap: 7px;
  flex: 1;
}

.face-card__row {
  display: flex;
  align-items: center;
  justify-content: space-between;
  gap: 8px;
}

.face-card__source {
  font-size: 12.5px;
  font-weight: 600;
  color: var(--fa-ink-900);
}

.face-card__time {
  font-size: 11px;
  color: var(--fa-ink-400);
  white-space: nowrap;
}

.face-metrics {
  margin: 0;
  display: grid;
  grid-template-columns: repeat(3, minmax(0, 1fr));
  gap: 4px;
  padding: 6px 7px;
  border-radius: 5px;
  background: var(--fa-surface-sunken);
}

.face-metrics__item {
  min-width: 0;
}

.face-metrics__item dt {
  font-size: 10.5px;
  color: var(--fa-ink-400);
  white-space: nowrap;
}

.face-metrics__item dd {
  margin: 1px 0 0;
  font-size: 12px;
  font-weight: 600;
  color: var(--fa-ink-900);
  white-space: nowrap;
}

.face-card__foot {
  display: flex;
  align-items: center;
  justify-content: space-between;
  gap: 6px;
  margin-top: auto;
  padding-top: 6px;
  border-top: 1px dashed var(--fa-border);
}

.face-card__embedder {
  font-size: 11px;
  color: var(--fa-ink-400);
  overflow: hidden;
  text-overflow: ellipsis;
  white-space: nowrap;
  min-width: 0;
}

@media (max-width: 1180px) {
  .info-grid {
    grid-template-columns: repeat(2, minmax(0, 1fr));
  }

  .reg-result__stats {
    grid-template-columns: repeat(3, minmax(0, 1fr));
  }
}

@media (prefers-reduced-motion: reduce) {
  .face-card,
  .back-link {
    transition: none;
  }
}
</style>
