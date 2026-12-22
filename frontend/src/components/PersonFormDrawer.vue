<script setup lang="ts">
/**
 * 人员新建 / 编辑抽屉。
 * - person_no 仅创建时可填（PATCH 不可修改，且不发送该字段）；
 * - schedules 留空 = 全天允许；编辑时出现即整体替换；
 * - 服务端 422 details.fields 与 409 person_no_conflict 映射到对应字段。
 */
import { ElMessage } from 'element-plus'
import { computed, reactive, ref, watch } from 'vue'

import { createPerson, updatePerson } from '@/api/persons'
import type { PersonCreatePayload, PersonDetail, PersonUpdatePayload, Schedule } from '@/types/api'
import { describeError, isApiError } from '@/utils/errors'
import {
  MAX_SCHEDULES,
  mapScheduleFieldErrors,
  normalizeSchedules,
  type ScheduleRowErrors,
  schedulesToPayload,
  validateSchedules,
} from '@/utils/schedules'

import ScheduleEditor from './ScheduleEditor.vue'

const props = withDefaults(
  defineProps<{
    mode?: 'create' | 'edit'
    person?: PersonDetail | null
  }>(),
  { mode: 'create', person: null },
)

const visible = defineModel<boolean>({ default: false })

const emit = defineEmits<{
  saved: [person: PersonDetail]
}>()

const PERSON_NO_MAX = 32
const NAME_MAX = 64
const NOTE_MAX = 255

const form = reactive({
  personNo: '',
  name: '',
  validFrom: '' as string | null,
  validUntil: '' as string | null,
  note: '',
})

const scheduleRows = ref<Schedule[]>([])
const scheduleErrors = ref<Array<ScheduleRowErrors | null>>([])
const scheduleFormError = ref('')

const errors = reactive({
  personNo: '',
  name: '',
  validFrom: '',
  validUntil: '',
  note: '',
})

const formError = ref('')
const submitting = ref(false)

const isEdit = computed(() => props.mode === 'edit')
const title = computed(() => (isEdit.value ? '编辑人员' : '新建人员'))

function resetForm(): void {
  errors.personNo = ''
  errors.name = ''
  errors.validFrom = ''
  errors.validUntil = ''
  errors.note = ''
  formError.value = ''
  scheduleErrors.value = []
  scheduleFormError.value = ''

  if (props.mode === 'edit' && props.person) {
    form.personNo = props.person.person_no ?? ''
    form.name = props.person.name ?? ''
    form.validFrom = props.person.valid_from ?? ''
    form.validUntil = props.person.valid_until ?? ''
    form.note = props.person.note ?? ''
    scheduleRows.value = normalizeSchedules(props.person.schedules)
  } else {
    form.personNo = ''
    form.name = ''
    form.validFrom = ''
    form.validUntil = ''
    form.note = ''
    scheduleRows.value = []
  }
}

watch(
  () => [visible.value, props.mode, props.person] as const,
  ([open]) => {
    if (open) resetForm()
  },
  { immediate: true },
)

function clearScheduleServerErrors(): void {
  if (scheduleErrors.value.length > 0) scheduleErrors.value = []
  scheduleFormError.value = ''
}

function onSchedulesUpdate(next: Schedule[]): void {
  scheduleRows.value = next
  clearScheduleServerErrors()
}

function nullIfEmpty(value: string | null): string | null {
  if (value === null || value === undefined) return null
  const text = value.trim()
  return text === '' ? null : text
}

function validate(): boolean {
  errors.personNo = ''
  errors.name = ''
  errors.validFrom = ''
  errors.validUntil = ''
  errors.note = ''
  formError.value = ''
  scheduleFormError.value = ''

  const personNo = form.personNo.trim()
  const name = form.name.trim()
  const note = form.note.trim()

  if (!isEdit.value) {
    if (!personNo) errors.personNo = '请输入人员编号'
    else if (personNo.length > PERSON_NO_MAX) errors.personNo = `人员编号长度不能超过 ${PERSON_NO_MAX}`
  }
  if (!name) errors.name = '请输入姓名'
  else if (name.length > NAME_MAX) errors.name = `姓名长度不能超过 ${NAME_MAX}`

  if (note.length > NOTE_MAX) errors.note = `备注长度不能超过 ${NOTE_MAX}，当前 ${note.length}`

  const from = nullIfEmpty(form.validFrom)
  const until = nullIfEmpty(form.validUntil)
  if (from && !/^\d{4}-\d{2}-\d{2}$/.test(from)) errors.validFrom = '日期格式须为 YYYY-MM-DD'
  if (until && !/^\d{4}-\d{2}-\d{2}$/.test(until)) errors.validUntil = '日期格式须为 YYYY-MM-DD'
  if (!errors.validFrom && !errors.validUntil && from && until && from > until) {
    errors.validUntil = '有效期结束日期不能早于开始日期'
  }

  if (scheduleRows.value.length > MAX_SCHEDULES) {
    scheduleFormError.value = `通行时段最多 ${MAX_SCHEDULES} 条`
    return false
  }
  const result = validateSchedules(scheduleRows.value)
  scheduleErrors.value = result.rows
  scheduleFormError.value = result.formError ?? ''

  return (
    !errors.personNo &&
    !errors.name &&
    !errors.validFrom &&
    !errors.validUntil &&
    !errors.note &&
    result.ok
  )
}

function applyServerError(error: unknown): void {
  if (!isApiError(error)) {
    formError.value = describeError(error, '保存失败，请稍后重试')
    return
  }
  if (error.code === 'person_no_conflict' || error.status === 409) {
    errors.personNo = error.message || '人员编号已存在'
    return
  }
  const fields = error.fields
  let mapped = false
  if (fields.person_no) {
    errors.personNo = fields.person_no
    mapped = true
  }
  if (fields.name) {
    errors.name = fields.name
    mapped = true
  }
  if (fields.valid_from) {
    errors.validFrom = fields.valid_from
    mapped = true
  }
  if (fields.valid_until) {
    errors.validUntil = fields.valid_until
    mapped = true
  }
  if (fields.note) {
    errors.note = fields.note
    mapped = true
  }
  const scheduleMapped = mapScheduleFieldErrors(fields, scheduleRows.value.length)
  if (Object.keys(scheduleMapped.rows).length > 0) {
    const rows: Array<ScheduleRowErrors | null> = scheduleRows.value.map(
      () => null,
    )
    for (const [indexText, rowErrors] of Object.entries(scheduleMapped.rows)) {
      rows[Number(indexText)] = rowErrors
    }
    scheduleErrors.value = rows
    mapped = true
  }
  if (scheduleMapped.formErrors.length > 0) {
    scheduleFormError.value = scheduleMapped.formErrors.join('；')
    mapped = true
  }
  if (!mapped) {
    formError.value = describeError(error, '保存失败，请稍后重试')
  }
}

async function submit(): Promise<void> {
  if (submitting.value) return
  if (!validate()) return
  submitting.value = true
  try {
    const common: PersonUpdatePayload = {
      name: form.name.trim(),
      valid_from: nullIfEmpty(form.validFrom),
      valid_until: nullIfEmpty(form.validUntil),
      note: nullIfEmpty(form.note),
      schedules: schedulesToPayload(scheduleRows.value),
    }
    let saved: PersonDetail
    if (isEdit.value && props.person) {
      saved = await updatePerson(props.person.id, common)
    } else {
      const payload: PersonCreatePayload = { person_no: form.personNo.trim(), ...common }
      saved = await createPerson(payload)
    }
    if (!isEdit.value) {
      ElMessage.success(`已创建人员 ${saved.person_no}（${saved.name}）`)
    } else if (saved.gallery_reloaded === false) {
      ElMessage.warning('人员信息已保存，但底库重载未确认生效，如通行异常请稍后重试或重启推理服务')
    } else {
      ElMessage.success('人员信息已保存')
    }
    visible.value = false
    emit('saved', saved)
  } catch (error) {
    applyServerError(error)
  } finally {
    submitting.value = false
  }
}

function onClosed(): void {
  formError.value = ''
  scheduleErrors.value = []
  scheduleFormError.value = ''
}
</script>

<template>
  <el-drawer
    v-model="visible"
    :title="title"
    size="540px"
    :close-on-click-modal="false"
    :close-on-press-escape="!submitting"
    :show-close="!submitting"
    append-to-body
    class="person-drawer"
    @closed="onClosed"
  >
    <form class="pform" novalidate @submit.prevent="submit">
      <div class="pform__section">
        <h3 class="pform__section-title">基本信息</h3>

        <div class="pfield">
          <label class="pfield__label" for="pf-no">
            人员编号
            <span v-if="!isEdit" class="pfield__req" aria-hidden="true">*</span>
            <span v-if="isEdit" class="pfield__lock">创建后不可修改</span>
          </label>
          <el-input
            id="pf-no"
            v-model="form.personNo"
            :disabled="isEdit || submitting"
            :maxlength="PERSON_NO_MAX"
            placeholder="如 EMP-0001"
            autocomplete="off"
            :class="{ 'is-invalid': errors.personNo }"
            @input="errors.personNo = ''; formError = ''"
          />
          <p v-if="errors.personNo" class="pfield__error" role="alert">{{ errors.personNo }}</p>
        </div>

        <div class="pfield">
          <label class="pfield__label" for="pf-name">
            姓名 <span class="pfield__req" aria-hidden="true">*</span>
          </label>
          <el-input
            id="pf-name"
            v-model="form.name"
            :disabled="submitting"
            :maxlength="NAME_MAX"
            show-word-limit
            placeholder="请输入姓名"
            autocomplete="off"
            :class="{ 'is-invalid': errors.name }"
            @input="errors.name = ''; formError = ''"
          />
          <p v-if="errors.name" class="pfield__error" role="alert">{{ errors.name }}</p>
        </div>

        <div class="pform__row">
          <div class="pfield">
            <label class="pfield__label" for="pf-from">有效期开始</label>
            <el-date-picker
              id="pf-from"
              v-model="form.validFrom"
              type="date"
              value-format="YYYY-MM-DD"
              format="YYYY-MM-DD"
              placeholder="留空 = 不限"
              :disabled="submitting"
              :class="{ 'is-invalid': errors.validFrom }"
              class="pfield__date"
              @change="errors.validFrom = ''; errors.validUntil = ''; formError = ''"
            />
            <p v-if="errors.validFrom" class="pfield__error" role="alert">{{ errors.validFrom }}</p>
          </div>
          <div class="pfield">
            <label class="pfield__label" for="pf-until">有效期结束</label>
            <el-date-picker
              id="pf-until"
              v-model="form.validUntil"
              type="date"
              value-format="YYYY-MM-DD"
              format="YYYY-MM-DD"
              placeholder="留空 = 不限"
              :disabled="submitting"
              :class="{ 'is-invalid': errors.validUntil }"
              class="pfield__date"
              @change="errors.validUntil = ''; formError = ''"
            />
            <p v-if="errors.validUntil" class="pfield__error" role="alert">{{ errors.validUntil }}</p>
          </div>
        </div>
        <p class="pfield__hint">有效期开始/结束日期均可留空；结束日期包含当天。</p>

        <div class="pfield">
          <label class="pfield__label" for="pf-note">备注</label>
          <el-input
            id="pf-note"
            v-model="form.note"
            type="textarea"
            :rows="2"
            :maxlength="NOTE_MAX"
            show-word-limit
            resize="none"
            :disabled="submitting"
            placeholder="选填，如所属部门、岗位等"
            :class="{ 'is-invalid': errors.note }"
            @input="errors.note = ''; formError = ''"
          />
          <p v-if="errors.note" class="pfield__error" role="alert">{{ errors.note }}</p>
        </div>
      </div>

      <div class="pform__section">
        <h3 class="pform__section-title">通行时段</h3>
        <p class="pfield__hint pform__section-hint">
          仅在所列星期与时间内允许通行；使用 24 小时制 HH:MM。结束时间早于开始时间表示跨午夜（至次日）。
        </p>
        <ScheduleEditor
          :model-value="scheduleRows"
          :errors="scheduleErrors"
          :form-error="scheduleFormError"
          :disabled="submitting"
          @update:model-value="onSchedulesUpdate"
        />
      </div>

      <div v-if="formError" class="pform__alert" role="alert">
        <svg viewBox="0 0 20 20" width="16" height="16" aria-hidden="true">
          <circle cx="10" cy="10" r="8" fill="none" stroke="currentColor" stroke-width="1.6" />
          <path d="M10 6v5" stroke="currentColor" stroke-width="1.8" stroke-linecap="round" />
          <circle cx="10" cy="14" r="1" fill="currentColor" />
        </svg>
        <span>{{ formError }}</span>
      </div>
    </form>

    <template #footer>
      <div class="pform__footer">
        <el-button :disabled="submitting" @click="visible = false">取消</el-button>
        <el-button type="primary" :loading="submitting" @click="submit">
          {{ isEdit ? '保存修改' : '创建人员' }}
        </el-button>
      </div>
    </template>
  </el-drawer>
</template>

<style scoped>
.pform {
  display: flex;
  flex-direction: column;
  gap: 20px;
}

.pform__section {
  display: flex;
  flex-direction: column;
  gap: 12px;
}

.pform__section + .pform__section {
  padding-top: 18px;
  border-top: 1px solid var(--fa-border);
}

.pform__section-title {
  margin: 0;
  font-size: 13px;
  font-weight: 700;
  color: var(--fa-teal-700);
  letter-spacing: 0.06em;
}

.pform__section-hint {
  margin-top: -6px;
}

.pform__row {
  display: grid;
  grid-template-columns: 1fr 1fr;
  gap: 12px;
}

.pfield {
  display: flex;
  flex-direction: column;
  gap: 5px;
  min-width: 0;
}

.pfield__label {
  display: flex;
  align-items: center;
  gap: 6px;
  font-size: 13px;
  font-weight: 600;
  color: var(--fa-ink-700);
}

.pfield__req {
  color: var(--fa-red-500);
}

.pfield__lock {
  margin-left: auto;
  font-size: 11px;
  font-weight: 400;
  color: var(--fa-ink-400);
}

.pfield__date {
  width: 100%;
}

.pfield__date:deep(.el-input__wrapper) {
  width: 100%;
}

.pfield :deep(.is-invalid .el-input__wrapper) {
  box-shadow: 0 0 0 1px var(--fa-red-500) inset;
}

.pfield__error {
  margin: 0;
  font-size: 12px;
  color: var(--fa-red-600);
  line-height: 1.4;
}

.pfield__hint {
  margin: 0;
  font-size: 12px;
  color: var(--fa-ink-400);
  line-height: 1.5;
}

.pform__alert {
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

.pform__alert svg {
  flex: none;
  margin-top: 1px;
}

.pform__footer {
  display: flex;
  justify-content: flex-end;
  gap: 10px;
}

.pform__footer :deep(.el-button + .el-button) {
  margin-left: 0;
}

@media (max-width: 600px) {
  .pform__row {
    grid-template-columns: 1fr;
  }
}
</style>

<style>
@media (max-width: 600px) {
  .person-drawer.el-drawer {
    width: 100% !important;
  }
}
</style>
