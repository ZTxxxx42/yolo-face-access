<script setup lang="ts">
/**
 * 通行时段编辑器：多条 `{weekdays(ISO 1..7), start, end}`，留空表示全天允许。
 * PATCH 时该字段出现即整体替换，因此这里始终以完整数组 v-model 输出。
 */
import { computed } from 'vue'

import type { Schedule } from '@/types/api'
import {
  isOvernight,
  MAX_SCHEDULES,
  WEEKDAY_OPTIONS,
  type ScheduleRowErrors,
} from '@/utils/schedules'

const props = withDefaults(
  defineProps<{
    modelValue: Schedule[]
    errors?: Array<ScheduleRowErrors | null>
    formError?: string
    disabled?: boolean
  }>(),
  { errors: () => [], formError: '', disabled: false },
)

const emit = defineEmits<{
  'update:modelValue': [value: Schedule[]]
}>()

const rows = computed(() => props.modelValue ?? [])
const canAdd = computed(() => rows.value.length < MAX_SCHEDULES)

function rowError(index: number, field: keyof ScheduleRowErrors): string {
  return props.errors?.[index]?.[field] ?? ''
}

function patchRow(index: number, patch: Partial<Schedule>) {
  const next = rows.value.map((row, i) => (i === index ? { ...row, ...patch } : row))
  emit('update:modelValue', next)
}

function addRow(): void {
  if (!canAdd.value) return
  emit('update:modelValue', [
    ...rows.value,
    { weekdays: [1, 2, 3, 4, 5], start: '09:00', end: '18:00' },
  ])
}

function removeRow(index: number): void {
  emit(
    'update:modelValue',
    rows.value.filter((_, i) => i !== index),
  )
}

function toStringTime(value: unknown): string {
  return typeof value === 'string' ? value : ''
}

function toWeekdayList(value: unknown): number[] {
  return Array.isArray(value) ? value.map((item) => Number(item)).filter((n) => Number.isInteger(n)) : []
}
</script>

<template>
  <div class="sched" :class="{ 'is-disabled': disabled }">
    <div v-if="rows.length === 0" class="sched__empty">
      <p class="sched__empty-title">未设置通行时段</p>
      <p class="sched__empty-desc">留空表示全天允许通行（不限制星期与时间）。</p>
    </div>

    <ul v-else class="sched__list">
      <li v-for="(row, index) in rows" :key="index" class="sched__row">
        <div class="sched__row-head">
          <span class="sched__row-index mono">时段 {{ index + 1 }}</span>
          <span v-if="isOvernight(row.start, row.end)" class="sched__overnight">
            跨午夜：结束时间早于开始时间，视为次日结束
          </span>
          <button
            type="button"
            class="sched__remove"
            :disabled="disabled"
            :aria-label="`删除时段 ${index + 1}`"
            @click="removeRow(index)"
          >
            <svg viewBox="0 0 16 16" width="14" height="14" aria-hidden="true">
              <path
                d="M3 4.5h10M6.2 4.5V3.3h3.6v1.2M4.4 4.5l.6 8.2h6l.6-8.2M6.7 7v3.6M9.3 7v3.6"
                fill="none"
                stroke="currentColor"
                stroke-width="1.3"
                stroke-linecap="round"
                stroke-linejoin="round"
              />
            </svg>
            <span>删除</span>
          </button>
        </div>

        <div class="sched__field">
          <span class="sched__label">星期</span>
          <el-checkbox-group
            :model-value="row.weekdays"
            :disabled="disabled"
            class="sched__days"
            :aria-label="`时段 ${index + 1} 星期`"
            @update:model-value="(val: unknown) => patchRow(index, { weekdays: toWeekdayList(val) })"
          >
            <el-checkbox-button
              v-for="day in WEEKDAY_OPTIONS"
              :key="day.value"
              :value="day.value"
            >
              {{ day.short }}
            </el-checkbox-button>
          </el-checkbox-group>
          <p v-if="rowError(index, 'weekdays')" class="sched__error" role="alert">
            {{ rowError(index, 'weekdays') }}
          </p>
        </div>

        <div class="sched__field">
          <span class="sched__label">时间范围</span>
          <div class="sched__times">
            <el-time-picker
              :model-value="row.start"
              format="HH:mm"
              value-format="HH:mm"
              :clearable="false"
              :disabled="disabled"
              placeholder="开始 HH:MM"
              aria-label="开始时间"
              class="sched__time"
              :class="{ 'is-invalid': rowError(index, 'start') }"
              @update:model-value="(val: unknown) => patchRow(index, { start: toStringTime(val) })"
            />
            <span class="sched__sep" aria-hidden="true">至</span>
            <el-time-picker
              :model-value="row.end"
              format="HH:mm"
              value-format="HH:mm"
              :clearable="false"
              :disabled="disabled"
              placeholder="结束 HH:MM"
              aria-label="结束时间"
              class="sched__time"
              :class="{ 'is-invalid': rowError(index, 'end') }"
              @update:model-value="(val: unknown) => patchRow(index, { end: toStringTime(val) })"
            />
          </div>
          <p v-if="rowError(index, 'start')" class="sched__error" role="alert">
            {{ rowError(index, 'start') }}
          </p>
          <p v-if="rowError(index, 'end')" class="sched__error" role="alert">
            {{ rowError(index, 'end') }}
          </p>
        </div>
      </li>
    </ul>

    <p v-if="formError" class="sched__error" role="alert">{{ formError }}</p>

    <div class="sched__foot">
      <el-button
        size="small"
        :disabled="disabled || !canAdd"
        :title="canAdd ? '' : `最多 ${MAX_SCHEDULES} 条`"
        @click="addRow"
      >
        <span class="sched__add-icon" aria-hidden="true">＋</span>
        添加时段
      </el-button>
      <span class="sched__count mono">{{ rows.length }} / {{ MAX_SCHEDULES }}</span>
      <span class="sched__hint">不添加任何时段 = 全天允许通行</span>
    </div>
  </div>
</template>

<style scoped>
.sched {
  display: flex;
  flex-direction: column;
  gap: 10px;
}

.sched__empty {
  padding: 12px 14px;
  border: 1px dashed var(--fa-border-strong);
  border-radius: var(--fa-radius);
  background: var(--fa-surface-sunken);
}

.sched__empty-title {
  margin: 0;
  font-size: 13px;
  font-weight: 600;
  color: var(--fa-ink-700);
}

.sched__empty-desc {
  margin: 3px 0 0;
  font-size: 12px;
  color: var(--fa-ink-500);
}

.sched__list {
  list-style: none;
  margin: 0;
  padding: 0;
  display: flex;
  flex-direction: column;
  gap: 10px;
}

.sched__row {
  padding: 10px 12px 12px;
  border: 1px solid var(--fa-border);
  border-radius: var(--fa-radius);
  background: var(--fa-surface);
  display: flex;
  flex-direction: column;
  gap: 9px;
}

.sched__row-head {
  display: flex;
  align-items: center;
  gap: 8px;
  min-height: 22px;
}

.sched__row-index {
  font-size: 12px;
  font-weight: 600;
  color: var(--fa-ink-500);
  letter-spacing: 0.02em;
}

.sched__overnight {
  font-size: 12px;
  color: var(--fa-amber-700);
  background: var(--fa-amber-100);
  border-radius: 4px;
  padding: 1px 6px;
  line-height: 1.5;
  flex: 1;
  min-width: 0;
}

.sched__remove {
  margin-left: auto;
  display: inline-flex;
  align-items: center;
  gap: 3px;
  padding: 2px 6px;
  border: none;
  border-radius: 4px;
  background: transparent;
  color: var(--fa-ink-400);
  font-size: 12px;
  cursor: pointer;
  transition: color var(--fa-dur) var(--fa-ease), background var(--fa-dur) var(--fa-ease);
}

.sched__remove:hover:not(:disabled) {
  color: var(--fa-red-600);
  background: var(--fa-red-100);
}

.sched__remove:disabled {
  opacity: 0.5;
  cursor: not-allowed;
}

.sched__field {
  display: flex;
  flex-direction: column;
  gap: 4px;
}

.sched__label {
  font-size: 12px;
  color: var(--fa-ink-500);
  font-weight: 600;
}

.sched__days {
  display: flex;
  flex-wrap: wrap;
  gap: 0;
}

.sched__days :deep(.el-checkbox-button__inner) {
  padding: 6px 0;
  width: 34px;
  text-align: center;
  font-size: 13px;
}

.sched__days :deep(.el-checkbox-button:first-child .el-checkbox-button__inner) {
  border-radius: 5px 0 0 5px;
}

.sched__days :deep(.el-checkbox-button:last-child .el-checkbox-button__inner) {
  border-radius: 0 5px 5px 0;
}

.sched__times {
  display: flex;
  align-items: center;
  gap: 6px;
}

.sched__time {
  flex: 1;
  min-width: 0;
}

.sched__time.is-invalid :deep(.el-input__wrapper) {
  box-shadow: 0 0 0 1px var(--fa-red-500) inset;
}

.sched__sep {
  font-size: 12px;
  color: var(--fa-ink-400);
  flex: none;
}

.sched__error {
  margin: 0;
  font-size: 12px;
  color: var(--fa-red-600);
  line-height: 1.4;
}

.sched__foot {
  display: flex;
  align-items: center;
  flex-wrap: wrap;
  gap: 8px;
}

.sched__add-icon {
  font-weight: 700;
  margin-right: 2px;
}

.sched__count {
  font-size: 12px;
  color: var(--fa-ink-400);
}

.sched__hint {
  font-size: 12px;
  color: var(--fa-ink-400);
  margin-left: auto;
}

@media (prefers-reduced-motion: reduce) {
  .sched__remove {
    transition: none;
  }
}
</style>
