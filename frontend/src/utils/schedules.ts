/**
 * 通行时段纯逻辑：规范化、星期格式化、跨午夜判断、表单校验、服务端字段错误映射。
 * 契约：`{ weekdays: number[] (ISO 1=周一…7=周日), start: "HH:MM", end: "HH:MM" }`。
 * 读取时兼容旧文档中的 `days`（0=周一…6=周日）。
 */
import type { Schedule } from '@/types/api'

export const MAX_SCHEDULES = 50

export const WEEKDAY_OPTIONS: ReadonlyArray<{ value: number; label: string; short: string }> = [
  { value: 1, label: '周一', short: '一' },
  { value: 2, label: '周二', short: '二' },
  { value: 3, label: '周三', short: '三' },
  { value: 4, label: '周四', short: '四' },
  { value: 5, label: '周五', short: '五' },
  { value: 6, label: '周六', short: '六' },
  { value: 7, label: '周日', short: '日' },
]

const WEEKDAY_NAMES = ['周一', '周二', '周三', '周四', '周五', '周六', '周日']
const TIME_RE = /^(?:[01]\d|2[0-3]):[0-5]\d$/

export function isValidTime(value: unknown): value is string {
  return typeof value === 'string' && TIME_RE.test(value)
}

/** `HH:MM` → 当日分钟数；非法返回 null。 */
export function timeToMinutes(value: string): number | null {
  if (!isValidTime(value)) return null
  const [hour, minute] = value.split(':').map(Number)
  return hour * 60 + minute
}

/** 结束时间早于开始时间 → 跨午夜（例如 22:00–06:00）。相同时间由校验判定为非法。 */
export function isOvernight(start: string, end: string): boolean {
  const s = timeToMinutes(start)
  const e = timeToMinutes(end)
  return s !== null && e !== null && e < s
}

/** 接受 weekdays（原样）或旧契约 days（0=周一…6=周日）→ 排序去重后的 ISO 星期 1..7。 */
export function normalizeWeekdays(raw: unknown): number[] {
  let values: unknown[] = []
  if (Array.isArray(raw)) {
    values = raw
  } else if (raw && typeof raw === 'object') {
    const record = raw as Record<string, unknown>
    if (Array.isArray(record.weekdays)) {
      values = record.weekdays
    } else if (Array.isArray(record.days)) {
      values = record.days.map((day) => (typeof day === 'number' && day >= 0 && day <= 6 ? day + 1 : day))
    }
  }
  const result = new Set<number>()
  for (const item of values) {
    const num = typeof item === 'string' && item.trim() !== '' ? Number(item) : item
    if (typeof num === 'number' && Number.isInteger(num) && num >= 1 && num <= 7) result.add(num)
  }
  return [...result].sort((a, b) => a - b)
}

/** 把任意来源的时段对象规范为编辑器数据结构。 */
export function normalizeSchedule(raw: unknown): Schedule {
  const record = raw && typeof raw === 'object' ? (raw as Record<string, unknown>) : {}
  return {
    weekdays: normalizeWeekdays(raw),
    start: typeof record.start === 'string' ? record.start : '',
    end: typeof record.end === 'string' ? record.end : '',
  }
}

export function normalizeSchedules(raw: unknown): Schedule[] {
  if (!Array.isArray(raw)) return []
  return raw.map(normalizeSchedule)
}

/** 星期展示：每天 / 周一至周五 / 周一、周三、周五。 */
export function formatWeekdays(weekdays: readonly number[]): string {
  const days = normalizeWeekdays(weekdays)
  if (days.length === 0) return '未选择'
  if (days.length === 7) return '每天'
  const segments: string[] = []
  let index = 0
  while (index < days.length) {
    let end = index
    while (end + 1 < days.length && days[end + 1] === days[end] + 1) end += 1
    if (end - index >= 2) {
      segments.push(`${WEEKDAY_NAMES[days[index] - 1]}至${WEEKDAY_NAMES[days[end] - 1]}`)
    } else {
      for (let cursor = index; cursor <= end; cursor += 1) segments.push(WEEKDAY_NAMES[days[cursor] - 1])
    }
    index = end + 1
  }
  return segments.join('、')
}

/** 紧凑展示（表格/标签中）：每天 / 一至五 / 一、三、五。 */
export function formatWeekdaysShort(weekdays: readonly number[]): string {
  const days = normalizeWeekdays(weekdays)
  if (days.length === 0) return '未选择'
  if (days.length === 7) return '每天'
  return formatWeekdays(days).replace(/周/g, '')
}

export function describeSchedule(schedule: Schedule): string {
  const suffix = isOvernight(schedule.start, schedule.end) ? '（跨午夜）' : ''
  return `${formatWeekdays(schedule.weekdays)} ${schedule.start}–${schedule.end}${suffix}`
}

export interface ScheduleRowErrors {
  weekdays?: string
  start?: string
  end?: string
}

export interface ScheduleValidationResult {
  ok: boolean
  hasErrors: boolean
  formError?: string
  rows: Array<ScheduleRowErrors | null>
}

/** 提交前校验全部时段行；空数组合法（表示全天允许）。 */
export function validateSchedules(rows: readonly Schedule[]): ScheduleValidationResult {
  const rowErrors = rows.map((row): ScheduleRowErrors | null => {
    const errors: ScheduleRowErrors = {}
    if (normalizeWeekdays(row.weekdays).length === 0) {
      errors.weekdays = '至少选择一天'
    }
    if (!isValidTime(row.start)) {
      errors.start = '开始时间须为 HH:MM（00:00–23:59）'
    }
    if (!isValidTime(row.end)) {
      errors.end = '结束时间须为 HH:MM（00:00–23:59）'
    }
    if (!errors.start && !errors.end && row.start === row.end) {
      errors.end = '结束时间不能与开始时间相同'
    }
    return Object.keys(errors).length > 0 ? errors : null
  })
  const hasErrors = rowErrors.some((item) => item !== null)
  let formError: string | undefined
  if (rows.length > MAX_SCHEDULES) {
    formError = `通行时段最多 ${MAX_SCHEDULES} 条`
  }
  return { ok: !hasErrors && !formError, hasErrors, formError, rows: rowErrors }
}

/** 转为提交负载：星期排序去重、时间去除首尾空白。 */
export function schedulesToPayload(rows: readonly Schedule[]): Schedule[] {
  return rows.map((row) => ({
    weekdays: normalizeWeekdays(row.weekdays),
    start: row.start.trim(),
    end: row.end.trim(),
  }))
}

const ROW_KEY_RE = /^schedules\[(\d+)\]\.(weekdays|start|end)$/

export interface MappedScheduleErrors {
  rows: Record<number, ScheduleRowErrors>
  formErrors: string[]
}

/** 把后端 `details.fields` 中的 `schedules[i].xxx` 映射回编辑器行；其余归为整体错误。 */
export function mapScheduleFieldErrors(
  fields: Readonly<Record<string, string>>,
  rowCount = Number.POSITIVE_INFINITY,
): MappedScheduleErrors {
  const rows: Record<number, ScheduleRowErrors> = {}
  const formErrors: string[] = []
  for (const [key, message] of Object.entries(fields)) {
    if (key === 'schedules') {
      formErrors.push(message)
      continue
    }
    const match = ROW_KEY_RE.exec(key)
    if (!match) continue
    const index = Number(match[1])
    if (index >= rowCount) {
      formErrors.push(message)
      continue
    }
    const field = match[2] as keyof ScheduleRowErrors
    rows[index] = { ...(rows[index] ?? {}), [field]: message }
  }
  return { rows, formErrors }
}
