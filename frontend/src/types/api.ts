/**
 * 后端 Web API 契约类型（与 src/face_access/web/serializers.py、schemas.py 对齐）。
 * 说明：通行时段的星期字段后端实际使用 `weekdays`（ISO 1=周一…7=周日）。
 */

export interface Page<T> {
  items: T[]
  total: number
  page: number
  page_size: number
}

/* ---------- 认证 ---------- */

export interface AuthUser {
  username: string
  must_change_password: boolean
  last_login_at?: string | null
}

export interface LoginResult {
  username: string
  must_change_password: boolean
}

/* ---------- 人员 ---------- */

export type PersonStatus = 'active' | 'disabled'

export interface Schedule {
  /** ISO 星期：1=周一 … 7=周日 */
  weekdays: number[]
  /** HH:MM 24 小时制 */
  start: string
  /** HH:MM 24 小时制；小于 start 表示跨午夜 */
  end: string
}

export interface PersonListItem {
  id: string
  person_no: string
  name: string
  status: PersonStatus | string
  valid_from: string | null
  valid_until: string | null
  note: string | null
  schedule_count: number
  template_count: number
  usable_template_count: number
  created_at: string
  updated_at: string
  disabled_at: string | null
}

export interface PersonDetail extends PersonListItem {
  schedules: Schedule[]
  faces: FaceTemplate[]
  /** 仅写操作（创建/编辑/启用/停用）响应携带 */
  gallery_reloaded?: boolean
}

export interface PersonCreatePayload {
  person_no: string
  name: string
  valid_from: string | null
  valid_until: string | null
  note: string | null
  schedules: Schedule[]
}

export interface PersonUpdatePayload {
  name: string
  valid_from: string | null
  valid_until: string | null
  note: string | null
  schedules: Schedule[]
}

/* ---------- 人脸模板 ---------- */

export type FaceSource = 'upload' | 'camera_capture'

export interface FaceTemplate {
  id: string
  image_url: string
  embedder_version: string
  is_usable: boolean
  det_score: number | null
  blur_score: number | null
  face_size_px: number | null
  source: FaceSource | string
  created_at: string
}

export interface FaceMetrics {
  det_score: number
  blur_score: number
  face_size_px: number
  face_ratio: number
}

export interface FaceThresholds {
  min_face_size_px: number
  min_face_ratio: number
  min_det_score: number
  min_blur_score: number
}

export interface FaceRegistrationResult {
  id: string
  image_url: string
  similarity_to_self: number
  metrics: FaceMetrics
  embedder_version: string
  source: FaceSource | string
  created_at: string
  gallery_reloaded: boolean
}

/* ---------- 通行事件 ---------- */

export type Decision = 'allowed' | 'denied'
export type SnapshotStatus = 'stored' | 'expired' | 'missing'
export type EventOrder = 'occurred_at_desc' | 'occurred_at_asc'

export interface EventSummary {
  id: string
  occurred_at: string
  person_id: string | null
  person_no: string | null
  person_name: string | null
  is_stranger: boolean
  decision: Decision | string
  decision_reason: string
  similarity: number | null
  face_count: number
  snapshot_url: string | null
  snapshot_status: SnapshotStatus | string
}

export interface EventDetail extends EventSummary {
  threshold_snapshot: number | null
  track_id: number | null
  created_at: string
}

/* ---------- 系统状态（结构随推理服务版本变化，保留索引签名做防御性渲染） ---------- */

export interface RetentionSummary {
  started_at?: string | null
  finished_at?: string | null
  duration_ms?: number | null
  snapshots_expired?: number | null
  orphan_files_deleted?: number | null
  events_deleted?: number | null
  sessions_deleted?: number | null
  errors?: number | null
  [key: string]: unknown
}

/** `POST /api/system/retention/run` 单次清理摘要（与 status 的 `last_summary` 同形）。 */
export interface RetentionRunResult extends RetentionSummary {
  started_at: string
  finished_at: string
  duration_ms: number
  snapshots_expired: number
  orphan_files_deleted: number
  events_deleted: number
  sessions_deleted: number
  errors: number
}

export interface WebStatus {
  version?: string
  time?: string
  retention?: {
    last_run_at?: string | null
    last_summary?: RetentionSummary | null
    [key: string]: unknown
  } | null
  [key: string]: unknown
}

export interface InferenceStatus {
  reachable: boolean
  error?: string
  [key: string]: unknown
}

export interface SystemStatus {
  web?: WebStatus
  inference?: InferenceStatus
  [key: string]: unknown
}
