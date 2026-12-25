/**
 * Playwright E2E 的 /api/** 拦截层：所有用例使用确定性内存数据，不访问真实后端。
 * 通过单个 `page.route('**\/api/**')` 分发，按路径与方法模拟认证、人员、通行记录、系统状态与预览流。
 */
import type { Page, Route } from '@playwright/test'

import type {
  AuthUser,
  EventDetail,
  EventSummary,
  FaceTemplate,
  LoginResult,
  Page as ApiPage,
  PersonDetail,
  PersonListItem,
  RetentionRunResult,
  SystemStatus,
} from '../src/types/api'

export const TEST_USERNAME = 'admin'
export const TEST_PASSWORD = 'Access@2026'

/** 1x1 透明 PNG：让 <img src="/api/preview/stream"> 真正触发 load 事件。 */
const TINY_PNG = Buffer.from(
  'iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAYAAAAfFcSJAAAADUlEQVR42mP8z8BQDwAEhQGAhKmMIQAAAABJRU5ErkJggg==',
  'base64',
)

export interface MockApiOptions {
  authenticated?: boolean
  mustChangePassword?: boolean
  persons?: PersonListItem[]
  personsFailure?: string | null
  personsDelayMs?: number
  /** 按人员 id 索引的人脸模板；未提供时使用 DEFAULT_PERSON_FACES */
  personFaces?: Record<string, FaceTemplate[]>
  events?: EventSummary[]
  eventsFailure?: string | null
  exportFailure?: string | null
  exportFilename?: string
  galleryReloaded?: boolean
  system?: SystemStatus
  retentionRunDelayMs?: number
  retentionRunConflict?: boolean
  retentionRunFailure?: string | null
  retentionRunResult?: RetentionRunResult
}

export interface RecordedRequest {
  method: string
  pathname: string
  query: URLSearchParams
  body: unknown
}

export interface MockApi {
  state: {
    authenticated: boolean
    mustChangePassword: boolean
    username: string
    persons: PersonListItem[]
    personsFailure: string | null
    personsDelayMs: number
    personFaces: Record<string, FaceTemplate[]>
    events: EventSummary[]
    eventsFailure: string | null
    exportFailure: string | null
    exportFilename: string
    galleryReloaded: boolean
    system: SystemStatus
    retentionRunDelayMs: number
    retentionRunConflict: boolean
    retentionRunFailure: string | null
    retentionRunResult: RetentionRunResult
  }
  requests: RecordedRequest[]
  requestsFor(pathname: string, method?: string): RecordedRequest[]
  lastRequest(pathname: string, method?: string): RecordedRequest | undefined
}

export function makePerson(index: number, overrides: Partial<PersonListItem> = {}): PersonListItem {
  const seq = index + 1
  const personNo = `P-${String(1000 + seq)}`
  const base: PersonListItem = {
    id: `p-${1000 + seq}`,
    person_no: personNo,
    name: seq === 1 ? '张三' : seq === 2 ? '李四' : `测试人员${String(seq).padStart(2, '0')}`,
    status: seq === 3 ? 'disabled' : 'active',
    valid_from: '2026-01-01',
    valid_until: seq === 2 ? '2026-12-31' : null,
    note: seq === 1 ? '前台值守' : null,
    schedule_count: seq === 1 ? 2 : 1,
    template_count: seq === 2 ? 0 : 3,
    usable_template_count: seq === 2 ? 0 : 3,
    created_at: `2026-01-${String(seq).padStart(2, '0')}T09:00:00`,
    updated_at: `2026-01-${String(seq).padStart(2, '0')}T09:00:00`,
    disabled_at: seq === 3 ? '2026-02-01T10:00:00' : null,
  }
  return { ...base, ...overrides }
}

export function makeFace(index: number, overrides: Partial<FaceTemplate> = {}): FaceTemplate {
  const seq = index + 1
  const base: FaceTemplate = {
    id: `face-${1000 + seq}`,
    image_url: `/api/persons/p-1001/faces/face-${1000 + seq}/image`,
    embedder_version: 'arcface-r100:c4f1a2b3d4e5',
    is_usable: true,
    det_score: 0.98,
    blur_score: 126.5,
    face_size_px: 182,
    source: 'upload',
    created_at: `2026-01-${String(seq).padStart(2, '0')}T09:30:00`,
  }
  return { ...base, ...overrides }
}

export function makeEvent(index: number, overrides: Partial<EventSummary> = {}): EventSummary {
  const base: EventSummary = {
    id: `evt-${1000 + index + 1}`,
    occurred_at: `2026-03-01T08:${String(30 + index * 5).padStart(2, '0')}:00`,
    person_id: `p-${1001 + index}`,
    person_no: `P-${1001 + index}`,
    person_name: `测试人员${String(index + 1).padStart(2, '0')}`,
    is_stranger: false,
    decision: 'allowed',
    decision_reason: 'allowed',
    similarity: 0.9,
    face_count: 1,
    snapshot_url: null,
    snapshot_status: 'none',
  }
  return { ...base, ...overrides }
}

export const DEFAULT_PERSONS: PersonListItem[] = Array.from({ length: 23 }, (_, index) =>
  makePerson(index),
)

/** p-1001（张三）有 3 个可用模板，与 DEFAULT_PERSONS 的 template_count 保持一致。 */
export const DEFAULT_PERSON_FACES: Record<string, FaceTemplate[]> = {
  'p-1001': [
    makeFace(0),
    makeFace(1, { created_at: '2026-01-05T10:20:00' }),
    makeFace(2, {
      source: 'camera_capture',
      det_score: 0.95,
      blur_score: 98.2,
      face_size_px: 164,
      created_at: '2026-01-06T14:05:00',
    }),
  ],
}

export const DEFAULT_EVENTS: EventSummary[] = [
  makeEvent(0, {
    id: 'evt-1001',
    occurred_at: '2026-03-01T08:30:15',
    person_id: 'p-1001',
    person_no: 'P-1001',
    person_name: '张三',
    decision: 'allowed',
    decision_reason: 'allowed',
    similarity: 0.93,
  }),
  makeEvent(1, {
    id: 'evt-1002',
    occurred_at: '2026-03-01T08:35:20',
    person_id: 'p-1002',
    person_no: 'P-1002',
    person_name: '李四',
    decision: 'denied',
    decision_reason: 'out_of_schedule',
    similarity: 0.88,
  }),
  makeEvent(2, {
    id: 'evt-1003',
    occurred_at: '2026-03-01T08:40:00',
    person_id: null,
    person_no: null,
    person_name: null,
    is_stranger: true,
    decision: 'denied',
    decision_reason: 'stranger',
    similarity: null,
  }),
  makeEvent(3, {
    id: 'evt-1004',
    occurred_at: '2026-03-01T08:45:00',
    person_id: 'p-1003',
    person_no: 'P-1003',
    person_name: '测试人员03',
    is_stranger: false,
    decision: 'denied',
    decision_reason: 'person_disabled',
    similarity: 0.91,
  }),
]

export const DEFAULT_SYSTEM_STATUS: SystemStatus = {
  web: { version: '0.9.0', time: '2026-03-01T10:00:00', retention: null },
  inference: { reachable: true, fps: 12.5 },
}

export const DEFAULT_RETENTION_RUN_RESULT: RetentionRunResult = {
  started_at: '2026-03-01T12:00:00+08:00',
  finished_at: '2026-03-01T12:00:00+08:00',
  duration_ms: 12,
  snapshots_expired: 1,
  orphan_files_deleted: 2,
  events_deleted: 3,
  sessions_deleted: 4,
  errors: 0,
}

function errorEnvelope(
  code: string,
  message: string,
  details: Record<string, unknown> | null = null,
): object {
  return { error: { code, message, details, request_id: 'e2e-request' } }
}

async function fulfillJson(route: Route, status: number, body: unknown): Promise<void> {
  await route.fulfill({
    status,
    contentType: 'application/json; charset=utf-8',
    headers: { 'Cache-Control': 'no-store' },
    body: JSON.stringify(body),
  })
}

async function fulfillError(
  route: Route,
  status: number,
  code: string,
  message: string,
  details: Record<string, unknown> | null = null,
): Promise<void> {
  await fulfillJson(route, status, errorEnvelope(code, message, details))
}

function paginate<T>(items: T[], url: URL): ApiPage<T> {
  const page = Math.max(1, Number(url.searchParams.get('page')) || 1)
  const pageSize = Math.max(1, Number(url.searchParams.get('page_size')) || 20)
  const start = (page - 1) * pageSize
  return {
    items: items.slice(start, start + pageSize),
    total: items.length,
    page,
    page_size: pageSize,
  }
}

function delay(ms: number): Promise<void> {
  return ms > 0 ? new Promise((resolve) => setTimeout(resolve, ms)) : Promise.resolve()
}

export async function mockApi(page: Page, options: MockApiOptions = {}): Promise<MockApi> {
  const state: MockApi['state'] = {
    authenticated: options.authenticated ?? true,
    mustChangePassword: options.mustChangePassword ?? false,
    username: TEST_USERNAME,
    persons: (options.persons ?? DEFAULT_PERSONS).map((item) => ({ ...item })),
    personsFailure: options.personsFailure ?? null,
    personsDelayMs: options.personsDelayMs ?? 0,
    personFaces: structuredClone(options.personFaces ?? DEFAULT_PERSON_FACES),
    events: (options.events ?? DEFAULT_EVENTS).map((item) => ({ ...item })),
    eventsFailure: options.eventsFailure ?? null,
    exportFailure: options.exportFailure ?? null,
    exportFilename: options.exportFilename ?? 'events_20260301.csv',
    galleryReloaded: options.galleryReloaded ?? true,
    // 深拷贝，避免手动清理等场景修改 system 时污染跨用例共享的默认对象。
    system: structuredClone(options.system ?? DEFAULT_SYSTEM_STATUS),
    retentionRunDelayMs: options.retentionRunDelayMs ?? 0,
    retentionRunConflict: options.retentionRunConflict ?? false,
    retentionRunFailure: options.retentionRunFailure ?? null,
    retentionRunResult: { ...(options.retentionRunResult ?? DEFAULT_RETENTION_RUN_RESULT) },
  }
  const requests: RecordedRequest[] = []

  const api: MockApi = {
    state,
    requests,
    requestsFor(pathname, method) {
      return requests.filter(
        (item) =>
          item.pathname === pathname && (!method || item.method === method.toUpperCase()),
      )
    },
    lastRequest(pathname, method) {
      const matched = api.requestsFor(pathname, method)
      return matched[matched.length - 1]
    },
  }

  await page.route('**/api/**', async (route) => {
    const request = route.request()
    const method = request.method().toUpperCase()
    const url = new URL(request.url())
    const pathname = url.pathname
    let body: unknown = null
    if (method !== 'GET' && method !== 'HEAD') {
      try {
        body = request.postDataJSON()
      } catch {
        body = request.postData()
      }
    }
    requests.push({ method, pathname, query: new URLSearchParams(url.searchParams), body })

    /* ---------- 认证 ---------- */
    if (pathname === '/api/auth/me' && method === 'GET') {
      if (!state.authenticated) {
        await fulfillError(route, 401, 'unauthorized', '登录状态已失效，请重新登录')
        return
      }
      const user: AuthUser = {
        username: state.username,
        must_change_password: state.mustChangePassword,
        last_login_at: '2026-03-01T08:00:00',
      }
      await fulfillJson(route, 200, user)
      return
    }

    if (pathname === '/api/auth/login' && method === 'POST') {
      const payload =
        body && typeof body === 'object' ? (body as Record<string, unknown>) : {}
      if (payload.username !== TEST_USERNAME || payload.password !== TEST_PASSWORD) {
        await fulfillError(route, 401, 'invalid_credentials', '用户名或口令错误')
        return
      }
      state.authenticated = true
      const result: LoginResult = {
        username: state.username,
        must_change_password: state.mustChangePassword,
      }
      await fulfillJson(route, 200, result)
      return
    }

    if (pathname === '/api/auth/logout' && method === 'POST') {
      state.authenticated = false
      await route.fulfill({ status: 204 })
      return
    }

    if (pathname === '/api/auth/password' && method === 'POST') {
      state.mustChangePassword = false
      await route.fulfill({ status: 204 })
      return
    }

    /* ---------- 人员 ---------- */
    if (pathname === '/api/persons' && method === 'GET') {
      await delay(state.personsDelayMs)
      if (state.personsFailure) {
        await fulfillError(route, 500, 'internal_error', state.personsFailure)
        return
      }
      const keyword = (url.searchParams.get('query') ?? '').trim()
      const status = url.searchParams.get('status') ?? ''
      let items = [...state.persons]
      if (keyword) {
        items = items.filter(
          (item) =>
            item.person_no.includes(keyword) ||
            item.name.includes(keyword) ||
            (item.note ?? '').includes(keyword),
        )
      }
      if (status) items = items.filter((item) => item.status === status)
      await fulfillJson(route, 200, paginate(items, url))
      return
    }

    const statusMatch = pathname.match(/^\/api\/persons\/([^/]+)\/(disable|enable)$/)
    if (statusMatch && method === 'POST') {
      const id = decodeURIComponent(statusMatch[1])
      const action = statusMatch[2]
      const index = state.persons.findIndex((item) => item.id === id)
      if (index < 0) {
        await fulfillError(route, 404, 'not_found', '人员不存在')
        return
      }
      const nextStatus = action === 'disable' ? 'disabled' : 'active'
      const updated: PersonListItem = {
        ...state.persons[index],
        status: nextStatus,
        disabled_at: nextStatus === 'disabled' ? '2026-03-01T09:00:00' : null,
        updated_at: '2026-03-01T09:00:00',
      }
      state.persons[index] = updated
      const detail: PersonDetail = {
        ...updated,
        schedules: [],
        faces: [],
        gallery_reloaded: state.galleryReloaded,
      }
      await fulfillJson(route, 200, detail)
      return
    }

    const faceImageMatch = pathname.match(/^\/api\/persons\/([^/]+)\/faces\/([^/]+)\/image$/)
    if (faceImageMatch && method === 'GET') {
      const personId = decodeURIComponent(faceImageMatch[1])
      const faceId = decodeURIComponent(faceImageMatch[2])
      const exists = (state.personFaces[personId] ?? []).some((face) => face.id === faceId)
      if (!exists) {
        await fulfillError(route, 404, 'not_found', '人脸模板图片不存在')
        return
      }
      await route.fulfill({
        status: 200,
        headers: { 'Content-Type': 'image/png', 'Cache-Control': 'no-store' },
        body: TINY_PNG,
      })
      return
    }

    const personMatch = pathname.match(/^\/api\/persons\/([^/]+)$/)
    if (personMatch && method === 'GET') {
      const id = decodeURIComponent(personMatch[1])
      const person = state.persons.find((item) => item.id === id)
      if (!person) {
        await fulfillError(route, 404, 'not_found', '人员不存在')
        return
      }
      const detail: PersonDetail = {
        ...person,
        schedules: [],
        faces: (state.personFaces[id] ?? []).map((face) => ({ ...face })),
      }
      await fulfillJson(route, 200, detail)
      return
    }

    /* ---------- 通行记录 ---------- */
    if (pathname === '/api/events/export.csv' && method === 'GET') {
      if (state.exportFailure) {
        await fulfillError(route, 500, 'export_failed', state.exportFailure)
        return
      }
      const csv = 'occurred_at,person_no,decision\n2026-03-01T08:30:15,P-1001,allowed\n'
      await route.fulfill({
        status: 200,
        headers: {
          'Content-Type': 'text/csv; charset=utf-8',
          'Content-Disposition': `attachment; filename="${state.exportFilename}"`,
          'Cache-Control': 'no-store',
        },
        body: csv,
      })
      return
    }

    if (pathname === '/api/events' && method === 'GET') {
      if (state.eventsFailure) {
        await fulfillError(route, 500, 'internal_error', state.eventsFailure)
        return
      }
      let items = [...state.events]
      const decision = url.searchParams.get('decision')
      if (decision) items = items.filter((item) => item.decision === decision)
      const stranger = url.searchParams.get('is_stranger')
      if (stranger === 'true') items = items.filter((item) => item.is_stranger)
      else if (stranger === 'false') items = items.filter((item) => !item.is_stranger)
      const keyword = (url.searchParams.get('query') ?? '').trim()
      if (keyword) {
        items = items.filter(
          (item) =>
            (item.person_name ?? '').includes(keyword) || (item.person_no ?? '').includes(keyword),
        )
      }
      const reasons = url.searchParams.getAll('reason')
      if (reasons.length > 0) {
        items = items.filter((item) => reasons.includes(item.decision_reason))
      }
      const from = url.searchParams.get('from')
      if (from) items = items.filter((item) => item.occurred_at >= from)
      const to = url.searchParams.get('to')
      if (to) items = items.filter((item) => item.occurred_at <= to)
      const ascending = url.searchParams.get('order') === 'occurred_at_asc'
      items.sort(
        (left, right) =>
          left.occurred_at.localeCompare(right.occurred_at) * (ascending ? 1 : -1),
      )
      await fulfillJson(route, 200, paginate(items, url))
      return
    }

    const eventMatch = pathname.match(/^\/api\/events\/([^/]+)$/)
    if (eventMatch && method === 'GET') {
      const id = decodeURIComponent(eventMatch[1])
      const event = state.events.find((item) => item.id === id)
      if (!event) {
        await fulfillError(route, 404, 'not_found', '通行记录不存在')
        return
      }
      const detail: EventDetail = {
        ...event,
        threshold_snapshot: 0.75,
        track_id: 1,
        created_at: event.occurred_at,
      }
      await fulfillJson(route, 200, detail)
      return
    }

    /* ---------- 系统状态与保留期清理 ---------- */
    if (pathname === '/api/system/status' && method === 'GET') {
      await fulfillJson(route, 200, state.system)
      return
    }

    if (pathname === '/api/system/retention/run' && method === 'POST') {
      await delay(state.retentionRunDelayMs)
      if (state.retentionRunConflict) {
        await fulfillError(
          route,
          409,
          'retention_already_running',
          '保留期清理正在执行中，请稍后再试',
        )
        return
      }
      if (state.retentionRunFailure) {
        await fulfillError(route, 500, 'internal_error', state.retentionRunFailure)
        return
      }
      const result: RetentionRunResult = { ...state.retentionRunResult }
      // 同步最近一次清理摘要到系统状态，便于前端刷新状态后展示结果。
      state.system.web = {
        ...state.system.web,
        retention: {
          last_run_at: result.finished_at,
          last_summary: { ...result },
        },
      }
      await fulfillJson(route, 200, result)
      return
    }

    /* ---------- 预览流 / 单帧 ---------- */
    if (
      (pathname === '/api/preview/stream' || pathname === '/api/preview/frame') &&
      method === 'GET'
    ) {
      await route.fulfill({
        status: 200,
        headers: { 'Content-Type': 'image/png', 'Cache-Control': 'no-store' },
        body: TINY_PNG,
      })
      return
    }

    await fulfillError(route, 404, 'not_found', `未 mock 的接口：${method} ${pathname}`)
  })

  return api
}
