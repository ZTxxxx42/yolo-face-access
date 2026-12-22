import { flushPromises, mount, type VueWrapper } from '@vue/test-utils'
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest'

import { resetSystemState } from '@/stores/system'
import type { RetentionRunResult, SystemStatus, WebStatus } from '@/types/api'
import { ApiError } from '@/utils/errors'

const { messageMock, messageBoxMock, getSystemStatusMock, runRetentionMock } = vi.hoisted(() => ({
  messageMock: {
    success: vi.fn(),
    warning: vi.fn(),
    error: vi.fn(),
  },
  messageBoxMock: {
    confirm: vi.fn(),
  },
  getSystemStatusMock: vi.fn(),
  runRetentionMock: vi.fn(),
}))

vi.mock('element-plus/es', async (importOriginal) => {
  const actual = await importOriginal<typeof import('element-plus/es')>()
  return {
    ...actual,
    ElMessage: messageMock,
    ElMessageBox: messageBoxMock,
  }
})

vi.mock('@/api/system', () => ({
  getSystemStatus: getSystemStatusMock,
  runRetention: runRetentionMock,
}))

import SystemStatusView from './SystemStatusView.vue'

const RUN_RESULT: RetentionRunResult = {
  started_at: '2026-03-01T12:00:00+08:00',
  finished_at: '2026-03-01T12:00:00+08:00',
  duration_ms: 12,
  snapshots_expired: 1,
  orphan_files_deleted: 2,
  events_deleted: 3,
  sessions_deleted: 4,
  errors: 0,
}

function makeStatus(retention: WebStatus['retention'] = null): SystemStatus {
  return {
    web: {
      version: '0.9.0',
      time: '2026-03-01T10:00:00+08:00',
      retention,
    },
    inference: { reachable: true, status: 'ok' },
  }
}

function deferred<T>(): {
  promise: Promise<T>
  resolve: (value: T) => void
  reject: (reason: unknown) => void
} {
  let resolve!: (value: T) => void
  let reject!: (reason: unknown) => void
  const promise = new Promise<T>((res, rej) => {
    resolve = res
    reject = rej
  })
  return { promise, resolve, reject }
}

function apiError(status: number, code: string, message: string): ApiError {
  return new ApiError({ status, code, message, details: null, requestId: null })
}

let wrapper: VueWrapper | null = null

async function mountView(): Promise<VueWrapper> {
  wrapper = mount(SystemStatusView)
  await flushPromises()
  return wrapper
}

beforeEach(() => {
  resetSystemState()
  getSystemStatusMock.mockReset()
  runRetentionMock.mockReset()
  messageMock.success.mockReset()
  messageMock.warning.mockReset()
  messageMock.error.mockReset()
  messageBoxMock.confirm.mockReset()
  getSystemStatusMock.mockResolvedValue(makeStatus())
})

afterEach(() => {
  wrapper?.unmount()
  wrapper = null
  resetSystemState()
})

describe('SystemStatusView 手动保留期清理', () => {
  it('取消确认时不发起请求也不提示', async () => {
    messageBoxMock.confirm.mockRejectedValue('cancel')
    const view = await mountView()
    const button = view.get('.retention__run')
    expect(button.text()).toContain('立即清理')

    await button.trigger('click')
    await flushPromises()

    expect(messageBoxMock.confirm).toHaveBeenCalledTimes(1)
    const [content, title, options] = messageBoxMock.confirm.mock.calls[0]
    expect(content).toContain('不可撤销')
    expect(content).toContain('过期')
    expect(title).toBe('立即清理保留期数据')
    expect(options?.confirmButtonText).toBe('确认清理')
    expect(runRetentionMock).not.toHaveBeenCalled()
    expect(messageMock.success).not.toHaveBeenCalled()
    expect(messageMock.error).not.toHaveBeenCalled()
    expect(button.attributes('disabled')).toBeUndefined()
  })

  it('确认后展示 loading/禁用，成功展示中文摘要并刷新系统状态', async () => {
    messageBoxMock.confirm.mockResolvedValue('confirm')
    getSystemStatusMock
      .mockResolvedValueOnce(makeStatus())
      .mockResolvedValueOnce(
        makeStatus({ last_run_at: RUN_RESULT.finished_at, last_summary: { ...RUN_RESULT } }),
      )
    const pending = deferred<RetentionRunResult>()
    runRetentionMock.mockReturnValue(pending.promise)

    const view = await mountView()
    const button = view.get('.retention__run')

    await button.trigger('click')
    await flushPromises()

    expect(runRetentionMock).toHaveBeenCalledTimes(1)
    expect(button.classes()).toContain('is-loading')
    expect(button.attributes('disabled')).toBeDefined()
    expect(button.text()).toContain('清理中')

    pending.resolve(RUN_RESULT)
    await flushPromises()
    await flushPromises()

    expect(messageMock.success).toHaveBeenCalledTimes(1)
    const text = messageMock.success.mock.calls[0][0] as string
    expect(text).toContain('保留期清理完成')
    expect(text).toContain('过期事件 3 条')
    expect(text).toContain('过期抓拍 1 条')
    expect(text).toContain('孤立文件 2 个')
    expect(text).toContain('过期会话 4 条')
    expect(text).toContain('耗时 12 ms')
    expect(messageMock.error).not.toHaveBeenCalled()
    expect(getSystemStatusMock).toHaveBeenCalledTimes(2)
    expect(button.attributes('disabled')).toBeUndefined()
    expect(button.classes()).not.toContain('is-loading')
    expect(button.text()).toContain('立即清理')
    expect(view.get('.retention__stats').text()).toContain('清理过期事件（条）')
  })

  it('清理摘要 errors > 0 时改用警告提示', async () => {
    messageBoxMock.confirm.mockResolvedValue('confirm')
    runRetentionMock.mockResolvedValue({ ...RUN_RESULT, errors: 2 })

    const view = await mountView()
    await view.get('.retention__run').trigger('click')
    await flushPromises()
    await flushPromises()

    expect(messageMock.success).not.toHaveBeenCalled()
    expect(messageMock.warning).toHaveBeenCalledTimes(1)
    const text = messageMock.warning.mock.calls[0][0] as string
    expect(text).toContain('保留期清理完成')
    expect(text).toContain('2 个环节出错')
    expect(getSystemStatusMock).toHaveBeenCalledTimes(2)
  })

  it('409 冲突时展示中文冲突提示且不刷新状态', async () => {
    messageBoxMock.confirm.mockResolvedValue('confirm')
    runRetentionMock.mockRejectedValue(
      apiError(409, 'retention_already_running', '保留期清理正在执行中，请稍后再试'),
    )

    const view = await mountView()
    const button = view.get('.retention__run')
    await button.trigger('click')
    await flushPromises()
    await flushPromises()

    expect(messageMock.error).toHaveBeenCalledWith('保留期清理正在执行中，请稍后再试')
    expect(messageMock.success).not.toHaveBeenCalled()
    expect(getSystemStatusMock).toHaveBeenCalledTimes(1)
    expect(button.attributes('disabled')).toBeUndefined()
    expect(button.classes()).not.toContain('is-loading')
  })

  it('普通失败时展示后端中文错误信息并恢复按钮', async () => {
    messageBoxMock.confirm.mockResolvedValue('confirm')
    runRetentionMock.mockRejectedValue(
      apiError(500, 'internal_error', '清理服务暂时不可用，请稍后重试'),
    )

    const view = await mountView()
    const button = view.get('.retention__run')
    await button.trigger('click')
    await flushPromises()
    await flushPromises()

    expect(messageMock.error).toHaveBeenCalledWith('清理服务暂时不可用，请稍后重试')
    expect(messageMock.success).not.toHaveBeenCalled()
    expect(getSystemStatusMock).toHaveBeenCalledTimes(1)
    expect(button.attributes('disabled')).toBeUndefined()
    expect(button.text()).toContain('立即清理')
  })
})
