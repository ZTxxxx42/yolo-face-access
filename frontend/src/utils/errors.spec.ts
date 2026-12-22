import { describe, expect, it } from 'vitest'

import {
  ApiError,
  describeError,
  extractFieldErrors,
  friendlyMessage,
  isAbortError,
  isApiError,
  parseErrorEnvelope,
  retryAfterSeconds,
} from './errors'

function makeError(init: Partial<ConstructorParameters<typeof ApiError>[0]> = {}): ApiError {
  return new ApiError({
    status: 400,
    code: 'bad_request',
    message: '',
    details: null,
    requestId: null,
    ...init,
  })
}

describe('parseErrorEnvelope', () => {
  it('解析标准错误信封', () => {
    const parsed = parseErrorEnvelope(
      {
        error: {
          code: 'person_no_conflict',
          message: '人员编号已存在',
          details: { fields: { person_no: '已存在' } },
          request_id: 'req-123',
        },
      },
      409,
    )
    expect(parsed).toEqual({
      status: 409,
      code: 'person_no_conflict',
      message: '人员编号已存在',
      details: { fields: { person_no: '已存在' } },
      requestId: 'req-123',
    })
  })

  it('非 JSON / 结构不符时按 HTTP 状态兜底', () => {
    const parsed = parseErrorEnvelope('<html>Bad Gateway</html>', 502)
    expect(parsed.code).toBe('bad_gateway')
    expect(parsed.message).toBe('网关异常，服务暂时不可用')
    expect(parsed.details).toBeNull()
    expect(parsed.requestId).toBeNull()
  })

  it('未知 5xx / 4xx 有通用兜底文案', () => {
    expect(parseErrorEnvelope(null, 500).code).toBe('server_error')
    expect(parseErrorEnvelope(null, 418).code).toBe('http_error')
    expect(parseErrorEnvelope(null, 418).message).toContain('418')
  })

  it('信封缺少 code/message 时回退到状态码默认值', () => {
    const parsed = parseErrorEnvelope({ error: { details: [] } }, 404)
    expect(parsed.code).toBe('not_found')
    expect(parsed.message).toBe('请求的资源不存在')
    expect(parsed.details).toBeNull()
  })
})

describe('extractFieldErrors', () => {
  it('只保留非空字符串字段', () => {
    expect(
      extractFieldErrors({ fields: { name: '姓名必填', note: '  ', count: 3, valid_until: '日期非法' } }),
    ).toEqual({ name: '姓名必填', valid_until: '日期非法' })
  })

  it('details 为空或 fields 非对象时返回空对象', () => {
    expect(extractFieldErrors(null)).toEqual({})
    expect(extractFieldErrors({ fields: ['a'] })).toEqual({})
  })
})

describe('retryAfterSeconds', () => {
  it('读取数字与数字字符串并向上取整', () => {
    expect(retryAfterSeconds(makeError({ details: { retry_after_seconds: 30 } }))).toBe(30)
    expect(retryAfterSeconds(makeError({ details: { retry_after_seconds: 12.2 } }))).toBe(13)
    expect(retryAfterSeconds(makeError({ details: { retry_after_seconds: '45' } }))).toBe(45)
  })

  it('非法值返回 null', () => {
    expect(retryAfterSeconds(makeError({ details: null }))).toBeNull()
    expect(retryAfterSeconds(makeError({ details: { retry_after_seconds: 0 } }))).toBeNull()
    expect(retryAfterSeconds(makeError({ details: { retry_after_seconds: 'abc' } }))).toBeNull()
  })
})

describe('friendlyMessage', () => {
  it('同源校验与内容类型错误给出可理解提示', () => {
    expect(friendlyMessage(makeError({ code: 'origin_check_failed' }))).toContain('同源校验')
    expect(friendlyMessage(makeError({ code: 'unsupported_content_type' }))).toContain(
      'application/json',
    )
  })

  it('强制改密 / 推理不可用 / 抓拍不可用', () => {
    expect(friendlyMessage(makeError({ code: 'password_change_required' }))).toContain('修改口令')
    expect(friendlyMessage(makeError({ code: 'inference_unavailable' }))).toContain('推理服务')
    expect(friendlyMessage(makeError({ code: 'snapshot_unavailable' }))).toContain('抓拍图')
  })

  it('保留期清理冲突给出中文提示（不依赖后端 message）', () => {
    expect(
      friendlyMessage(makeError({ status: 409, code: 'retention_already_running', message: '' })),
    ).toBe('保留期清理正在执行中，请稍后再试')
  })

  it('登录限流附带重试秒数', () => {
    const message = friendlyMessage(
      makeError({ code: 'too_many_login_attempts', details: { retry_after_seconds: 60 } }),
    )
    expect(message).toContain('60 秒')
  })

  it('其余错误优先使用后端中文 message', () => {
    expect(friendlyMessage(makeError({ code: 'person_not_found', message: '人员不存在' }))).toBe(
      '人员不存在',
    )
    expect(friendlyMessage(makeError({ code: 'x', message: '' }))).toBe('操作失败，请稍后重试')
  })
})

describe('ApiError 与辅助函数', () => {
  it('fields getter 解析 details.fields', () => {
    const error = makeError({ status: 422, details: { fields: { name: '名称不能为空' } } })
    expect(error.fields).toEqual({ name: '名称不能为空' })
    expect(isApiError(error)).toBe(true)
    expect(isApiError(new Error('x'))).toBe(false)
  })

  it('aborted / network 标志', () => {
    expect(makeError({ code: 'aborted' }).aborted).toBe(true)
    expect(makeError({ code: 'network_error' }).isNetworkError).toBe(true)
    expect(isAbortError(makeError({ code: 'aborted' }))).toBe(true)
    expect(isAbortError({ name: 'AbortError' })).toBe(true)
    expect(isAbortError(new Error('other'))).toBe(false)
  })

  it('describeError 对未知值返回兜底文案', () => {
    expect(describeError(makeError({ code: 'x', message: '后端消息' }))).toBe('后端消息')
    expect(describeError(new Error('普通异常'))).toBe('普通异常')
    expect(describeError(null, '自定义兜底')).toBe('自定义兜底')
  })
})
