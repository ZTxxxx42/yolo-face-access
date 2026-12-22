import { describe, expect, it } from 'vitest'

import { buildSearchParams, queryString, safeRedirect } from './query'

describe('buildSearchParams', () => {
  it('跳过 null / undefined / 空串，保留 0 与 false', () => {
    const params = buildSearchParams({
      a: 'x',
      b: '',
      c: null,
      d: undefined,
      e: 0,
      f: false,
      g: ' ',
    })
    expect(params.toString()).toBe('a=x&e=0&f=false&g=+')
  })

  it('数组按重复键追加并过滤空值', () => {
    const params = buildSearchParams({ reason: ['stranger', '', null, 'out_of_schedule'] })
    expect(params.getAll('reason')).toEqual(['stranger', 'out_of_schedule'])
  })

  it('空输入返回空参数', () => {
    expect(buildSearchParams(null).toString()).toBe('')
    expect(buildSearchParams().toString()).toBe('')
  })
})

describe('safeRedirect', () => {
  it('放行站内相对路径', () => {
    expect(safeRedirect('/preview')).toBe('/preview')
    expect(safeRedirect('/events?page=2&decision=denied')).toBe('/events?page=2&decision=denied')
    expect(safeRedirect('/persons/abc123#faces')).toBe('/persons/abc123#faces')
    expect(safeRedirect('  /status  ')).toBe('/status')
    expect(safeRedirect('/login-help')).toBe('/login-help')
  })

  it('拒绝开放重定向与协议相对地址', () => {
    expect(safeRedirect('//evil.example')).toBe('/preview')
    expect(safeRedirect('/\\evil.example')).toBe('/preview')
    expect(safeRedirect('https://evil.example')).toBe('/preview')
    expect(safeRedirect('javascript:alert(1)')).toBe('/preview')
    expect(safeRedirect('preview')).toBe('/preview')
  })

  it('拒绝反斜杠与控制字符', () => {
    expect(safeRedirect('/events\\foo')).toBe('/preview')
    expect(safeRedirect('/events\nSet-Cookie')).toBe('/preview')
    expect(safeRedirect('/events\u0000')).toBe('/preview')
    expect(safeRedirect('/events\u007f')).toBe('/preview')
  })

  it('拒绝跳回登录 / 改密页（含带查询串）', () => {
    expect(safeRedirect('/login')).toBe('/preview')
    expect(safeRedirect('/login?redirect=/events')).toBe('/preview')
    expect(safeRedirect('/change-password')).toBe('/preview')
    expect(safeRedirect('/change-password?x=1')).toBe('/preview')
    expect(safeRedirect('/login', '/events')).toBe('/events')
  })

  it('非字符串回退到 fallback', () => {
    expect(safeRedirect(null)).toBe('/preview')
    expect(safeRedirect(undefined)).toBe('/preview')
    expect(safeRedirect(['/events'])).toBe('/preview')
    expect(safeRedirect({ path: '/events' }, '/status')).toBe('/status')
  })
})

describe('queryString', () => {
  it('读取单值字符串，数组取首项', () => {
    expect(queryString({ a: 'x', b: ['y', 'z'], c: 1 }, 'a')).toBe('x')
    expect(queryString({ b: ['y', 'z'] }, 'b')).toBe('y')
    expect(queryString({ c: 1 }, 'c', 'fallback')).toBe('fallback')
    expect(queryString(undefined, 'a', 'fb')).toBe('fb')
    expect(queryString({}, 'missing')).toBe('')
  })
})
