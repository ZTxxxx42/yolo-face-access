import { describe, expect, it } from 'vitest'

import { defaultPathFor, resolveNavigation, type GuardLocation } from './guards'

const activeUser = { must_change_password: false }
const mustChangeUser = { must_change_password: true }

function loc(path: string, fullPath = path, meta: GuardLocation['meta'] = {}): GuardLocation {
  return { path, fullPath, meta }
}

describe('defaultPathFor', () => {
  it('未登录 / 需改密 / 正常', () => {
    expect(defaultPathFor(null)).toBe('/login')
    expect(defaultPathFor(mustChangeUser)).toBe('/change-password')
    expect(defaultPathFor(activeUser)).toBe('/preview')
  })
})

describe('resolveNavigation — 未登录', () => {
  it('public 路由放行', () => {
    expect(resolveNavigation(loc('/login', '/login', { public: true }), null)).toBe(true)
  })

  it('根路径与空 fullPath 跳到 /login（不带 redirect）', () => {
    expect(resolveNavigation(loc('/', '/'), null)).toEqual({ path: '/login' })
    expect(resolveNavigation(loc('/preview', ''), null)).toEqual({ path: '/login' })
  })

  it('其他页面带上原地址 redirect', () => {
    expect(resolveNavigation(loc('/events', '/events?page=2&decision=denied'), null)).toEqual({
      path: '/login',
      query: { redirect: '/events?page=2&decision=denied' },
    })
    expect(resolveNavigation(loc('/persons/p1'), null)).toEqual({
      path: '/login',
      query: { redirect: '/persons/p1' },
    })
  })
})

describe('resolveNavigation — 已登录且需强制改密', () => {
  it('改密页放行', () => {
    expect(
      resolveNavigation(loc('/change-password', '/change-password', { passwordChangeAllowed: true }), mustChangeUser),
    ).toBe(true)
  })

  it('其余页面（含登录页、首页）一律回改密页', () => {
    expect(resolveNavigation(loc('/preview'), mustChangeUser)).toEqual({ path: '/change-password' })
    expect(resolveNavigation(loc('/events'), mustChangeUser)).toEqual({ path: '/change-password' })
    expect(resolveNavigation(loc('/login', '/login', { public: true }), mustChangeUser)).toEqual({
      path: '/change-password',
    })
  })
})

describe('resolveNavigation — 已登录且无需改密', () => {
  it('访问登录页 / 改密页重定向到默认首页', () => {
    expect(resolveNavigation(loc('/login', '/login', { public: true }), activeUser)).toEqual({
      path: '/preview',
    })
    expect(
      resolveNavigation(loc('/change-password', '/change-password', { passwordChangeAllowed: true }), activeUser),
    ).toEqual({ path: '/preview' })
  })

  it('普通业务页面放行', () => {
    expect(resolveNavigation(loc('/preview', '/preview'), activeUser)).toBe(true)
    expect(resolveNavigation(loc('/events', '/events?page=3'), activeUser)).toBe(true)
    expect(resolveNavigation(loc('/persons/p1'), activeUser)).toBe(true)
    expect(resolveNavigation(loc('/status'), activeUser)).toBe(true)
  })
})
