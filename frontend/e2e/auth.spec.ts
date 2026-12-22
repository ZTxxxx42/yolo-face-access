import { expect, test } from '@playwright/test'

import { mockApi, TEST_USERNAME } from './mocks'
import { computedStyle, loginViaUi } from './support'

test.describe('认证流程与按需组件渲染', () => {
  test('未登录访问受保护页面会跳转登录页并保留 redirect', async ({ page }) => {
    const api = await mockApi(page, { authenticated: false })

    await page.goto('/persons?status=active')

    await expect(page).toHaveURL(/\/login\?/)
    const url = new URL(page.url())
    expect(url.pathname).toBe('/login')
    expect(url.searchParams.get('redirect')).toBe('/persons?status=active')
    await expect(page).toHaveTitle('登录 · 门禁值守台')
    await expect(page.getByRole('heading', { name: '欢迎回来' })).toBeVisible()
    await expect(page.getByPlaceholder('请输入用户名')).toBeVisible()
    await expect(page.getByPlaceholder('请输入口令')).toBeVisible()
    await expect(page.getByRole('button', { name: '登录', exact: true })).toBeVisible()
    // 受保护页面未挂载，不应触发人员列表请求。
    expect(api.requestsFor('/api/persons')).toHaveLength(0)

    // 按需引入后 el-input / el-button 样式仍应生效（不被主题变量破坏）。
    const inputStyle = await computedStyle(page.locator('.login__form .el-input__wrapper').first(), [
      'display',
      'box-shadow',
    ])
    expect(inputStyle['display']).toMatch(/flex/)
    expect(inputStyle['box-shadow']).not.toBe('none')
    const buttonStyle = await computedStyle(page.locator('.login__submit'), [
      'background-color',
      'border-top-style',
      'height',
    ])
    expect(buttonStyle['background-color']).toBe('rgb(31, 111, 120)')
    expect(buttonStyle['border-top-style']).toBe('solid')
    expect(parseFloat(buttonStyle['height'])).toBeGreaterThan(30)
  })

  test('错误口令登录提示中文错误文案并清空口令', async ({ page }) => {
    const api = await mockApi(page, { authenticated: false })

    await page.goto('/login')
    await loginViaUi(page, TEST_USERNAME, 'wrong-password')

    const alert = page.locator('.login__alert')
    await expect(alert).toBeVisible()
    await expect(alert).toHaveAttribute('role', 'alert')
    await expect(alert).toContainText('用户名或口令错误，请检查后重试')
    await expect(page.getByPlaceholder('请输入用户名')).toHaveValue(TEST_USERNAME)
    await expect(page.getByPlaceholder('请输入口令')).toHaveValue('')
    await expect(page).toHaveURL(/\/login$/)
    expect(api.requestsFor('/api/auth/login', 'POST')).toHaveLength(1)
    expect(api.requestsFor('/api/persons')).toHaveLength(0)
  })

  test('登录成功进入实时预览：导航、中文状态、预览流与单帧探测', async ({ page }) => {
    const api = await mockApi(page, { authenticated: false })

    await page.goto('/login')
    await loginViaUi(page)

    await expect(page).toHaveURL(/\/preview$/)
    await expect(page).toHaveTitle('实时预览 · 门禁值守台')

    const nav = page.locator('.sidebar')
    for (const label of ['实时预览', '人员管理', '通行记录', '系统状态']) {
      await expect(nav.getByRole('link', { name: label })).toBeVisible()
    }
    await expect(page.locator('.topbar__username')).toHaveText(TEST_USERNAME)
    await expect(page.locator('.topbar__health')).toContainText('推理在线')
    await expect(page.getByRole('heading', { name: '预览控制' })).toBeVisible()

    // 预览流 mock 返回有效 PNG，<img> 触发 load -> LIVE。
    const video = page.locator('.pv-video')
    await expect(video).toBeVisible()
    await expect(page.locator('.pv-stage__bar')).toContainText('实时流已连接')
    await expect(page.locator('.pv-hud__live')).toContainText('LIVE')
    expect(await video.evaluate((el) => (el as HTMLImageElement).naturalWidth)).toBe(1)
    expect(api.lastRequest('/api/preview/stream')?.query.get('annotated')).toBe('1')

    // 布局内按需组件（el-button / el-switch）样式生效。
    const pauseStyle = await computedStyle(page.getByRole('button', { name: '暂停预览' }), [
      'border-top-style',
      'background-color',
    ])
    expect(pauseStyle['border-top-style']).toBe('solid')
    expect(pauseStyle['background-color']).not.toBe('rgba(0, 0, 0, 0)')
    const switchStyle = await computedStyle(page.locator('.el-switch__core'), ['width', 'display'])
    expect(parseFloat(switchStyle['width'])).toBeGreaterThan(20)

    // 单帧探测走 /api/preview/frame，结果面板渲染中文成功文案。
    await page.getByRole('button', { name: '探测', exact: true }).click()
    const probe = page.locator('.pv-probe')
    await expect(probe).toBeVisible()
    await expect(probe).toContainText('探测成功')
    await expect(probe).toContainText('单帧探测成功：预览源已返回一帧画面')
    expect(api.lastRequest('/api/preview/frame')?.query.get('annotated')).toBe('1')
  })

  test('首次登录需改密：跳转改密页并展示 ElMessage 警告', async ({ page }) => {
    await mockApi(page, { authenticated: false, mustChangePassword: true })

    await page.goto('/login')
    await loginViaUi(page)

    await expect(page).toHaveURL(/\/change-password$/)
    await expect(page).toHaveTitle('修改口令 · 门禁值守台')
    await expect(page.getByRole('heading', { name: '修改口令' })).toBeVisible()
    await expect(page.locator('.cp__notice')).toContainText('必须修改口令后才能继续使用系统')
    await expect(page.getByRole('button', { name: '修改口令并进入系统' })).toBeVisible()

    const warning = page.locator('.el-message--warning')
    await expect(warning).toBeVisible()
    await expect(warning).toContainText('首次登录或口令已被重置，请先修改口令')
    const warningStyle = await computedStyle(warning, [
      'position',
      'background-color',
      'border-radius',
    ])
    expect(warningStyle['position']).toBe('fixed')
    expect(warningStyle['background-color']).not.toBe('rgba(0, 0, 0, 0)')
    expect(parseFloat(warningStyle['border-radius'])).toBeGreaterThan(0)
  })
})
