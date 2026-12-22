import { expect, test } from '@playwright/test'

import { mockApi } from './mocks'
import { computedStyle } from './support'

test.describe('系统状态与手动保留期清理', () => {
  test('立即清理：取消不发请求，确认后按钮 loading/禁用，成功展示中文摘要并刷新状态', async ({
    page,
  }) => {
    const api = await mockApi(page, { retentionRunDelayMs: 600 })

    await page.goto('/status')
    await expect(page).toHaveTitle('系统状态 · 门禁值守台')
    await expect(page.locator('.retention__idle')).toContainText('尚未运行')

    const runButton = page.locator('.retention__run')
    await expect(runButton).toBeVisible()
    await expect(runButton).toBeEnabled()
    await expect(runButton).toContainText('立即清理')

    // 先取消确认框：不应发起请求，按钮保持可用。
    await runButton.click()
    const box = page.locator('.el-message-box')
    await expect(box).toBeVisible()
    await expect(box).toContainText('立即清理保留期数据')
    await expect(box).toContainText('此操作不可撤销')
    await expect(box).toContainText('过期')
    const boxStyle = await computedStyle(box, ['background-color', 'border-radius'])
    expect(boxStyle['background-color']).not.toBe('rgba(0, 0, 0, 0)')
    expect(parseFloat(boxStyle['border-radius'])).toBeGreaterThan(0)
    await box.getByRole('button', { name: '取消', exact: true }).click()
    await expect(box).toBeHidden()
    expect(api.requestsFor('/api/system/retention/run', 'POST')).toHaveLength(0)
    await expect(runButton).toBeEnabled()

    const statusRequestsBefore = api.requestsFor('/api/system/status').length

    // 再次点击并确认：请求延迟期间按钮 loading 且禁用。
    await runButton.click()
    await expect(box).toBeVisible()
    await box.getByRole('button', { name: '确认清理', exact: true }).click()

    await expect(runButton).toBeDisabled()
    await expect(runButton).toHaveClass(/is-loading/)
    await expect(runButton).toContainText('清理中')

    const success = page.locator('.el-message--success')
    await expect(success).toBeVisible()
    await expect(success).toContainText('保留期清理完成')
    await expect(success).toContainText('过期事件 3 条')
    await expect(success).toContainText('过期抓拍 1 条')
    await expect(success).toContainText('孤立文件 2 个')
    await expect(success).toContainText('过期会话 4 条')
    const messageStyle = await computedStyle(success, ['position', 'background-color'])
    expect(messageStyle['position']).toBe('fixed')
    expect(messageStyle['background-color']).not.toBe('rgba(0, 0, 0, 0)')

    expect(api.requestsFor('/api/system/retention/run', 'POST')).toHaveLength(1)
    await expect.poll(() => api.requestsFor('/api/system/status').length).toBeGreaterThan(
      statusRequestsBefore,
    )
    await expect(page.locator('.retention')).not.toContainText('尚未运行')
    const stats = page.locator('.retention__stats')
    await expect(stats).toContainText('清理过期事件（条）')
    await expect(
      stats.locator('.retention-stat', { hasText: '清理过期事件（条）' }),
    ).toContainText('3')
    await expect(
      stats.locator('.retention-stat', { hasText: '清理孤立文件（个）' }),
    ).toContainText('2')
    await expect(runButton).toBeEnabled()
    await expect(runButton).not.toHaveClass(/is-loading/)
    await expect(runButton).toContainText('立即清理')
  })

  test('409 冲突时展示中文错误提示且按钮恢复可用', async ({ page }) => {
    const api = await mockApi(page, { retentionRunConflict: true })

    await page.goto('/status')
    await expect(page.locator('.retention__idle')).toContainText('尚未运行')
    const runButton = page.locator('.retention__run')
    await expect(runButton).toBeEnabled()

    await runButton.click()
    const box = page.locator('.el-message-box')
    await expect(box).toBeVisible()
    await box.getByRole('button', { name: '确认清理', exact: true }).click()

    const error = page.locator('.el-message--error')
    await expect(error).toBeVisible()
    await expect(error).toContainText('保留期清理正在执行中，请稍后再试')
    const errorStyle = await computedStyle(error, ['position', 'background-color'])
    expect(errorStyle['position']).toBe('fixed')
    expect(errorStyle['background-color']).not.toBe('rgba(0, 0, 0, 0)')

    expect(api.requestsFor('/api/system/retention/run', 'POST')).toHaveLength(1)
    await expect(runButton).toBeEnabled()
    await expect(runButton).not.toHaveClass(/is-loading/)
    await expect(runButton).toContainText('立即清理')
    await expect(page.locator('.retention__idle')).toContainText('尚未运行')
  })
})
