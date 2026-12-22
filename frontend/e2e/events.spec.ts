import { expect, test } from '@playwright/test'

import { mockApi } from './mocks'
import { chooseSelectOption, computedStyle } from './support'

test.describe('通行记录', () => {
  test('渲染 mock 记录与中文标签，按决策与关键词筛选并写入 URL 与请求参数', async ({ page }) => {
    const api = await mockApi(page)

    await page.goto('/events')

    await expect(page).toHaveTitle('通行记录 · 门禁值守台')
    const table = page.locator('.events-table')
    await expect(table).toBeVisible()
    for (const text of [
      '张三',
      '李四',
      '未登记人员',
      '测试人员03',
      '允许通行',
      '不在允许通行时段',
      '未登记陌生人',
      '人员已停用',
      '陌生人',
      '已登记',
    ]) {
      await expect(table).toContainText(text)
    }
    await expect(page.locator('.list-head__count')).toContainText('共 4 条')

    // 默认请求参数：倒序、第 1 页、每页 20。
    const initial = api.lastRequest('/api/events')
    expect(initial?.query.get('decision')).toBeNull()
    expect(initial?.query.get('order')).toBe('occurred_at_desc')
    expect(initial?.query.get('page')).toBe('1')
    expect(initial?.query.get('page_size')).toBe('20')

    // el-table 按需样式生效。
    const tableStyle = await computedStyle(table.locator('.el-table__inner-wrapper'), ['display'])
    expect(tableStyle['display']).toBe('flex')

    // el-select 按需样式生效。
    const decisionSelect = page
      .locator('.field', { hasText: '通行决策' })
      .locator('.el-select')
    const selectStyle = await computedStyle(decisionSelect.locator('.el-select__wrapper'), [
      'box-shadow',
      'display',
    ])
    expect(selectStyle['box-shadow']).not.toBe('none')
    expect(selectStyle['display']).toMatch(/flex/)

    await chooseSelectOption(page, decisionSelect, '拒绝')

    await expect(page).toHaveURL(/[?&]decision=denied/)
    await expect
      .poll(() => api.lastRequest('/api/events')?.query.get('decision'))
      .toBe('denied')
    const filtered = api.lastRequest('/api/events')
    expect(filtered?.query.get('order')).toBe('occurred_at_desc')
    expect(filtered?.query.get('page')).toBe('1')
    expect(filtered?.query.get('page_size')).toBe('20')

    await expect(page.locator('.filter-chips .chip')).toContainText('决策：拒绝')
    await expect(page.locator('.list-head__count')).toContainText('共 3 条')
    const rows = table.locator('.el-table__body tbody tr')
    await expect(rows).toHaveCount(3)
    await expect(table).toContainText('李四')
    await expect(table).toContainText('测试人员03')
    await expect(table).not.toContainText('张三')

    // 继续按人员搜索（回车触发），URL 与请求参数同时保留决策筛选。
    const searchInput = page.getByPlaceholder('姓名 / 人员编号')
    await searchInput.fill('李四')
    await searchInput.press('Enter')

    await expect(page).toHaveURL(/query=/)
    await expect.poll(() => api.lastRequest('/api/events')?.query.get('query')).toBe('李四')
    expect(api.lastRequest('/api/events')?.query.get('decision')).toBe('denied')
    await expect(page.locator('.list-head__count')).toContainText('共 1 条')
    await expect(rows).toHaveCount(1)
    await expect(table).toContainText('李四')
  })

  test('时间范围起止倒置时展示中文校验提示且不发起新请求', async ({ page }) => {
    const api = await mockApi(page)

    await page.goto('/events?from=2026-03-02T00%3A00%3A00&to=2026-03-01T00%3A00%3A00')

    await expect(page.locator('.list-head__count')).toContainText('共 0 条')
    const before = api.requestsFor('/api/events').length
    expect(before).toBe(1)

    await page.getByRole('button', { name: '查询', exact: true }).click()

    const alert = page.locator('.filter-error')
    await expect(alert).toBeVisible()
    await expect(alert).toHaveAttribute('role', 'alert')
    await expect(alert).toHaveText('开始时间不能晚于结束时间')
    expect(api.requestsFor('/api/events')).toHaveLength(before)
  })

  test('导出失败时展示后端中文错误（ElMessage 样式生效）', async ({ page }) => {
    const api = await mockApi(page, { exportFailure: '导出服务暂时不可用，请稍后重试' })

    await page.goto('/events')
    await expect(page.locator('.events-table')).toContainText('张三')

    await page.getByRole('button', { name: /导出 CSV/ }).click()

    const message = page.locator('.el-message--error')
    await expect(message).toBeVisible()
    await expect(message).toContainText('导出服务暂时不可用，请稍后重试')
    const messageStyle = await computedStyle(message, [
      'position',
      'background-color',
      'border-radius',
    ])
    expect(messageStyle['position']).toBe('fixed')
    expect(messageStyle['background-color']).not.toBe('rgba(0, 0, 0, 0)')
    expect(parseFloat(messageStyle['border-radius'])).toBeGreaterThan(0)

    const exportRequests = api.requestsFor('/api/events/export.csv', 'GET')
    expect(exportRequests).toHaveLength(1)
    expect(exportRequests[0].query.get('decision')).toBeNull()
    expect(exportRequests[0].query.get('order')).toBe('occurred_at_desc')
  })
})
