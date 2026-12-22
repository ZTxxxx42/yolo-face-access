import { expect, test } from '@playwright/test'

import { mockApi } from './mocks'
import { computedStyle } from './support'

test.describe('人员管理', () => {
  test('渲染 mock 人员、中文分页与停用确认流程（含 v-loading 与 ElMessage 样式）', async ({
    page,
  }) => {
    const api = await mockApi(page)

    await page.goto('/persons')

    await expect(page).toHaveTitle('人员管理 · 门禁值守台')
    const table = page.locator('.persons-table')
    await expect(table).toBeVisible()
    await expect(table).toContainText('P-1001')
    await expect(table).toContainText('张三')
    await expect(table).toContainText('李四')
    await expect(table).toContainText('启用')

    // el-table 按需样式：内部容器为 flex 布局。
    const tableStyle = await computedStyle(table.locator('.el-table__inner-wrapper'), ['display'])
    expect(tableStyle['display']).toBe('flex')

    // 中文 locale：分页尺寸选择器与跳页器文案。
    const pager = page.locator('.el-pagination')
    await expect(pager).toBeVisible()
    await expect(pager).toContainText('条/页')
    await expect(pager).toContainText('前往')
    await expect(pager).toContainText('页')
    await expect(page.locator('.pager__summary')).toContainText('共 23 条')
    const activePageStyle = await computedStyle(pager.locator('.el-pager li.is-active'), [
      'background-color',
      'color',
    ])
    expect(activePageStyle['background-color']).toBe('rgb(31, 111, 120)')

    const firstRow = table.locator('.el-table__body tbody tr').filter({ hasText: 'P-1001' }).first()
    await expect(firstRow).toContainText('张三')
    await firstRow.getByRole('button', { name: '停用', exact: true }).click()

    // ElMessageBox 确认弹窗与按需样式。
    const box = page.locator('.el-message-box')
    await expect(box).toBeVisible()
    await expect(box).toContainText('停用人员')
    await expect(box).toContainText(
      '停用后「张三（P-1001）」将无法通过人脸识别通行，历史记录保留。确定停用吗？',
    )
    const confirmButton = box.getByRole('button', { name: '确认停用', exact: true })
    await expect(confirmButton).toBeVisible()
    await expect(box.getByRole('button', { name: '取消', exact: true })).toBeVisible()
    const boxStyle = await computedStyle(box, ['background-color', 'width'])
    expect(boxStyle['background-color']).not.toBe('rgba(0, 0, 0, 0)')
    expect(parseFloat(boxStyle['width'])).toBeGreaterThan(200)

    // 放慢列表刷新，验证 v-loading 指令样式与加载遮罩。
    api.state.personsDelayMs = 1000
    await confirmButton.click()

    const mask = table.locator('.el-loading-mask')
    await expect(mask).toBeVisible()
    const maskStyle = await computedStyle(mask, ['position', 'background-color'])
    expect(maskStyle['position']).toBe('absolute')
    expect(maskStyle['background-color']).not.toBe('rgba(0, 0, 0, 0)')

    // 停用成功提示（ElMessage 函数式组件样式）。
    const success = page.locator('.el-message--success')
    await expect(success).toBeVisible()
    await expect(success).toContainText('已停用人员 P-1001')
    const successStyle = await computedStyle(success, ['position', 'background-color'])
    expect(successStyle['position']).toBe('fixed')
    expect(successStyle['background-color']).not.toBe('rgba(0, 0, 0, 0)')
    expect(api.lastRequest('/api/persons/p-1001/disable', 'POST')).toBeTruthy()

    // 刷新后行状态与操作按钮更新为停用 / 启用。
    await expect(firstRow.getByRole('button', { name: '启用', exact: true })).toBeVisible()
    await expect(firstRow).toContainText('停用')
    expect(api.requestsFor('/api/persons', 'GET').length).toBeGreaterThanOrEqual(2)
  })

  test('列表加载失败展示错误态与中文错误信息，重试后恢复', async ({ page }) => {
    const api = await mockApi(page, { personsFailure: '数据库繁忙，请稍后重试' })

    await page.goto('/persons')

    const errorBox = page.locator('.state-box--error')
    await expect(errorBox).toBeVisible()
    await expect(errorBox).toHaveAttribute('role', 'alert')
    await expect(errorBox).toContainText('人员列表加载失败')
    await expect(errorBox).toContainText('数据库繁忙，请稍后重试')
    const retryButton = errorBox.getByRole('button', { name: '重新加载' })
    await expect(retryButton).toBeVisible()

    api.state.personsFailure = null
    await retryButton.click()

    const table = page.locator('.persons-table')
    await expect(table).toBeVisible()
    await expect(table).toContainText('张三')
    await expect(page.locator('.pager__summary')).toContainText('共 23 条')
    expect(api.requestsFor('/api/persons', 'GET')).toHaveLength(2)
  })
})
