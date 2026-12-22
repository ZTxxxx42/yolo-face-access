import { expect, type Locator, type Page } from '@playwright/test'

import { TEST_PASSWORD, TEST_USERNAME } from './mocks'

/** 通过真实登录页填写并提交表单（不直接写 Cookie，覆盖前端登录流程）。 */
export async function loginViaUi(
  page: Page,
  username = TEST_USERNAME,
  password = TEST_PASSWORD,
): Promise<void> {
  const usernameInput = page.getByPlaceholder('请输入用户名')
  await expect(usernameInput).toBeVisible()
  await usernameInput.fill(username)
  const passwordInput = page.getByPlaceholder('请输入口令')
  await passwordInput.fill(password)
  await page.getByRole('button', { name: '登录', exact: true }).click()
}

/** 读取元素的计算样式，用于断言按需引入的 Element Plus CSS 确实生效。 */
export async function computedStyle(
  locator: Locator,
  properties: string[],
): Promise<Record<string, string>> {
  return locator.evaluate((element, keys) => {
    const style = window.getComputedStyle(element)
    return Object.fromEntries(keys.map((key) => [key, style.getPropertyValue(key)]))
  }, properties)
}

/** 依次打开 el-select 并点选指定中文选项。 */
export async function chooseSelectOption(
  page: Page,
  select: Locator,
  optionText: string,
): Promise<void> {
  await select.locator('.el-select__wrapper').click()
  const dropdown = page.locator('.el-select__popper:visible')
  await expect(dropdown).toBeVisible()
  await dropdown.getByRole('option', { name: optionText, exact: true }).click()
}
