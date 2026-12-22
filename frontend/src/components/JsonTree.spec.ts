import { mount } from '@vue/test-utils'
import { describe, expect, it } from 'vitest'

import JsonTree from './JsonTree.vue'

describe('JsonTree', () => {
  it('顶层对象默认展开并展示标量字段', () => {
    const wrapper = mount(JsonTree, {
      props: { data: { version: '1.0.0', enabled: true, extra: null } },
    })
    expect(wrapper.find('details').attributes('open')).toBeDefined()
    const text = wrapper.text()
    expect(text).toContain('version')
    expect(text).toContain('1.0.0')
    expect(text).toContain('true')
    expect(text).toContain('null')
    expect(text).toContain('对象（3 个字段）')
  })

  it('嵌套对象默认折叠，递归渲染数组', () => {
    const wrapper = mount(JsonTree, {
      props: { data: { nested: { a: 1 }, list: ['x', 'y'] } },
    })
    const branches = wrapper.findAll('details')
    expect(branches).toHaveLength(3)
    expect(branches[0]?.attributes('open')).toBeDefined()
    expect(branches[1]?.attributes('open')).toBeUndefined()
    expect(branches[2]?.attributes('open')).toBeUndefined()
    expect(wrapper.text()).toContain('对象（1 个字段）')
    expect(wrapper.text()).toContain('数组（2 项）')
  })

  it('空对象 / 空数组 / 原始值安全展示', () => {
    expect(mount(JsonTree, { props: { data: {} } }).text()).toContain('（空对象）')
    expect(mount(JsonTree, { props: { data: [] } }).text()).toContain('（空数组）')
    expect(mount(JsonTree, { props: { data: 'plain', label: '文本' } }).text()).toContain('plain')
    expect(mount(JsonTree, { props: { data: null } }).text()).toContain('null')
    expect(mount(JsonTree, { props: { data: undefined } }).text()).toContain('—')
  })

  it('按纯文本输出，不把字符串当作 HTML 解析', () => {
    const payload = '<img src=x onerror=alert(1)>'
    const wrapper = mount(JsonTree, { props: { data: { note: payload } } })
    expect(wrapper.find('img').exists()).toBe(false)
    expect(wrapper.text()).toContain(payload)
  })
})
