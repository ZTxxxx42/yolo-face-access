import { mount } from '@vue/test-utils'
import { describe, expect, it } from 'vitest'

import StatusPill from './StatusPill.vue'

describe('StatusPill', () => {
  it('默认 neutral / md / 不显示圆点', () => {
    const wrapper = mount(StatusPill, { slots: { default: '允许' } })
    expect(wrapper.text()).toBe('允许')
    expect(wrapper.classes()).toContain('pill')
    expect(wrapper.classes()).toContain('pill--neutral')
    expect(wrapper.classes()).toContain('pill--md')
    expect(wrapper.find('.pill__dot').exists()).toBe(false)
  })

  it('按 props 渲染色调、尺寸与圆点', () => {
    const wrapper = mount(StatusPill, {
      props: { tone: 'bad', size: 'sm', dot: true },
      slots: { default: '拒绝' },
    })
    expect(wrapper.classes()).toContain('pill--bad')
    expect(wrapper.classes()).toContain('pill--sm')
    expect(wrapper.find('.pill__dot').attributes('aria-hidden')).toBe('true')
  })
})
