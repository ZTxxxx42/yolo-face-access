<script setup lang="ts">
/**
 * 通用 key-value 折叠展示：可渲染任意嵌套对象/数组（未知字段的防御性兜底）。
 * 纯文本插值，不使用 v-html。
 */
import { computed } from 'vue'

import { formatScalar } from '@/utils/format'

interface Props {
  data: unknown
  label?: string
  depth?: number
  /** 未指定时：顶层默认展开，嵌套默认折叠 */
  defaultOpen?: boolean
}

const props = withDefaults(defineProps<Props>(), {
  label: '',
  depth: 0,
  defaultOpen: undefined,
})

type Kind = 'empty' | 'primitive' | 'array' | 'object'

const kind = computed<Kind>(() => {
  const value = props.data
  if (value === null || value === undefined) return 'empty'
  if (Array.isArray(value)) return value.length > 0 ? 'array' : 'empty'
  if (typeof value === 'object') {
    return Object.keys(value as Record<string, unknown>).length > 0 ? 'object' : 'empty'
  }
  return 'primitive'
})

const entries = computed<Array<{ key: string; value: unknown }>>(() => {
  if (kind.value === 'array') {
    return (props.data as unknown[]).map((item, index) => ({ key: `[${index}]`, value: item }))
  }
  if (kind.value === 'object') {
    return Object.entries(props.data as Record<string, unknown>).map(([key, value]) => ({ key, value }))
  }
  return []
})

const emptyText = computed(() => {
  if (props.data === null) return 'null'
  if (props.data === undefined) return '—'
  if (Array.isArray(props.data)) return '（空数组）'
  return '（空对象）'
})

const primitiveText = computed(() => formatScalar(props.data))

const open = computed(() => props.defaultOpen ?? props.depth === 0)

function isBranch(value: unknown): boolean {
  return typeof value === 'object' && value !== null
}

function leafText(value: unknown): string {
  if (value === null) return 'null'
  if (value === undefined) return '—'
  if (typeof value === 'boolean') return String(value)
  return formatScalar(value)
}

function branchMeta(value: unknown): string {
  if (Array.isArray(value)) return `数组（${value.length} 项）`
  const count = Object.keys(value as Record<string, unknown>).length
  return `对象（${count} 个字段）`
}
</script>

<template>
  <div class="json-tree">
    <details v-if="kind === 'array' || kind === 'object'" class="json-tree__branch" :open="open">
      <summary class="json-tree__summary">
        <span v-if="label" class="json-tree__key">{{ label }}</span>
        <span class="json-tree__meta">{{ branchMeta(data) }}</span>
      </summary>
      <ul class="json-tree__children">
        <li v-for="entry in entries" :key="entry.key" class="json-tree__item">
          <JsonTree
            v-if="isBranch(entry.value)"
            :data="entry.value"
            :label="entry.key"
            :depth="depth + 1"
          />
          <div v-else class="json-tree__leaf">
            <span class="json-tree__key">{{ entry.key }}</span>
            <span
              class="json-tree__value mono"
              :class="{ 'is-null': entry.value === null || entry.value === undefined }"
            >
              {{ leafText(entry.value) }}
            </span>
          </div>
        </li>
      </ul>
    </details>
    <div v-else class="json-tree__leaf">
      <span v-if="label" class="json-tree__key">{{ label }}</span>
      <span
        class="json-tree__value mono"
        :class="{ 'is-null': kind === 'empty' }"
      >
        {{ kind === 'primitive' ? primitiveText : emptyText }}
      </span>
    </div>
  </div>
</template>

<style scoped>
.json-tree {
  font-size: 13px;
  line-height: 1.65;
  min-width: 0;
}

.json-tree__branch {
  min-width: 0;
}

.json-tree__summary {
  cursor: pointer;
  list-style: none;
  display: flex;
  align-items: baseline;
  gap: 8px;
  padding: 1px 0;
  user-select: none;
  border-radius: var(--fa-radius-sm);
}

.json-tree__summary::-webkit-details-marker {
  display: none;
}

.json-tree__summary::before {
  content: '';
  width: 0;
  height: 0;
  margin-top: 1px;
  border-left: 5px solid var(--fa-ink-400);
  border-top: 4px solid transparent;
  border-bottom: 4px solid transparent;
  transition: transform var(--fa-dur) var(--fa-ease);
  flex: none;
  align-self: center;
}

.json-tree__branch[open] > .json-tree__summary::before {
  transform: rotate(90deg);
}

.json-tree__summary:hover .json-tree__key {
  color: var(--fa-teal-700);
}

.json-tree__key {
  color: var(--fa-ink-500);
  font-weight: 600;
  word-break: break-word;
}

.json-tree__key::after {
  content: '：';
  color: var(--fa-ink-400);
  font-weight: 400;
}

.json-tree__meta {
  color: var(--fa-ink-400);
  font-size: 12px;
}

.json-tree__children {
  list-style: none;
  margin: 2px 0 2px 6px;
  padding: 0 0 0 12px;
  border-left: 1px solid var(--fa-border);
}

.json-tree__item {
  min-width: 0;
  padding: 1px 0;
}

.json-tree__leaf {
  display: flex;
  flex-wrap: wrap;
  align-items: baseline;
  gap: 0 4px;
  min-width: 0;
}

.json-tree__value {
  color: var(--fa-ink-900);
  word-break: break-all;
  overflow-wrap: anywhere;
}

.json-tree__value.is-null {
  color: var(--fa-ink-400);
}
</style>
