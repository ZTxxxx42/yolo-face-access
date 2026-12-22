<script setup lang="ts">
withDefaults(
  defineProps<{
    tone?: 'ok' | 'bad' | 'warn' | 'neutral' | 'info'
    dot?: boolean
    size?: 'sm' | 'md'
  }>(),
  { tone: 'neutral', dot: false, size: 'md' },
)
</script>

<template>
  <span class="pill" :class="[`pill--${tone}`, `pill--${size}`]">
    <span v-if="dot" class="pill__dot" aria-hidden="true" />
    <slot />
  </span>
</template>

<style scoped>
.pill {
  display: inline-flex;
  align-items: center;
  gap: 6px;
  height: 22px;
  padding: 0 9px;
  border-radius: 999px;
  border: 1px solid transparent;
  font-size: 12px;
  font-weight: 600;
  line-height: 1;
  letter-spacing: 0.02em;
  white-space: nowrap;
  vertical-align: middle;
}

.pill--sm {
  height: 20px;
  padding: 0 7px;
  font-size: 11px;
}

.pill__dot {
  width: 6px;
  height: 6px;
  border-radius: 50%;
  background: currentColor;
  flex: none;
}

.pill--ok {
  color: var(--fa-green-700);
  background: var(--fa-green-100);
  border-color: rgba(31, 122, 85, 0.22);
}

.pill--bad {
  color: var(--fa-red-700);
  background: var(--fa-red-100);
  border-color: rgba(184, 58, 51, 0.22);
}

.pill--warn {
  color: var(--fa-amber-700);
  background: var(--fa-amber-100);
  border-color: rgba(217, 142, 43, 0.3);
}

.pill--info {
  color: var(--fa-teal-700);
  background: var(--fa-teal-050);
  border-color: rgba(31, 111, 120, 0.2);
}

.pill--neutral {
  color: var(--fa-ink-500);
  background: var(--fa-surface-sunken);
  border-color: var(--fa-border);
}
</style>
