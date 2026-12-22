import { fileURLToPath, URL } from 'node:url'

import vue from '@vitejs/plugin-vue'
import AutoImport from 'unplugin-auto-import/vite'
import Components from 'unplugin-vue-components/vite'
import { ElementPlusResolver } from 'unplugin-vue-components/resolvers'
import { defineConfig } from 'vitest/config'

// 开发代理目标：默认本机后端；可用 VITE_API_PROXY_TARGET 覆盖。
const proxyTarget = process.env.VITE_API_PROXY_TARGET ?? 'http://127.0.0.1:8000'

export default defineConfig({
  plugins: [
    vue(),
    // Element Plus 按需引入：模板中的 <el-*> 组件与 v-loading 指令由 Components 自动注册，
    // ElMessage / ElMessageBox 等函数式 API 由 AutoImport 自动导入；两者均通过
    // ElementPlusResolver 同步引入对应样式（importStyle: 'css'），不再全量加载 index.css。
    AutoImport({
      resolvers: [ElementPlusResolver()],
      dts: 'src/auto-imports.d.ts',
    }),
    Components({
      // 仅自动解析 Element Plus 组件；项目自有组件仍保持显式 import。
      dirs: [],
      resolvers: [ElementPlusResolver()],
      dts: 'src/components.d.ts',
    }),
  ],
  resolve: {
    alias: {
      '@': fileURLToPath(new URL('./src', import.meta.url)),
    },
  },
  server: {
    port: 5173,
    proxy: {
      // 注意：changeOrigin 必须为 false。后端同源校验比较 Origin/Referer 与 Host，
      // 若改写 Host 为 127.0.0.1:8000，浏览器发来的 localhost:5173 会被判定跨站而 403。
      '/api': {
        target: proxyTarget,
        changeOrigin: false,
      },
    },
  },
  build: {
    outDir: 'dist',
    emptyOutDir: true,
    sourcemap: false,
    target: 'es2022',
    chunkSizeWarningLimit: 900,
    rollupOptions: {
      output: {
        manualChunks(id: string) {
          if (!id.includes('node_modules')) return undefined
          // Element Plus 交给 Rollup 按路由自动拆包：首屏只加载当前页面用到的组件，
          // 避免把所有按需组件重新合并回一个首屏必载的大 chunk。
          if (id.includes('element-plus')) return undefined
          if (id.includes('/vue/') || id.includes('vue-router') || id.includes('@vue/')) {
            return 'vendor-vue'
          }
          return 'vendor'
        },
      },
    },
  },
  test: {
    environment: 'happy-dom',
    include: ['src/**/*.spec.ts'],
    restoreMocks: true,
    server: {
      deps: {
        // 组件测试需挂载按需引入的 Element Plus 组件（其样式模块会 import .css），
        // 内联后交给 Vite 处理，避免 Node 直接加载 .css 报 Unknown file extension。
        inline: ['element-plus'],
      },
    },
  },
})
