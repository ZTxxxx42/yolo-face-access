<script setup lang="ts">
import zhCn from 'element-plus/es/locale/lang/zh-cn'
import { RouterView } from 'vue-router'
</script>

<template>
  <!-- 全局中文 locale：按需引入后不再 app.use(ElementPlus)，用 ConfigProvider 提供组件文案 -->
  <el-config-provider :locale="zhCn">
    <RouterView />
  </el-config-provider>
</template>
