<script setup lang="ts">
/** 登录/改密分屏外壳：左侧品牌实景面板（取景框 reticule 签名元素），右侧表单区。 */
</script>

<template>
  <div class="auth-shell">
    <section class="auth-brand">
      <div class="auth-brand__grid" aria-hidden="true" />
      <div class="auth-brand__top">
        <span class="brand-mark" aria-hidden="true">
          <svg viewBox="0 0 40 40" width="34" height="34">
            <rect width="40" height="40" rx="9" fill="#123A42" />
            <g fill="none" stroke="#7CC4C8" stroke-width="2.2" stroke-linecap="round">
              <path d="M10 15v-3.5A1.5 1.5 0 0 1 11.5 10H15" />
              <path d="M25 10h3.5a1.5 1.5 0 0 1 1.5 1.5V15" />
              <path d="M30 25v3.5a1.5 1.5 0 0 1-1.5 1.5H25" />
              <path d="M15 30h-3.5A1.5 1.5 0 0 1 10 28.5V25" />
            </g>
            <circle cx="20" cy="18" r="4.2" fill="#D98E2B" />
            <path
              d="M13.2 29c1-3.8 3.6-5.7 6.8-5.7s5.8 1.9 6.8 5.7"
              fill="none"
              stroke="#D98E2B"
              stroke-width="2.6"
              stroke-linecap="round"
            />
          </svg>
        </span>
        <span class="brand-name">门禁值守台</span>
      </div>

      <div class="auth-brand__visual" aria-hidden="true">
        <svg viewBox="0 0 320 320" class="reticule">
          <circle cx="160" cy="160" r="130" fill="none" stroke="rgba(124,196,200,0.22)" stroke-width="1" />
          <circle
            cx="160"
            cy="160"
            r="98"
            fill="none"
            stroke="rgba(124,196,200,0.4)"
            stroke-width="1"
            stroke-dasharray="2 8"
          />
          <g stroke="rgba(124,196,200,0.28)" stroke-width="1">
            <line x1="160" y1="14" x2="160" y2="76" />
            <line x1="160" y1="244" x2="160" y2="306" />
            <line x1="14" y1="160" x2="76" y2="160" />
            <line x1="244" y1="160" x2="306" y2="160" />
          </g>
          <g fill="rgba(124,196,200,0.55)">
            <circle cx="160" cy="30" r="2" />
            <circle cx="160" cy="290" r="2" />
            <circle cx="30" cy="160" r="2" />
            <circle cx="290" cy="160" r="2" />
          </g>
          <!-- 取景角标 -->
          <g fill="none" stroke="#5FC2C7" stroke-width="2.6" stroke-linecap="round">
            <path d="M36 62V42a6 6 0 0 1 6-6h20" />
            <path d="M258 36h20a6 6 0 0 1 6 6v20" />
            <path d="M284 258v20a6 6 0 0 1-6 6h-20" />
            <path d="M62 284H42a6 6 0 0 1-6-6v-20" />
          </g>
          <!-- 人脸框 -->
          <rect
            x="112"
            y="96"
            width="96"
            height="118"
            rx="8"
            fill="rgba(217,142,43,0.07)"
            stroke="#D98E2B"
            stroke-width="2"
          />
          <g fill="none" stroke="#F0B25C" stroke-width="3.2" stroke-linecap="round">
            <path d="M112 118v-14a8 8 0 0 1 8-8h14" />
            <path d="M186 96h14a8 8 0 0 1 8 8v14" />
            <path d="M208 192v14a8 8 0 0 1-8 8h-14" />
            <path d="M134 214h-14a8 8 0 0 1-8-8v-14" />
          </g>
          <circle cx="160" cy="150" r="4" fill="#D98E2B" />
          <line x1="120" y1="112" x2="200" y2="112" class="reticule__scan" stroke="#F0B25C" stroke-width="1.4" stroke-opacity="0.7" />
        </svg>
      </div>

      <div class="auth-brand__copy">
        <p class="eyebrow">EDGE FACE ACCESS CONSOLE</p>
        <h1>边缘人脸识别<br />通行管理后台</h1>
        <p class="lede">实时预览 · 人员底库 · 通行审计 · 运行状态</p>
      </div>

      <p class="auth-brand__foot">
        <span class="auth-brand__dot" aria-hidden="true" />
        本机部署 · 数据不出内网
      </p>
    </section>

    <main class="auth-main">
      <div class="auth-main__inner">
        <slot />
      </div>
    </main>
  </div>
</template>

<style scoped>
.auth-shell {
  min-height: 100vh;
  display: grid;
  grid-template-columns: minmax(400px, 44%) 1fr;
  background: var(--fa-paper);
}

/* ---- 左侧品牌面板 ---- */
.auth-brand {
  position: relative;
  overflow: hidden;
  display: flex;
  flex-direction: column;
  justify-content: space-between;
  padding: 34px 44px 30px;
  color: var(--fa-sidebar-text);
  background:
    radial-gradient(circle at 72% 34%, rgba(42, 138, 148, 0.34), transparent 52%),
    linear-gradient(160deg, var(--fa-teal-900) 0%, var(--fa-teal-950) 100%);
}

.auth-brand__grid {
  position: absolute;
  inset: 0;
  background-image:
    linear-gradient(rgba(124, 196, 200, 0.06) 1px, transparent 1px),
    linear-gradient(90deg, rgba(124, 196, 200, 0.06) 1px, transparent 1px);
  background-size: 44px 44px;
  mask-image: radial-gradient(circle at 50% 42%, #000 0%, transparent 78%);
  pointer-events: none;
}

.auth-brand__top {
  position: relative;
  display: flex;
  align-items: center;
  gap: 10px;
  z-index: 1;
}

.brand-name {
  font-size: 17px;
  font-weight: 700;
  letter-spacing: 0.08em;
  color: #eaf5f4;
}

.auth-brand__visual {
  position: relative;
  display: flex;
  justify-content: center;
  align-items: center;
  flex: 1;
  min-height: 180px;
  padding: 12px 0;
  z-index: 1;
}

.reticule {
  width: min(100%, 330px);
  height: auto;
  max-height: 44vh;
  overflow: visible;
}

.reticule__scan {
  animation: reticule-scan 3.6s var(--fa-ease) infinite alternate;
}

@keyframes reticule-scan {
  from {
    transform: translateY(0);
  }
  to {
    transform: translateY(92px);
  }
}

.auth-brand__copy {
  position: relative;
  z-index: 1;
  margin-bottom: 26px;
}

.eyebrow {
  font-family: var(--fa-font-mono);
  font-size: 11px;
  letter-spacing: 0.22em;
  color: var(--fa-teal-300);
  margin-bottom: 10px;
}

.auth-brand__copy h1 {
  font-size: 28px;
  line-height: 1.3;
  font-weight: 700;
  letter-spacing: 0.02em;
  color: #f4fbfa;
}

.lede {
  margin-top: 10px;
  font-size: 13px;
  color: var(--fa-sidebar-text-dim);
  letter-spacing: 0.04em;
}

.auth-brand__foot {
  position: relative;
  z-index: 1;
  display: flex;
  align-items: center;
  gap: 8px;
  font-size: 12px;
  color: var(--fa-sidebar-text-dim);
  letter-spacing: 0.04em;
}

.auth-brand__dot {
  width: 7px;
  height: 7px;
  border-radius: 50%;
  background: var(--fa-amber-500);
  box-shadow: 0 0 0 3px rgba(217, 142, 43, 0.22);
}

/* ---- 右侧表单区 ---- */
.auth-main {
  display: flex;
  align-items: center;
  justify-content: center;
  padding: 36px 28px;
  background:
    radial-gradient(circle at 100% 0%, rgba(31, 111, 120, 0.09), transparent 42%),
    var(--fa-paper);
}

.auth-main__inner {
  width: 100%;
  max-width: 392px;
}

@media (max-width: 900px) {
  .auth-shell {
    grid-template-columns: 1fr;
  }

  .auth-brand {
    padding: 22px 24px;
    gap: 10px;
  }

  .auth-brand__visual {
    display: none;
  }

  .auth-brand__copy {
    margin-bottom: 0;
  }

  .auth-brand__copy h1 {
    font-size: 21px;
  }

  .auth-brand__copy h1 br {
    display: none;
  }

  .lede,
  .auth-brand__foot {
    display: none;
  }

  .auth-main {
    align-items: flex-start;
    padding: 24px 16px 40px;
  }
}
</style>
