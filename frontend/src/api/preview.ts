import { apiProbe } from './client'

export const PREVIEW_STREAM_PATH = '/api/preview/stream'
export const PREVIEW_FRAME_PATH = '/api/preview/frame'

/**
 * MJPEG 流地址。`_ts` 仅用于强制重建连接（切换标注 / 重连时避免复用旧连接）。
 * <img> 同源加载自动携带会话 Cookie。
 */
export function previewStreamUrl(annotated: boolean, cacheBust: number): string {
  const params = new URLSearchParams({
    annotated: annotated ? '1' : '0',
    _ts: String(cacheBust),
  })
  return `${PREVIEW_STREAM_PATH}?${params.toString()}`
}

/** 单帧探测：流断开时用 `/api/preview/frame` 获取真实错误码（503/401 等）。 */
export async function probePreviewFrame(annotated: boolean, signal?: AbortSignal): Promise<void> {
  await apiProbe(PREVIEW_FRAME_PATH, {
    query: { annotated: annotated ? '1' : '0', _ts: Date.now() },
    signal,
  })
}
