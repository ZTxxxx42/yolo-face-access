/** 文件下载辅助：解析 Content-Disposition 文件名并通过 blob URL 触发保存。 */

/** 从 `Content-Disposition` 解析文件名；优先 `filename*`（RFC 5987），回退 `filename`，否则默认名。 */
export function filenameFromContentDisposition(
  header: string | null | undefined,
  fallback = 'events.csv',
): string {
  if (!header) return fallback
  let name = ''
  const extended = /filename\*\s*=\s*([^']*)'[^']*'([^;]+)/i.exec(header)
  if (extended) {
    const rawValue = extended[2].trim().replace(/^"|"$/g, '')
    try {
      name = decodeURIComponent(rawValue)
    } catch {
      name = rawValue
    }
  }
  if (!name) {
    // 带引号形式允许空串（`filename=""` 应回退默认名），不带引号形式去掉可能残留的引号
    const quoted = /filename\s*=\s*"([^"]*)"/i.exec(header)
    if (quoted) {
      name = quoted[1].trim()
    } else {
      const plain = /filename\s*=\s*([^;]+)/i.exec(header)
      if (plain) name = plain[1].trim().replace(/^"|"$/g, '')
    }
  }
  // 去掉路径分隔符与控制字符，防止目录穿越
  name = name
    .replace(/[\\/]/g, '_')
    .replace(/[\u0000-\u001f\u007f]/g, '')
    .trim()
  return name || fallback
}

export function saveBlob(blob: Blob, filename: string): void {
  const url = URL.createObjectURL(blob)
  const link = document.createElement('a')
  link.href = url
  link.download = filename
  link.rel = 'noopener'
  link.style.display = 'none'
  document.body.appendChild(link)
  link.click()
  link.remove()
  window.setTimeout(() => URL.revokeObjectURL(url), 1000)
}
