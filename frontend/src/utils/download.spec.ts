import { describe, expect, it } from 'vitest'

import { filenameFromContentDisposition } from './download'

describe('filenameFromContentDisposition', () => {
  it('优先解析 RFC 5987 filename*', () => {
    expect(
      filenameFromContentDisposition(
        `attachment; filename="events.csv"; filename*=UTF-8''%E9%80%9A%E8%A1%8C%E8%AE%B0%E5%BD%95.csv`,
      ),
    ).toBe('通行记录.csv')
    expect(
      filenameFromContentDisposition(`attachment; filename*=UTF-8'zh-CN'%E6%8A%A5%E8%A1%A8.csv`),
    ).toBe('报表.csv')
  })

  it('回退到带引号 / 不带引号的 filename', () => {
    expect(filenameFromContentDisposition('attachment; filename="events-2025.csv"')).toBe(
      'events-2025.csv',
    )
    expect(filenameFromContentDisposition('attachment; filename=export.csv')).toBe('export.csv')
    expect(filenameFromContentDisposition('attachment; filename="report.csv"; size=12')).toBe(
      'report.csv',
    )
  })

  it('缺少或无法解析 header 时使用 fallback', () => {
    expect(filenameFromContentDisposition(null)).toBe('events.csv')
    expect(filenameFromContentDisposition('')).toBe('events.csv')
    expect(filenameFromContentDisposition('attachment', 'custom.csv')).toBe('custom.csv')
    expect(filenameFromContentDisposition('attachment; filename=""', 'fb.csv')).toBe('fb.csv')
  })

  it('清理路径分隔符与控制字符，防止目录穿越', () => {
    expect(filenameFromContentDisposition('attachment; filename="../../evil.csv"')).toBe(
      '.._.._evil.csv',
    )
    expect(filenameFromContentDisposition('attachment; filename="a\\b.csv"')).toBe('a_b.csv')
    expect(filenameFromContentDisposition('attachment; filename="a\u0000b\u001fc.csv"')).toBe(
      'abc.csv',
    )
  })

  it('filename* 编码非法时保留原始值而非抛错', () => {
    expect(filenameFromContentDisposition(`attachment; filename*=UTF-8''%E9%80`)).toBe('%E9%80')
  })
})
