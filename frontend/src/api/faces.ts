import type { FaceRegistrationResult, FaceTemplate } from '@/types/api'

import { apiRequest, apiRequestWithMeta } from './client'

function facesPath(personId: string): string {
  return `/api/persons/${encodeURIComponent(personId)}/faces`
}

export async function listFaces(personId: string, signal?: AbortSignal): Promise<FaceTemplate[]> {
  const data = await apiRequest<{ items?: FaceTemplate[] }>(facesPath(personId), { signal })
  return Array.isArray(data?.items) ? data.items : []
}

/** 上传图片注册（multipart/form-data，字段名 file，JPEG/PNG/WebP）。 */
export function uploadFace(
  personId: string,
  file: File,
  signal?: AbortSignal,
): Promise<FaceRegistrationResult> {
  const form = new FormData()
  form.append('file', file, file.name)
  return apiRequest<FaceRegistrationResult>(facesPath(personId), {
    method: 'POST',
    body: form,
    signal,
  })
}

/** 摄像头抓拍注册（无请求体）。 */
export function captureFace(
  personId: string,
  signal?: AbortSignal,
): Promise<FaceRegistrationResult> {
  return apiRequest<FaceRegistrationResult>(`${facesPath(personId)}/capture`, {
    method: 'POST',
    signal,
  })
}

export interface DeleteFaceResult {
  /** 后端 X-Gallery-Reloaded 响应头；缺失时为 null */
  galleryReloaded: boolean | null
}

export async function deleteFace(personId: string, faceId: string): Promise<DeleteFaceResult> {
  const { response } = await apiRequestWithMeta<void>(
    `${facesPath(personId)}/${encodeURIComponent(faceId)}`,
    { method: 'DELETE' },
  )
  const raw = response.headers.get('X-Gallery-Reloaded')
  const galleryReloaded = raw === null ? null : raw.trim().toLowerCase() === 'true'
  return { galleryReloaded }
}

/** 人脸缩略图地址（带 Cookie 的同源 img 请求）。 */
export function faceImageUrl(face: Pick<FaceTemplate, 'image_url'>): string {
  return face.image_url
}
