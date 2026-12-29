export type Photo = { id: number; name: string; width: number; height: number; good?: boolean };

async function call<T>(path: string, options?: RequestInit): Promise<T> {
  let response: Response;
  try {
    response = await fetch(`/api${path}`, options);
  } catch {
    throw Error("The server could not be reached. Check that it is running.");
  }
  if (response.status === 204) return undefined as T;
  const data = await response.json().catch(() => null);
  if (!response.ok || !data) {
    throw Error(typeof data?.detail === "string" ? data.detail : "Something went wrong. Please try again.");
  }
  return data as T;
}

type Found = { photos: Photo[] };
export type Info = { demo: boolean; credits: Record<string, { author: string; url: string }> };

export const getInfo = () => call<Info>("/info");

export const listPhotos = (before?: number) =>
  call<Found & { total: number }>(`/photos${before === undefined ? "" : `?before=${before}`}`);
export const addPhoto = (file: File) =>
  call<{ photo: Photo; new: boolean }>(`/photos?name=${encodeURIComponent(file.name.slice(-300))}`, { method: "POST", body: file });
export const deletePhoto = (id: number) => call<void>(`/photos/${id}`, { method: "DELETE" });
export const searchWords = (text: string) => call<Found>(`/search?q=${encodeURIComponent(text)}`);
export const searchPhoto = (file: File) => call<Found>("/search", { method: "POST", body: file });
export const similarTo = (id: number) => call<Found>(`/photos/${id}/similar`);
export const picture = (id: number, size: "thumb" | "full") => `/api/photos/${id}/${size}`;
