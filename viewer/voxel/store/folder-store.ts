// A zarrita store over a local folder (File System Access API: `showDirectoryPicker`), so that a
// store of many gigabytes opens without a server. A key is a path below the folder; a range is
// read with `File.slice`, so a chunk of a sharded store costs its bytes, not its shard's.
import type { AbsolutePath, AsyncReadable, RangeQuery } from '@zarrita/storage'

export class FolderStore implements AsyncReadable {
  readonly #root: FileSystemDirectoryHandle
  /** The directories already walked to, by their path. */
  readonly #dirs = new Map<string, Promise<FileSystemDirectoryHandle | undefined>>()

  constructor(root: FileSystemDirectoryHandle) {
    this.#root = root
  }

  get name(): string {
    return this.#root.name
  }

  async get(key: AbsolutePath): Promise<Uint8Array | undefined> {
    const file = await this.#file(key)
    return file ? new Uint8Array(await file.arrayBuffer()) : undefined
  }

  async getRange(key: AbsolutePath, range: RangeQuery): Promise<Uint8Array | undefined> {
    const file = await this.#file(key)
    if (!file) return undefined
    const blob =
      'suffixLength' in range
        ? file.slice(Math.max(0, file.size - range.suffixLength))
        : file.slice(range.offset, range.offset + range.length)
    return new Uint8Array(await blob.arrayBuffer())
  }

  /** The file at `key`, undefined where there is none (as a 404 over HTTP). */
  async #file(key: AbsolutePath): Promise<File | undefined> {
    const parts = key.split('/').filter((p) => p !== '')
    const name = parts.pop()
    if (name === undefined) return undefined
    const dir = await this.#dir(parts)
    if (!dir) return undefined
    try {
      return await (await dir.getFileHandle(name)).getFile()
    } catch (error) {
      if (missing(error)) return undefined
      throw error
    }
  }

  #dir(parts: string[]): Promise<FileSystemDirectoryHandle | undefined> {
    const path = parts.join('/')
    let found = this.#dirs.get(path)
    if (!found) {
      found = (async () => {
        if (parts.length === 0) return this.#root
        const parent = await this.#dir(parts.slice(0, -1))
        if (!parent) return undefined
        try {
          return await parent.getDirectoryHandle(parts[parts.length - 1] ?? '')
        } catch (error) {
          if (missing(error)) return undefined
          throw error
        }
      })()
      this.#dirs.set(path, found)
    }
    return found
  }
}

function missing(error: unknown): boolean {
  return (
    error instanceof Error && (error.name === 'NotFoundError' || error.name === 'TypeMismatchError')
  )
}
