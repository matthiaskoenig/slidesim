// A File System Access directory handle over a directory of node:fs, as the viewer's folder store
// (voxel/store/folder-store.ts) reads a local folder: for the tests of the sources that open one.
import { existsSync } from 'node:fs'
import { readFile, readdir, stat } from 'node:fs/promises'
import { join } from 'node:path'

/**
 * A File System Access directory handle over a directory of node:fs: the methods the viewer's
 * folder store calls (`getDirectoryHandle`, `getFileHandle`, `getFile`), a missing entry a
 * `NotFoundError` as in the browser.
 */
export function fakeDirectory(path: string): FileSystemDirectoryHandle {
  const notFound = (name: string): Error => {
    const error = new Error(`${name} not found`)
    error.name = 'NotFoundError'
    return error
  }
  const handle = {
    kind: 'directory',
    name: path.split('/').pop() ?? '',
    async getDirectoryHandle(name: string) {
      const child = join(path, name)
      if (!existsSync(child) || !(await stat(child)).isDirectory()) throw notFound(name)
      return fakeDirectory(child)
    },
    async getFileHandle(name: string) {
      const child = join(path, name)
      if (!existsSync(child) || !(await stat(child)).isFile()) throw notFound(name)
      return {
        kind: 'file',
        name,
        getFile: async () => new File([await readFile(child)], name),
      }
    },
    async *entries() {
      for (const name of await readdir(path)) yield [name, null]
    },
  }
  return handle as unknown as FileSystemDirectoryHandle
}
