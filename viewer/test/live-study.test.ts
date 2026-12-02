import { readFileSync } from 'node:fs'
import { describe, expect, test } from 'vitest'
import { isSlab, SCENES, sceneOf, SLAB_PARAMS, SLABS } from '../src/live/study'

/** A scene of the 3D lobules of the testdata. */
function testdata(name: string): unknown {
  const url = new URL(`../../testdata/studies/lobules3d/${name}`, import.meta.url)
  return JSON.parse(readFileSync(url, 'utf8'))
}

describe('live study', () => {
  test('slabs_are_the_scenes_of_the_testdata', () => {
    // the page's slabs are the scenes the tests of the browser build run (wasm/host, wasm/js)
    expect(SLABS.slab3d.scene).toEqual(testdata('slab_h75.scene.json'))
    expect(SLABS.slab3d150.scene).toEqual(testdata('slab.scene.json'))
    expect(SLAB_PARAMS).toEqual({
      lobuleRadiusUm: 300,
      rings: 0,
      jitter: 0.1,
      seed: 0,
      centreRadiusUm: 30,
      cornerRadiusUm: 25,
      wallSizeUm: 20,
      interiorSizeUm: 50,
    })
  })

  test('scene_of_the_url', () => {
    expect(sceneOf('slab3d')).toBe('slab3d')
    expect(sceneOf('slab3d150')).toBe('slab3d150')
    for (const text of [undefined, '', 'lobule2d', 'slab', 'SLAB3D', 'slab3d75']) {
      expect(sceneOf(text)).toBe('lobule2d')
    }
    expect(SCENES.map((s) => s.id)).toEqual(['lobule2d', 'slab3d', 'slab3d150'])
    expect(SCENES.map((s) => isSlab(s.id))).toEqual([false, true, true])
  })
})
