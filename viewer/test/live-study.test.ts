import { readFileSync } from 'node:fs'
import { describe, expect, test } from 'vitest'
import { SCENES, sceneOf, SLAB_PARAMS, SLAB_SCENE } from '../src/live/study'

const SLAB = new URL('../../testdata/studies/lobules3d/slab_h75.scene.json', import.meta.url)

describe('live study', () => {
  test('slab_is_the_scene_of_the_testdata', () => {
    // the page's slab is the scene the tests of the browser build run (wasm/host, wasm/js)
    expect(SLAB_SCENE).toEqual(JSON.parse(readFileSync(SLAB, 'utf8')))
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
    for (const text of [undefined, '', 'lobule2d', 'slab', 'SLAB3D']) {
      expect(sceneOf(text)).toBe('lobule2d')
    }
    expect(SCENES.map((s) => s.id)).toEqual(['lobule2d', 'slab3d'])
  })
})
