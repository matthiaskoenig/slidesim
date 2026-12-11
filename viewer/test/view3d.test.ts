// The view of a 3D result in the page's URL (src/ui/view3d.ts): what each parameter takes, the
// default for anything else and the note which says so; the scene a panel reports.
import { describe, expect, it } from 'vitest'
import {
  camNote,
  parseClip,
  parseMode,
  parseSide,
  parseView,
  scene3d,
  VOXEL_MODES,
} from '../src/ui/view3d'

describe('the 3D view in the URL', () => {
  it('takes the values it knows, silently', () => {
    expect(parseView('3d')).toEqual({ value: '3d', note: '' })
    expect(parseView('2d')).toEqual({ value: '2d', note: '' })
    expect(parseMode('cutaway')).toEqual({ value: 'cutaway', note: '' })
    expect(parseMode('iso')).toEqual({ value: 'iso', note: '' })
    expect(parseMode('volume')).toEqual({ value: 'volume', note: '' })
    expect(parseClip('on')).toEqual({ value: true, note: '' })
    expect(parseClip('off')).toEqual({ value: false, note: '' })
    expect(parseSide('below')).toEqual({ value: 'below', note: '' })
    expect(parseSide('above')).toEqual({ value: 'above', note: '' })
  })

  it('none is the default, silently', () => {
    for (const none of [undefined, '']) {
      expect(parseView(none)).toEqual({ value: '2d', note: '' })
      expect(parseMode(none)).toEqual({ value: 'cutaway', note: '' })
      expect(parseClip(none)).toEqual({ value: true, note: '' })
      expect(parseSide(none)).toEqual({ value: 'below', note: '' })
    }
  })

  it('a_mode_a_voxel_store_does_not_offer_shows_its_volume_said', () => {
    expect(parseMode('volume', VOXEL_MODES)).toEqual({ value: 'volume', note: '' })
    expect(parseMode(undefined, VOXEL_MODES)).toEqual({ value: 'volume', note: '' })
    expect(parseMode('cutaway', VOXEL_MODES)).toEqual({
      value: 'volume',
      note: 'The cutaway is not offered for a voxel store yet: the volume is shown.',
    })
    expect(parseMode('cloud', VOXEL_MODES)).toEqual({
      value: 'volume',
      note: 'The 3D mode cloud is not known: the volume is shown.',
    })
  })

  it('another value is the default, said', () => {
    expect(parseView('3D')).toEqual({
      value: '2d',
      note: 'The view 3D is not known: the 2D slice is shown.',
    })
    expect(parseMode('cloud')).toEqual({
      value: 'cutaway',
      note: 'The 3D mode cloud is not known: the cutaway is shown.',
    })
    expect(parseClip('yes')).toEqual({
      value: true,
      note: 'The clip yes is neither on nor off: the clip is on.',
    })
    expect(parseSide('left')).toEqual({
      value: 'below',
      note: 'The side left is neither below nor above: the side below is kept.',
    })
    expect(camNote('1,2')).toBe('The camera 1,2 is not one: the default view is shown.')
  })

  it('the scene of a panel', () => {
    expect(scene3d({ axis: 2, position: 150 }, true, 'below')).toBe('3d:z:150:below')
    expect(scene3d({ axis: 0, position: -16.44 }, true, 'above')).toBe('3d:x:-16.4:above')
    expect(scene3d({ axis: 1, position: 3 }, false, 'above')).toBe('3d:off')
  })
})
