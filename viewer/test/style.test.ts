// The outline colours of the tags (src/gpu/style.ts): fixed for the tags of slidesim's scenes,
// those of the vessel trees among them, and for any other tag a colour of its own within a mesh.
import { describe, expect, it } from 'vitest'
import { TAG_COLOURS, tagColour, tagNamesOf } from '../src/gpu/style'

type Rgb = readonly [number, number, number]
/** The distance of two colours, sRGB bytes. */
const distance = (a: Rgb, b: Rgb) => Math.hypot(a[0] - b[0], a[1] - b[1], a[2] - b[2])
/** Colours this far apart or more read as different ones beside each other. */
const APART = 50

describe('tagColour', () => {
  it('keeps the colours of the lobule tags', () => {
    // whatever the other tags of the mesh
    for (const names of [[], ['tissue', 'wall'], Object.keys(TAG_COLOURS)]) {
      expect(tagColour('portal_wall', names)).toEqual([255, 110, 110])
      expect(tagColour('central_wall', names)).toEqual([110, 198, 255])
      expect(tagColour('vessel_wall', names)).toEqual([255, 209, 102])
      expect(tagColour('section_edge', names)).toEqual([255, 255, 255])
      expect(tagColour('field_cut', names)).toEqual([199, 146, 234])
    }
  })

  it('gives the walls of the vessel trees colours of their own', () => {
    const vessels = ['A_terminal', 'P_terminal', 'V_terminal', 'block']
    const colours = vessels.map((name) => tagColour(name, vessels))
    // arterial red, venous blue
    const [a, , v] = colours as [Rgb, Rgb, Rgb, Rgb]
    expect(a[0]).toBeGreaterThan(a[1] + 100)
    expect(v[2]).toBeGreaterThan(v[0] + 100)
    const known = Object.entries(TAG_COLOURS)
    for (const [k, c] of colours.entries()) {
      // fixed: the same in any mesh
      expect(tagColour(vessels[k] ?? '', [])).toEqual(c)
      for (const d of colours.slice(k + 1)) expect(distance(c, d)).toBeGreaterThanOrEqual(APART)
      for (const [name, d] of known) {
        if (name !== vessels[k]) expect(distance(c, d)).toBeGreaterThanOrEqual(APART)
      }
    }
  })

  it('gives every other tag of a mesh a colour no other tag of it has', () => {
    const names = [
      'portal_wall',
      'central_wall',
      'tissue',
      'wall',
      'necrotic',
      'surviving',
      'necrosis_border',
      'inlet',
      'upper',
      'A_terminal',
    ]
    const colours = names.map((name) => tagColour(name, names))
    for (const [k, c] of colours.entries()) {
      for (const d of colours.slice(k + 1)) expect(distance(c, d)).toBeGreaterThanOrEqual(APART)
      // and none of a known tag, present or not
      if (!((names[k] ?? '') in TAG_COLOURS)) {
        for (const d of Object.values(TAG_COLOURS)) {
          expect(distance(c, d)).toBeGreaterThanOrEqual(APART)
        }
      }
    }
  })

  it('takes the other tags of a mesh in the order of their names', () => {
    // the same mesh, its tags in another order: the same colours
    const one = ['wall', 'tissue', 'portal_wall']
    const two = ['portal_wall', 'tissue', 'wall']
    for (const name of one) expect(tagColour(name, one)).toEqual(tagColour(name, two))
    // a tag alone takes the first colour, as the first of its mesh
    expect(tagColour('tissue', ['tissue'])).toEqual(tagColour('tissue', one))
    expect(tagColour('wall', one)).not.toEqual(tagColour('tissue', one))
  })
})

describe('tagNamesOf', () => {
  it('names the tags of the cells and of the facets of a mesh, each once', () => {
    const cells = new Uint32Array()
    expect(
      tagNamesOf({
        tags: [{ name: 'tissue', cells }],
        facets: [
          { name: 'block', vertices: cells },
          { name: 'A_terminal', vertices: cells },
        ],
      }),
    ).toEqual(['tissue', 'block', 'A_terminal'])
  })
})
