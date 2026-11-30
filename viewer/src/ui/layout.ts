// The layout of the view panels, one per selected variable: one fills the view; two sit side by
// side, stacked where the panels' room is narrower than `NARROW_PANELS`; three and four form a
// 2 x 2 grid; more a grid of ceil(sqrt(n)) columns, filled row by row.

/** The width of the panels' room, CSS px, below which two panels are stacked. */
export const NARROW_PANELS = 700

export interface PanelGrid {
  cols: number
  rows: number
}

/** The grid of `n` panels in a room `width` CSS px wide. */
export function panelGrid(n: number, width: number): PanelGrid {
  if (n <= 1) return { cols: 1, rows: 1 }
  if (n === 2) return width < NARROW_PANELS ? { cols: 1, rows: 2 } : { cols: 2, rows: 1 }
  const cols = Math.ceil(Math.sqrt(n))
  return { cols, rows: Math.ceil(n / cols) }
}
