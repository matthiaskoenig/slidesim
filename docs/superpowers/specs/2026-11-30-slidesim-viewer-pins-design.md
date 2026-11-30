# slidesim: several pinned points in the viewer

Status: design, 2026-11-30, from the user's feedback: "it should be possible to select multiple
points, to see the timecourses". A small change to the viewer (`viewer/`), after the viewer
feedback change (#14).

## Goals

1. A click on the mesh pins a point; further clicks pin further points (today a click moves the
   one pinned point). Each pinned point has a number and a colour of its own (a categorical palette
   that reads in light and dark), and a marker with its number in every panel.
2. The time course shows every pinned point: in each variable's lane one line per point, in the
   point's colour, with the numbers in a legend. Hovering a line or a legend entry highlights that
   point's marker.
3. A pinned point is removed by clicking its marker again or by its remove button in the legend;
   "Clear" removes all. At most 8 points (the palette's size); a 9th click says so instead of
   pinning.
4. The pinned points are in the URL (`?pins=x1,y1;x2,y2` in um, rounded to 0.1 um), so a view with
   its time courses can be linked; points off the mesh are dropped with the message the viewer
   gives today.
5. Live runs: the time courses of all pinned points grow as frames arrive.

## Non-goals

Points in 3D (part C), exporting the time courses (a later change), naming points.

## Anti-goals

A layout jump when points are added, lines that cannot be told apart in either theme, a time
course that blanks while one point's values load.

## Tests

Unit: the palette and the 8-point limit, the URL round trip. End to end: pin three points on the
remote example, three markers in every panel, three lines per lane with the probe values of the
store at those points (to 1e-6 relative), remove one by its marker and one by the legend, Clear,
the URL state, the 9th click refused, keyboard access to the legend's remove buttons, 390 px
without horizontal scroll. Pixel review at 1280 and 390 px, light and dark, with 1 and 2 variables.
