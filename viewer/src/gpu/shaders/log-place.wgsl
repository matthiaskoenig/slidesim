// The place in a log colour scale of a value at the linear place `t` of the colour range (0 at
// its low end lo, 1 at its high end hi), for the shaders which colour by the panel's range:
// ln(v / lo) / ln(hi / lo) of the value v = lo + t (hi - lo), with `ratio` hi / lo, a value at or
// below lo at 0 (range.ts `normaliser`). The linear place interpolated over a triangle and then
// placed here is exact P1: the colour of the value at the pixel. A ratio not above 1 is the
// linear scale: `t` as it is.
fn log_place(t: f32, ratio: f32) -> f32 {
  if (ratio <= 1.0) {
    return t;
  }
  return log(max(1.0 + t * (ratio - 1.0), 1.0)) / log(ratio);
}
