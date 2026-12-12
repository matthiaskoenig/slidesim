// The place in a log colour scale of a value at the linear place `t` of the colour range (0 at
// its low end lo, 1 at its high end hi), for the shaders which colour by the panel's range:
// ln(v / lo) / ln(hi / lo) of the value v = lo + t (hi - lo), with `ratio` hi / lo, a value at or
// below lo at 0 (range.ts `normaliser`). The linear place interpolated over a triangle and then
// placed here is exact P1: the colour of the value at the pixel. A ratio not above 1 is the
// linear scale: `t` as it is. range.ts `logRatio` gives 0 for a range within 1.001 of flat
// (`LOG_FLAT`, where log and linear differ by less than (ratio - 1) / 8 and an f32 so near 1 holds
// the log of no value); the same bound here only guards against a ratio rounded in f32.
fn log_place(t: f32, ratio: f32) -> f32 {
  if (ratio <= 1.001) {
    return t;
  }
  return log(max(1.0 + t * (ratio - 1.0), 1.0)) / log(ratio);
}
