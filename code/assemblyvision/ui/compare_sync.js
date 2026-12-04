// Comparison mode time rule (inlined into app.js by app.py; tested with node).
// lead: raw footage time, follow: overlay time, offset: raw time of the overlay's
// first frame. Returns the time to seek the overlay to, or null when it is
// already within tol seconds of the raw footage.
function avSyncTime(lead, follow, offset, tol) {
  const target = Math.max(0, lead - (offset || 0));
  return Math.abs(follow - target) > (tol === undefined ? 0.1 : tol) ? target : null;
}
function avClock(s) {
  s = Math.max(0, Math.floor(s || 0));
  return Math.floor(s / 60) + ":" + String(s % 60).padStart(2, "0");
}
// The sync step of the comparison mode (2026-12-04): while playing, a drift up to seekOver seconds is closed by the
// follow video's playbackRate (within 1 +- maxRate), so it never seeks for a small drift; a larger drift seeks, at most
// once per minGapMs. Paused, the follow video is put on the exact time. Returns {seek: time or null, rate}.
function avSyncAction(lead, follow, offset, playing, msSinceSeek, opts) {
  const o = Object.assign({seekOver: 1.0, minGapMs: 300, dead: 0.04, gain: 0.5, maxRate: 0.25, pausedTol: 0.05}, opts || {});
  const target = Math.max(0, lead - (offset || 0));
  const drift = follow - target;                       // > 0: the follow video is ahead
  if (!playing) return {seek: Math.abs(drift) > o.pausedTol ? target : null, rate: 1};
  if (Math.abs(drift) > o.seekOver) return {seek: msSinceSeek >= o.minGapMs ? target : null, rate: 1};
  if (Math.abs(drift) <= o.dead) return {seek: null, rate: 1};
  return {seek: null, rate: Math.min(1 + o.maxRate, Math.max(1 - o.maxRate, 1 - o.gain * drift))};
}
