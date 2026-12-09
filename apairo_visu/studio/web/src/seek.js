// Pure helpers behind a data panel's frame field and header: no DOM, so Node
// can test them as shipped.

// Sequence id holding global frame `index`, from detail.sequences runs
// [{id, start, stop}]; null when the dataset has no sequence structure.
export function sequenceOf(sequences, index) {
  const run = (sequences || []).find((s) => index >= s.start && index < s.stop);
  return run ? run.id : null;
}

// Position in track {indices, stems} of what the user typed: a file stem
// (000850, or 850 without the padding nobody types) and, failing that, a
// plain channel row. A stem shared by several sequences (each restarting at
// 000000) resolves in the sequence of frame `near` first -- the one on
// screen -- and only then anywhere; -1 when nothing matches.
export function seekTrack(t, text, sequences = null, near = null) {
  const numeric = /^\d+$/.test(text);
  if (t.stems) {
    const same = (s) => s === text ||
      (numeric && /^\d+$/.test(s) && Number(s) === Number(text));
    const want = near == null ? null : sequenceOf(sequences, near);
    if (want != null) {
      const k = t.stems.findIndex(
        (s, i) => same(s) && sequenceOf(sequences, t.indices[i]) === want);
      if (k >= 0) return k;
    }
    const k = t.stems.findIndex(same);
    if (k >= 0) return k;
  }
  if (numeric && Number(text) < t.indices.length) return Number(text);
  return -1;
}

// Sequence to name in a panel header: the held frame's own when the panel
// shows a held scan (its file belongs to that sequence), the current
// frame's otherwise.
export function shownSequence(sample, held) {
  return (held ? held.frame : sample.frame)?.sequence ?? null;
}
