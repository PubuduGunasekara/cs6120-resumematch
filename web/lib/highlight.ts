// Finds a quoted passage in a text the way resumematch.frontend.render
// highlight_spans does for the resume: the quote's words in order, with
// case, punctuation and whitespace between them ignored. Keep the two in step.

const WORD = /[A-Za-z0-9+#]+/g;
const GAP = "[^A-Za-z0-9+#]+";

function escapeRegExp(s: string): string {
  return s.replace(/[.*+?^${}()|[\]\\]/g, "\\$&");
}

export function quotePattern(quote: string): RegExp | null {
  const words = quote.match(WORD);
  return words ? new RegExp(words.map(escapeRegExp).join(GAP), "gi") : null;
}

/** [start, end) of every place the quote occurs in text, in order. */
export function findQuote(text: string, quote: string): [number, number][] {
  const pattern = quotePattern(quote);
  if (!pattern) return [];
  return [...text.matchAll(pattern)].map((m) => [m.index, m.index + m[0].length]);
}
