"use client";

import { useParams, useSearchParams } from "next/navigation";
import { Fragment, Suspense, useEffect, useRef, useState } from "react";
import * as I from "@/components/Icons";
import { findQuote } from "@/lib/highlight";
import { handleSignedOut } from "@/lib/session";
import type { Posting } from "@/lib/types";

const SECTION_LABEL: Record<Posting["chunks"][number]["section"], string> = {
  description: "Description",
  skills_desc: "Skills",
};

/** One section of the posting, with every occurrence of the cited passage marked. */
function PostingText({ text, quote, activeIndex }: { text: string; quote: string; activeIndex: number | null }) {
  const spans = quote ? findQuote(text, quote) : [];
  const parts: React.ReactNode[] = [];
  let pos = 0;
  spans.forEach(([s, e], i) => {
    parts.push(<Fragment key={`t${i}`}>{text.slice(pos, s)}</Fragment>,
               <mark key={`m${i}`} className={i === activeIndex ? "active" : ""}>{text.slice(s, e)}</mark>);
    pos = e;
  });
  parts.push(<Fragment key="end">{text.slice(pos)}</Fragment>);
  return <div className="paper">{parts}</div>;
}

function PostingView() {
  const { jobId } = useParams<{ jobId: string }>();
  const quote = useSearchParams().get("q")?.trim() ?? "";
  const [posting, setPosting] = useState<Posting | null>(null);
  const [error, setError] = useState<string | null>(null);
  const ref = useRef<HTMLDivElement>(null);

  useEffect(() => {
    let cancelled = false;
    (async () => {
      try {
        const res = await fetch(`/api/posting/${encodeURIComponent(jobId)}`);
        if (handleSignedOut(res)) return;
        const body = await res.json().catch(() => null);
        if (cancelled) return;
        if (res.ok) setPosting(body as Posting);
        else setError(body?.detail?.message ?? "This posting couldn't be loaded.");
      } catch {
        if (!cancelled) setError("This posting couldn't be loaded. Check that the API is running.");
      }
    })();
    return () => { cancelled = true; };
  }, [jobId]);

  // The first match is the cited passage. Scroll the window only:
  // scrollIntoView also moved the sticky app shell (see app/resume/page.tsx).
  useEffect(() => {
    const mark = ref.current?.querySelector(".paper mark.active");
    if (!mark) return;
    const top = mark.getBoundingClientRect().top + window.scrollY - window.innerHeight / 3;
    window.scrollTo({ top: Math.max(0, top), behavior: "smooth" });
  }, [posting, quote]);

  if (error) return <div className="error-box narrow" role="alert"><p className="error">{error}</p></div>;
  if (!posting) return <p className="small muted">Loading</p>;

  const firstSection = quote ? posting.chunks.findIndex((c) => findQuote(c.text, quote).length > 0) : -1;

  return (
    <article className="narrow posting-page" ref={ref}>
      <p className="eyebrow">Job posting</p>
      <h1 className="detail-title">{posting.title}</h1>
      {posting.company && <p className="muted">{posting.company}</p>}
      {posting.url && (
        <a className="posting-link" href={posting.url} target="_blank" rel="noopener noreferrer">
          Original posting on LinkedIn <I.External size={13} /> <span className="muted">(may have closed)</span>
        </a>
      )}
      {quote && (
        firstSection >= 0
          ? <p className="cite-note"><mark className="active">Highlighted</mark> the passage your report cites.</p>
          : <p className="cite-note">The cited passage wasn&apos;t found in this posting&apos;s text: &ldquo;{quote}&rdquo;</p>
      )}
      {posting.chunks.map((c, i) => (
        <section key={c.section} aria-label={SECTION_LABEL[c.section]}>
          <h2 className="section-title">{SECTION_LABEL[c.section]}</h2>
          <PostingText text={c.text} quote={quote} activeIndex={i === firstSection ? 0 : null} />
        </section>
      ))}
    </article>
  );
}

export default function PostingPage() {
  return <Suspense><PostingView /></Suspense>;
}
