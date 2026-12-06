"use client";

import { useState } from "react";
import { handleSignedOut } from "@/lib/session";
import { readError } from "@/lib/workspace";

// Mirrors resumematch.api.app.tailor_to_json.
export type Bullets = {
  kind: "bullets"; message: string | null;
  shown: { original: string; text: string; requirement: string }[];
  rejected: { original: string; text: string; issue: string }[];
};
// Built from the resume and the posting by code (tailor.letter_header), never by the model.
export type LetterHeader = { name: string | null; contact: string | null; date_text: string; company: string | null; role: string };
export type Letter = {
  kind: "letter"; message: string | null; left_out: number;
  paragraphs: { text: string; resume_quote: string | null; requirement: string | null }[][];
  rejected: { text: string; issue: string }[];
  header: LetterHeader | null;
};

// The greeting and sign-off are added here and in frontend/letter_pdf.py (body_blocks).
// A greeting the model wrote is kept; a sign-off it wrote at the end of the letter
// ("Sincerely, Daniela Marquez.") is dropped, so the letter is signed once, with the
// name taken from the resume.
const HAS_GREETING = /^\s*(dear|to whom|hello)\b/i;
const MODEL_SIGN_OFF = /^\s*(sincerely|best regards|kind regards|warm regards|regards|respectfully|yours truly|best)\s*,/i;
type Sentence = Letter["paragraphs"][number][number];
export function withoutSignOff(paragraphs: Sentence[][]): Sentence[][] {
  const out = paragraphs.map((p) => [...p]);
  const last = out[out.length - 1];
  while (last?.length && MODEL_SIGN_OFF.test(last[last.length - 1].text)) last.pop();
  return out.filter((p) => p.length);
}
export function greeting(body: string[]): string | null {
  return body.length && !HAS_GREETING.test(body[0]) ? "Dear Hiring Manager," : null;
}
export function signOff(body: string[], h: LetterHeader | null): string[] {
  return body.length ? ["Sincerely,", ...(h?.name ? [h.name] : [])] : [];
}

/** The header as blocks of lines: sender, date, recipient. Empty fields are left out. */
export function headerBlocks(h: LetterHeader | null): string[][] {
  if (!h) return [];
  const blocks = [[h.name, h.contact], [h.date_text], [h.company, `Re: ${h.role}`]];
  return blocks.map((b) => b.filter((line): line is string => !!line)).filter((b) => b.length);
}

type PrepItem = { requirement: string; status: string; question: string; hint: string; generated: boolean; issue: string | null };
export type Interview = { kind: "interview"; message: string | null; items: PrepItem[]; general: PrepItem[]; templates: number };

const GROUPS: { title: string; statuses: string[] }[] = [
  { title: "Questions about gaps, to rehearse first", statuses: ["not_found", "partly"] },
  { title: "Questions about what your resume shows", statuses: ["shown"] },
  { title: "General strengths", statuses: ["soft"] },
];

export function InterviewView({ data }: { data: Interview }) {
  if (data.message) return <p className="small muted">{data.message}</p>;
  const failed = data.items.filter((i) => !i.generated && i.issue);
  const groups = GROUPS.map((g) => ({ ...g, items: data.items.filter((i) => g.statuses.includes(i.status)) }));
  if (data.general.length) groups.push({ title: "About the role", statuses: ["general"], items: data.general });
  return (
    <div className="tailor-out">
      {groups.filter((g) => g.items.length).map((g) => (
        <div key={g.title} className="prep-group">
          <p className="label">{g.title}</p>
          {g.items.map((i, n) => (
            <div className="rewrite" key={n}>
              <p className="question">{i.question}</p>
              {i.status !== "general" && <p className="small muted">For: {i.requirement}</p>}
              <p className="small">{i.hint}</p>
            </div>
          ))}
        </div>
      ))}
      <p className="small muted">
        Questions are what an interviewer is likely to ask; what to draw on comes from your resume and the checks above,
        not from the model.
        {data.templates > 0 && ` ${data.templates} ${data.templates === 1 ? "question is a plain template" : "questions are plain templates"} because the model's question failed a check or was missing.`}
      </p>
      {failed.length > 0 && (
        <details className="how">
          <summary>Why some model questions weren&apos;t used</summary>
          <ul>{failed.map((i, n) => <li key={n}>{i.requirement}: {i.issue}</li>)}</ul>
        </details>
      )}
    </div>
  );
}

function CopyButton({ text, label = "Copy" }: { text: string; label?: string }) {
  const [done, setDone] = useState(false);
  return (
    <button type="button" className="link-button" onClick={() => {
      navigator.clipboard?.writeText(text).then(() => { setDone(true); setTimeout(() => setDone(false), 1500); }).catch(() => {});
    }}>{done ? "Copied" : label}</button>
  );
}

/** Asks the API to typeset the letter shown on the page and saves the file it returns. */
function DownloadLetter({ header, paragraphs }: { header: LetterHeader | null; paragraphs: string[] }) {
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState<string | null>(null);
  async function download() {
    setBusy(true); setError(null);
    try {
      const res = await fetch("/api/letter-pdf", {
        method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify({ header, paragraphs }),
      });
      if (handleSignedOut(res)) return;
      if (!res.ok) { setError((await readError(res)).message); return; }
      const name = /filename="([^"]+)"/.exec(res.headers.get("Content-Disposition") || "")?.[1] || "cover-letter.pdf";
      const url = URL.createObjectURL(await res.blob());
      const a = document.createElement("a");
      a.href = url; a.download = name;
      document.body.appendChild(a); a.click(); a.remove();
      setTimeout(() => URL.revokeObjectURL(url), 1000);
    } catch {
      setError("Couldn't reach the API. Is it running on port 8000?");
    } finally {
      setBusy(false);
    }
  }
  return (
    <>
      <button type="button" className="link-button" onClick={download} disabled={busy}>
        {busy ? "Preparing the PDF" : "Download as PDF"}
      </button>
      {error && <span className="muted"> {error}</span>}
    </>
  );
}

export function BulletsView({ data }: { data: Bullets }) {
  if (data.message) return <p className="small muted">{data.message}</p>;
  return (
    <div className="tailor-out">
      {data.shown.length === 0 && <p className="small muted">Every suggestion added something your resume doesn&apos;t say, so none are shown. Try again for new suggestions.</p>}
      {data.shown.map((b, i) => (
        <div className="rewrite" key={i}>
          <p className="small muted">Your resume: {b.original}</p>
          <p>{b.text} <CopyButton text={b.text} /></p>
          {b.requirement && <p className="small muted">For: {b.requirement}</p>}
        </div>
      ))}
      {data.rejected.length > 0 && (
        <details className="how">
          <summary>{data.rejected.length} {data.rejected.length === 1 ? "suggestion was" : "suggestions were"} left out</summary>
          <ul>{data.rejected.map((r, i) => <li key={i}>{r.text} <span className="muted">({r.issue})</span></li>)}</ul>
        </details>
      )}
    </div>
  );
}

export function LetterView({ data }: { data: Letter }) {
  if (data.message) return <p className="small muted">{data.message}</p>;
  const head = headerBlocks(data.header);
  const paragraphs = withoutSignOff(data.paragraphs);
  const body = paragraphs.map((p) => p.map((s) => s.text).join(" "));
  const hello = greeting(body);
  const bye = signOff(body, data.header);
  const plain = [...head.map((b) => b.join("\n")), ...(hello ? [hello] : []), ...body, ...(bye.length ? [bye.join("\n")] : [])]
    .join("\n\n");
  return (
    <div className="tailor-out">
      <div className="letter">
        {head.length > 0 && (
          <div className={data.header?.name ? "letter-head named" : "letter-head"}>
            {head.map((b, i) => <p key={i}>{b.map((line, j) => <span key={j}>{line}<br /></span>)}</p>)}
          </div>
        )}
        {hello && <p>{hello}</p>}
        {paragraphs.map((p, i) => (
          <p key={i}>
            {p.map((s, j) => (
              <span key={j}>
                {s.resume_quote
                  ? <span className="cited" title={`From your resume: "${s.resume_quote}"`}>{s.text}</span>
                  : s.text}{" "}
              </span>
            ))}
          </p>
        ))}
        {bye.length > 0 && <p>{bye.map((line, i) => <span key={i}>{line}<br /></span>)}</p>}
      </div>
      <p className="small letter-actions">
        <CopyButton text={plain} label="Copy the letter" /> <DownloadLetter header={data.header} paragraphs={body} />
      </p>
      <p className="small muted">
        Underlined sentences come from your resume (hover to see the line). The name, contact line, company and
        role at the top, the greeting and the sign-off are filled in from your resume and the posting, not
        written by the model. This is a draft to
        edit: tools, names and numbers were checked against your resume, ordinary phrasing was not.
        {data.left_out > 0 && ` ${data.left_out} repeated or extra general ${data.left_out === 1 ? "sentence was" : "sentences were"} left out.`}
      </p>
      {data.rejected.length > 0 && (
        <details className="how">
          <summary>{data.rejected.length} {data.rejected.length === 1 ? "sentence failed" : "sentences failed"} a check</summary>
          <ul>{data.rejected.map((r, i) => <li key={i}>{r.text} <span className="muted">({r.issue})</span></li>)}</ul>
        </details>
      )}
    </div>
  );
}
