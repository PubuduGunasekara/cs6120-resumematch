// Mirrors resumematch.api.app.report_to_json. All wording shown to the
// user comes from the Python side so both front ends say the same thing.

export type Status = "shown" | "partly" | "not_found";

export interface Requirement {
  text: string;
  met: boolean;
  status: Status;
  importance: "required" | "preferred" | "unspecified";
  credential: boolean;
  soft: boolean;
  resume_quote: string | null;
  posting_sentence: string | null;
  partly: string[];
  spans: [number, number][];   // where resume_quote is in resume_text
}

export interface Job {
  rank: number;
  job_id: string;
  title: string;
  company: string | null;
  url: string | null;
  details: { location?: string | null; work_type?: string | null; level?: string | null; remote?: boolean; salary?: string | null };
  tier: "best" | "potential" | "no";
  reason: string;
  met: number;
  checked: number;
  partly: number;
  requirements: Requirement[];
  highlight: [number, number][];
}

export interface AppliedFilters { applied: string; caveats: string[]; postings: number | null }

export interface Report {
  filters: AppliedFilters | null;
  headline: string;
  summary: string;
  total_postings: number | null;
  best_job_id: string | null;
  jobs: Job[];
  learn_first: { text: string; jobs: number; credential: boolean }[];
  resume_text: string;
  how: {
    sections: string[];
    retrieved: { title: string; company: string | null; matched_sections: string[] }[];
    corrections: { original: string; corrected: string }[];
    rejected: RemovedClaim[];
    attempts: number;
  };
}

/** A claim the model proposed that a check removed (report.how.rejected). */
export interface RemovedClaim {
  requirement: string;
  claimed_as: "matched" | "missing" | string;
  issue: string;
  job_id: string;
  title: string | null;
}

// Mirrors resumematch.api.app.role_report_to_json.
export interface RoleTerm {
  term: string;
  postings: number;
  share: number;
  lift: number;
  shown: boolean | null;
  examples: { job_id: string; title: string; company: string | null; url: string | null }[];
}

export interface RoleReport {
  filters: AppliedFilters | null;
  role: string;
  headline: string;
  summary: string;
  matched: number;
  analyzed: number;
  with_resume: boolean;
  terms: RoleTerm[];
  facts: {
    remote_share?: number;
    salary_listed_share?: number;
    top_locations?: { name: string; postings: number }[];
    work_types?: { name: string; postings: number }[];
  };
}

// Mirrors resumematch.api.app.posting (GET /api/posting/{job_id}).
export interface Posting {
  job_id: string;
  title: string;
  company: string | null;
  url: string | null;
  chunks: { section: "description" | "skills_desc"; text: string }[];
}
