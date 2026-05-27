# ledger/

One file per identity. `L-YYYY-MM-DD-NNN-<slug>.md`. Curator's surface.

Each file is a single `## L-YYYY-MM-DD-NNN: <title>` block followed by
the canonical four sections: **Observed**, **Context**, **Why it might
matter**, **Status**, **Linked attempts**.

**Atomic ownership.** A new identity is a new file. Status changes
(`unexploited → partial → exploited`) edit the file in place. The
filename never changes — IDs are append-only.

**Listing.** `ls ledger/` returns the corpus. The curator discovers
existing entries by filename; the ideator and skeptic read this
directory to cite by ID.

**What belongs here.** A statement about the *problem*, not a tweak.
"The BAE loss is permutation-symmetric in the dictionary index" is a
ledger entry. "lr=3e-3 worked better than 1e-3" is an experiment
result; it goes in the per-round experiment log under
`artifacts/experiments/optimizer/`, not here.
