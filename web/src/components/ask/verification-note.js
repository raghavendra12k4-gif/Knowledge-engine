// Build the verification notice shown under an answer.  The text reflects the
// action the backend actually applied: unsupported claims are removed under the
// "remove" policy, while the default "mark" policy keeps and flags them.
export function verificationNoteHTML(verification) {
  if (!verification) return "";
  const claims = Array.isArray(verification.claims) ? verification.claims : [];
  const counts = verification.counts || null;
  const policy = verification.policy || "mark";

  const removed = counts ? counts.removed || 0 : claims.filter((c) => c.action === "removed").length;
  const marked = counts ? counts.marked || 0 : claims.filter((c) => c.action === "marked").length;
  const flaggedKept = claims.filter(
    (c) =>
      c.action !== "removed" &&
      (c.status === "partially supported" ||
        c.status === "unverified" ||
        (policy === "mark" && c.status === "unsupported"))
  ).length;
  const keptUnverified = marked + flaggedKept;

  const parts = [];
  if (removed) {
    parts.push(`${removed} claim${removed === 1 ? "" : "s"} could not be verified and were removed.`);
  }
  if (keptUnverified) {
    parts.push(
      `${keptUnverified} claim${keptUnverified === 1 ? "" : "s"} could not be fully verified and were kept.`
    );
  }
  if (!parts.length) return "";
  return `<p class="ask-verification">${parts.join(" ")}</p>`;
}