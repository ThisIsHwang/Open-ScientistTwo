"""Track unresolved manuscript problems independently of provider retries."""

from ..research.integrity import repeated_edge
from ..store import canonical, digest


class Progress:
    """Stop a recurring transition, including oscillation. Counts alone are ambiguous."""

    def __init__(self):
        self.states = []

    def stalled(self, feedback):
        issues = feedback.get("issues") or [feedback.get("problem", "")]
        normalized = sorted(" ".join(issue.casefold().split()) for issue in issues)
        self.states.append(digest(canonical(normalized)))
        return repeated_edge(self.states)


class OpenFindings:
    """Detect unchanged obligations even when the reviewer rephrases new comments."""

    def __init__(self):
        self.counts = {}
        self.sizes = []

    def stuck(self, report):
        # Only count findings explicitly marked open in independent follow-ups.
        # A resolved item or a newly discovered issue starts its own history.
        active = {(row["kind"], " ".join(row["issue"].casefold().split()))
                  for row in report.get("unresolved", [])}
        self.counts = {k: self.counts.get(k, 0) + 1 for k in active}
        self.sizes = [*self.sizes[-2:], len(active)]
        return (max(self.counts.values(), default=0) >= 3
                and self.sizes[0] <= self.sizes[1] <= self.sizes[2])
