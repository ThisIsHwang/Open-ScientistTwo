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
