"""Search author's optional bridge choices after repeated overflow of a fixed draft."""
import re

from ..store import IntegrityError, canonical, digest
from .fit import overflow
from .ledger import publish


def too_long(reason, pages):
    return bool(pages and overflow(reason.partition(" Supply additional")[0], pages))


def best_fit(choices, pages, compile_pair, *, limit=12):
    """Prefer retaining bridges. Never accept on an estimate or an unverified undershoot."""
    lo, hi = 0, len(choices) - 1
    tried = set()
    best = None
    while len(tried) < min(limit, len(choices)):
        searching = lo <= hi
        if searching:
            index = (lo + hi) // 2
        else:
            # Floats sometimes break monotonicity. Try nearby untested layouts.
            remaining = [i for i in range(best[0] if best else len(choices)) if i not in tried]
            if not remaining:
                break
            index = min(remaining, key=lambda i: abs(i - lo))
        if index in tried:
            break
        tried.add(index)
        try:
            result = compile_pair(choices[index])
        except ValueError as exc:
            match = re.fullmatch(r"Compiled (\d+) pages, require (\d+)\. Rebalance the text\.", str(exc))
            if not match or int(match[2]) != pages:
                raise
            if not searching:
                continue
            if int(match[1]) > pages:
                lo = index + 1
            else:
                hi = index - 1
        else:
            best = index, result
            hi = index - 1
            if not index or index - 1 in tried:
                break
    return best


class OverflowHistory:
    """Group failures by the full text and selector maps, not by wording of repair proposals."""

    def __init__(self):
        self.reset()
        self.exhausted = set()

    def reset(self):
        self.source = None
        self.count = 0
        self.plans = {}

    def record(self, amended, draft, reason, pages):
        if not amended or "appendix" not in amended or not too_long(reason, pages):
            self.reset()
            return
        source = digest(canonical(dict(documents=amended, pages=pages)))
        if self.source != source:
            self.reset()
            self.source = source
        self.count += 1
        if draft.optional_moves:
            self.plans.setdefault(digest(canonical(draft.model_dump()["optional_moves"])), draft)

    def recover(self, ledger, worker, root, name, amended, records, cfg):
        from .focused import build, layouts
        if not self.count:
            return None
        store = ledger.store
        tag = name.split("/")[-1]
        key = name + "/bridge-recovery"
        saved = store.get(key)
        # Historical decisions must not be displaced by a newly available fallback.
        if not saved and (store.get(f"request/model/{name}/repair/0")
                          or store.get(f"request/model/{name}/writer/0")):
            return None
        if digest(canonical(dict(documents=amended, pages=cfg.pages))) != self.source:
            raise IntegrityError("Overflow manuscript changed")
        if self.source in self.exhausted:
            return "stop"
        if self.count < 2:
            return None
        state = dict(source=self.source, proposals=list(self.plans), count=self.count)
        if not saved:
            if ledger.replay:
                raise IntegrityError("Missing overflow search boundary")
            store.set(key, store.put_json(state))
        elif store.json(saved) != state:
            raise IntegrityError("Overflow search history changed")
        ranked = []
        for fingerprint, proposal in self.plans.items():
            moves = proposal.optional_moves
            # Keep each author-approved proposal intact. Combining unrelated plans can
            # remove both halves of a comparison. Only optional bridge text may vary.
            full = list(layouts(amended, moves, records, optional_bridges=True))
            size = sum(1 for _ in layouts(amended, moves, records))
            if len(full) > size:
                ranked.append((len(full[-1]["main"][0]), fingerprint, full[size:]))

        def compile_pair(pair):
            return build(ledger, worker, name, pair, [], records, cfg, exact=True)

        output = root / (tag + "-bridge-search.json")
        for _, fingerprint, choices in sorted(ranked)[:3]:
            best = best_fit(choices, cfg.pages, compile_pair)
            if best:
                i, built = best
                _, receipts, _, _ = built
                publish(output, canonical(dict(**state, selected=fingerprint, omitted=i + 1,
                                               available=len(choices), main=receipts["main"]["manuscript"],
                                               appendix=receipts["appendix"]["manuscript"])))
                return self.plans[fingerprint], built
        publish(output, canonical(dict(**state, selected=None)))
        self.exhausted.add(self.source)
        return "rewrite"
