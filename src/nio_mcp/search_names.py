import re
from collections.abc import Iterable


def _words(name: str) -> list[str]:
    return re.findall(r"[^\W_]+", name.casefold())


def _one_edit_apart(first: str, second: str) -> bool:
    if len(first) == len(second):
        differences = [i for i, (a, b) in enumerate(zip(first, second)) if a != b]
        if len(differences) == 1:
            return True
        if len(differences) == 2:
            left, right = differences
            return right == left + 1 and first[left:right + 1] == second[left:right + 1][::-1]
        return False

    short, long = sorted((first, second), key=len)
    if len(long) != len(short) + 1:
        return False
    index = next((i for i, (a, b) in enumerate(zip(short, long)) if a != b), len(short))
    return short[index:] == long[index + 1:]


def _match_rank(query: list[str], name: list[str]) -> int:
    """Rank how well a name matches: 3 every word, 2 by prefix, 1 one typo, 0 none.

    Extra words in the name don't lower the rank, so "Jeff Repko" matches a
    bridge's "Jeff Repko (FB)" exactly as well as the plain name.
    """
    missing = [word for word in query if word not in name]
    if not missing:
        return 3
    unmatched = [
        word for word in missing
        if not (len(word) >= 3 and any(part.startswith(word) for part in name))
    ]
    if not unmatched:
        return 2
    if len(unmatched) == 1 and len(unmatched[0]) >= 4 and any(
        _one_edit_apart(unmatched[0], part) for part in name
    ):
        return 1
    return 0


MAX_NAME_MATCHES = 50


def resolve_names(query: str, candidates: Iterable[tuple[str, str]], *, kind: str) -> list[str]:
    """Return every Matrix ID with a name in the best match tier.

    One person often has several IDs (bridged accounts) and one chat several
    rooms, so ties are all kept. Weaker tiers only apply when no stronger
    match exists. Raises ValueError when too many IDs match to be useful.
    """
    words = _words(query)
    if not words:
        return []
    best_rank = 0
    matches: dict[str, str] = {}
    for identity, name in candidates:
        rank = _match_rank(words, _words(name))
        if rank == 0 or rank < best_rank:
            continue
        if rank > best_rank:
            best_rank = rank
            matches.clear()
        matches.setdefault(identity, name)

    if len(matches) > MAX_NAME_MATCHES:
        examples = ", ".join(sorted(set(matches.values()))[:5])
        exact_filter = "room_id" if kind == "room" else "sender MXID"
        raise ValueError(
            f"{len(matches)} {kind}s match {query!r} (e.g. {examples}). "
            f"Use a more specific name or an exact {exact_filter}."
        )
    return sorted(matches)
