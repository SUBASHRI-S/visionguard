from pipeline.episodes import Episode, EpisodeOutcome, Score
from scripts.model_gate import compare


def _score(clip, caught_ids, all_ids, false_alarms=0, duplicates=0):
    eps = [Episode(id=i, rule="no_helmet", start=0, end=5, region=(0, 0, 1, 1)) for i in all_ids]
    outs = [EpisodeOutcome(e, incidents=[{}] if e.id in caught_ids else [], delay=1.0 if e.id in caught_ids else None)
            for e in eps]
    return Score(clip, outs, [{}] * false_alarms, duplicates, 0)


def test_accept_when_it_gains_and_loses_nothing_important():
    old = [_score("c", {"a"}, ["a", "b", "c"])]
    new = [_score("c", {"a", "b"}, ["a", "b", "c"])]
    v = compare(old, new)
    assert v.decision == "ACCEPT" and v.gains == ["c/b"] and v.losses == []


def test_reject_on_more_false_alarms_even_with_more_catches():
    v = compare([_score("c", {"a"}, ["a", "b"])], [_score("c", {"a", "b"}, ["a", "b"], false_alarms=1)])
    assert v.decision == "REJECT" and any("false alarms" in r for r in v.reasons)


def test_reject_when_it_catches_fewer():
    v = compare([_score("c", {"a", "b"}, ["a", "b"])], [_score("c", {"a"}, ["a", "b"])])
    assert v.decision == "REJECT" and v.losses == ["c/b"]


def test_tie_when_gains_equal_losses_and_duplicates_are_only_a_note():
    v = compare([_score("c", {"a"}, ["a", "b"])], [_score("c", {"b"}, ["a", "b"], duplicates=2)])
    assert v.decision == "TIE" and any("duplicate" in r for r in v.reasons)
