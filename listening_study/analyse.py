"""Compares the answers of a listening study with the metrics of ``musicaiz.evaluate``.

    pip install -e . scipy
    python listening_study/analyse.py study answers/
    python listening_study/analyse.py study --simulate 30      # invented answers, to see if the study is big enough

The decisions are fixed here before any answer exists, so nobody can choose them after seeing the results:

- A participant counts if they finished and if, in the pieces that they heard twice, how much they liked them
  changes 2.5 points or less on average.
- Ratings of pieces that a participant already knew do not count, nor the second time of the repeated ones.
- The ratings of each participant are centered on their own mean, since some people are more generous.
- The main result is the Spearman correlation between ``like`` and how close each excerpt is to the reference
  in each metric, with the distances of the ``mz-1`` protocol. The p values are corrected with Benjamini-Hochberg.
- The same correlation *inside each system* says if the metric also sorts the pieces of one model. If only the first
  one is high, the metric tells good systems from bad ones, but it could be for another difference between them.
- *OA* is the correlation between the OA of each system and its mean rating. With few systems it only describes.
"""

import argparse
import json
import sys
import warnings
from pathlib import Path

import numpy as np
from scipy import stats

import musicaiz
from musicaiz.batch import load_many

sys.path.insert(0, str(Path(__file__).parents[1] / "scripts"))
from validate_listeners import adjusted, describe, distances, overlap  # noqa: E402

QUESTIONS = ("like", "sense", "human")
CHANGE = 2.5


def read_answers(path, study):
    """The files of the participants, without the wrong ones nor the ones that somebody sent twice."""
    files = sorted(Path(path).rglob("*.json")) if Path(path).is_dir() else [Path(path)]
    found = {}
    for file in files:
        try:
            data = json.loads(file.read_text(encoding="utf-8"))
            for person in data if isinstance(data, list) else [data]:
                if person["study"] != study["study"]:
                    raise ValueError(f"it is of the study {person['study']}")
                for a in person["answers"]:
                    if a["excerpt"] not in study["excerpts"] or any(a[q] not in range(1, 8) for q in QUESTIONS):
                        raise ValueError("it has an answer that the page cannot give")
                found[person["id"]] = person
        except (ValueError, KeyError, TypeError) as error:
            print(f"{file.name} does not count: {error}", file=sys.stderr)
    return list(found.values())


def select(people, trials):
    kept, unfinished, inconsistent = [], 0, 0
    for person in people:
        first, changes = {}, []
        for a in person["answers"]:
            if a["excerpt"] in first:
                changes.append(abs(a["like"] - first[a["excerpt"]]["like"]))
            else:
                first[a["excerpt"]] = a
        if len(person["answers"]) < trials:
            unfinished += 1
        elif changes and np.mean(changes) > CHANGE:
            inconsistent += 1
        else:
            kept.append([a for a in first.values() if not a["known"]])
    print(f"{len(people)} participants: {len(kept)} count, {unfinished} did not finish and "
          f"{inconsistent} were not consistent")
    return kept


def matrix(people, excerpts, question):
    """People x excerpts, centered on the mean of each person, with nan where they did not hear it."""
    index = {e: i for i, e in enumerate(excerpts)}
    result = np.full((len(people), len(excerpts)), np.nan)
    for row, answers in zip(result, people):
        for a in answers:
            row[index[a["excerpt"]]] = a[question]
        row -= np.nanmean(row)
    return result


def mean(x):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")  # an excerpt that nobody heard
        return np.nanmean(x, axis=0)


def reliability(ratings, random):
    """How much two halves of the people agree (Spearman-Brown). No metric should be expected to beat its root."""
    values = []
    for _ in range(200):
        order = random.permutation(len(ratings))
        a, b = mean(ratings[order[::2]]), mean(ratings[order[1::2]])
        ok = np.isfinite(a) & np.isfinite(b)
        r = stats.spearmanr(a[ok], b[ok]).statistic
        values.append(2 * r / (1 + r))
    return float(np.mean(values))


def centered(x, systems):
    """Ranks without the mean of each system, so only the differences inside of them are left."""
    ranks = stats.rankdata(x)
    for s in np.unique(systems):
        ranks[systems == s] -= ranks[systems == s].mean()
    return ranks


def correlations(closeness, rating, systems):
    rows = {}
    for name, d in closeness.items():
        ok = np.isfinite(d) & np.isfinite(rating)
        if ok.sum() < 10 or np.ptp(d[ok]) < 1e-12:
            continue
        r = stats.spearmanr(d[ok], rating[ok])
        inside = np.corrcoef(centered(d[ok], systems[ok]), centered(rating[ok], systems[ok]))[0, 1]
        rows[name] = r.statistic, r.pvalue, inside
    return rows


def system_overlaps(pieces, reference, metrics, systems):
    """The OA of the excerpts of each system."""
    return {
        name: {s: overlap([p for p, x in zip(pieces, systems) if x == s], reference, name) for s in np.unique(systems)}
        for name in metrics if name != "copied_notes"
    }


def simulate(people, study, page, closeness, share, random):
    """People whose taste depends on a hidden quality of each excerpt, and a part of it is ``scale_consistency``."""
    names = list(study["excerpts"])
    known = stats.zscore(closeness["scale_consistency"])
    quality = share * known + np.sqrt(1 - share ** 2) * random.standard_normal(len(names))
    quality = dict(zip(names, quality))
    result = []
    for p in range(people):
        mine = random.normal(4, 0.7)
        answers = []
        for e in page["lists"][p % len(page["lists"])]:
            # people differ more among them than with themselves
            noise = random.normal(0, 1.2, len(QUESTIONS))
            values = np.clip(np.rint(mine + 0.8 * quality[e] + noise), 1, 7).astype(int).tolist()
            rating = dict(zip(QUESTIONS, values))
            answers.append({"excerpt": e, "known": False, **rating})
        result.append({"study": study["study"], "id": str(p), "answers": answers})
    return result


def power(args, study, page, closeness, random, times=200):
    """How often a study with these people finds a metric, for several real correlations."""
    print(f"\nWith {args.simulate} participants, a metric with this real correlation is found (p < 0.05, "
          f"corrected for {len(closeness)} metrics) this often:")
    systems = np.array([e["system"] for e in study["excerpts"].values()])
    for share in (0.0, 0.2, 0.3, 0.4, 0.5):
        hits = 0
        for _ in range(times):
            people = simulate(args.simulate, study, page, closeness, share, random)
            answers = [list({a["excerpt"]: a for a in reversed(p["answers"])}.values()) for p in people]
            rows = correlations(closeness, mean(matrix(answers, list(study["excerpts"]), "like")), systems)
            q = dict(zip(rows, adjusted([r[1] for r in rows.values()])))
            hits += q["scale_consistency"] < 0.05 and rows["scale_consistency"][0] > 0
        print(f"  {share:.1f}: {hits / times:.0%}")


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("study", type=Path, help="the folder of build.py")
    parser.add_argument("answers", nargs="?", help="a folder with the files of the participants")
    parser.add_argument("--simulate", type=int, metavar="PEOPLE")
    parser.add_argument("--save", metavar="JSON")
    args = parser.parse_args()
    if bool(args.answers) == bool(args.simulate):
        parser.error("give the answers or --simulate")
    study = json.loads((args.study / "key.json").read_text(encoding="utf-8"))
    html = (args.study / "index.html").read_text(encoding="utf-8")
    page = json.JSONDecoder().raw_decode(html, html.index("const DATA = ") + len("const DATA = "))[0]
    excerpts = list(study["excerpts"])
    systems = np.array([study["excerpts"][e]["system"] for e in excerpts])

    pieces = {Path(p).stem: d for p, d in load_many(args.study / "excerpts", func=describe)}
    reference = [d for _, d in load_many(args.study / "reference", func=describe)]
    closeness = {n: d if n == "copied_notes" else -d
                 for n, d in distances([pieces[e] for e in excerpts], reference).items()}
    closeness = {n: d for n, d in closeness.items() if np.ptp(d[np.isfinite(d)]) > 1e-12}

    overlaps = system_overlaps([pieces[e] for e in excerpts], reference, closeness, systems)

    random = np.random.RandomState(0)
    if args.simulate:
        print("INVENTED ANSWERS, to check the study. They say nothing of the metrics.\n")
        people = simulate(args.simulate, study, page, closeness, 0.5, random)
    else:
        people = read_answers(args.answers, study)
    kept = select(people, len(page["lists"][0]))
    if len(kept) < 4:
        sys.exit("At least 4 participants are needed.")

    result = {"study": study["study"], "musicaiz": musicaiz.__version__, "participants": len(kept),
              "simulated": bool(args.simulate), "questions": {}}
    ratings = {q: matrix(kept, excerpts, q) for q in QUESTIONS}
    print(f"{np.isfinite(ratings['like']).sum(axis=0).mean():.1f} ratings of each excerpt\n")

    print("Rating of each system, from the mean of each person, with its 95% interval")
    names = sorted(set(systems), key=lambda s: -np.nanmean(ratings["like"][:, systems == s]))
    samples = [random.randint(0, len(kept), len(kept)) for _ in range(500)]
    print(f"{'system':12}" + "".join(f"{q:>24}" for q in QUESTIONS))
    for s in names:
        cells = []
        for q in QUESTIONS:
            x = ratings[q][:, systems == s]
            low, high = np.percentile([np.nanmean(x[i]) for i in samples], [2.5, 97.5])
            cells.append(f"{np.nanmean(x):+.2f} ({low:+.2f} to {high:+.2f})")
        print(f"{s:12}" + "".join(f"{c:>24}" for c in cells))

    for q in QUESTIONS:
        agreement = reliability(ratings[q], random)
        rows = correlations(closeness, mean(ratings[q]), systems)
        p = adjusted([r[1] for r in rows.values()])
        print(f"\n{q}: listeners agree {agreement:.2f}, so the most that a metric can reach is about "
              f"{np.sqrt(max(agreement, 0)):.2f}")
        print(f"{'metric':25} {'Spearman':>8} {'p (BH)':>8} {'inside each system':>19} {'OA':>6}")
        liked = {s: np.nanmean(ratings[q][:, systems == s]) for s in names}
        by_system = {
            n: float(stats.spearmanr([oa[s] for s in names], [liked[s] for s in names]).statistic)
            if min(np.ptp(list(oa.values())), np.ptp(list(liked.values()))) > 1e-12 else None
            for n, oa in overlaps.items()
        }
        for (name, r), corrected in sorted(zip(rows.items(), p), key=lambda x: -x[0][1][0]):
            print(f"{name:25} {r[0]:+8.2f} {corrected:8.2g} {r[2]:+19.2f} "
                  + ("     -" if by_system.get(name) is None else f"{by_system[name]:+6.2f}"))
        result["questions"][q] = {"agreement": agreement, "metrics": {
            n: {"spearman": r[0], "p": float(c), "inside": r[2], "oa": by_system.get(n)}
            for (n, r), c in zip(rows.items(), p)}}
    if args.simulate:
        power(args, study, page, closeness, random)
    if args.save:
        Path(args.save).write_text(json.dumps(result, indent=1) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
