"""Print every number the README uses, from results.json, words.json and look.json. The nets are the average of three runs."""
import json
from pathlib import Path

import numpy as np

HERE = Path(__file__).parent
NAMES = {"small": "Small GPT", "big": "Big GPT, four times the net", "experts": "8 experts, a router picks 2", "random": "8 experts, a fixed random table picks 2"}


def read(name):
    return json.loads((HERE / name).read_text(encoding="utf-8"))


def mean(runs, *keys):
    values = []
    for run in runs:
        for k in keys:
            run = run[k]
        values.append(run)
    return float(np.mean(values))


def main():
    r, words, look = read("results.json"), read("words.json"), read("look.json")
    nets, lookup = r["nets"], r["lookup"]
    test, new = r["filings"]["test"], r["new_employers"]["test"]
    print(f"Filings: {r['filings']['train']:,} to learn from (April 1 to June 21), {r['filings']['check']:,} to pick settings (June 22 to 30), {test:,} to test (July to September).")
    print(f"Test filings by an employer that never came up in training: {new:,} ({100 * new / test:.1f}%).")
    print("Test filings that came up in training:", ", ".join(f"{k} {v}%" for k, v in look["seen_before"].items()))

    print("\n| | Weights | Weights at work on each piece | Bits per filing | Occupation right | Pay off by |\n|---|---|---|---|---|---|")
    print(f"| Looking up the same title (and employer) | | | | {lookup['occupation']:.1f}% | {lookup['pay_miss']:.1f}% |")
    print(f"| Word counts | {words['occupation']['weights'] / 1e6:.1f} million | | | {words['occupation']['test']:.1f}% | {words['pay']['test']:.1f}% |")
    small = mean(nets["small"]["runs"], "test", "bits")
    for kind in ("small", "big", "experts", "random"):
        runs = nets[kind]["runs"]
        bits = mean(runs, "test", "bits")
        print(f"| {NAMES[kind]} | {runs[0]['weights'] / 1e6:.2f} million | {runs[0]['at_work'] / 1e6:.2f} million | {bits:.2f} | {mean(runs, 'test', 'occupation'):.1f}% | {mean(runs, 'test', 'pay_miss'):.1f}% |")

    print("\nOnly the filings by employers it never saw:\n\n| | Bits per filing | Occupation right | Pay off by |\n|---|---|---|---|")
    print(f"| Looking up the same title (and employer) | | {lookup['new_employers']['occupation']:.1f}% | {lookup['new_employers']['pay_miss']:.1f}% |")
    print(f"| Word counts | | {words['occupation']['new_employers']:.1f}% | {words['pay']['new_employers']:.1f}% |")
    for kind in ("small", "big", "experts", "random"):
        runs = nets[kind]["runs"]
        print(f"| {NAMES[kind]} | {mean(runs, 'test', 'new_employers', 'bits'):.2f} | {mean(runs, 'test', 'new_employers', 'occupation'):.1f}% | {mean(runs, 'test', 'new_employers', 'pay_miss'):.1f}% |")

    print()
    for kind in ("small", "big", "experts", "random"):
        runs, n = nets[kind]["runs"], nets[kind]
        bits = [x["test"]["bits"] for x in runs]
        by_part = {p: mean(runs, "test", "bits_by_part", p) for p in runs[0]["test"]["bits_by_part"]}
        print(f"{NAMES[kind]}: bits {min(bits):.2f} to {max(bits):.2f} over the three runs, {100 * (small - np.mean(bits)) / small:.1f}% fewer than the small GPT,"
              f" dropout {n['drop']} (check bits by dropout {n['check_by_dropout']}), best step {[x['best_step'] for x in runs]},"
              f" {mean(runs, 'seconds'):.0f} seconds to train. By part: " + ", ".join(f"{p} {v:.2f}" for p, v in by_part.items()))
    uneven = [v for run in nets["experts"]["runs"] for step in run["log"] for v in step["uneven"]]
    end = [v for run in nets["experts"]["runs"] for v in run["log"][-1]["uneven"]]
    print(f"Evenness penalty of the router's experts: {min(uneven):.2f} to {max(uneven):.2f} over training, {min(end):.2f} to {max(end):.2f} at the end.")
    print(f"Occupations in the spring filings, the answers word counts pick from: {words['occupation']['weights'] // words['occupation']['marks']}")
    print(f"Lookup settings tried on the check filings: {lookup['tries']}. Word counts, learning rates tried: {words['occupation']['check_by_lr']} and {words['pay']['check_by_lr']}.")

    runs = look["runs"]
    layers = len(runs[0]["shares"])
    print(f"\nInside the three expert nets, on {look['filings']:,} test filings ({look['pieces']:,} pieces).")
    print("\nHow often you can name the expert that counts most for a piece, knowing only:\n\n| | " + " | ".join(f"Layer {n + 1}" for n in range(layers)) + " |\n|---|" + "---|" * layers)
    for clue in runs[0]["name_it"]:
        print(f"| {clue[0].upper() + clue[1:]} | " + " | ".join(f"{np.mean([run['name_it'][clue][n] for run in runs]):.1f}%" for n in range(layers)) + " |")

    shares = np.array([run["shares"] for run in runs])  # run, layer, part, expert
    two = np.sort(shares, -1)[..., -2:].sum(-1).mean((0, 1))  # each piece goes to two experts, so two can do all the work
    print("\nShare of each part's work done by its two busiest experts, averaged over runs and layers: " + ", ".join(f"{p} {v:.1f}%" for p, v in zip(look["parts"], two)))
    busiest = 2 * shares.max(-1)  # run, layer, part: out of every 100 pieces read while guessing that part, how many its busiest expert works on
    for n in range(layers):
        print(f"Busiest expert per part in layer {n + 1}, out of 100 pieces, each run: " + "; ".join(f"{p} " + ", ".join(f"{v:.0f}" for v in busiest[:, n, i]) for i, p in enumerate(look["parts"])))
    later = busiest[:, 1:, :-1]
    print(f"Past the first layer, the busiest expert for the title, employer, city or occupation gets {later.min():.0f} to {later.max():.0f} of every 100 pieces")
    pay = 2 * shares[:, :, list(look["parts"]).index("pay")].max(-1)  # each piece goes to two experts, so this is out of every 100 pay pieces
    print(f"The expert that works on the most pay pieces in each layer gets {pay.min():.0f} to {pay.max():.0f} of every 100 of them (runs x layers: {np.round(pay, 1).tolist()})")
    lost = np.array([run["lost"] for run in runs])  # run, layer, expert, part
    worst = lost.sum(-1).max(-1)
    print("Most bits lost per filing when one expert is sent home, by layer (each run): " + "; ".join(f"layer {n + 1}: " + ", ".join(f"{v:.1f}" for v in worst[:, n]) for n in range(layers)))
    for run, name in zip(runs, ("first", "second", "third")):
        best = [(sum(lost_), layer, e) for layer, experts in enumerate(run["lost"]) for e, lost_ in enumerate(experts)]
        for total, layer, e in sorted(best, reverse=True)[:3]:
            print(f"  {name} run, layer {layer + 1}, expert {e + 1}: {total:.1f} bits lost, mostly " + ", ".join(f"{p} +{v:.1f}" for p, v in sorted(zip(look["parts"], run["lost"][layer][e]), key=lambda t: -t[1])[:2])
                  + ". It gets most of: " + " ".join(repr(w) for w, _ in run["favorites"][layer][e][:8]))


if __name__ == "__main__":
    main()
