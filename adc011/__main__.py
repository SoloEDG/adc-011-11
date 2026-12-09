import json
from dataclasses import asdict
from .batching import distribute
from .sequences import sample_data
from .validation import full_batch, run


def main() -> None:
    samples = sample_data()
    batches = distribute(samples, (1, 0, 2, 2), devices=2)
    update = run(samples, batches, weight=1.0, learning_rate=0.05, cycle_size=4)[0]
    reference = full_batch(samples, 1.0, 0.05)
    local = asdict(update)
    for display, part in zip(local["parts"], update.parts):
        display["local_loss"] = part.local_loss
    print(json.dumps({"update": local, "full_batch": asdict(reference),
                      "absolute_difference": abs(update.after - reference.after)}, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
