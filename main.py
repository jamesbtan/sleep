from typing import NamedTuple, Sequence, Any
from pprint import pprint
import argparse
import json
import sys

import optuna
from optuna.trial import TrialState

optuna.logging.set_verbosity(optuna.logging.WARNING)
study = optuna.create_study(
    study_name="sleep",
    direction="maximize",
    storage="sqlite:///persist.db",
    load_if_exists=True,
)

class Spec(NamedTuple):
    type: str
    args: Sequence = ()
    kwargs: dict[str, Any] = {}
spec_map = {
    "winddown": Spec("float", (7, 9), {"step": 0.5}),
    "blue_light_glasses": Spec("int", (0, 1)),
    "earplugs": Spec(
        "categorical",
        (
            (
                "alpine silent",
                "alpine deepsleep",
                "loop dream (foam)",
                "loop dream (silicone)",
                "silicone",
                "foam",
            ),
        ),
    ),
    "mask": Spec("categorical", ((None, "cheap", "manta"),)),
    "temp": Spec("int", (68, 75)),
}


def main():
    trial = get_trial()
    pprint(trial.params, sort_dicts=False)
    save_results(trial)


def get_trial():
    # TODO consider querying from sqlite database isntead of iterating
    trials = (s for s in study.get_trials() if s.state == TrialState.RUNNING)
    try:
        trial = next(trials)
        print("re-using params")
    except StopIteration:
        trial = study.ask()
        get_params(trial)
    return trial


def get_params(trial):
    for k, v in spec_map.items():
        get_param(trial, k, v)


def get_param(trial, name, spec):
    getattr(trial, f"suggest_{spec.type}")(name, *spec.args, **spec.kwargs)


def save_results(trial):
    # use _trial_id and number to transparently work with FrozenTrial
    while True:
        score = int(input("Sleep score: "))
        if 0 <= score <= 100:
            break
        print("Invalid sleep score")
    # TODO consider opening text editor
    notes = input("Notes: ")
    if notes:
        study._storage.set_trial_user_attr(trial._trial_id, "notes", notes)

    study.tell(trial.number, score)


def export_data_to_file(*, name):
    def dump_trial(t):
        dump = {"params": t.params, "value": t.value}
        if t.user_attrs and "notes" in t.user_attrs:
            dump["notes"] = t.user_attrs["notes"]
        return dump

    data = [dump_trial(t) for t in study.get_trials() if t.state != TrialState.RUNNING]
    with open(name, "w") as f:
        json.dump(data, f)


def import_data_from_file(*, name):
    with open(name, "r") as f:
        trials = json.load(f)
    import_data(trials)


def import_data(trials):
    distributions = {
        name: getattr(optuna.distributions, f"{spec.type.capitalize()}Distribution")(
            *spec.args, **spec.kwargs
        )
        for name, spec in spec_map.items()
    }
    for trial in trials:
        # trial = {"params": ..., "value": ..., "notes"?: ...}
        otrial = {
            "distributions": distributions,
            "params": trial["params"],
            "value": trial["value"],
        }
        if "notes" in trial:
            otrial["user_attrs"] = {"notes": trial["notes"]}
        study.add_trial(optuna.trial.create_trial(**otrial))


if __name__ == "__main__":
    try:
        # pprint(study.get_trials())
        parser = argparse.ArgumentParser()
        data_cmds = parser.add_mutually_exclusive_group()
        data_cmds.add_argument("-i", "--import", nargs="?", const="export.json")
        data_cmds.add_argument("-e", "--export", nargs="?", const="export.json")
        args = parser.parse_args()
        if getattr(args, "import"):
            import_data_from_file(name=getattr(args, "import"))
        elif args.export:
            export_data_to_file(name=args.export)
        else:
            main()
    except KeyboardInterrupt:
        sys.exit(1)
