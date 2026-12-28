"""Every sentence and every headline number of the app. Review claims here.

NUMBERS holds the numbers of the study. tests/test_numbers.py recalculates each one from data/study.
AVOID holds claims that the study does not support. tests/test_text.py looks for them everywhere.
"""
from hopwise.report import LIMITS as MODEL_LIMITS
from hopwise.report import SIMULATED

NUMBERS = {
    # win 1: pruning to 90 % and the hop-aware loop, against dense with the simple rule
    "saving": 73, "saving_low": 65, "saving_high": 77,
    "after_pruning": 44, "after_loop": 27, "after_change": 24,
    "less_firing": 60, "saving_same_firing": 35,
    # win 2: accuracy at that point
    "auc_pruned": 0.968, "auc_dense": 0.970, "auc_patients": 15,
    # win 3: against the best of 5 Mt-KaHyPar runs
    "kahypar_low": 8, "kahypar_high": 16, "kahypar_better": 17,
    # win 4: against the simple rule, by sparsity
    "simple_dense": 16, "simple_75": 23, "simple_90": 37, "simple_95": 59,
    # win 5: against the same loop without distances
    "control_low": 7, "control_high": 15,
    # win 6: send on change
    "change_low": 7, "change_high": 20, "input_before": 16, "input_after": 2.2,
    # win 7: the 14 older networks
    "older": 14, "older_better": 13, "older_tied": 1, "older_motor": 9,
    # win 8: speed
    "seconds": 3,
    "patients": 17,
}
N = NUMBERS

# claims that the study does not support
AVOID = ("energy saved on a chip", "saved on the chip", "beat edgemap", "beats edgemap", "better than edgemap",
         "state of the art", "state-of-the-art", "new algorithm", "novel", "a seizure detector", "measured on hardware",
         "real hardware shows", "proven", "guarantee")

STUDY_REPO = "https://github.com/rishav-singh15/snn-mapping-study"
NOTEBOOK_15 = STUDY_REPO + "/blob/main/notebooks/15_mapping_benchmark.ipynb"
STUDY_TABLES = STUDY_REPO + "/tree/main/results"
EXPLORER = "https://rishav-singh15.github.io/snn-mapping-explorer/"

PAGES = {"home": "Home", "map": "Map", "design": "Design", "evidence": "Evidence", "method": "Method"}

LEVELS = {0.0: "Dense", 0.75: "75 %", 0.9: "90 %", 0.95: "95 %"}
INPUTS = {"step": "From outside, every step", "change": "From outside, on change", "chip": "On the chip"}

METHOD = {
    "simple rule": "Simple rule",
    "greedy": "Greedy",
    "Mt-KaHyPar hypergraph": "Mt-KaHyPar hypergraph",
    "hop-aware loop": "Hop-aware loop",
}

# the same methods as starting points of the loop, in the middle of a sentence
START = {"simple rule": "the simple rule", "greedy": "the greedy method", "Mt-KaHyPar hypergraph": "Mt-KaHyPar"}

# the names in the study's tables, and what the app calls them
STUDY_METHOD = {
    "hop-aware loop": "Hop-aware loop",
    "loop without distances": "Loop without distances (control)",
    "automatic pick of the others": "Best of all others, picked per network",
    "KaHyPar hyper, best of 5": "Mt-KaHyPar hypergraph, best of 5",
    "KaHyPar hyper": "Mt-KaHyPar hypergraph, 1 run",
    "KaHyPar layout, best of 5": "Mt-KaHyPar layout-aware, best of 5",
    "greedy + repair": "Greedy with repair",
    "greedy": "Greedy",
    "overlap paper style": "Our version of the overlap paper",
    "EdgeMap style": "Our version of EdgeMap",
    "KaHyPar graph": "Mt-KaHyPar plain graph",
}


def network_name(name):
    """L_post_s42 -> large, pruned later. The names come from notebooks 05 and 10."""
    size, kind = name.split("_")[:2]
    return (f"{ {'S': 'small', 'M': 'medium', 'L': 'large'}[size] }, "
            f"{ {'dense': 'dense', 'sparse': 'pruned', 'pre': 'sparse from the start', 'post': 'pruned after training'}[kind] }")


def layer_name(i, net):
    """How a layer is called in the middle of a sentence."""
    last = len(net.layers) - 1
    if last == 0:
        return "no layers given"
    if net.inputs == 0:
        return f"layer {i + 1}"
    if i == 0:
        return "input"
    return "output" if i == last else f"hidden layer {i}"


# ------------------------------------------------------------------ Home

HOME = {
    "title": "Put neurons that talk to each other close together.",
    "lead": "Hopwise places a spiking neural network on a many-core chip so that its messages travel less.",
    "button": "Map a network",
    "evidence": "See the evidence",
    "simple": "Simple rule",
    "hopwise": "Hopwise",
    "chip_energy": "{energy:,.0f} pJ per time step",
    "about_chips": (
        "Each tile is a core of the chip, and each dot is a neuron.",
        "The thicker a line, the more messages cross it.",
        "Both chips run the same network with the same spikes. It belongs to patient {patient}, the median patient of the 17, "
        "not the best one.",
        "The energy is simulated with a cost model.",
    ),
    "result": "What the study found",
    "saving": f"{N['saving']} %",
    "saving_text": f"less modelled energy with pruning and our mapping, against the dense network with the simple rule. "
                   f"{N['saving_low']} to {N['saving_high']} % across {N['patients']} patients.",
    "auc": f"{N['auc_pruned']:.3f}",
    "auc_text": f"mean test AUC after pruning. The dense networks reach {N['auc_dense']:.3f}. "
                f"Counted for the {N['auc_patients']} of {N['patients']} patients with enough seizure windows.",
    "better": f"{N['kahypar_better']} of {N['patients']}",
    "better_text": f"patients better than with Mt-KaHyPar, best of 5 runs, at every sparsity level. "
                   f"The median gain is {N['kahypar_low']} to {N['kahypar_high']} % less energy.",
    "source": "Source",
    "steps": f"Where the {N['saving']} % comes from",
    "steps_lead": "Modelled energy at each step. The dense network with the simple rule is 100.",
    "step_names": ("Dense network, simple rule", "Pruned to 90 %, simple rule", "Pruned to 90 %, hop-aware loop",
                   "The same, with input sent on change"),
    "firing": f"The first drop, from 100 to {N['after_pruning']}, is not our mapping. Almost all of it is lower activity: at 90 % "
              f"sparsity, the hidden neurons send about {N['less_firing']} % fewer spikes, and fewer spikes cost less with any "
              f"mapping. If pruned networks fired as often as dense ones, pruning and mapping together would save "
              f"{N['saving_same_firing']} %.",
}

# ------------------------------------------------------------------ Map

EXAMPLES = {
    "seizure_90": ("Seizure, 90 % pruned", "The main case. Patient {patient}, the median patient of the 17."),
    "seizure_dense": ("Seizure, dense", "The same network before pruning. The gain is smaller."),
    "seizure_95": ("Seizure, 95 % pruned", "The same network with even fewer connections. The gain is largest here."),
    "motor_medium": ("Motor imagery, medium", "A second task, with a small gain."),
    "seizure_tiny": ("Seizure, tiny (64-8-1)", "With outside input it fits on one core, so there is nothing to map."),
    "seizure_change": ("Seizure, with input changes", "The only example that can send input on change. Patient chb01 was used "
                                                      "to choose settings, so it is not part of the reported results."),
}

MAP = {
    "title": "Map a network",
    "network": "Network",
    "example": "Example",
    "upload": "Your own file",
    "upload_label": "A .npz or .json file",
    "upload_help": "Up to 4,000 neurons. The file is read in memory and never saved.",
    "format": "How the file should look",
    "format_text": """
**`.npz`** with one matrix per layer, `W0`, `W1`, and so on, in the shape (outputs, inputs). Zero means no connection.
Add `rates` with the spikes per step of every neuron, inputs first. Without it, all neurons count equally.

```python
np.savez_compressed("network.npz", W0=w0, W1=w1, rates=rates)
```

**`.json`** for any other pattern:

```json
{"neurons": 5, "inputs": 2, "connections": [{"source": 0, "targets": [2, 3], "rate": 0.4}]}
```
""",
    "size": "{neurons:,} neurons ({layers}), {connections:,} connections.",
    "chip": "Chip",
    "per_core": "Neurons per core",
    "grid": "Grid",
    "grid_auto": "Auto",
    "grid_own": "Own size",
    "width": "Width",
    "height": "Height",
    "input": "Input",
    "no_changes": "On change needs input-change data. This network has none.",
    "only_chip": "This file does not say which neurons are inputs, so all of them sit on the chip.",
    "port": "Input port",
    "port_help": "Click an edge position.",
    "advanced": "Cost constants and seed",
    "e_router": "Energy per router (E_R), pJ",
    "e_link": "Energy per link (E_T), pJ",
    "l_router": "Time per router (L_R), ns",
    "l_link": "Time per link (L_T), ns",
    "seed": "Seed",
    "run": "Run",
    "run_again": "Run live",
    "not_study_settings": "These settings were not part of the benchmark.",
    "not_study_network": "This network was not part of the benchmark.",
    "no_rates": "No firing rates given, so all neurons count equally.",
    "ready": "Press Run to map this network.",
    "ready_size": "{neurons:,} neurons need at least {cores:,} cores.",
    "waiting": "Waiting for a free slot",
    "saved": "Saved result, recomputed and checked when this page opened.",
    "live": "Live run, {seconds:.1f} s.",
    "stopped_early": "The time limit of {limit:.0f} s was reached. This is the best mapping so far.",
    "energy": "Energy",
    "energy_unit": "pJ per time step",
    "less": "{percent} % less",
    "same_energy": "No change",
    "distance": "Distance",
    "distance_unit": "hops per message",
    "messages": "Messages",
    "messages_unit": "per time step",
    "elp": "Energy × latency (ELP)",
    "elp_unit": "pJ × ns",
    "checked": "Checked",
    "checked_text": "A second, plain scorer got the same cost. Every neuron has one core, no core is over its limit, "
                    "and no two cores share a place.",
    "started_from": "The loop ran from {count} starting points. The best end result started from {method}.",
    "started_from_one": "The loop started from {method}.",
    "check_failed": "The check failed, so no result is shown.",
    "check_failed_help": "This is a bug in Hopwise, not in your network. Please report it with the text below.",
    "went_wrong": "Something went wrong while mapping this network, so no result is shown.",
    "tabs": ("Methods", "Cores", "Can you beat it?", "Download"),
    "table": {"method": "Method", "energy": "Energy, pJ", "change": "Against simple rule", "elp": "ELP",
              "messages": "Messages", "hops": "Hops", "seconds": "Seconds", "note": "Note"},
    "table_note": "Energy and messages are per time step. The time of the loop includes its starting points.",
    "table_note_runs": "Mt-KaHyPar gets 1 run here. On the Evidence page it gets 5.",
    "cores_lead": "What sits on each core of the hop-aware mapping.",
    "cores": {"core": "Core", "place": "Place (x, y)", "neurons": "Neurons", "full": "Full", "layers": "Layers",
              "sends": "Sends", "receives": "Receives", "partner": "Talks most to"},
    "game_lead": "These are the cores of the hop-aware mapping, lined up row by row. Which neurons share a core is fixed. "
                 "Find better places for the cores, then compare with the optimiser.",
    "game_one_core": "There is only one core, so there is nothing to move.",
    "game_no_messages": "No message travels between cores here, so every layout costs the same.",
    "download_lead": "The hop-aware mapping, ready to use.",
    "download_json": "mapping.json",
    "download_json_help": "Everything needed to repeat this mapping",
    "download_csv": "mapping.csv",
    "download_csv_help": "One row per neuron: layer, core, x and y",
    "download_report": "report.html",
    "download_report_help": "One page to read or print",
}

CHIP = {
    "canvas": "The chip. Each tile is a core, each dot a neuron, and the lines are messages between cores. "
              "The Cores tab shows the same as a table.",
    "simple": "Simple rule",
    "loop": "Hop-aware loop",
    "start": "Start: {method}",
    "which": "Which mapping to show",
    "all": "All links",
    "moving": "Moving messages",
    "hint": "Hover a neuron to see where its messages go. Click a core to see what is on it.",
    "hintTouch": "Tap a neuron to see where its messages go. Tap a core to see what is on it.",
    "neuron": "Neuron {neuron} ({layer}) spikes {rate} times per step.",
    "rare": "Neuron {neuron} ({layer}) spikes less than 0.01 times per step.",
    "silent": "Neuron {neuron} ({layer}) never spikes.",
    "noTargets": "It sends to no other neuron.",
    "oneTarget": "It has 1 target.",
    "targetsOneCore": "It has {targets} targets on 1 core.",
    "targets": "It has {targets} targets on {cores} cores.",
    "ownCore": "Those on its own core need no message.",
    "noMessage": "So it sends no message.",
    "oneMessage": "Each spike needs 1 message.",
    "messages": "Each spike needs {messages} messages, not {targets}.",
    "tooMany": "This network is too large to show single connections.",
    "core": "Core {core} holds {held} of {limit} neurons: {layers}.",
    "fromLayer": "{n} from {layer}",
    "traffic": "Per step it sends {sends} and receives {receives} messages.",
    "partners": "It talks most to {list}.",
    "partner": "core {other} ({messages})",
    "and": " and ",
    "legend": "Darker core: sends and receives more messages. Thicker line: more messages.",
    "legendPort": "Arrow: input port.",
    "legendRoute": "Lines follow the grid only for drawing. The cost model counts distance, not congestion.",
    "play": "Replay",
    "stop": "Stop",
    "back": "One step back",
    "next": "One step on",
    "curve": "Energy after every round of the loop",
    "yours": "Your layout",
    "optimiser": "Optimiser",
    "gameHint": "Drag a core to another place. If the place is taken, the two cores swap.",
    "reveal": "Show the optimiser",
    "again": "Start again",
    "oneMove": "1 move so far.",
    "moves": "{n} moves so far.",
    "lost": "The optimiser uses {gap} pJ less than your layout. That is {percent} %.",
    "won": "You beat the optimiser by {gap} pJ.",
    "tied": "You matched the optimiser.",
}

# ------------------------------------------------------------------ Design

DESIGN = {
    "title": "How far should I prune?",
    "lead": f"Fewer connections cost less energy, but can cost accuracy. These are the four levels that were tested on the "
            f"large seizure network, for {N['patients']} patients. All of them use the hop-aware mapping.",
    "sparsity": "Connections removed",
    "limit": "Lowest accuracy I accept (mean test AUC)",
    "change": "Send input only when it changes",
    "advice": "Remove {level} of the connections. Of the levels that keep a mean AUC of at least {limit:.3f}, this one uses "
              "the least energy.",
    "advice_dense": "Keep the network dense. It is the only level that keeps a mean AUC of at least {limit:.3f}.",
    "advice_none": "No tested level reaches a mean AUC of {limit:.3f}. The best is {best:.3f}, with {level}.",
    "chart": "Modelled energy and accuracy",
    "chart_y": "Energy (dense network with the simple rule = 100)",
    "chart_x": "Test AUC",
    "chart_alt": "Scatter chart of energy against test AUC for dense networks and for 75, 90 and 95 % sparsity.",
    "eeg_alt": "The level of one EEG channel over 8 seconds, and below it a tick for every change of level.",
    "chart_limit": "my limit, {limit:.3f}",
    "dot": "One dot is one patient. The large mark is the median energy at the mean AUC. In blue: {level}.",
    "level_name": {0.0: "dense networks", 0.75: "75 % removed", 0.9: "90 % removed", 0.95: "95 % removed"},
    "this_level": "At this level",
    "energy_left": "Energy left",
    "energy_left_unit": "of the dense network with the simple rule",
    "auc": "Mean test AUC",
    "auc_unit": f"{N['auc_patients']} patients",
    "firing": "Hidden spikes left",
    "firing_unit": "of the dense network",
    "firing_note": "Much of what pruning saves is lower activity, not better mapping. Pruned networks fire less, and fewer "
                   "spikes cost less with any mapping.",
    "eeg_title": "Why sending on change works",
    "eeg_lead": f"Each EEG channel is always at one of 16 levels, and it often stays there. Sending the level at every step "
                f"repeats old news. For patient chb01, input drops from {N['input_before']} to about {N['input_after']} "
                f"messages per step in the dense network. No information is lost.",
    "eeg_window": "8 seconds of channel {channel}, patient chb01, validation data. The level changes at {percent:.0f} % of the "
                  "steps in this window. Over all windows of this patient it is {mean:.0f} %.",
    "eeg_level": "Level",
    "eeg_events": "Sent",
    "eeg_time": "Seconds",
    "change_gain": f"In the study, sending on change saved a further {N['change_low']} to {N['change_high']} % energy.",
    "notes_title": "Keep in mind",
    "notes": (
        "These results are for the large seizure network only.",
        "Only the four tested levels are shown. Nothing in between was measured, so nothing is drawn there.",
        f"AUC is counted for the {N['auc_patients']} patients with at least 5 seizure windows in their test file. "
        f"Patients chb14 and chb16 have 2.",
        "Sending on change needs a small memory in every receiving core for the last level. That memory is not costed.",
    ),
}

# ------------------------------------------------------------------ Evidence

EVIDENCE = {
    "title": f"{N['patients']} patients that were not used for tuning.",
    "lead": "All settings were chosen on patients chb01 to chb06. The chart and the seven questions use only the other 17, and "
            "the rules for a win were written before the run.",
    "sparsity": "Connections removed",
    "measure": "Measure",
    "measures": {"energy": "Energy", "elp": "ELP"},
    "input": "Input",
    "chart": "{measure} saved against the simple rule",
    "chart_alt": "Dot chart: energy or ELP saved against the simple rule, one row per method and one dot per patient. The "
                 "hop-aware loop saves the most. The medians are printed at the right.",
    "chart_note": "One dot is one patient, the mean of 3 training seeds. The bar and the number are the median. Right of zero "
                  "is better than the simple rule.",
    "few_methods": "For this way of counting input, the study ran only these methods.",
    "chart_x": "Less {measure} than the simple rule, %",
    "questions": "The seven questions",
    "level_name": {0.0: "For dense networks", 0.75: "At 75 % sparsity", 0.9: "At 90 % sparsity", 0.95: "At 95 % sparsity"},
    "questions_lead": "{level}, with input from outside at every step. A pass needs a median gain of at least 2 % and "
                      "p < 0.05, for both energy and ELP.",
    "columns": {"question": "Question", "energy": "Energy gain", "elp": "ELP gain", "better": "Patients better",
                "p": "p, energy", "p_elp": "p, ELP", "result": "Result"},
    "pass": "Pass",
    "fail": "Fail",
    "question": {
        "Q1": "Q1. Does Mt-KaHyPar beat the simple rule when input comes from outside?",
        "Q2": "Q2. Does the loop beat Mt-KaHyPar, best of 5?",
        "Q3": "Q3. Does it beat the layout-aware mode of Mt-KaHyPar, best of 5?",
        "Q4a": "Q4. Does it do better than our version of EdgeMap?",
        "Q4b": "Q4. Does it do better than our version of the overlap paper?",
        "Q5": "Q5. Do the distances matter, or only the extra search?",
        "Q6": "Q6. Does it beat the best of all others, picked per network?",
        "Q7": "Q7. Does sending on change save energy?",
    },
    "p_note": "Wilcoxon signed-rank test over the 17 patients, with Holm correction over the 4 sparsity levels.",
    "second": "A second task",
    "second_lead": f"The {N['older']} networks of the earlier notebooks, {N['older_motor']} of them for motor imagery, with "
                   f"input on the chip. The loop used less energy than the best of the other methods on {N['older_better']} of "
                   f"them, including all {N['older_motor']} motor imagery networks, and tied on {N['older_tied']}. They "
                   f"had been used before, so this is a check and not the main result.",
    "second_columns": {"network": "Network", "loop": "Loop against simple rule", "other": "Best other against simple rule",
                       "gap": "Loop against best other", "result": "Result"},
    "second_result": {True: "Lower", False: "Tied"},
    "failed": "What did not work",
    "failed_items": (
        "The first greedy method reached only about a third of the gain of Mt-KaHyPar at 90 and 95 % sparsity.",
        "Mt-KaHyPar alone adds nothing measurable on dense networks with outside input.",
        "Our versions of the two published pipelines are not the original tools. They say nothing certain about the originals.",
        "The layout-aware mode of Mt-KaHyPar crashed in 6 of about 1,000 calls and was too slow for the three largest "
        "older networks. It is not in this app.",
    ),
    "sources": "Where every number comes from",
    "sources_lead": "Every headline number in this app is recalculated from these tables by a test.",
    "source_columns": ("Number", "What it says", "File", "How it is calculated"),
    "source_of": "Source of the number you clicked",
    "notebook": "Open notebook 15",
    "data": "Open the tables",
}

SOURCES = {
    "saving": (f"{N['saving']} %", "Pruning to 90 % and the hop-aware loop, against dense with the simple rule",
               "stacked_savings.csv", f"1 - energy_hop_loop / dense energy_simple_rule. Mean over 3 seeds, median over "
               f"{N['patients']} patients. Range {N['saving_low']} to {N['saving_high']} %."),
    "auc": (f"{N['auc_pruned']:.3f} and {N['auc_dense']:.3f}", "Mean test AUC at 90 % sparsity, and dense",
            "stacked_savings.csv", f"Mean of test_auc over the {N['auc_patients']} patients with at least 5 seizure windows."),
    "firing": (f"{N['saving_same_firing']} %", "The saving if pruned networks fired as often as dense ones",
               "stacked_savings.csv", f"Like the {N['saving']} %, but with the column energy_hop_loop_dense_firing."),
    "better": (f"{N['kahypar_better']} of {N['patients']}", "Patients with less energy than the best of 5 Mt-KaHyPar runs",
               "benchmark_answers.csv", f"Q2, patients_better. The median gain is {N['kahypar_low']} to "
               f"{N['kahypar_high']} % over the four levels."),
    "simple": (f"{N['simple_dense']} / {N['simple_75']} / {N['simple_90']} / {N['simple_95']} %",
               "Less energy than the simple rule at dense / 75 / 90 / 95 %", "benchmark_runs.csv",
               f"Energy of the hop-aware loop against the simple rule. Mean over 3 seeds, median over {N['patients']} "
               f"patients."),
    "control": (f"{N['control_low']} to {N['control_high']} %", "Less energy than the same loop without distances",
                "benchmark_answers.csv", "Q5, energy_gain over the four levels."),
    "change": (f"{N['change_low']} to {N['change_high']} %", "Further saving from sending input on change",
               "benchmark_answers.csv", "Q7, energy_gain over the four levels."),
    "older": (f"{N['older_better']} of {N['older']}", "Older networks with less energy than the best other method",
              "benchmark_14_networks.csv", f"Mean over 3 seeds. Tied on {N['older_tied']}."),
    "seconds": (f"About {N['seconds']} s", "Time of the loop per network, on a 2-core Colab CPU", "benchmark_runs.csv",
                "Median of seconds, with its starting points."),
}

# ------------------------------------------------------------------ Method

METHOD_PAGE = {
    "title": "How it works",
    "one_message": "One message per core, not per connection",
    "one_message_text": "A neuron sends the same spike to all its targets. If five targets share a core, the chip needs one "
                        "message, not five. So the network is treated as a hypergraph: one group for every sending neuron, "
                        "weighted by how often it fires.",
    "per_connection": "Counting connections",
    "per_core": "Counting messages",
    "messages": "{n} messages",
    "again": "Send another spike",
    "loop": "The hop-aware loop",
    "loop_steps": (
        "Start from three mappings: the simple rule, the greedy method and Mt-KaHyPar.",
        "Move neurons between cores, using the real distances between the placed cores.",
        "Place the cores again.",
        "Repeat for four rounds, and keep the mapping with the lowest energy.",
    ),
    "loop_text": "Most tools reduce how many messages are sent. The loop also reduces how far they travel. The steps are known. "
                 "The work here is combining them, testing them fairly and turning them into a tool.",
    "cost": "What a message costs",
    "cost_text": "A message passes one router at every core on its way, and one link between two cores. Over *d* hops it costs",
    "cost_formula": "d × (router + link) + router",
    "cost_constants": "with 1.7 pJ for a router and 3.5 pJ for a link. Time works the same way, with 2.1 ns and 5.3 ns.",
    "cost_example": "So a message over 2 hops costs 2 × (1.7 + 3.5) + 1.7 = **12.1 pJ**.",
    "cost_total": "The energy of a mapping is the sum over all messages in one time step. ELP is that energy times the average "
                  "latency. Energy comes first in this app, because ELP can look better when cheap extra messages are added.",
    "limits": "Limits",
    "limits_lead": "This is a mapping study that uses EEG networks. Keep these limits in mind.",
    "links": "Links",
    "link_list": (
        ("The study, with all notebooks and results", STUDY_REPO),
        ("SNN Mapping Explorer, a replay of one EEG recording on a chip", EXPLORER),
    ),
    "references": "References",
    "reference_list": (
        "M. Ronzani and C. Silvano, [A case for hypergraphs to model and map SNNs on neuromorphic hardware]"
        "(https://arxiv.org/abs/2601.16118), arXiv:2601.16118, 2026. The hypergraph model and the cost constants.",
        "J. Xue et al., EdgeMap: an optimized mapping toolchain for spiking neural network in edge computing, "
        "Sensors 23(14):6548, 2023. The basis of our version of EdgeMap.",
        "[Mt-KaHyPar](https://github.com/kahypar/mt-kahypar), the hypergraph partitioner.",
    ),
    "data": "Data",
    "data_list": (
        "Seizure networks were trained on the [CHB-MIT Scalp EEG Database](https://doi.org/10.13026/C2K01R) by A. Shoeb and "
        "J. Guttag, PhysioNet, Open Data Commons Attribution License v1.0.",
        "Motor imagery networks were trained on [BNCI 2014-001](https://www.bnci-horizon-2020.eu/database/data-sets) (BCI "
        "Competition IV, data set 2a), Graz University of Technology, CC BY-ND 4.0.",
        "The example files hold connection patterns and firing rates. They hold no trained weights. The only EEG in this app is "
        "one 8-second window of patient chb01 on the Design page, as spike levels.",
    ),
    "authors": "Authors of the study",
    "authors_text": "Rishav Singh and Dr. Sarika Patil, Department of Electrical and Electronics Engineering, "
                    "Dr. Vishwanath Karad MIT World Peace University, Pune, India.",
}

LIMITS = MODEL_LIMITS

__all__ = ["SIMULATED", "LIMITS", "NUMBERS", "AVOID"]
