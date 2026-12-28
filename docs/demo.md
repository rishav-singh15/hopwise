# Three-minute demo

| Time | Do | Say |
|---|---|---|
| 0:00 | Home | "Brain-like chips have many small cores. Messages between cores cost energy, so where you put each neuron matters." |
| 0:25 | Map, press **Run live** | "This is a real trained network. The simple rule fills cores layer by layer." |
| 0:50 | Hover one neuron, read the line under the chip | "Twelve targets on four cores need four messages, not twelve. That is why I use a hypergraph." |
| 1:10 | Tick **All links**, press **Replay** | "Most tools reduce how many messages are sent. Mine also reduces how far they travel." |
| 1:40 | Evidence | "I tuned on 6 patients and tested on 17 others. It was better than Mt-KaHyPar for all 17." |
| 2:10 | Design | "Pruning plus mapping gives 73 % less modelled energy, with almost the same accuracy. Part of that is because pruned networks fire less." |
| 2:35 | Method, limits | "This is a cost model, not a chip. Next I would test it on real hardware." |

If there is time, let them try **Can you beat it?** on the Map page.

**Backup.** Record the demo as a video, and keep the app ready on the laptop. It runs without internet:
`streamlit run app/main.py`.

## Likely questions

**Is it measured on hardware?** No. It uses published cost constants. The ranking of the methods is the main result.

**How much of the 73 % is your mapping?** Pruning takes 100 down to 44, and the loop takes 44 down to 27. Almost all of the
first step is lower activity: the pruned networks send about 60 % fewer spikes. With the firing rates of the dense networks,
both steps together would save 35 %. On the same pruned network, the mapping alone saves 37 % against the simple rule.

**Did you invent this?** The steps are known. My work is combining them, testing them fairly and turning them into a tool.

**Why not just use Mt-KaHyPar?** Its normal mode counts messages, not how far they travel. Its layout-aware mode does
consider distance, but my loop used 13 to 35 % less energy than it here. That mode aims at a slightly different cost.

**Is the comparison fair?** Same time scale, tuning patients kept apart, rules written first. My loop optimises exactly the
cost that is reported, and I say so.

**What about congestion?** Not modelled. That is the first thing I would add.

**Does it scale?** Tested to about 3,600 neurons. Real chips hold far more, so larger networks need a multi-level version.
