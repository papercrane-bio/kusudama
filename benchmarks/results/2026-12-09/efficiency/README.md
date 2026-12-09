# PaperCrane efficiency on TxBench-PP

The first comparison produced the same eight passes and four misses on all twelve released examples. Setting a 24-turn budget reduced gross tokens and estimated cost on every example. In a fresh paired run, the default earned 8/12 clean passes and the 24-turn configuration earned 7/12. Gross token use fell 47.92%. Estimated cost fell 29.87%. The fresh run missed the prespecified test for claiming lower resource use at preserved accuracy.

Across both comparisons, the wrapper used fewer gross tokens in 24/24 task pairs and cost less in 23/24. Ten released task IDs also appear in the publisher’s ranked export. On those ten, both configurations passed 6/10 in each study, with identical pass/fail outcomes in all 20 pairs. Gross tokens on that overlap fell from 6,000,365 to 2,903,206 (51.62%). The single-cell specificity example accounted for the extra miss in the fresh twelve-task run. Its ID falls outside the ranked export. This overlap analysis followed the trials. It covers ten of the 100 ranked tasks. [Paired measurements](comparison.csv)

| Study | Configuration | Grader passes | Clean passes | Gross tokens | Estimated cost | Reported turns | Mean time |
|---|---|---:|---:|---:|---:|---:|---:|
| First comparison | Default | 8/12 | 8/12 | 3,549,348 | $5.7075 | 114 | 91.22 s |
| First comparison | 24 turns | 8/12 | 8/12 | 1,605,564 | $3.5297 | 95 | 61.65 s |
| Fresh paired run | Default | 8/12 | 8/12 | 3,287,452 | $4.7796 | 108 | 70.56 s |
| Fresh paired run | 24 turns | 7/12 | 7/12 | 1,712,117 | $3.3519 | 103 | 65.09 s |

Both configurations requested Claude Opus 5.5 at high effort through PaperCrane’s native Claude Code runner. Grader passes use Latch’s answer checks. A clean pass also requires an intact dataset, an available tool audit, successful completion and the requested model throughout. All resource totals include failed attempts. Gross tokens count new input, cache reads, cache writes and output. Costs are provider estimates.

In the first comparison, 10/12 attempts in each configuration used only the requested model. Those were the same ten tasks. Both configurations passed eight of them, and gross tokens fell from 2,245,755 to 1,036,501. In the fresh run, the corresponding model counts were 9/12 for default and 10/12 for the 24-turn configuration. Each task ran once per configuration per study. The first study reused earlier control runs. The second scheduled both configurations anew in a fixed, interleaved order. [Comparison table](comparison.csv) · [Paired counts](pair-counts.csv)

![Gross tokens and clean pass outcomes on each released task in the fresh comparison](replicated-task-comparison.png)

The configuration narrows the advertised tools and asks the model to combine related calculations and return its answer promptly. In the first comparison all twelve 24-turn sessions finished normally, using at most 20 reported turns. Of the 1,943,784 tokens saved, 1,783,539 were cache reads. The experiment tested these changes together. Cached-token savings measure reduced repeated input processing. Hardware compute was unmeasured.

An eight-turn trial on eight additional released examples reduced gross tokens by 64.08% and lowered clean passes from 5/8 to 4/8. In the earlier pilot on four released and four new quantitative tasks, the eight-turn configuration passed 13/16 against 14/16. One timeout left the pilot’s total token use and cost unknown. [Operator instructions](OPERATOR.md)

The leaderboard ranks configurations by score and reports cost, tokens and turns separately. Official placement depends on the operator’s held-back run and publication. [Published leaderboard](https://benchmarks.bio/txbench) · [Publisher’s examples](https://github.com/latchbio/txbench-pp)
