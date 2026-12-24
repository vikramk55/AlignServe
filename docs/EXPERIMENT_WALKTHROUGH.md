# Experiment walkthrough

## 1. Confirm the operating profile

Run setup and startup using the same profile. The small profile loads one model; full loads both. When full is running, all five strategies are enabled. The feedback-trained reward head remains unavailable until trained. Training needs 12 distinct usable opted-in prompt histories. These are data/model prerequisites, not arbitrary interface restrictions.

## 2. Test candidate selection

1. Select Conversation + inference trace, Original trained reward, 135M baseline, and a 48-token cap.
2. Enter: **Why does ice float on water?** Generate a response. Inspect the single candidate, reward score, total tokens, time, and throughput.
3. Select New conversation. Change only the strategy to Reward rejection (135M), set threshold to 10, and submit the exact same prompt. Inspect both candidates if the first score triggers rejection. Verify that the selected candidate has the highest displayed reward and the total tokens include both generations.
4. Repeat using threshold -10. A single candidate is expected when its score meets that threshold. These two extremes exercise branches; they do not calibrate an optimal threshold.
5. Open Matched baseline comparison and Session policy metrics. Compare added time/tokens and the change in the learned score. A zero reward delta is a valid result.

For Full profile, test 360M baseline, Alternating model blend (three turns: 135M, 360M, 135M), and Adaptive escalation with thresholds 10 and -10. Verify the model identity, extra candidates and costs in the trace.

## 3. Collect preferences and fit a reward head

1. Select Collect preferences, then explicitly opt in to local storage. Enter a neutral prompt; compare the two responses without model identity or reward scores. Select the one that is more helpful, accurate and relevant. Use Tie if neither has a clear advantage.
2. Start a new conversation and use a different prompt for each group. Example topics: explain a rainbow, plan a study session, compare a bicycle and a bus, describe how plants make food, suggest a beginner hobby, explain a compass, plan a simple picnic, explain a battery, describe a library, explain a lever, suggest a way to organize notes, explain why seasons change. Add more prompts as necessary; ties, identical and empty responses don't qualify.
3. Once progress reaches 12/12, select Train candidate reward head. Wait for completion; the table and epoch-loss chart display actual fit/validation/holdout measurements. The original head remains unchanged.
4. In a new conversation choose Feedback-trained candidate and compare response selection with the original head. Use a fresh prompt not used for training. Do not promote a candidate just because training loss decreases.

A 12-group split is a smoke-scale experiment, not statistically conclusive validation. Repeated tuning on the same holdout invalidates its independence. Public preference replay, described in README, uses existing human labels rather than invented user activity.

## 4. Read the measured evidence

Open the Measured research link at the top of the workbench, or open `docs/index.html` directly. The historical report presents the recorded reward, post-training, cache/quantization, routing and feedback experiment metrics. A confidence interval that crosses zero does not establish an improvement. Learned reward is not equivalent to accuracy, engagement or retention.

For fresh local measurements, use the CLI experiments described in README and build a separate report:

```powershell
.\.venv\Scripts\python.exe -m scripts.build_results --source local_runs
Start-Process local_runs/report.html
```

For a fresh offline training/benchmark run use `--source runs`. For public preference replay use `--source replay_runs`. The chosen source must contain actual measurement JSON files. Missing metrics are omitted; no prior results are silently merged. GitHub Pages displays the checked-in historical report with no Python or API key.
