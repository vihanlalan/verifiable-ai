# FedVerify 2.0: 5-minute demo script

One screen per minute. "Click" lines are what the person at the laptop does. "Say" lines are spoken. Before the talk, start the backend and frontend and open http://localhost:5173. Then on Screen 4 press "Deploy contracts" and "Register 4 partners" once, so the live steps don't wait on setup.

Presenter for each minute: [fill in names].

## Minute 1. The big picture (Screen 1)

Click: stay on the top of the page, then click "Peer filter" in the flow map.

Say: Five hospitals want to train one handwriting model without sharing their data. That works, but the server only ever sees each hospital's update, so it has no idea whether the update came from honest training. One bad hospital can poison the model, and if it scales its update 50 times it can take over the average.

Say: Every update in FedVerify goes through three checks before it's allowed into the model. Tier 1 asks whether the math is real. Tier 2 asks whether the update is pulling the model somewhere nobody else is. Tier 3 records the decision on a blockchain, where nobody can quietly rewrite it.

Click: "Replay the recorded run".

Say: This is our real 5-round run. Hospital 4 behaves for four rounds, then in round 5 it flips 3s to 7s and shouts 50 times louder. It scores 42.15 against a cut-off of 5.68, so it's dropped, and accuracy still ends at 94.94%. We also want to point out rounds 1 to 4. Our filter dropped Hospital 0 there, and Hospital 0 was honest. Its data was just unusual. That false alarm is the exact problem Tier 2 is designed around, and we haven't fully solved it.

## Minute 2. The receipt check (Screen 2)

Click: "Fake-math cheater", then "Run both checks live".

Say: A full zero-knowledge proof of one tiny training step took 23 seconds in our benchmark. Our fast check, Tensor-SumCheck, does its job in about 3 milliseconds with no trusted setup. It rejects this cheater because a real training step over 4 samples can only produce an update of rank 4, and this one has rank 32.

Click: "Sneaky label poisoner", then run again.

Say: Here's the important part. This client lied about its labels but did the math honestly, so both checks pass, and that's the correct answer. A proof of computation can't tell you whether the data was true. That's why Tier 2 exists.

## Minute 3. The peer filter (Screen 3)

Click: drag the loudness slider from 1 to 100.

Say: The usual way to spot an outlier is to compare it to the average and the spread. The attacker is part of both, though, so the louder it shouts, the more it stretches the ruler. With six clients its score can never pass 2.04, which is below the alarm. We use the median instead, and one wild value can't move a median.

Click: scroll to the false-alarm bars.

Say: Across 175 training runs, a standard SVD filter kicked out 35.6% of honest clients with unusual data. DW-SVD brings that down to 7.5%.

Click: scroll to the scorecard and point at the DW-SVD backdoor cell.

Say: We're showing every defense, not only ours. Against a subtle backdoor, DW-SVD lets the attack through 59.6% of the time on average, and Bulyan does far better at 1.8%. So DW-SVD is the right pick for protecting diverse honest clients, not for every attack.

## Minute 4. The blockchain judge (Screen 4)

Click: "Submit a real proof", then "Submit a tampered proof".

Say: The contract checks the proof itself on an Ethereum virtual machine. The real one is accepted for about 388 thousand gas, and the tampered one is refused, so nothing gets recorded.

Click: "Slash" on Partner 4, then click Version 3 in the history chain.

Say: A caught cheater loses its deposit. Every model version is chained by hash, so if someone edits version 3, every link after it breaks. We can also prove a single weight on-chain for around 40 thousand gas instead of storing the whole model. On Ethereum mainnet a full proof check costs about 29 dollars, so a layer-2 rollup at around 14 cents is where this would really run.

## Minute 5. The safety inspector (Screen 5)

Click: "Inspect all 3 critical functions" (takes a minute or two, so start it while talking).

Say: The judge is only as safe as its compiled code. Compilers rewrite code, especially with optimization on, so we don't audit the source. We read the bytecode and prove that every path to a storage write passes the security check first.

Say: To show the inspector isn't a rubber stamp, we delete each security check on purpose. It catches the missing check in all 6 cases, optimizer off and on.

Say: To sum up, Tier 1 catches fake math in milliseconds, Tier 2 catches what fake math can't, and Tier 3 makes the result public and costly to cheat. We've shown where each one falls short too.

## Likely questions


Q: Does the blockchain re-check the SVD?
A: No. The server computes the Tier-2 decision and passes the score to the contract. Each round now logs a SHA-256 fingerprint of the exact statistics, so anyone with the same updates can recompute it, but the contract itself doesn't.

Q: Does the rank check work in your real training rounds?
A: Not at this model size. The declared samples times epochs is bigger than the 64 to 128 layer width, so the bound doesn't bind there. It binds in the small circuit and in the wide-layer sweep.

Q: Why only 5 seeds and one attacker?
A: Compute time. The 175 runs took hours on CPU. We haven't run f = 2 or 3, or the gray-box and white-box attackers, in the grid yet.

Q: Is the 175-run grid real FEMNIST?
A: It uses synthetic writer profiles built to match FEMNIST statistics. Only the 5-round pipeline run uses real writer identities.

Q: Does the inspector work with --via-ir?
A: Not yet. Under via-IR the compiler's source map points every branch at the whole contract, so our tool can't find the gate. That needs a different way of locating it. [Decide before the talk whether Table 1's via-IR rows stay in the paper.]

If a live step stalls, switch to the backup screenshots in [folder] and keep talking.
