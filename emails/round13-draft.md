# Round 13 email: Le Minh's draft (as pasted in chat 2026-12-08, before the last review)

The email was SENT by Le Minh on 2026-12-08. The sent text is now in the Google Doc log (last entry as of
2026-12-08); use the log, not this file, for "what the professor has seen". Of the review fixes listed at the end,
only 1 (step 1 verdict "objective") and part of 11 (step 3 names panels a and b) are in the sent text. The draft says the discovery figure
(`figures/round13/fig_discovery.png`) is attached.

Sheet linked in the email: Report 13 tables, ID `1q1xZtPGmilPaIDDNeFyWE8sxbseTjiWHQv_A0nZSin8`, tabs "Step 1",
"Step 2", "Step 4".

---

1. PPO (E1 start, entropy bonus 0.003), two rewards type (own and group), 4 cells (setting I, 0.5 v_dom)
The group reward leaves E1 in 15/16 runs. It keeps pre-emption less often than own reward (1/16 vs 7/16, 1/32 vs
11/32 over both bonus levels). The bonus did act: Over the last 20 updates, policy entropy was 0.018-0.104 (own) and
0.014-0.127 (group), against 0.007-0.067 (own) and 0.007-0.063 (group) without it. At the start, P(rotate) was 0.88
for a case-free community at high N. So PPO tried those states and dropped them.
PPO on the evaluation runs: Every pick is below E1, and all 8 intervals are below zero. It plays about like m1 (6/8
intervals include zero). The bonus helps the group-reward picks: +256 and +94 over the picks without bonus, interval
above zero (but it does not bring them to E1).
PPO cannot keep pre-emption:
- Pre-emption works like insurance: the cost is immediate, and it falls on the community that rotates: fewers
  contacts today and some trust spent. The benefit is the outbreak that does not happen, days later. 83-91% of its
  gain goes to the other 7 communities.
- With its own payoff, a community barely sees the benefits: the benefit to itself is 4-9 per run, 0.016-0.035 of
  the run-to-run noise.
- The group reward counts the benefit to others, yet it keeps pre-emption less often: In the check, the group payoff
  shows pre-emption's value 1.4–2.3 times more clearly per run than the own payoff. The signal grows 6-11 times, the
  noise 4-5 times. But the check holds the other 7 communities fixed at E1. In training, all 8 communities draw their
  actions at once. So each community's group return also moves with the other 7 communities' random choices and
  their outbreaks. The learner cannot tell which community's choice caused the result (a credit assignment problem).
So the benefit is too small, too late, and too shared for this learner to separate the noise.

2. E3 on 2 new networks (ring and uniform)
E3 fails on both new networks. The best earlier rule at 0.75 v_dom is rule m in all 8 cells. On the uniform network
it is E1 in all 4 setting I cells and rule m in 3/4 setting II cells. At 0.5 v_dom, E3 is below the best earlier rule
on every network: interval below zero in 5/8 cells in 8x25, 3/8 cells on the ring, and 4/8 on the uniform network.
I compared 15 E3 rules with m1 at 0.75 v_dom: With true counts (Setting I): uniform network lies between the ring and
8x25. With detected counts (Setting II): no E3 rule beats m1 on either new networks. On the ring, no E3 rule beats m1
in either setting.
On 8x25: E3's gains come from three things: it rotates less than m1, keeps more Followers, and has fewer infections
in every cell. On the ring: the first two remain, but the infection saving is gone: about 0 in Setting I, 2-19 more
infected person-days in Setting II. On the uniform network: E3 saves 12-16 person-days in 3/4 cells (8x25: 25-37) in
setting I. In setting II, the picks behave almost like m1.
Pre-emption (E1) on the new networks: in Setting I: pre-emption pays on 8x25 and on the uniform network (4/4 cells)
but not on the ring (1/4); in setting II: pre-emption adds little on any network. The case-count rule on new
networks: best m rule is ahead of pure Nash in 20/20 worlds on 32 cells.
PPO on the ring: in the last report, PPO led to E3. I trained it again on the ring, and it finds nothing here. At
0.75 v_dom, it plays about like m1.

3. I'm attaching the discovery figure below.

4. Why E3 waits: I made one community with 1-2 cases rotate or wait on one day, with everything else the same, and
measured its infections over the next 14 days. On 8×25 with true counts, one extra rotation saves it 0.4-0.6
infected person-days when neighbor pressure is low, and about 0 when it is high. At high pressure about half of its
members already stay home (pure Nash responds to the infected share of the whole network), so the rotation removes
few contacts. With detected counts the drop goes the same way but is not significant. On the ring, a rotation at
high pressure still saves about 0.4 person-days, so waiting gives up protection there. On the uniform network, at
8×25's pressure, it saves about 0, so this does not explain E3's failure there.

---

## Review given in chat just before sending (main session, 2026-12-08); unknown which were applied

Content (numbers all match Report 13):
1. Step 1 did not state the verdict of the professor's test: "PPO leaves E1, so the problem is the objective, not
   exploration".
2. "The bonus did act ... So PPO tried those states" mixes two points: the states were tried because of the E1 start
   (P = 0.88), not the bonus.
3. The 83-91% and 4-9 numbers had no source (Round 12 check without learning; the professor has not seen it).
4. "The learner cannot tell" -> "may not be able to tell", plus "This is our reading, not a measurement".
5. "days later" and "too late" were not measured.
6. Step 2 did not give the fixed test's numbers (1 of 8 cells on each network, 5 needed; 8x25 7) or what the uniform
   control showed (number / size of communities, not locality); the uniform network was not introduced.
7. "The best earlier rule at 0.75 v_dom is rule m in all 8 cells" is true on the ring only.
8. "uniform lies between" had no numbers (3 of 15 E3 rules beat m1 there, the validation pick misses them).
9. Pre-emption sentence: missing "at 0.5 v_dom" and the locality insight (ring and uniform differ only in where the
   outside links go).
10. D-d: say plainly that the RL claim is narrower (PPO's candidate rule held on its own network only).
11. The figure needs a caption.
Typos: "fewers", "two rewards type".

Sheet slips seen 2026-12-08 after sending (still there when checked):
- Step 1: lambda 0.025 shows as "25" in both tables (Vietnamese locale); title "WORTHINESS OF EACH COMMUNITY'S
  PRE-EMPTION" has no note on how it was measured.
- Step 2, "Difference between m1 and E3": 8x25 setting I lambda 0 reads 386; the correct value is +368 (Report 12, 3c).
- Step 2, PPO-on-the-ring table: no title; its "Ring's best rule" is the validation pick WITH E3 (Report 13, step 2).
- Step 4: only the 8x25 table; the three-network table (Report 13, 4b) behind the ring / uniform sentence is missing.
- Positive numbers lost their "+" sign (Sheets parsing).
