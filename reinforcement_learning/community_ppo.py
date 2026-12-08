"""Round 12, step 1: a neural per-community policy trained with PPO, from the neutral start.

Wayne (Round 12): "Make the learner stronger, for example a neural policy
shared across communities trained with PPO. From the neutral start, it should
at least match the best rule in all 8 cells. ... If the learner cannot recover
the rule on its own, the later comparisons will not mean much."

Same task as community_rl.py (Round 11, step 3): every morning, for each of the
8 communities, choose rotation or pure Nash. Same information in step 1 (D2):
the community's infected count that morning and its follow rate yesterday, now
as continuous inputs instead of a 6 x 6 table. Same runs (D4): training
episodes from SeedSequence([6060, ...]) on the 20 training worlds (the very
episodes the Round 11 REINFORCE saw), the pick on the 500 validation runs, the
score on the 20 x 50 eval runs.

What changes is the learner. From the neutral start, Round 11's REINFORCE fell
274 and 364 behind m2 because:
  1. its baseline depended only on the day, so the advantage of one decision
     was mostly the noise of a 120-day return (sd 2000-4000 per run);
  2. every batch was used for one step and thrown away;
  3. each of the 36 table cells learned on its own, so rare cells barely moved.
PPO answers these with a learned value function (the critic), advantages over
a shorter credit window, several clipped passes over each batch, and one small
network shared by all states.

The file is built one piece at a time (Round 12 checklist in STATE.md). It is
pure numpy (D1): the networks are tiny, so the gradients are written by hand.
"""

import argparse
import csv
import glob
import re
import time
from pathlib import Path

import numpy as np

from network_communities import NETWORKS
from reinforcement_learning.community_rl import (DAYS, OUT, TRAIN_ROOT, cell_tag, community_policy_trajectory,
                                                 community_rewards)
from reinforcement_learning.rl_recommender import RULE_E1_MIN_CASES, RULE_E1_NEIGHBOR
from reinforcement_learning.run_community_rules import BETA, C, GAMMA, L_DAY, N_WORLDS, world_and_seeds


def init_mlp(n_inputs, n_hidden, rng, zero_output=True):
    """Parameters of a network with one hidden tanh layer and one output per input row.

    out(x) = tanh(x W1 + b1) . w2 + b2.
    The same shape serves both networks of PPO: the policy, whose output is the
    logit of P(rotate), and the critic, whose output is the value of a state.

    Every parameter is a numpy array (b2 is 0-d), so code that loops over the
    parameters (Adam, the gradient check) treats them all the same way.

    W1 is drawn N(0, 1 / n_inputs), so the hidden pre-activations start at
    order 1, where tanh is neither flat (saturated) nor just linear. b1 starts
    at 0. zero_output=True sets w2 = 0 and b2 = 0, so the output is exactly 0
    for every input: for the policy, P(rotate) = sigmoid(0) = 1/2 in every
    state. This is the neutral start, the network analog of theta = 0 in
    Round 11: no rule is built in. Seeds still differ through W1.
    """
    W1 = rng.normal(0.0, 1.0 / np.sqrt(n_inputs), size=(n_inputs, n_hidden))
    if zero_output:
        w2 = np.zeros(n_hidden)
    else:
        w2 = rng.normal(0.0, 1.0 / np.sqrt(n_hidden), size=n_hidden)
    return {"W1": W1, "b1": np.zeros(n_hidden), "w2": w2, "b2": np.array(0.0)}


def mlp_forward(params, x):
    """Outputs (n,) for inputs x (n, n_inputs), and the cache that mlp_backward needs.

    The cache keeps x and the hidden activations h = tanh(x W1 + b1). Every
    gradient is built from these two, so the backward pass does not recompute
    the forward pass.
    """
    x = np.atleast_2d(np.asarray(x, dtype=float))
    h = np.tanh(x @ params["W1"] + params["b1"])            # (n, n_hidden)
    out = h @ params["w2"] + params["b2"]                   # (n,)
    return out, (x, h)


def mlp_backward(params, cache, d_out):
    """Gradients of sum_i d_out[i] * out[i] with respect to every parameter (same keys and shapes).

    Why this form: PPO's losses are sums over decisions, loss = sum_i l_i(out_i),
    so by the chain rule
        d loss / d param = sum_i (d l_i / d out_i) * (d out_i / d param).
    The caller computes d_out[i] = d l_i / d out_i (for the policy from the
    clipped objective, for the critic from the squared error). This function
    only pushes d_out back through the network, so one function serves both.

    Chain rule, one layer at a time (n samples, H hidden units, z = x W1 + b1):
        out = h w2 + b2   ->  d w2 = h^T d_out          d b2 = sum of d_out
        h = tanh(z)       ->  d h  = d_out w2^T  (outer product, (n, H))
                              d z  = d h * tanh'(z)  (elementwise)
        z = x W1 + b1     ->  d W1 = x^T d z           d b1 = column sums of d z
    """
    x, h = cache
    d_out = np.asarray(d_out, dtype=float)                 # (n,)
    d_w2 = h.T @ d_out                                      # (H,)
    d_b2 = d_out.sum()
    d_h = np.outer(d_out, params["w2"])                     # (n, H)
    # Fill `...`: d_z, shape (n, H). It is d_h times tanh'(z), elementwise.
    # tanh'(z) = 1 - tanh(z)^2, and tanh(z) is already in the cache as h,
    # so z itself is not needed.
    d_z = d_h * (1 - h**2)
    # Fill `...`: d_W1, shape (n_inputs, H), the same shape as W1. It sums,
    # over the n samples, the outer product of sample i's input row and
    # sample i's row of d_z; one matrix product does this sum.
    d_W1 = x.T @ d_z
    d_b1 = d_z.sum(axis=0)                                  # (H,)
    return {"W1": d_W1, "b1": d_b1, "w2": d_w2, "b2": np.array(d_b2)}


def gae_advantages(rewards, values, lam, gamma=1.0):
    """GAE advantages and critic targets for every community; both arrays (days, n_communities).

    rewards[t, j]: the total payoff of community j's members on day t
    (community_rewards in community_rl.py). values[t, j]: the critic's value of
    community j's state on the morning of day t. Local credit, as in Round 11:
    community j's decisions are judged only by community j's own payoffs, so
    each column is computed on its own.

    One-step error (TD error):  delta_t = r_t + gamma V_{t+1} - V_t,
    with V = 0 after the last day: the run ends on day 120 and nothing follows.
    GAE:  A_t = delta_t + (gamma lam) delta_{t+1} + (gamma lam)^2 delta_{t+2} + ...
              = delta_t + gamma lam A_{t+1}     (computed backward from the last day)

    lam sets the credit window:
      lam = 1  A_t = (return-to-go) - V_t: the Round 11 REINFORCE advantage with
               the critic as baseline. Unbiased, but it carries the noise of
               every remaining day.
      lam = 0  A_t = delta_t: one real day plus the critic's guess for the rest.
               Little noise, but biased when the critic is wrong.
      between  day t+k gets weight lam^k (at 0.95 the weight halves after about
               14 days; the mean window is 1 / (1 - lam) = 20 days).
    gamma = 1 because the objective is the undiscounted 120-day total.

    Critic target: A_t + V_t (the lambda-return), the value the critic is moved toward.
    """
    rewards = np.asarray(rewards, dtype=float)
    values = np.asarray(values, dtype=float)
    # V_{t+1} for every day: the next row of values, and 0 after the last day.
    next_values = np.vstack([values[1:], np.zeros((1, values.shape[1]))])
    # Fill `...`: deltas, shape (days, n_communities), the TD error of every
    # day and community at once (the delta_t formula in the docstring).
    deltas = rewards + gamma * next_values - values
    advantages = np.zeros_like(deltas)
    running = np.zeros(deltas.shape[1])                     # A_{t+1}: 0 after the last day
    for t in range(len(deltas) - 1, -1, -1):
        # Fill `...`: A_t of every community, from deltas[t] and A_{t+1}
        # (held in running), with the recursion in the docstring.
        running = deltas[t] + gamma * lam * running
        advantages[t] = running
    return advantages, advantages + values


def sigmoid(x):
    """P(rotate) from a logit. The tanh form never overflows, even for very large |x|."""
    return 0.5 * (1.0 + np.tanh(0.5 * np.asarray(x, dtype=float)))


def bernoulli_log_prob(logits, actions):
    """log P(action) for 0/1 actions (1 = rotate) when P(rotate) = sigmoid(logit).

    log sigmoid(x) = x - log(1 + e^x) and log(1 - sigmoid(x)) = -log(1 + e^x), so
    both cases are a * x - log(1 + e^x). np.logaddexp(0, x) = log(1 + e^x)
    without overflow. The rollout stores these values for the actions it
    played (the "old" log-probabilities); the loss below recomputes them under
    the current network.
    """
    logits = np.asarray(logits, dtype=float)
    return np.asarray(actions, dtype=float) * logits - np.logaddexp(0.0, logits)


def ppo_policy_loss(logits, actions, old_log_probs, advantages, clip=0.2, entropy_coef=0.0):
    """Clipped PPO loss of a batch of rotate / pure-Nash decisions; returns (loss, d_logits, stats).

    logits: the CURRENT policy network's outputs for the batch's states, (n,).
    actions (0/1), old_log_probs (log P of the action under the policy that
    played it) and advantages (from gae_advantages, normalized by the caller)
    come from the rollout, all (n,).

    The ratio r_i = P_new(a_i) / P_old(a_i) says how much more (r > 1) or less
    (r < 1) likely decision i has become since the rollout. PPO maximizes
        mean_i  min(r_i A_i, clip(r_i, 1 - clip, 1 + clip) A_i)  +  entropy_coef * mean_i H_i.
    Why the min and the clip: the batch is reused for several passes, but its
    advantages are only trustworthy for a policy close to the one that played
    it. Once a good decision (A > 0) has become 1 + clip times as likely, or a
    bad one (A < 0) 1 - clip times as likely, the clipped term wins the min and
    is constant, so that decision stops pushing. A change in the wrong
    direction is never clipped: the min keeps the unclipped term there, so the
    gradient can undo it. The batch can therefore not move the policy far in
    one update, which is what Round 11's plain steps on 120-day noise lacked.
    H_i is the entropy of the Bernoulli choice; a small bonus keeps the policy
    from turning deterministic before it has seen enough.

    Returns loss = -(objective) (Adam minimizes), d_logits = d loss / d logits
    (n,), which mlp_backward pushes into the network, and stats:
    clip_fraction (share with |r - 1| > clip), approx_kl (mean of
    (r - 1) - log r, >= 0) and entropy (mean H), for the training log.
    """
    logits = np.asarray(logits, dtype=float)
    actions = np.asarray(actions, dtype=float)
    advantages = np.asarray(advantages, dtype=float)
    n = len(logits)
    p = sigmoid(logits)
    log_probs = bernoulli_log_prob(logits, actions)
    # Fill `...`: ratio, shape (n,): P_new(a_i) / P_old(a_i), computed from
    # the two log-probabilities (log_probs now, old_log_probs from the rollout).
    ratio = np.exp(log_probs - old_log_probs)
    clipped = np.clip(ratio, 1.0 - clip, 1.0 + clip)
    surrogate = np.minimum(ratio * advantages, clipped * advantages)
    entropy = np.logaddexp(0.0, logits) - p * logits        # H = -p log p - (1-p) log(1-p)
    loss = -(surrogate.mean() + entropy_coef * entropy.mean())

    # Gradient. `active` marks the decisions where the min takes the unclipped
    # term r A (always the case while r is inside [1 - clip, 1 + clip]); only
    # there does the surrogate depend on the logit. Elsewhere it is the
    # constant clip(r) A and its gradient is 0.
    active = ratio * advantages <= clipped * advantages
    # Fill `...`: d_surrogate, shape (n,): d (r_i A_i) / d logit_i where active,
    # 0 elsewhere. Chain rule: r = exp(log_prob - old), so
    # d r / d logit = r * d log_prob / d logit, and d log_prob / d logit = a - p
    # (the Round 11 score).
    d_surrogate = np.where(active, advantages * ratio * (actions - p), 0.0)
    d_entropy = -logits * p * (1.0 - p)                     # dH/dlogit = (dH/dp)(dp/dlogit) = -logit * p(1-p)
    d_logits = -(d_surrogate + entropy_coef * d_entropy) / n
    stats = {"clip_fraction": float(np.mean(np.abs(ratio - 1.0) > clip)),
             "approx_kl": float(np.mean(ratio - 1.0 - np.log(ratio))),
             "entropy": float(entropy.mean())}
    return float(loss), d_logits, stats


class Adam:
    """Adam optimizer for a dict of numpy parameters (an init_mlp network); one instance per network.

    Why not a plain step params -= lr * grad: its size depends on the scale of
    the gradient, which differs between the policy and the critic (payoff
    units), between layers, and over training. Adam keeps, for every
    parameter, a running mean of the gradient (m) and of its square (v), and
    steps by lr * m / sqrt(v):
      - dividing by sqrt(v) makes each parameter's step about lr in size,
        whatever its gradient scale (Round 11's per-cell mean step was a
        hand-made version of this for the table);
      - averaging the gradient in m (momentum) smooths the noise between
        minibatches, so a direction must recur to move the parameter far.
    m and v start at 0, so in the first steps they are too small; dividing
    by (1 - beta^t) corrects this bias (after one step, m_hat = g and v_hat = g^2).
    """

    def __init__(self, params, lr, beta1=0.9, beta2=0.999, eps=1e-8):
        self.lr, self.beta1, self.beta2, self.eps = lr, beta1, beta2, eps
        self.m = {k: np.zeros_like(value) for k, value in params.items()}
        self.v = {k: np.zeros_like(value) for k, value in params.items()}
        self.t = 0                                          # number of steps taken

    def step(self, params, grads):
        """One Adam step that DEcreases the loss; updates params in place (same keys and shapes as grads).

        In place (-=), so every object holding this dict, such as the policy
        that plays the next rollout, sees the new weights.
        """
        self.t += 1
        for k in params:
            self.m[k] = self.beta1 * self.m[k] + (1.0 - self.beta1) * grads[k]
            # Fill `...`: the running mean of the SQUARED gradient, with beta2
            # (shape of params[k]).
            self.v[k] = self.beta2 * self.v[k] + (1.0 - self.beta2) * grads[k]**2
            m_hat = self.m[k] / (1.0 - self.beta1 ** self.t)
            v_hat = self.v[k] / (1.0 - self.beta2 ** self.t)
            # Fill `...`: move params[k] in place against the gradient by
            # lr * m_hat / (sqrt(v_hat) + eps).
            params[k] -= self.lr * m_hat / (np.sqrt(v_hat) + self.eps)


# Step 1e: what the networks see, and the policy that plays a run.

def policy_inputs(counts, follow):
    """Policy network input, (n_communities, 2): [log1p(own infected count), yesterday's follow rate] (S1).

    The two numbers that the Round 11 table and the case-count rules see (D2),
    without bins. log1p spreads the small counts where m1 and m2 differ
    (0, 1, 2, 3 cases -> 0, 0.69, 1.10, 1.39) and compresses the large ones
    (25 -> 3.26), so the inputs stay where tanh units are not flat.
    """
    return np.column_stack([np.log1p(np.asarray(counts, dtype=float)), np.asarray(follow, dtype=float)])


def critic_inputs(day, counts, follow, days=DAYS, policy_x=None, true_total=None):
    """Critic network input: policy inputs + days left / days + log1p(network total) (S2; D9 for step 3).

    The value of a state depends on how many days are left (gamma = 1 and the
    run ends after day days - 1) and on the cases elsewhere, which can still
    reach the community. The critic only sets the baseline during training;
    the policy never sees these two extra numbers, so the RL plays with the
    rules' information. Days left counts today: on day t (0-based) the value
    covers days t .. days - 1, so the fraction is (days - t) / days.

    Step 3 (D9). policy_x, if given, is the policy's own input (the 4 columns
    of signal_policy_inputs), so the critic sees everything the policy sees
    and gets 6 columns. true_total, if given, is the TRUE number of infected
    people in the network this morning. It replaces the sum of `counts`,
    which in setting II is only the detected, lagged count (about half of the
    true total). The critic is used in training only, so this privileged
    number never reaches a decision. With both None this is the step 1
    critic, unchanged (4 columns).
    """
    x = policy_inputs(counts, follow) if policy_x is None else policy_x
    n = len(x)
    days_left = np.full(n, (days - day) / days)
    # Fill `...`: total, the network total the critic sees. It is the sum of
    # `counts` when true_total is None (step 1, and every old call), and
    # true_total otherwise.
    total = sum(counts) if true_total is None else true_total
    network_total = np.full(n, np.log1p(total))
    return np.column_stack([x, days_left, network_total])


def signal_policy_inputs(counts, follow, neighbor, trend):
    """Policy input of the step 3 PPO, (n_communities, 4): [log1p O, follow, log1p N, slog T] (D9).

    The step 1 pair (policy_inputs, unchanged) plus the two numbers the
    extended rules read (D5, D6), all from the same signal: true counts in
    setting I, detected and lagged counts in setting II.

    Neighbor cases N >= 0 are a weighted sum of case shares. log1p squeezes
    them the same way as the own count (log1p N <= 2.14 on D8's runs), so a
    tanh unit sees all three case inputs on one scale.

    The trend T = O(d) - O(d - 2) is an integer of either sign (-6 .. +7 on
    D8's runs, 0 on 83-88% of community-days). log1p alone cannot take
    T < 0, so the size is squeezed and the sign kept:
        slog(T) = sign(T) * log1p(|T|).
    It is odd (slog(-T) = -slog(T)), 0 at T = 0, and +/-0.69 at T = +/-1,
    the step that E2 reads.
    """
    trend = np.asarray(trend, dtype=float)
    # Fill `...`: slog_trend, (n_communities,): sign(T) * log1p(|T|),
    # elementwise on the array `trend`.
    slog_trend = np.sign(trend) * np.log1p(np.abs(trend))
    return np.column_stack([policy_inputs(counts, follow), np.log1p(np.asarray(neighbor, dtype=float)), slog_trend])


class NeuralRotationPolicy:
    """Callable for run_rl_trajectory(community_rule=...): which communities rotate today, from the policy network.

    A drop-in replacement for community_rl.TabularRotationPolicy: same call,
    same `decisions` record, same use of rng. rng=None plays greedily: rotate
    where P > 1/2 (logit > 0). Otherwise each community's choice is drawn from
    P with ONE uniform per community per day, exactly as the table does. So a
    neutral network (P = 1/2 everywhere) with rng([seed, 1]) makes the same
    choices as Round 11's neutral table, and the training episodes stay
    comparable (S11).

    params is held by reference, not copied: Adam updates the dict in place
    between batches, so each new policy object plays the current weights.
    Records per day, for the PPO update:
      policy_x   (n_communities, 2)  policy inputs (4 with signal=True)
      critic_x   (n_communities, 4)  critic inputs (6 with signal=True)
      decisions  (n_communities,)    bool, True = rotate
      log_probs  (n_communities,)    log P(decision) under the network that
                                     played it: PPO's "old" log-probabilities

    signal=True is the step 3 learner (D9): the policy reads O, N, T
    (signal_policy_inputs) and the critic also gets the TRUE network total.
    run_rl_trajectory hands neighbor= / trend= only to a rule whose
    needs_signal is True (and only when it runs with a CaseSignal), and
    true_total= only to a rule whose needs_true_total is True, so the two
    flags below are what asks for them. signal=False is the step 1 learner,
    unchanged: no flag set, nothing extra passed in.
    """

    def __init__(self, params, rng=None, signal=False):
        self.params = params
        self.rng = rng
        self.needs_signal = self.needs_true_total = signal
        self.policy_x, self.critic_x, self.decisions, self.log_probs = [], [], [], []

    def __call__(self, day, community_counts, community_follow, neighbor=None, trend=None, true_total=None):
        if self.needs_signal:
            if neighbor is None or trend is None or true_total is None:
                # Without a CaseSignal run_rl_trajectory passes no N / T, and
                # a silent fallback to N = T = 0 would train a different learner.
                raise ValueError("a signal policy needs neighbor=, trend= and true_total= "
                                 "(play it through community_policy_trajectory, which builds the CaseSignal)")
            # Fill `...`: x, the policy input (n_communities, 4) from this
            # morning's own counts, follow rates, neighbor cases and trend
            # (the function written in 2h-i).
            x = signal_policy_inputs(community_counts, community_follow, neighbor, trend)
            # Fill `...`: critic_x, the critic input (n_communities, 6): the
            # 2h-i critic function given today's day, counts and follow, plus
            # the policy input x and the true network total.
            critic_x = critic_inputs(day, community_counts, community_follow, policy_x=x, true_total=true_total)
        else:
            x = policy_inputs(community_counts, community_follow)
            critic_x = critic_inputs(day, community_counts, community_follow)
        logits, _ = mlp_forward(self.params, x)
        p = sigmoid(logits)
        if self.rng is None:
            rotate = p > 0.5
        else:
            # Fill `...`: rotate, bool (n_communities,): each community's choice
            # drawn from p with self.rng, one uniform per community. Use the
            # same call as TabularRotationPolicy.__call__ in community_rl.py,
            # so the random stream is consumed in the same way.
            rotate = self.rng.random(len(p)) < p
        self.policy_x.append(x)
        self.critic_x.append(critic_x)
        self.decisions.append(rotate.copy())
        # Fill `...`: log P of today's decisions under this network,
        # (n_communities,). bernoulli_log_prob takes the logits and the 0/1 actions.
        self.log_probs.append(bernoulli_log_prob(logits, rotate))
        return rotate


# PPO settings S3-S9 (DECISIONS.md, Round 12 setup). The learning rate is a
# training argument (S10), not fixed here.
HIDDEN = 32             # S3: hidden tanh units of each network
VALUE_SCALE = 100.0     # S4: the critic predicts return / 100
GAE_LAMBDA = 0.95       # S5 (gamma = 1)
CLIP = 0.2              # S6
EPOCHS = 4              # S7: passes over each batch
MINIBATCHES = 4         # S7: minibatches per pass
ENTROPY_COEF = 0.01     # S9


def episode_record(policy, rewards):
    """One played run in the form ppo_update reads: the policy's daily records stacked, plus the rewards.

    policy: the NeuralRotationPolicy that played the run (sampled play).
    rewards: (days, n_communities), each community's members' payoff per day
    (community_rewards in community_rl.py).
    """
    return {"policy_x": np.array(policy.policy_x),                 # (days, C, 2)
            "critic_x": np.array(policy.critic_x),                 # (days, C, 4)
            "actions": np.array(policy.decisions, dtype=float),    # (days, C), 1 = rotate
            "old_log_probs": np.array(policy.log_probs),           # (days, C)
            "rewards": np.asarray(rewards, dtype=float)}           # (days, C)


def ppo_update(policy_params, critic_params, policy_opt, critic_opt, episodes, rng, lam=GAE_LAMBDA, clip=CLIP,
               epochs=EPOCHS, minibatches=MINIBATCHES, entropy_coef=ENTROPY_COEF, value_scale=VALUE_SCALE):
    """One PPO update from a batch of played runs; changes both networks in place and returns training stats.

    1. The critic values every state of the batch BEFORE any change, in payoff
       units (network output x value_scale).
    2. gae_advantages turns each run's rewards and values into advantages and
       critic targets, community by community (local credit).
    3. All decisions of the batch are pooled: one row per (run, day, community).
    4. Advantages are normalized over the batch (S8), so the step size does
       not depend on the payoff scale of the cell.
    5. `epochs` passes over the batch in a new random order (rng), each split
       into `minibatches`. On every minibatch: one Adam step for the policy on
       ppo_policy_loss, and one for the critic on the squared error
       0.5 * mean (prediction - target)^2, both in critic units (payoff / value_scale).
    The advantages and targets stay those of step 1-2 for all passes: PPO's
    clip, not new targets, keeps the policy near the one that played the batch.

    Stats: means over the minibatch steps of the policy loss, clip_fraction,
    approx_kl, entropy and value loss; and the critic's explained variance
    before the update, 1 - Var(target - value) / Var(target): near 1 when the
    critic predicts the returns well, 0 when it is no better than a constant.
    """
    # 1. Values before the update, (days, C) per run, in payoff units.
    values = []
    for episode in episodes:
        critic_x = episode["critic_x"]
        out, _ = mlp_forward(critic_params, critic_x.reshape(-1, critic_x.shape[-1]))
        values.append(out.reshape(critic_x.shape[:2]) * value_scale)
    # 2. Advantages and critic targets, run by run.
    gae = [gae_advantages(episode["rewards"], value, lam) for episode, value in zip(episodes, values)]
    # 3. Pool every decision of the batch: row r is one (run, day, community).
    policy_x = np.concatenate([e["policy_x"].reshape(-1, e["policy_x"].shape[-1]) for e in episodes])
    critic_x = np.concatenate([e["critic_x"].reshape(-1, e["critic_x"].shape[-1]) for e in episodes])
    actions = np.concatenate([e["actions"].ravel() for e in episodes])
    old_log_probs = np.concatenate([e["old_log_probs"].ravel() for e in episodes])
    advantages = np.concatenate([a.ravel() for a, _t in gae])
    targets = np.concatenate([t.ravel() for _a, t in gae]) / value_scale              # critic units
    old_values = np.concatenate([value.ravel() for value in values]) / value_scale    # critic units
    explained_variance = 1.0 - np.var(targets - old_values) / (np.var(targets) + 1e-12)
    # 4. Fill `...`: the normalized advantages, (n,): subtract the batch mean
    # and divide by the batch standard deviation (+ 1e-8, in case they are all equal).
    advantages = (advantages - advantages.mean()) / (advantages.std() + 1e-8)

    # 5. Passes over the batch.
    n = len(actions)
    log = {"policy_loss": [], "clip_fraction": [], "approx_kl": [], "entropy": [], "value_loss": []}
    for _ in range(epochs):
        for rows in np.array_split(rng.permutation(n), minibatches):
            logits, cache = mlp_forward(policy_params, policy_x[rows])
            loss, d_logits, stats = ppo_policy_loss(logits, actions[rows], old_log_probs[rows], advantages[rows],
                                                    clip, entropy_coef)
            policy_opt.step(policy_params, mlp_backward(policy_params, cache, d_logits))
            predicted, cache = mlp_forward(critic_params, critic_x[rows])
            # Fill `...`: d_values, (len(rows),): the derivative of the critic
            # loss 0.5 * mean over the minibatch of (predicted - targets[rows])^2
            # with respect to each prediction (mlp_backward then pushes it into the critic).
            d_values = (predicted - targets[rows]) / len(rows)
            critic_opt.step(critic_params, mlp_backward(critic_params, cache, d_values))
            log["policy_loss"].append(loss)
            for key in ("clip_fraction", "approx_kl", "entropy"):
                log[key].append(stats[key])
            log["value_loss"].append(0.5 * float(np.mean((predicted - targets[rows]) ** 2)))
    summary = {key: float(np.mean(values_)) for key, values_ in log.items()}
    summary["explained_variance"] = float(explained_variance)
    return summary


# Training on the epidemic (S11, S13, S14).
NET_ROOT = 7171         # S11: network init and minibatch order; the episodes use TRAIN_ROOT (6060), as in Round 11
LOG_EVERY = 50          # S13
# Greedy-map grid (S13): rows are the lower edges of Round 11's case bins (0, 1, 2, 3, 4-5, 6+),
# columns one follow rate inside each of its six follow bins (<.5, .5-.55, .55-.65, .65-.75, .75-.9, >=.9).
# So the map reads like Round 11's table: m1 rotates in rows 1-5, m2 in rows 2-5.
MAP_CASES = (0, 1, 2, 3, 4, 6)
MAP_FOLLOW = (0.45, 0.525, 0.6, 0.7, 0.825, 0.95)
# Step 3 (D9): neighbor cases N at which a signal network's greedy map is also saved (trend 0). The grid
# spans both settings' E1 thresholds (n* 0.80-3.48, D8), so reading (b) "does P(rotate) rise with N at
# O = 0?" can be read off the saved maps; the weights are saved too, so any other map can be redrawn.
MAP_NEIGHBOR = (0.0, 0.5, 1.0, 1.5, 2.0, 2.5, 3.0, 3.5)


def detection_tag(tag, detect_prob=1.0, detect_delay=0):
    """The run tag with setting II's suffix: tag + '_p050_lag2' for p 0.5 / delay 2, the tag itself in setting I.

    The same suffix as the rule files (run_community_rules), so a PPO file and
    the rule file it is compared with name their setting the same way, and
    evaluate's "<prefix>_lr*" glob never mixes the two settings' runs.
    """
    if (detect_prob, detect_delay) == (1.0, 0):
        return tag
    return f"{tag}_p{round(detect_prob * 100):03d}_lag{detect_delay}"


def network_tag(tag, network="default"):
    """The run tag with the network's suffix (Round 13, step 2f): tag + '_ring10' on the ring, the tag itself on 8 x 25.

    Applied BEFORE detection_tag, so a ring run in setting II is named
    <tag>_ring10_p050_lag2. The 8 x 25 names of Rounds 11-12 do not change,
    and evaluate's "<prefix>_lr*" glob can never mix the two networks' runs.
    """
    return tag if network == "default" else f"{tag}_{network}"


def ppo_prefix(v, intro_rate, flip_prob, tag=None):
    """File-name prefix of a cell's PPO runs (S14). It never matches Round 11's community_rl_* globs.

    tag=None is the S1-S14 setting (the first pilot). A learner variant (other
    entropy coef, lam_GAE or start) carries a tag right after the cell, e.g.
    community_ppo_<cell>_ent0_lr0.003_seed0. evaluate globs "<prefix>_lr*", and
    "_lr" must follow the prefix directly, so one setting's pick never sees
    another setting's runs.
    """
    base = f"community_ppo_{cell_tag(v, intro_rate, flip_prob)}"
    return base if tag is None else f"{base}_{tag}"


def greedy_map(policy_params, neighbor=0.0, trend=0.0):
    """Bool array (len(MAP_CASES), len(MAP_FOLLOW)): where greedy play rotates on the grid of states.

    A step 3 network (4 inputs, D9) is read at the given neighbor cases N and
    trend T, the same in every cell of the grid. The default N = T = 0 is a
    community whose neighbors are case-free and whose own count is flat. A
    step 1 network (2 inputs) ignores neighbor and trend. Which one it is
    comes from the network itself (rows of W1), so a saved run can never be
    read with the wrong input layout.
    """
    cases, follow = np.meshgrid(MAP_CASES, MAP_FOLLOW, indexing="ij")
    if policy_params["W1"].shape[0] == 4:
        size = cases.size
        # Fill `...`: x, the step 3 policy input (size, 4) of every grid cell:
        # the grid's cases and follow rates flattened (as in the else line
        # below), and the SAME neighbor and trend in every row, each given as
        # an array of length `size` (np.full).
        x = signal_policy_inputs(cases.ravel(), follow.ravel(), np.full(size, neighbor), np.full(size, trend))
    else:
        x = policy_inputs(cases.ravel(), follow.ravel())
    logits, _ = mlp_forward(policy_params, x)
    return (logits > 0).reshape(cases.shape)          # logit > 0 <=> P(rotate) > 1/2


def format_map(rotate_map):
    """One line: 'cases:' then one character per follow column, R = rotate, . = pure Nash."""
    return " ".join(f"{c}:" + "".join("R" if r else "." for r in row) for c, row in zip(MAP_CASES, rotate_map))


def score_runs(worlds_and_seeds, v, intro_rate, flip_prob, policy_params, sample, signal=False, detect_prob=1.0,
               detect_delay=0):
    """Mean over the given runs of (group payoff, Followers on the last day, rotating share).

    community_rl.validation_scores with the network in place of the table:
    greedy play (sample=False) or sampled play with rng([seed, 1]). signal /
    detect_prob / detect_delay: the step 3 learner and the planner's signal
    it plays on (D7, D9); the defaults are step 1.
    """
    payoffs, followers, rotating = [], [], []
    for world, seeds in worlds_and_seeds:
        for seed in seeds:
            policy = NeuralRotationPolicy(policy_params, rng=np.random.default_rng([seed, 1]) if sample else None,
                                          signal=signal)
            _s, pay, _r, _a, strategies = community_policy_trajectory(world, DAYS, seed, v, intro_rate, flip_prob, policy,
                                                                      detect_prob, detect_delay)
            payoffs.append(float(np.asarray(pay).sum()))
            followers.append(float(np.asarray(strategies)[-1].mean()))
            rotating.append(float(np.mean(policy.decisions)))
    return float(np.mean(payoffs)), float(np.mean(followers)), float(np.mean(rotating))


def entropy_schedule(update, entropy_coef, anneal_updates=None):
    """The entropy bonus used at a given update: constant, or a straight-line decay to 0.

    anneal_updates None keeps entropy_coef at every update (S9 and the pilot
    2 / 3 settings, unchanged). Otherwise the bonus falls linearly from
    entropy_coef at update 0 to 0 at update anneal_updates, and stays 0 after.

    Why anneal (pilot 4, after the main run played m1 in every cell): m1 and
    m2 differ only in the 1-case row. A bonus of 0 stops exploring that row
    early and locks into m1 (pilot 2, main run); a constant 0.01 keeps
    exploring it but stays too random to the end and spends trust (pilot 3,
    sampled 2313). Decaying the bonus explores the row while the trust cost
    of a rotation at 1 case is still being learned, and ends near greedy.
    """
    if anneal_updates is None:
        return entropy_coef
    # Fill `...`: the linear decay: entropy_coef times the share of the
    # annealing window still left after `update` updates (1 at update 0,
    # 0 at update anneal_updates); clip that share at 0, so the bonus stays 0
    # once the window is over (no negative bonus = no push toward certainty).
    return entropy_coef * max(0.0, 1.0 - update/anneal_updates)


START_LOGIT = 2.0        # start check: Round 11's theta = +/-2, i.e. P(rotate) = 0.88 / 0.12 next to the threshold
START_SHARPNESS = 0.95   # start check: |tanh| of the step unit at the two counts next to the threshold


def rule_start(policy_params, min_cases, logit=START_LOGIT, sharpness=START_SHARPNESS):
    """Turn a freshly initialized policy into the rule 'rotate when cases >= min_cases' (start check).

    Round 11's start check retrained the table learner from m2 (theta = +2 at
    >= 2 cases, -2 below) to ask: is m2 a point the learner stays at, or does
    it drift back to m1 even from there? This builds the same start for the
    network, so PPO can be asked the same question (min_cases 2 = m2, 1 = m1).

    How: hidden unit 0 becomes a step in the case input at the threshold,
        h0 = tanh(k * (log1p(count) - theta)),   no weight on the follow rate,
    with theta halfway (in log1p units) between min_cases - 1 and min_cases,
    and the output reads only that unit: w2 = (logit / sharpness, 0, ..., 0),
    b2 = 0. So the logit is -logit at min_cases - 1 cases and +logit at
    min_cases (P = 0.12 / 0.88, as Round 11's table), a little further from 0
    at counts further away (at most logit / sharpness, P = 0.89), and the
    same at every follow rate. The greedy map is exactly the rule.

    Why not a saturated step (huge k): tanh would be flat there and PPO could
    not move the threshold through unit 0 at all. With |h0| = 0.95 next to
    the threshold the unit keeps 1 - 0.95^2 = 10% of its slope, so the
    threshold can still move; the other 31 units keep their random W1 and
    w2 = 0, as in the neutral start, so seeds still differ there and the
    learner has the same freedom to build any other map.

    Changes policy_params in place (after init_mlp, before Adam is built) and
    draws no random numbers, so the network-init stream and the episodes are
    the same as in the neutral run of the same seed.
    """
    lo, hi = np.log1p(min_cases - 1), np.log1p(min_cases)    # input of the last non-rotating / first rotating count
    # Fill `...`: theta, the threshold on the log1p(count) input, halfway
    # between lo and hi.
    theta = (lo+hi)/2
    # Slope such that tanh(k * (hi - theta)) = sharpness (and -sharpness at lo,
    # by symmetry around theta).
    k = np.arctanh(sharpness) / (hi - theta)
    policy_params["W1"][:, 0] = (k, 0.0)                     # column 0 = unit 0: case input only, follow ignored
    policy_params["b1"][0] = -k * theta                       # so the pre-activation is k * (x - theta)
    policy_params["w2"][:] = 0.0
    # Fill `...`: the output weight of unit 0, so that the logit next to the
    # threshold (where h0 = +/- sharpness) is exactly +/- logit.
    policy_params["w2"][0] = logit / sharpness
    policy_params["b2"][()] = 0.0
    return policy_params


START_RULES = {"m1": 1, "m2": 2}   # start check: --start-rule name -> min_cases of rule_start
E1_NEIGHBOR_HALF_WIDTH = np.log(2) / 2   # E1 start: the N step reaches +/- sharpness this far from its centre (log1p units),
                                         # the same width as the m1 case step (log1p 0 and log1p 1 are ln 2 / 2 from its centre)
E1_NEIGHBOR_EPS = 1e-6                   # E1 start: the N step's centre sits this far below log1p(n_star), so N = n_star rotates


def e1_start(policy_params, min_cases, n_star, logit=START_LOGIT, sharpness=START_SHARPNESS):
    """Turn a freshly initialized SIGNAL policy into rule E1, 'rotate when O >= min_cases OR N >= n_star'.

    E1 start check (2026-12-04, a diagnostic): the neutral signal learner never
    tries rotation at O = 0, so it cannot find E1's pre-emptive rotation. Started
    AT E1, does it keep it (its failure is search) or drift back to m1 (its own
    gradient does not support E1)? Same idea as rule_start, on the 4-input net
    of D9 (rows of W1: 0 = log1p O, 1 = follow, 2 = log1p N, 3 = slog T).

    How: two step units, then an OR in the output.
        h0 = tanh(k_o * (log1p O - theta_o)): rule_start's case step at min_cases
             (theta_o halfway between log1p(min_cases - 1) and log1p(min_cases),
             |h0| = sharpness at those two counts);
        h1 = tanh(k_n * (log1p N - theta_n)): a step on the neighbor signal, centred
             just below log1p(n_star), |h1| = sharpness at E1_NEIGHBOR_HALF_WIDTH from
             the centre (N has no 'next count', so the width is the m1 case step's);
        logit = (logit / sharpness) * (h0 + h1) + b2.
    b2 puts the logit at exactly 0 where O = 0 and N sits at the centre (h1 = 0),
    so the switch on N is exact at O = 0: the pre-emptive rotation that E1 adds
    to m. For min_cases = 1, O = 0 is the count next to the threshold (h0 =
    -sharpness) and b2 = logit. For min_cases = 2, O = 0 sits further out on the
    case step (h0 = -1.0000 instead of -0.95), so b2 is a little larger, and at
    O = 1 the switch moves down by arctanh(1 - sharpness) / k_n = 0.0095 in log1p N:
    for n* 2.64 to N 2.606. N is a multiple of 1/25 (link counts times cases over
    community size 25), so no N lies between 2.60 and 2.64 and the greedy map is
    still exactly E1 on every state a run can reach. (One hidden layer adds h0 and
    h1, so no b2 is exact on a continuous N at every count; exact at O = 0 is
    the choice that keeps E1's own part exact.) With the default logit 2:
        neither holds (N far below n*):         P = 0.11-0.12, as rule_start's 0.12;
        own cases only (O >= m, N far below):   P = 0.87 (m 1) / 0.88 (m 2), as rule_start's 0.88;
        O = 0 and N passing n*:                 P from 0.5 to 0.88 (h1 = sharpness);
        both:                                   P = 0.98 to 1.00.

    Units 0 and 1 read nothing else (follow and T weights 0); the other 30 units
    keep their random W1 and w2 = 0, so seeds still differ there, as in the
    neutral start. Changes policy_params in place (after init_mlp, before Adam
    is built) and draws no random numbers: the critic and the episodes are the
    neutral run's.
    """
    if policy_params["W1"].shape[0] != 4:
        raise ValueError("e1_start needs the signal network (4 inputs: O, follow, N, T)")
    # Unit 0: rule_start's case step, on input row 0 only.
    lo, hi = np.log1p(min_cases - 1), np.log1p(min_cases)
    theta_o = (lo + hi) / 2
    k_o = np.arctanh(sharpness) / (hi - theta_o)
    policy_params["W1"][:, 0] = (k_o, 0.0, 0.0, 0.0)
    policy_params["b1"][0] = -k_o * theta_o
    # Unit 1: the neighbor step, on input row 2 only.
    # Fill `...`: theta_n, the centre of the N step on the log1p N input:
    # E1_NEIGHBOR_EPS below log1p(n_star), so that N = n_star itself lands on
    # the rotating side (E1 rotates when N >= n_star).
    theta_n = np.log1p(n_star) - E1_NEIGHBOR_EPS
    k_n = np.arctanh(sharpness) / E1_NEIGHBOR_HALF_WIDTH
    policy_params["W1"][:, 1] = (0.0, 0.0, k_n, 0.0)
    policy_params["b1"][1] = -k_n * theta_n
    # Output: the same weight on both steps, as rule_start's unit 0.
    policy_params["w2"][:] = 0.0
    policy_params["w2"][0] = policy_params["w2"][1] = logit / sharpness
    h0_at_zero = np.tanh(-k_o * theta_o)                      # unit 0 at O = 0 (log1p 0 = 0): -0.95 for m 1, -1.0000 for m 2
    # Fill `...`: b2, the output bias that makes the logit exactly 0 at
    # O = 0 (h0 = h0_at_zero) with N at the centre of its step (h1 = 0).
    policy_params["b2"][()] = -h0_at_zero * policy_params["w2"][0]
    return policy_params


E1_START_NAME = re.compile(r"e1_m(\d+)_n(\d+\.\d\d)$")   # --start-rule e1_m<m>_n<n*>, the rule rows' own name


def parse_start_rule(name, signal, detect_prob=1.0, detect_delay=0):
    """(kind, min_cases, n_star) of a --start-rule name: ("m", m, None) for m1 / m2, ("e1", m, n*) for E1.

    m1 / m2 (rule_start) build the 2-input step 1 network. e1_m<m>_n<n*>
    (e1_start, 2026-12-04) builds the signal network and must lie on D8's E1
    grid of the run's own setting (RULE_E1_MIN_CASES x RULE_E1_NEIGHBOR[(p,
    delay)]), named as its rule row rule_e1_m<m>_n<n*:.2f>: a start is always
    one of the rules that were scored, never a value typed in. n* comes back as
    the grid's own float, so the step sits at exactly the rule's threshold.
    """
    if name in START_RULES:
        if signal:
            raise ValueError(f"--start-rule {name} builds a 2-input network; the signal learner starts neutral or at E1")
        return "m", START_RULES[name], None
    match = E1_START_NAME.match(name)
    if match is None:
        raise ValueError(f"unknown start rule {name!r}: use m1, m2 or e1_m<m>_n<n*> (D8 grid)")
    if not signal:
        raise ValueError(f"--start-rule {name} needs the signal network (--signal): E1 reads N")
    m, n_star = int(match.group(1)), float(match.group(2))
    grid = RULE_E1_NEIGHBOR.get((detect_prob, detect_delay), ())
    on_grid = [g for g in grid if abs(g - n_star) < 1e-9]
    if m not in RULE_E1_MIN_CASES or not on_grid:
        raise ValueError(f"{name} is not on D8's E1 grid for detect (p, delay) = {(detect_prob, detect_delay)}: "
                         f"m in {RULE_E1_MIN_CASES}, n* in {grid}")
    return "e1", m, on_grid[0]


def train(v, intro_rate, flip_prob, lr, seed_id, n_updates=1000, batch=20, out_dir=OUT, val_runs=None,
          entropy_coef=ENTROPY_COEF, gae_lambda=GAE_LAMBDA, start_prob=0.5, tag=None, entropy_anneal=None,
          start_rule=None, signal=False, detect_prob=1.0, detect_delay=0, network="default"):
    """Train one PPO run of a cell from the neutral start, save it, and score it on validation.

    Round 13 (step 2f): network names the contact network of the training and
    validation worlds (network_communities.NETWORKS; "default" = 8 x 25, the
    Round 11-12 runs). The worlds come from world_and_seeds(..., network=), so
    world w of the ring is built from the same SeedSequence as world w of
    8 x 25, and the community rewards have one column per community of that
    network (community_rewards reads the count from the ids). The tag must
    carry the network (network_tag); the npz and, off the default, the val
    rows record it, and evaluate refuses runs of another network.

    Step 3 (D9): signal=True trains the learner that reads O, N, T (4 policy
    inputs, 6 critic inputs with the TRUE network total); detect_prob /
    detect_delay set the planner's signal it trains and is scored on
    (setting I = 1.0 / 0, setting II = 0.5 / 2). The episodes, the action
    uniforms and the network-init stream are the step 1 ones, so the neutral
    start plays step 1's update-0 batch in both settings (the gate of 2h-iv).
    With signal, start_rule may be an E1 rule e1_m<m>_n<n*> of the setting's D8
    grid (E1 start check, 2026-12-04: e1_start); m1 / m2 need the 2-input net
    (parse_start_rule). n_updates = 0 saves and scores the start network itself
    (no curve file): the E1 start's greedy validation score must equal the rule's.

    Learner variants (after the first pilot failed gate G1): entropy_coef and
    gae_lambda replace S9 and S5; start_prob sets P(rotate) at the start, the
    SAME in every state (the output weights stay 0 and only the output bias is
    log(p / (1 - p))), so no rule about cases is built in. start_prob = 0.5 is
    the neutral coin flip of Round 11; any other value starts more cautious
    and, from update 0 on, plays other episodes than Round 11. A variant must
    carry a tag (see ppo_prefix). entropy_anneal (pilot 4) decays the bonus
    from entropy_coef to 0 over that many updates (entropy_schedule); None
    keeps it constant. start_rule ("m1" / "m2", start check after step 1)
    starts AT that rule instead of the neutral start (rule_start); it cannot
    be combined with start_prob. The episodes still come from the same
    streams, but sampled play differs from update 0 on, so the batches are
    not the neutral run's.

    Each update plays `batch` sampled 120-day runs and then calls ppo_update
    once: 1,000 updates x 20 runs, the Round 11 budget (D4). The runs are drawn
    from the Round 11 master stream SeedSequence([6060, seed_id, v, lambda, eps])
    (a training world, then a seed) and the actions from rng([seed, 1]). The
    neutral network plays P = 1/2 like Round 11's neutral table, so the first
    batch is Round 11's first batch run for run (the smoke-test check), and the
    1,000 batches are the first 1,000 of Round 11's 1,001. Network init and
    minibatch order come from their own stream NET_ROOT, so they never shift
    the episodes.

    Outputs in out_dir (existing files are never overwritten):
      <name>.npz        policy_* and critic_* weights, the final greedy map, settings
      <name>_curve.csv  one row per update: the batch's mean group payoff (sampled
                        play, before the update), rotating share and ppo_update's stats
      <name>_val.csv    greedy and sampled scores on the validation runs
    with name = community_ppo_<cell>_lr<lr>_seed<seed_id>.
    """
    out_dir = Path(out_dir)
    name = f"{ppo_prefix(v, intro_rate, flip_prob, tag)}_lr{lr:g}_seed{seed_id}"
    if (out_dir / f"{name}.npz").exists():
        print(f"{name} exists; skipping.")
        return
    cell_key = [round(v * 100_000), round(intro_rate * 1000), round(flip_prob * 1000)]
    if network not in NETWORKS:
        raise ValueError(f"unknown network {network!r}; choices {sorted(NETWORKS)}")
    training = [world_and_seeds("validation", i, 0, network=network)[0] for i in range(N_WORLDS)]   # 20 training worlds
    master = np.random.default_rng([TRAIN_ROOT, seed_id, *cell_key])
    net_rng = np.random.default_rng([NET_ROOT, seed_id, *cell_key])
    # m1 / m2 only on the 2-input net, E1 only on the signal net and on the setting's D8 grid.
    start = None if start_rule is None else parse_start_rule(start_rule, signal, detect_prob, detect_delay)
    # Fill `...`: n_policy, n_critic, the input sizes of the two networks:
    # the column counts of policy_inputs / critic_inputs for step 1, or of
    # signal_policy_inputs / critic_inputs(policy_x=...) when signal is True
    # (the critic always has two more columns than the policy).
    n_policy, n_critic = (4,6) if signal else (2,4)
    policy_params = init_mlp(n_policy, HIDDEN, net_rng)             # neutral start: output layer 0
    critic_params = init_mlp(n_critic, HIDDEN, net_rng)
    if start_prob != 0.5:
        # w2 = 0, so the logit is b2 in every state and P(rotate) = start_prob everywhere.
        policy_params["b2"][()] = np.log(start_prob / (1.0 - start_prob))
    if start is not None:
        if start_prob != 0.5:
            raise ValueError("start_rule and start_prob both set the start; use one of them")
        # Both draw no random numbers: critic init and episodes stay the neutral run's.
        if start[0] == "m":
            rule_start(policy_params, start[1])
        else:
            e1_start(policy_params, start[1], start[2])
    policy_opt, critic_opt = Adam(policy_params, lr), Adam(critic_params, lr)
    curve, started = [], time.time()
    for update in range(n_updates):
        episodes, payoffs_total = [], []
        for _ in range(batch):
            world = training[int(master.integers(N_WORLDS))]
            seed = int(master.integers(2 ** 63))
            player = NeuralRotationPolicy(policy_params, rng=np.random.default_rng([seed, 1]), signal=signal)
            _states, payoffs, _r, _a, _w = community_policy_trajectory(world, DAYS, seed, v, intro_rate, flip_prob,
                                                                       player, detect_prob, detect_delay)
            # Fill `...`: append this run to `episodes` in the form ppo_update
            # reads: episode_record of the player, with each community's daily
            # rewards from community_rewards(payoffs, communities); the
            # communities are world[1].
            episodes.append(episode_record(player, community_rewards(payoffs, world[1])))
            payoffs_total.append(float(np.sum(payoffs)))
        # Fill `...`: one PPO update of both networks on this batch, with their
        # optimizers and net_rng for the minibatch order; keep its stats.
        coef_now = entropy_schedule(update, entropy_coef, entropy_anneal)
        stats = ppo_update(policy_params, critic_params, policy_opt, critic_opt, episodes, net_rng,
                           lam=gae_lambda, entropy_coef=coef_now)
        curve.append({"update": update, "mean_payoff": float(np.mean(payoffs_total)),
                      "rotating_share": float(np.mean([e["actions"].mean() for e in episodes])),
                      "entropy_coef_used": coef_now, **stats})
        if update % LOG_EVERY == 0 or update == n_updates - 1:
            print(f"[{name}] update {update}/{n_updates} | batch payoff {curve[-1]['mean_payoff']:.2f} | "
                  f"rotating {curve[-1]['rotating_share']:.3f} | entropy {stats['entropy']:.3f} "
                  f"(bonus {coef_now:.4f}) | "
                  f"kl {stats['approx_kl']:.4f} | clip {stats['clip_fraction']:.3f} | "
                  f"EV {stats['explained_variance']:.3f} | greedy map {format_map(greedy_map(policy_params))} | "
                  + (f"at N 2.0 {format_map(greedy_map(policy_params, neighbor=2.0))} | " if signal else "")
                  + f"{time.time() - started:.0f}s", flush=True)
    out_dir.mkdir(parents=True, exist_ok=True)
    np.savez(out_dir / f"{name}.npz", **{f"policy_{k}": value for k, value in policy_params.items()},
             **{f"critic_{k}": value for k, value in critic_params.items()},
             greedy_map=greedy_map(policy_params), map_cases=MAP_CASES, map_follow=MAP_FOLLOW,
             hidden=HIDDEN, value_scale=VALUE_SCALE, gae_lambda=gae_lambda, clip=CLIP, epochs=EPOCHS,
             minibatches=MINIBATCHES, entropy_coef=entropy_coef, start_prob=start_prob, tag=str(tag), lr=lr,
             batch=batch, n_updates=n_updates, start_rule=str(start_rule),          # "None" = neutral / start_prob
             entropy_anneal=-1 if entropy_anneal is None else entropy_anneal,   # -1 = constant bonus (no pickled None)
             signal=signal, detect_prob=detect_prob, detect_delay=detect_delay, network=network,
             # step 3: greedy maps at each N of MAP_NEIGHBOR (trend 0); empty for a step 1 network
             map_neighbor=MAP_NEIGHBOR if signal else (),
             greedy_map_by_neighbor=np.array([greedy_map(policy_params, neighbor=n) for n in MAP_NEIGHBOR])
             if signal else np.zeros((0, len(MAP_CASES), len(MAP_FOLLOW)), dtype=bool))
    if curve:                                                   # empty only for n_updates = 0 (the start gate)
        with open(out_dir / f"{name}_curve.csv", "w", newline="") as handle:
            writer = csv.DictWriter(handle, fieldnames=list(curve[0]))
            writer.writeheader()
            writer.writerows(curve)
    validation = [world_and_seeds("validation", i, val_runs, network=network) for i in range(N_WORLDS)]
    rows = []
    for mode, sample in (("greedy", False), ("sample", True)):
        payoff, follow, rotating = score_runs(validation, v, intro_rate, flip_prob, policy_params, sample, signal,
                                              detect_prob, detect_delay)
        rows.append({"run_name": name, "v": v, "intro_rate": intro_rate, "flip_prob": flip_prob, "lr": lr,
                     "seed_id": seed_id, "signal": int(signal), "detect_prob": detect_prob,
                     "detect_delay": detect_delay,
                     "init": start_rule or ("neutral" if start_prob == 0.5 else f"p{start_prob:g}"),
                     "tag": tag or "", "entropy_coef": entropy_coef,
                     "entropy_anneal": "" if entropy_anneal is None else entropy_anneal, "gae_lambda": gae_lambda,
                     "batch": batch, "n_updates": n_updates, "mode": mode, "val_payoff": payoff, "val_followers_end": follow, "val_rotating_share": rotating,
                     # Off the default only, so the 8 x 25 val files keep the Round 12 columns.
                     **({} if network == "default" else {"network": network})})
        print(f"[{name}] validation {mode}: payoff {payoff:.1f}, Followers at the end {follow:.2f}, "
              f"rotating share {rotating:.3f}", flush=True)
    with open(out_dir / f"{name}_val.csv", "w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    print(f"[{name}] done in {time.time() - started:.0f}s", flush=True)


def load_networks(path):
    """(policy_params, critic_params) of a saved run (.npz written by train)."""
    saved = np.load(path)
    keys = ("W1", "b1", "w2", "b2")
    return ({k: np.array(saved[f"policy_{k}"]) for k in keys}, {k: np.array(saved[f"critic_{k}"]) for k in keys})


def evaluate(v, intro_rate, flip_prob, out_dir=OUT, eval_runs=None, tag=None, detect_prob=1.0, detect_delay=0,
             network="default"):
    """Pick the cell's best trained run and play mode on VALIDATION, then play it on the eval runs.

    Round 13 (step 2f): network = the eval worlds' network; the chosen run must
    have been trained on it (its val rows record it; Round 11-12 rows have no
    such column and count as 8 x 25), and the eval runs are then paired seed
    for seed with that network's rule files (community_rules_ring10_eval_*).

    tag selects one learner setting (see ppo_prefix): only its runs are
    candidates, and its output and rows carry the tag.

    Step 3 (D9): whether the chosen network is the signal learner is read
    from the network (4 input rows), and it plays the eval runs on the
    planner's signal given by detect_prob / detect_delay, which must be the
    one it was trained and picked on (the val rows record it; old step 1
    rows have no such column and count as setting I).

    The candidates are every row of the cell's <prefix>_lr*_seed*_val.csv
    files: each trained run (lr x seed) once greedy and once sampled. Nothing
    about the eval runs enters the pick, so the eval score is not inflated by
    picking the best of several (the winner's curse of Round 11, step 2b).

    The chosen policy then plays the 20 eval worlds x 50 runs, seed for seed
    with the saved eval rows of the rules (community_rules_eval_*) and of the
    Round 11 RL, so every difference is paired. Sampled play draws from
    rng([seed, 1]), as on validation. Output: community_ppo_eval_<cell>_d120.csv,
    one row per run, policy "community_ppo", with the same summary columns as
    community_rl.evaluate.
    """
    from multiday_game import summarize_trajectory

    out_dir = Path(out_dir)
    setting = "" if tag is None else f"_{tag}"
    policy_name = f"community_ppo{setting}"
    tag = cell_tag(v, intro_rate, flip_prob) + setting
    output = out_dir / f"community_ppo_eval_{tag}_d{DAYS}.csv"
    if output.exists():
        print(f"{output} exists; skipping.")
        return
    prefix = ppo_prefix(v, intro_rate, flip_prob, setting[1:] or None)
    candidates = [row for path in sorted(glob.glob(str(out_dir / f"{prefix}_lr*_seed*_val.csv")))
                  for row in csv.DictReader(open(path))]
    if not candidates:
        raise SystemExit(f"No trained PPO runs for {tag} in {out_dir}.")
    # Fill `...`: best, the candidate row (a dict) with the highest
    # validation payoff; its "val_payoff" value is a string in the CSV.
    best = max(candidates, key=lambda row: float(row["val_payoff"]))
    policy_params, _critic = load_networks(out_dir / f"{best['run_name']}.npz")
    sample = best["mode"] == "sample"
    signal = policy_params["W1"].shape[0] == 4
    trained_on = (float(best.get("detect_prob", 1.0)), int(best.get("detect_delay", 0)))
    if trained_on != (detect_prob, detect_delay):
        raise ValueError(f"{best['run_name']} was trained on detect (p, delay) = {trained_on}, "
                         f"not {(detect_prob, detect_delay)}")
    if best.get("network", "default") != network:
        raise ValueError(f"{best['run_name']} was trained on network {best.get('network', 'default')!r}, not {network!r}")
    print(f"[eval {tag}] chosen on validation: {best['run_name']} {best['mode']} "
          f"(val payoff {float(best['val_payoff']):.1f}, best of {len(candidates)})", flush=True)
    rows = []
    for w in range(N_WORLDS):
        world, seeds = world_and_seeds("eval", w, eval_runs, network=network)
        for run, seed in enumerate(seeds):
            # Fill `...`: the policy that plays this run: the chosen network,
            # greedy (rng None) or sampled with the run's rng([seed, 1]),
            # exactly as score_runs plays it on validation.
            policy = NeuralRotationPolicy(policy_params, rng=np.random.default_rng([seed,1]) if sample else None,
                                          signal=signal)
            states, payoffs, recs, actions, strategies = community_policy_trajectory(world, DAYS, seed, v, intro_rate,
                                                                                     flip_prob, policy, detect_prob,
                                                                                     detect_delay)
            summary = summarize_trajectory(world[0], states, payoffs, actions, recs, strategies)
            decisions = np.array(policy.decisions)
            summary.update(rotating_share=float(decisions.mean()),
                           rotating_path=";".join(str(int(x)) for x in decisions.sum(axis=1)))
            rows.append({"split": "eval", "world": w, "run": run, "policy": policy_name, "days": DAYS,
                         "beta": BETA, "gamma": GAMMA, "L_day": L_DAY, "c": C, "v": v, "behavior": "v3",
                         "intro_rate": intro_rate, "flip_prob": flip_prob, "detect_prob": detect_prob,
                         "detect_delay": detect_delay, "signal": int(signal), "chosen_run": best["run_name"],
                         "chosen_mode": best["mode"], **({} if network == "default" else {"network": network}),
                         **summary})
    out_dir.mkdir(parents=True, exist_ok=True)
    with output.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    print(f"[eval {tag}] mean payoff {np.mean([r['group_payoff'] for r in rows]):.1f} on {len(rows)} runs", flush=True)


def main():
    parser = argparse.ArgumentParser(description="Round 12 step 1: per-community PPO from the neutral start.")
    parser.add_argument("mode", choices=("train", "evaluate"))
    parser.add_argument("--v", type=float, required=True)
    parser.add_argument("--intro-rate", type=float, required=True)
    parser.add_argument("--flip-prob", type=float, required=True)
    parser.add_argument("--lr", type=float, default=None, help="train: learning rate of both networks (S10)")
    parser.add_argument("--seed-id", type=int, default=0)
    parser.add_argument("--updates", type=int, default=1000)
    parser.add_argument("--batch", type=int, default=20)
    parser.add_argument("--output-dir", type=Path, default=OUT)
    parser.add_argument("--runs", type=int, default=None,
                        help="smoke tests only: runs per world for validation (train) or eval (evaluate)")
    parser.add_argument("--entropy-coef", type=float, default=ENTROPY_COEF, help="train: replaces S9")
    parser.add_argument("--gae-lambda", type=float, default=GAE_LAMBDA, help="train: replaces S5")
    parser.add_argument("--start-prob", type=float, default=0.5,
                        help="train: P(rotate) at the start, the same in every state (0.5 = neutral coin flip)")
    parser.add_argument("--entropy-anneal", type=int, default=None,
                        help="train: decay the entropy bonus linearly to 0 over this many updates (pilot 4)")
    parser.add_argument("--start-rule", default=None,
                        help="train: start AT this rule instead of the neutral start: m1 / m2 (start check, 2-input "
                             "net) or e1_m<m>_n<n*> of the setting's D8 grid (E1 start check, with --signal)")
    parser.add_argument("--signal", action="store_true",
                        help="step 3 (D9): the policy reads O, N, T; the critic also gets the true network total")
    parser.add_argument("--detect-prob", type=float, default=1.0,
                        help="planner's signal (D7): share of infection episodes detected (setting II: 0.5)")
    parser.add_argument("--detect-delay", type=int, default=0, help="planner's signal (D7): delay in days (setting II: 2)")
    parser.add_argument("--network", choices=sorted(NETWORKS), default="default",
                        help="contact network of the worlds (Round 13 step 2f; default = 8 x 25); a non-default "
                             "network adds _<network> to the tag")
    parser.add_argument("--tag", default=None,
                        help="name of a learner variant; required with the options above. A non-default detection "
                             "adds _p<100p>_lag<k> to it (as in the rule files)")
    args = parser.parse_args()
    if args.entropy_anneal is not None and args.entropy_anneal <= 0:
        parser.error("--entropy-anneal must be a positive number of updates")
    # Anything smaller than the real budget or the real validation / eval runs
    # must not land next to the saved results.
    smoke = args.runs is not None or args.updates != 1000 or args.batch != 20
    if smoke and args.output_dir.resolve() == OUT.resolve():
        parser.error("--runs, --updates and --batch change the budget or the runs; use them only with another --output-dir")
    detection = (args.detect_prob, args.detect_delay) != (1.0, 0)
    variant = ((args.entropy_coef, args.gae_lambda, args.start_prob) != (ENTROPY_COEF, GAE_LAMBDA, 0.5)
               or args.entropy_anneal is not None or args.start_rule is not None or args.signal or detection
               or args.network != "default")
    if variant and args.tag is None:
        parser.error("--entropy-coef, --gae-lambda, --start-prob, --entropy-anneal, --start-rule, --signal and "
                     "--detect-prob / --detect-delay and --network need a --tag, so their runs never mix with S1-S14 runs")
    if args.start_rule is not None and args.start_prob != 0.5:
        parser.error("--start-rule and --start-prob both set the start; use one of them")
    if not (0.0 < args.detect_prob <= 1.0) or args.detect_delay < 0:
        parser.error("--detect-prob must be in (0, 1] and --detect-delay >= 0")
    if args.updates < 0:
        parser.error("--updates must be >= 0 (0 = save and score the start itself)")
    if args.start_rule is not None and args.start_rule.startswith("e1_") and args.network != "default":
        parser.error("an E1 start is built on the 8 x 25 n_star grid (D8); it is not defined on another network")
    if args.start_rule is not None:
        try:
            parse_start_rule(args.start_rule, args.signal, args.detect_prob, args.detect_delay)
        except ValueError as error:
            parser.error(str(error))
    tag = (detection_tag(network_tag(args.tag, args.network), args.detect_prob, args.detect_delay)
           if args.tag is not None else None)
    if args.mode == "train":
        if args.lr is None:
            parser.error("train needs --lr")
        train(args.v, args.intro_rate, args.flip_prob, args.lr, args.seed_id, args.updates, args.batch,
              args.output_dir, args.runs, args.entropy_coef, args.gae_lambda, args.start_prob, tag,
              args.entropy_anneal, args.start_rule, args.signal, args.detect_prob, args.detect_delay, args.network)
    else:
        evaluate(args.v, args.intro_rate, args.flip_prob, args.output_dir, args.runs, tag, args.detect_prob,
                 args.detect_delay, args.network)


if __name__ == "__main__":
    main()
