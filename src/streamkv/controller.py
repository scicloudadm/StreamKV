"""Adaptive bitrate controller.

The controller is a small contextual policy that nudges the per-layer bit-width
prior in response to runtime telemetry. Key properties:

* It is trained offline by REINFORCE with a learned baseline on logged serving
  traces, then frozen for deployment.
* Online it only proposes a bounded offset db in {-1, 0, +1} per layer, applied
  on top of the offline prior, and rate-limited to change at most one level
  every ``rate_limit_steps`` steps. This keeps the operating point stable and
  leaves final authority with the DP scheduler.
* The online quality guardrail is *label-free*: it watches the attention-
  distortion divergence D_attn, never ground-truth perplexity, and
  reverts affected layers to a conservative bit-width when the divergence
  exceeds a calibrated threshold.
"""

from __future__ import annotations

from dataclasses import dataclass

import torch
import torch.nn as nn

from .cost_model import BIT_WIDTHS

OFFSETS = (-1, 0, 1)


@dataclass
class Context:
    """Runtime telemetry context c_t.

    bandwidth_gbps: measured interconnect bandwidth gamma_t.
    mem_util: memory utilization in [0, 1].
    queue_len: pending request count.
    avg_seq_len: mean sequence length of queued requests.
    """

    bandwidth_gbps: float
    mem_util: float
    queue_len: int
    avg_seq_len: float

    def to_features(self, bw_ref: float = 600.0, q_ref: float = 64.0, seq_ref: float = 4096.0):
        return torch.tensor(
            [
                self.bandwidth_gbps / bw_ref,
                self.mem_util,
                self.queue_len / q_ref,
                self.avg_seq_len / seq_ref,
            ],
            dtype=torch.float32,
        )


class PolicyNet(nn.Module):
    """2-layer MLP policy with 128 hidden units.

    Produces, for each layer, a categorical distribution over the bounded
    offsets {-1, 0, +1}.
    """

    def __init__(self, num_layers: int, hidden: int = 128, context_dim: int = 4):
        super().__init__()
        self.num_layers = num_layers
        self.body = nn.Sequential(
            nn.Linear(context_dim, hidden),
            nn.ReLU(),
            nn.Linear(hidden, hidden),
            nn.ReLU(),
        )
        self.head = nn.Linear(hidden, num_layers * len(OFFSETS))
        self.baseline = nn.Linear(hidden, 1)  # value baseline b(c) for REINFORCE

    def forward(self, feats: torch.Tensor):
        h = self.body(feats)
        logits = self.head(h).reshape(-1, self.num_layers, len(OFFSETS))
        value = self.baseline(h).squeeze(-1)
        return logits, value


class AdaptiveBitrateController:
    def __init__(
        self,
        num_layers: int,
        bit_set: tuple[int, ...] = BIT_WIDTHS,
        rate_limit_steps: int = 16,
        conservative_bits: int = 8,
        distortion_threshold: float = 0.05,
        seed: int = 42,
    ):
        torch.manual_seed(seed)
        self.num_layers = num_layers
        self.bit_set = tuple(sorted(bit_set))
        self.policy = PolicyNet(num_layers)
        self.rate_limit_steps = rate_limit_steps
        self.conservative_bits = conservative_bits
        self.distortion_threshold = distortion_threshold
        self._steps_since_change = [rate_limit_steps] * num_layers
        self._last_offset = [0] * num_layers

    # -- offline training (REINFORCE with baseline) ------------------------
    def train_offline(
        self,
        traces: list[tuple[Context, "callable"]],
        epochs: int = 200,
        lr: float = 1e-4,
        seed: int = 42,
    ) -> list[float]:
        """Train the policy on logged traces.

        Each trace is a (context, reward_fn) pair, where ``reward_fn`` maps a
        sampled per-layer offset vector to a scalar reward (negative latency
        subject to the quality constraint). Returns the reward curve.
        """
        torch.manual_seed(seed)
        opt = torch.optim.Adam(self.policy.parameters(), lr=lr)
        curve = []
        for _ in range(epochs):
            epoch_reward = 0.0
            opt.zero_grad()
            loss = torch.zeros(())
            for ctx, reward_fn in traces:
                feats = ctx.to_features().unsqueeze(0)
                logits, value = self.policy(feats)
                dist = torch.distributions.Categorical(logits=logits.squeeze(0))
                idx = dist.sample()  # (num_layers,)
                offsets = [OFFSETS[i] for i in idx.tolist()]
                reward = float(reward_fn(offsets))
                advantage = reward - value.squeeze(0).item()
                logp = dist.log_prob(idx).sum()
                # policy gradient + baseline regression
                loss = loss - advantage * logp
                loss = loss + 0.5 * (value.squeeze(0) - reward) ** 2
                epoch_reward += reward
            loss = loss / max(1, len(traces))
            loss.backward()
            opt.step()
            curve.append(epoch_reward / max(1, len(traces)))
        return curve

    # -- online use (frozen policy, bounded + rate-limited) ----------------
    @torch.no_grad()
    def propose_offsets(self, ctx: Context) -> list[int]:
        """Greedy bounded offset per layer, respecting the rate limit."""
        feats = ctx.to_features().unsqueeze(0)
        logits, _ = self.policy(feats)
        choice = logits.squeeze(0).argmax(dim=-1).tolist()
        offsets = []
        for l, ci in enumerate(choice):
            desired = OFFSETS[ci]
            if self._steps_since_change[l] < self.rate_limit_steps:
                desired = self._last_offset[l]  # rate-limited: hold previous
            else:
                if desired != self._last_offset[l]:
                    self._steps_since_change[l] = 0
                self._last_offset[l] = desired
            self._steps_since_change[l] += 1
            offsets.append(desired)
        return offsets

    def apply_prior(self, prior_bits: list[int], offsets: list[int]) -> list[int]:
        """Apply bounded offsets to the offline prior, clamped to the bit set."""
        lo, hi = min(self.bit_set), max(self.bit_set)
        out = []
        for b, d in zip(prior_bits, offsets):
            nb = int(min(hi, max(lo, b + d)))
            # snap to the nearest valid bit-width in the candidate set
            nb = min(self.bit_set, key=lambda v: abs(v - nb))
            out.append(nb)
        return out

    def fallback(self, prior_bits: list[int]) -> list[int]:
        """Stale/unavailable telemetry -> revert to the offline prior."""
        return list(prior_bits)

    # -- label-free quality guardrail -----------------------------
    def guardrail(self, bits: list[int], attn_distortion: list[float]) -> list[int]:
        """Raise layers whose attention distortion exceeds the threshold to a
        conservative bit-width. Uses no labels: ``attn_distortion`` is the
        intrinsic KL divergence between full-precision and compressed attention
, sampled on a small shadow fraction at runtime."""
        out = list(bits)
        for l, d in enumerate(attn_distortion):
            if d > self.distortion_threshold:
                out[l] = max(out[l], self.conservative_bits)
        return out
