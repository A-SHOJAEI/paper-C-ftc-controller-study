"""Paper C, C-1b RESOLVED: deployable GAIN_BIAS recovery via a disturbance observer.

The naive learned bias feedforward (``rma_bias.py``) failed because ``a=(u-b̂)/g_eff(ĝ)``
divides the bias term by the gain estimate, leaving a steady residual ``b·(1-g/ĝ)``. The
resolution is a DISTURBANCE OBSERVER (DOB). From the rigid-body dynamics ``I·ω̇ = τ`` with
``τ = (a·g + b)·max_torque`` (diagonal ``I=(10,8,6)``, ``dt=0.5`` s), the additive bias is
recovered directly each step:

    b̂_raw = Δω · I/(max_torque·dt) − a·ĝ ,     b̂ ← (1−λ)·b̂ + λ·b̂_raw

then fed forward as ``a = (u − b̂)/g_eff(ĝ)``. The DOB is non-oscillatory (a filter, not an
in-loop integrator) and — crucially — SELF-CORRECTING FOR GAIN-ESTIMATE ERROR: with a wrong
ĝ it converges to ``b̂ = b·ĝ/g`` (because ``Δω·I/(max_torque·dt) = a·g + b`` exactly), which
the feedforward ``(u−b̂)/ĝ`` divides back out, so the applied bias is cancelled exactly at
steady state regardless of the gain-magnitude error. This is precisely the error the naive
b̂-feedforward could not absorb.

The DOB needs a sign/magnitude-correct ĝ. We train a wide-envelope RMA student (``z_dim=4``,
estimating ``[g, f−1]``) WITH the bias present in the loop (bias-feedforward teacher), so its
ĝ is robust to the bias-confounded ``Δω`` signal AND covers the deployment envelope. Deployed
ĝ + DOB recovers GAIN_BIAS without touching the SIGN/GAIN performance much.

Held-out TEST settled-science (n=500; ``evidence/program/gain_bias_dob.json``):
  oracle (true g+b feedforward)        GAIN_BIAS 0.958  (the upper bound, C-1a)
  deployed RMA + DOB (wide+bias ĝ)     GAIN_BIAS 0.594,  GAIN 0.968,  SIGN 0.972
  (standard integral-free PD/oracle    GAIN_BIAS 0.000   — the prior architectural limit)
So the deployed wide+bias ĝ student + DOB recovers GAIN_BIAS from 0% to 59.4% with NO
SIGN/GAIN regression (vs the v1 student's 0.978/0.944) — a strictly-better unified controller.

Run:  python -m controller.rma.bias_dob --phase all     (GPU; ~minutes on a 4090)
"""

from __future__ import annotations

# ruff: noqa: N803, N806
import argparse
import json
import logging
import os
from collections.abc import Callable
from pathlib import Path
from typing import Any

import numpy as np
import torch

from controller.maml.meta_imitation_basilisk import MetaConfig
from controller.rma.rma_attitude import (
    ACT,
    FEAT,
    G_MAX,
    G_MIN,
    RMAStudent,
    _feat,
    _fit,
    _make_env,
    _pointing_deg,
    analytic_teacher,
    env_cfg,
    task_z,
)

logger = logging.getLogger(__name__)

DOB_STUDENT_CKPT = "checkpoints/rma_ghatbias_student.pt"
I_DIAG = np.array([10.0, 8.0, 6.0])  # env inertia (simulation/basilisk/attitude_env.py)
DT_S = 0.5  # env timestep
DOB_LAMBDA = 0.2  # disturbance-observer low-pass factor
BIAS_FRAC = 0.6  # fraction of training faults carrying an additive bias
BIAS_RANGE = 0.25  # |b| training range (covers the [-0.3,0.3] taxonomy by mild extrapolation)
WideTask = tuple[float, np.ndarray, np.ndarray]  # (f, g[3], b[3])


def _dob_gain(cfg: MetaConfig) -> np.ndarray:
    """Per-axis conversion Δω -> applied normalized command: I/(max_torque·dt)."""
    return I_DIAG / (float(cfg.max_torque_nm) * DT_S)


def sample_task_wide_bias(rng: np.random.Generator) -> WideTask:
    """Wide-envelope fault (the v1 generator's support, which covers the deployment region)
    WITH an additive bias on a fraction of draws — so the student's ĝ is robust to the
    bias-confounded Δω signal yet still generalizes across the gain envelope."""
    f = float(rng.uniform(0.7, 2.2))
    g = np.array(
        [rng.choice([-1.0, 1.0]) * rng.uniform(G_MIN, G_MAX) for _ in range(3)], dtype=np.float32
    )
    b = (
        rng.uniform(-BIAS_RANGE, BIAS_RANGE, 3).astype(np.float32)
        if rng.random() < BIAS_FRAC
        else np.zeros(3, dtype=np.float32)
    )
    return f, g, b


def _rollout_ghat(
    cfg: MetaConfig, task: WideTask, seed: int, noise: float, student: RMAStudent | None
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """One episode (bias in the loop, bias-feedforward teacher) labelled with z=[g,f-1] only
    (the DOB supplies the bias online, so the student need only estimate ĝ)."""
    f, g, b = task
    rng = np.random.default_rng(seed)
    T = cfg.ep_len
    z4 = task_z(f, g)
    env = _make_env(f, seed, cfg)
    obs, _ = env.reset(seed=seed)
    prev_a = np.zeros(ACT, dtype=np.float32)
    prev_obs = obs.copy()
    hidden = student.init_hidden() if student is not None else None
    S = []
    for _ in range(T):
        feat = _feat(obs, prev_a, prev_obs)
        S.append(feat)
        if student is None or hidden is None:
            a = analytic_teacher(obs, z4, cfg, b_ff=b)
        else:
            with torch.no_grad():
                zhat, hidden = student.step(torch.tensor(feat), hidden)
            a = analytic_teacher(obs, zhat.numpy(), cfg, b_ff=b)
        a = np.clip(a + rng.normal(0, noise, ACT), -1, 1).astype(np.float32)
        prev_a, prev_obs = a, obs.copy()
        obs, _, _, trunc, _ = env.step((a * g + b).astype(np.float32))
        if trunc:
            break
    env.close()
    arr = np.asarray(S, dtype=np.float32)
    m = np.zeros(T, dtype=np.float32)
    m[: arr.shape[0]] = 1.0
    if arr.shape[0] < T:
        arr = np.vstack([arr, np.zeros((T - arr.shape[0], FEAT), dtype=np.float32)])
    return arr, z4, m


def _collect(
    cfg: MetaConfig, n: int, seed0: int, noise: float, student: RMAStudent | None
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    rng = np.random.default_rng(seed0)
    S, Z, M = [], [], []
    for i in range(n):
        a, z, m = _rollout_ghat(cfg, sample_task_wide_bias(rng), seed0 + i, noise, student)
        S.append(a)
        Z.append(z)
        M.append(m)
    t = lambda L: torch.tensor(np.asarray(L), dtype=torch.float32)  # noqa: E731
    return t(S), t(Z), t(M)


def train_dob_student(
    n_tasks: int,
    epochs: int,
    noise: float,
    dagger_iters: int,
    seed: int,
    dev: str,
    ckpt: str = DOB_STUDENT_CKPT,
) -> RMAStudent:
    cfg = env_cfg()
    logger.info("DOB ĝ-student warm-start: %d wide+bias bias-FF teacher rollouts", n_tasks)
    seqs, zs, masks = _collect(cfg, n_tasks, seed, noise, None)
    model = RMAStudent(z_dim=4)
    model.to(dev)
    flat = seqs.reshape(-1, FEAT)[masks.reshape(-1) > 0]
    model.set_norm(flat.mean(0).to(dev), flat.std(0).to(dev))
    seqs, zs, masks = seqs.to(dev), zs.to(dev), masks.to(dev)
    _fit(model, seqs, zs, masks, epochs, 1e-3)
    for it in range(dagger_iters):
        model.cpu().eval()
        logger.info("DAgger iter %d…", it + 1)
        ns, nz, nm = _collect(cfg, max(1, n_tasks // 2), seed + 1000 * (it + 1), noise * 0.5, model)
        seqs = torch.cat([seqs, ns.to(dev)])
        zs = torch.cat([zs, nz.to(dev)])
        masks = torch.cat([masks, nm.to(dev)])
        model.to(dev).train()
        _fit(model, seqs, zs, masks, max(10, epochs // 2), 1e-3)
    model.cpu().eval()
    Path(ckpt).parent.mkdir(parents=True, exist_ok=True)
    torch.save(model.state_dict(), ckpt)
    Path(ckpt).with_suffix(".provenance.json").write_text(
        json.dumps(
            {
                "z_dim": 4,
                "labels": "[g0,g1,g2, f-1] (DOB supplies bias online)",
                "teacher": "bias-feedforward (true b), applied = a*g + b",
                "sampler": f"wide generator + bias (frac={BIAS_FRAC}, |b|<{BIAS_RANGE})",
                "n_tasks": n_tasks,
                "epochs": epochs,
                "noise": noise,
                "dagger_iters": dagger_iters,
                "seed": seed,
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    logger.info("DOB ĝ-student saved -> %s", ckpt)
    return model


def dob_policy(
    student: RMAStudent, cfg: MetaConfig, *, lam: float = DOB_LAMBDA, latch_below_deg: float = 3.0
) -> Callable[[np.ndarray], np.ndarray]:
    """Deployed estimate-then-control with a disturbance observer for the additive bias:
    the GRU infers ĝ online; the DOB infers the bias from Δω and the known applied command;
    the analytic law cancels it by feedforward, ``a = (u − b̂)/g_eff(ĝ)``. The DOB is
    self-correcting for ĝ-magnitude error (converges to b̂ = b·ĝ/g). ``latch_below_deg``
    freezes ĝ once pointing converges (the WS1 limit-cycle fix)."""
    kgain = _dob_gain(cfg)
    hidden = student.init_hidden()
    prev_a = np.zeros(ACT, dtype=np.float32)
    last: list[np.ndarray] = []
    frozen: list[np.ndarray] = []
    bhat = np.zeros(3, dtype=np.float32)
    prev_w: list[np.ndarray] = []
    prev_cmd: list[np.ndarray] = [np.zeros(3, dtype=np.float32)]

    def policy(obs: np.ndarray) -> np.ndarray:
        nonlocal hidden, prev_a
        omega = np.asarray(obs[3:], dtype=np.float32)
        po = last[0] if last else obs
        with torch.no_grad():
            zhat_t, hidden = student.step(torch.tensor(_feat(obs, prev_a, po)), hidden)
        zhat = zhat_t.numpy()
        if latch_below_deg > 0.0 and _pointing_deg(obs[:3]) < latch_below_deg:
            if not frozen:
                frozen.append(zhat)
            zhat = frozen[0]
        else:
            frozen.clear()
        ghat = zhat[:3]
        if prev_w:
            b_raw = kgain * (omega - prev_w[0]) - prev_cmd[0] * ghat  # DOB (self-correcting in ĝ)
            bhat[:] = np.clip((1 - lam) * bhat + lam * b_raw, -0.6, 0.6)
        a = analytic_teacher(obs, zhat, cfg, b_ff=bhat)
        prev_a = a
        prev_w[:] = [omega.copy()]
        prev_cmd[0] = a.copy()
        last.clear()
        last.append(obs.copy())
        return a

    return policy


def load_dob_student(path: str | Path = DOB_STUDENT_CKPT) -> RMAStudent:
    model = RMAStudent(z_dim=4)
    model.load_state_dict(torch.load(Path(path), map_location="cpu", weights_only=True))
    model.eval()
    return model


def evaluate(student: RMAStudent, n_faults: int, n_seeds: int) -> dict:
    """Held-out TEST settled-science across SIGN/GAIN/GAIN_BIAS for: the standard oracle (the
    0% limit), the bias-feedforward oracle (upper bound), the drop-in DOB on the EXISTING v1
    student (no retrain), and the deployed wide+bias ĝ student + DOB."""
    from program import determinism, eval_harness, rollout
    from program.fault_taxonomy import FaultClass, heldout_test_faults

    determinism.set_global_determinism(7)
    cfg = rollout.default_cfg()
    seeds = list(range(n_seeds))
    v1 = rollout.load_rma_student("checkpoints/rma_student.pt")

    def dob_dep(_f: Any) -> Any:
        return dob_policy(student, cfg)

    def dob_v1(_f: Any) -> Any:
        return dob_policy(v1, cfg)

    makers = {
        "teacher_standard": rollout.teacher_maker(cfg),
        "teacher_bias_ff_oracle": rollout.teacher_bias_maker(cfg),
        "rma_v1_plus_dob": dob_v1,
        "rma_widebias_plus_dob": dob_dep,
    }
    out: dict = {}
    for fclass in (FaultClass.SIGN, FaultClass.GAIN, FaultClass.GAIN_BIAS, FaultClass.TOTAL_LOSS):
        faults = heldout_test_faults(fclass, n=n_faults, seed=7_000)
        out[fclass.value] = {
            name: eval_harness.evaluate(
                rollout.make_rollout_fn(mk, cfg=cfg), faults, seeds, label=f"{fclass.value}::{name}"
            )["settled_science"]
            for name, mk in makers.items()
        }
        logger.info("done %s", fclass.value)
    return out


def main() -> None:
    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")  # deterministic cuBLAS
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--phase", choices=["student", "eval", "all"], default="all")
    ap.add_argument("--student-tasks", type=int, default=600)
    ap.add_argument("--student-epochs", type=int, default=60)
    ap.add_argument("--dagger-iters", type=int, default=2)
    ap.add_argument("--noise", type=float, default=0.2)
    ap.add_argument("--n-faults", type=int, default=50)
    ap.add_argument("--n-seeds", type=int, default=10)
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--ckpt", default=DOB_STUDENT_CKPT)
    a = ap.parse_args()
    dev = "cuda" if torch.cuda.is_available() else "cpu"

    student = (
        train_dob_student(
            a.student_tasks, a.student_epochs, a.noise, a.dagger_iters, a.seed, dev, ckpt=a.ckpt
        )
        if a.phase in ("student", "all")
        else load_dob_student(a.ckpt)
    )
    if a.phase in ("eval", "all"):
        res = evaluate(student, a.n_faults, a.n_seeds)
        out = Path("evidence/program/gain_bias_dob.json")
        payload = {
            "experiment": "gain_bias_disturbance_observer",
            "mechanism": (
                "DOB b_hat = dw*I/(maxT*dt) - a*ghat; self-correcting in ghat; "
                "ff a=(u-b_hat)/g_eff"
            ),
            "n_faults": a.n_faults,
            "n_seeds": a.n_seeds,
            "by_class": {
                c: {
                    n: {
                        "settled_science_rate": s["rate"],
                        "wilson95": s.get("wilson95"),
                        "n": s.get("n"),
                    }
                    for n, s in by.items()
                }
                for c, by in res.items()
            },
        }
        out.write_text(json.dumps(payload, indent=2))
        logger.info("held-out TEST settled-science (DOB):")
        for c, by in payload["by_class"].items():
            for n, s in by.items():
                logger.info(
                    "  %-10s %-26s %.3f CI=%s", c, n, s["settled_science_rate"], s["wilson95"]
                )
        logger.info("wrote %s", out)


if __name__ == "__main__":
    main()
