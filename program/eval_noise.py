"""Sensor-noise robustness sweep (A4): star-tracker noise/bias on the attitude
the POLICY sees, scored on the TRUE settled gate.

Why: every headline eval to date used perfect state feedback — a stated
limitation. This sweep answers the obvious review question ("does the learned
fault-ID survive realistic attitude-measurement noise?") without changing the
audited rollout path: the corruptor perturbs only the policy's observation
(``rollout.rollout(obs_corruptor=...)``); the scored trace stays the true
simulator pointing error.

Noise model: the measured attitude is the true attitude composed with a small
random rotation — angle ~ N(0, sigma_deg) about a uniformly random axis per
step (star-tracker NEA-style), plus an optional FIXED per-episode bias rotation
(mounting/calibration error). Exact MRP composition (Schaub & Junkins), not an
additive approximation. Body rates are left clean (gyro noise is a separate
channel; clean rates keep the attribution to the star tracker).

The sigma=0 level must reproduce the no-corruptor numbers exactly (built-in
consistency check: the corruptor becomes the identity).

Run:  python -m program.eval_noise [--faults 50 --seeds 5]
Out:  evidence/program/noise_robustness.json  (keys are dot-path-safe)
"""

from __future__ import annotations

import argparse
import json
import logging
from pathlib import Path

import numpy as np

from program import rollout
from program.fault_taxonomy import Fault, FaultClass, heldout_test_faults

logger = logging.getLogger(__name__)

OUT = Path("evidence/program/noise_robustness.json")
NOISE_LEVELS_DEG = (0.0, 0.001, 0.01, 0.05)  # star-tracker per-step noise sigma
BIAS_ARM_DEG = 0.1  # fixed per-episode attitude bias (mounting/calibration error)
CLASSES = (FaultClass.GAIN, FaultClass.SIGN)


def _mrp_compose(s1: np.ndarray, s2: np.ndarray) -> np.ndarray:
    """MRP of rotation s2 followed by s1 (Schaub & Junkins direct addition)."""
    n1, n2 = float(s1 @ s1), float(s2 @ s2)
    den = 1.0 + n1 * n2 - 2.0 * float(s1 @ s2)
    if abs(den) < 1e-9:  # shadow-set singularity; unreachable at our magnitudes
        den = 1e-9
    return ((1.0 - n2) * s1 + (1.0 - n1) * s2 - 2.0 * np.cross(s2, s1)) / den


def _small_rotation_mrp(rng: np.random.Generator, angle_deg: float) -> np.ndarray:
    axis = rng.normal(size=3)
    axis /= max(float(np.linalg.norm(axis)), 1e-12)
    return np.tan(np.radians(angle_deg) / 4.0) * axis


def make_star_corruptor(sigma_deg: float, bias_deg: float) -> rollout.MakeObsCorruptor:
    """Fresh, deterministically seeded corruptor per (fault, seed) episode."""

    def make(fault: Fault, seed: int) -> rollout.ObsCorruptor:
        rng = np.random.default_rng(
            [seed, int(fault.f * 1e6), int(sigma_deg * 1e9), int(bias_deg * 1e9)]
        )
        bias = _small_rotation_mrp(rng, bias_deg) if bias_deg > 0.0 else None

        def corruptor(obs: np.ndarray, step: int) -> np.ndarray:
            out = np.asarray(obs, dtype=np.float32).copy()
            s = out[:3].astype(float)
            if bias is not None:
                s = _mrp_compose(bias, s)
            if sigma_deg > 0.0:
                noise = _small_rotation_mrp(rng, float(rng.normal(0.0, sigma_deg)))
                s = _mrp_compose(noise, s)
            out[:3] = s.astype(np.float32)
            return out

        return corruptor

    return make


def run(n_faults: int = 50, n_seeds: int = 5, out: Path = OUT) -> dict:
    if not rollout.basilisk_available():
        raise ModuleNotFoundError("Basilisk required (HANDOFF.md §6).", name="Basilisk")
    from program import eval_harness

    cfg = rollout.default_cfg()
    seeds = list(range(n_seeds))

    makers: dict[str, rollout.MakePolicy] = {}
    v1 = rollout.load_rma_student()
    makers["rma_student_latched"] = rollout.rma_student_maker(v1, cfg, latch_below_deg=3.0)
    v2_ck = Path("checkpoints/rma_student_v2.pt")
    if v2_ck.exists():
        v2 = rollout.load_rma_student(v2_ck)
        makers["rma_student_v2_latched"] = rollout.rma_student_maker(v2, cfg, latch_below_deg=3.0)
    from controller.baselines.classical import ClassicalConfig, adaptive_fl_policy

    ccfg = ClassicalConfig(max_torque_nm=float(cfg.max_torque_nm))
    makers["classical_adaptive"] = lambda _f: adaptive_fl_policy(ccfg)
    makers["teacher_privileged"] = rollout.teacher_maker(cfg)

    arms: list[tuple[str, float, float]] = [
        (f"sigma_{str(lv).replace('.', 'p')}_deg", lv, 0.0) for lv in NOISE_LEVELS_DEG
    ]
    arms.append((f"bias_{str(BIAS_ARM_DEG).replace('.', 'p')}_deg", 0.0, BIAS_ARM_DEG))

    by_arm: dict[str, dict] = {}
    for arm_key, sigma_deg, bias_deg in arms:
        mkc = (
            None
            if sigma_deg == 0.0 and bias_deg == 0.0
            else make_star_corruptor(sigma_deg, bias_deg)
        )
        by_arm[arm_key] = {}
        for fclass in CLASSES:
            faults = heldout_test_faults(fclass, n=n_faults, seed=7_000)
            by_arm[arm_key][fclass.value] = {
                name: eval_harness.evaluate(
                    rollout.make_rollout_fn(mk, cfg=cfg, make_obs_corruptor=mkc),
                    faults,
                    seeds,
                    label=f"{arm_key}::{fclass.value}::{name}",
                )
                for name, mk in makers.items()
            }
        logger.info("done arm %s", arm_key)

    payload = {
        "experiment": "noise_robustness",
        "noise_model": (
            "star tracker: measured attitude = true MRP composed with a per-step random "
            "rotation (angle ~ N(0, sigma_deg), uniform axis) and/or a FIXED per-episode "
            "bias rotation; exact MRP composition; body rates left clean (gyro separate). "
            "Corruptor affects ONLY the policy's observation — the settled gate scores the "
            "TRUE simulator state (see rollout.rollout obs_corruptor)."
        ),
        "n_faults": n_faults,
        "n_seeds": n_seeds,
        "primary_gate": "settled_science (0.2 deg held over final dwell window)",
        "latch_below_deg": 3.0,
        "consistency_note": "sigma_0p0_deg must equal the no-corruptor taxonomy numbers",
        "by_arm": by_arm,
    }
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    logger.info("wrote %s", out)
    return payload


def _print_table(payload: dict) -> None:
    arms = list(payload["by_arm"])
    names = list(next(iter(payload["by_arm"].values()))["gain"].keys())
    for fclass in ("gain", "sign"):
        print(f"\nsettled-science rate — class {fclass.upper()} (rows=controllers, cols=arms)")
        print(f"{'controller':26s} " + " ".join(f"{a:>16s}" for a in arms))
        for name in names:
            cells = [
                f"{payload['by_arm'][a][fclass][name]['settled_science']['rate']:>16.3f}"
                for a in arms
            ]
            print(f"{name:26s} " + " ".join(cells))


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    ap = argparse.ArgumentParser()
    ap.add_argument("--faults", type=int, default=50)
    ap.add_argument("--seeds", type=int, default=5)
    ap.add_argument("--out", default=str(OUT))
    args = ap.parse_args()
    payload = run(n_faults=args.faults, n_seeds=args.seeds, out=Path(args.out))
    _print_table(payload)


if __name__ == "__main__":
    main()
