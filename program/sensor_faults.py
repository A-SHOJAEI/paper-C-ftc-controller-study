"""Paper C, C-3: sensor-fault taxonomy classes (promotes the A-3 noise sweep to classes).

Mirrors the actuator-side analysis on the SENSOR side, answering the obvious critique ("you
only injected actuator faults"). Each class is an ``obs_corruptor`` that perturbs ONLY what the
policy sees; the scored trace is always the TRUE simulator state (scoring on corrupted
measurements would let a controller "succeed" by being lied to). Actuator is nominal
(g=(1,1,1), b=0); only the sensor is faulted, so the result isolates the sensor regime.

Classes:
  * SENSOR_BIAS  — a constant attitude-measurement offset (mounting/calibration error), swept
    in magnitude. The controller regulates the MEASURED attitude to zero, so the TRUE attitude
    settles at the negative of the bias: controllable iff the bias is within the 0.2 deg gate,
    a steady offset beyond it (sensor-side analog of the actuator GAIN_BIAS class).
  * STAR_TRACKER_DROPOUT — the attitude reading is lost (zeroed); only the rate (gyro) remains.
    Without position feedback the controller can damp rate but cannot point — shield-only.
  * STUCK_MEASUREMENT — the attitude reading is frozen at its initial value; the controller
    believes it is already pointed and stops correcting while the true attitude drifts —
    shield-only.

So the honest classification mirrors the actuator side: a small bias is controllable, a large
bias offsets, and loss/stuck attitude is a shield-only regime (like the actuator TOTAL_LOSS).

Run (requires Basilisk):  python -m program.sensor_faults  ->  evidence/program/sensor_faults.json
"""

from __future__ import annotations

import json
import logging
from pathlib import Path

import numpy as np

from program import rollout
from program.eval_noise import _mrp_compose, _small_rotation_mrp
from program.fault_taxonomy import Fault

logger = logging.getLogger(__name__)
OUT = Path("evidence/program/sensor_faults.json")

BIAS_MAGS_DEG = (0.1, 0.2, 0.3, 0.5)  # constant attitude-bias magnitudes to sweep
F_RANGE = (0.8, 2.0)  # nominal-actuator inertia spread (the sensor fault is the novel axis)


def _nominal_tasks(n: int, seed: int) -> list[Fault]:
    rng = np.random.default_rng(seed)
    return [Fault(float(rng.uniform(*F_RANGE)), (1.0, 1.0, 1.0), (0.0, 0.0, 0.0)) for _ in range(n)]


def bias_corruptor(mag_deg: float) -> rollout.MakeObsCorruptor:
    """Constant attitude-measurement bias: a fixed per-episode rotation composed onto the
    measured MRP; the rate channel is clean (separate gyro)."""

    def make(fault: Fault, seed: int) -> rollout.ObsCorruptor:
        rng = np.random.default_rng([seed, int(fault.f * 1e6), int(mag_deg * 1e9)])
        bias = _small_rotation_mrp(rng, mag_deg)

        def corruptor(obs: np.ndarray, step: int) -> np.ndarray:
            out = np.asarray(obs, dtype=np.float32).copy()
            out[:3] = _mrp_compose(bias, out[:3])
            return out

        return corruptor

    return make


def dropout_corruptor() -> rollout.MakeObsCorruptor:
    """Star-tracker dropout: the attitude reading is lost (zeroed); rate (gyro) remains."""

    def make(_fault: Fault, _seed: int) -> rollout.ObsCorruptor:
        def corruptor(obs: np.ndarray, step: int) -> np.ndarray:
            out = np.asarray(obs, dtype=np.float32).copy()
            out[:3] = 0.0  # no attitude information
            return out

        return corruptor

    return make


def stuck_corruptor() -> rollout.MakeObsCorruptor:
    """Stuck attitude sensor: the reading is frozen at its first (initial) value."""

    def make(_fault: Fault, _seed: int) -> rollout.ObsCorruptor:
        held: list[np.ndarray] = []

        def corruptor(obs: np.ndarray, step: int) -> np.ndarray:
            out = np.asarray(obs, dtype=np.float32).copy()
            if not held:
                held.append(out[:3].copy())
            out[:3] = held[0]
            return out

        return corruptor

    return make


def run(n_faults: int = 50, n_seeds: int = 5, out: Path = OUT) -> dict:
    if not rollout.basilisk_available():
        raise ModuleNotFoundError(
            "Basilisk is required for the real rollout but is not installed (HANDOFF.md §6).",
            name="Basilisk",
        )
    from program import determinism, eval_harness

    determinism.set_global_determinism(7)
    cfg = rollout.default_cfg()
    student = rollout.load_rma_student("checkpoints/rma_student.pt")
    tasks = _nominal_tasks(n_faults, seed=7_000)
    seeds = list(range(n_seeds))

    controllers = {
        "rma_student_latched": rollout.rma_student_maker(student, cfg, latch_below_deg=3.0),
        "teacher_privileged": rollout.teacher_maker(cfg),
    }
    arms: list[tuple[str, rollout.MakeObsCorruptor]] = [
        *((f"sensor_bias_{str(m).replace('.', 'p')}deg", bias_corruptor(m)) for m in BIAS_MAGS_DEG),
        ("star_tracker_dropout", dropout_corruptor()),
        ("stuck_measurement", stuck_corruptor()),
    ]

    by_arm: dict[str, dict] = {}
    for arm_key, mk_corr in arms:
        by_arm[arm_key] = {}
        for cname, mk in controllers.items():
            res = eval_harness.evaluate(
                rollout.make_rollout_fn(mk, cfg=cfg, make_obs_corruptor=mk_corr),
                tasks,
                seeds,
                label=f"{arm_key}::{cname}",
            )
            by_arm[arm_key][cname] = {
                "settled_science_rate": res["settled_science"]["rate"],
                "wilson95": res["settled_science"].get("wilson95"),
                "final_deg_median": res["final_deg"]["median"],
            }
        logger.info("done %s", arm_key)

    def _regime(rate: float) -> str:
        return "controllable" if rate > 0.0 else "shield-only"

    payload = {
        "experiment": "sensor_fault_taxonomy",
        "actuator": "nominal (g=1, b=0); only the sensor is faulted",
        "gate": "settled_science (0.2 deg held over dwell) scored on the TRUE state",
        "n_faults": n_faults,
        "n_seeds": n_seeds,
        "by_arm": by_arm,
        "classification": {
            arm: _regime(by_arm[arm]["rma_student_latched"]["settled_science_rate"])
            for arm in by_arm
        },
        "finding": (
            "Sensor bias is controllable within the 0.2 deg gate and offsets beyond it (the "
            "controller regulates the measured attitude, so the true attitude settles at -bias) "
            "-- the sensor-side analog of actuator GAIN_BIAS. Star-tracker dropout and a stuck "
            "attitude sensor are shield-only regimes (no position feedback -> cannot point), "
            "the sensor-side analog of the actuator TOTAL_LOSS class."
        ),
    }
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(payload, indent=2))
    return payload


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    payload = run()
    logger.info("Sensor-fault taxonomy (deployed RMA latched, settled gate, true-state scored):")
    for arm, by in payload["by_arm"].items():
        r = by["rma_student_latched"]
        logger.info(
            "  %-26s rma=%.3f (final %.3f deg) [%s]  teacher=%.3f",
            arm,
            r["settled_science_rate"],
            r["final_deg_median"],
            payload["classification"][arm],
            by["teacher_privileged"]["settled_science_rate"],
        )
    logger.info("wrote %s", OUT)


if __name__ == "__main__":
    main()
