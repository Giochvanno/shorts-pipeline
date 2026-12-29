"""The character rig: kinematics, IK and the walk cycle, as geometry (nothing is drawn)."""

import math

import pytest

from pipeline.animate.rig import (
    BONE,
    REST,
    bob,
    fk,
    foot_outline,
    ik_arm,
    standing_pelvis,
    walk_pose,
)
from pipeline.animate.timing import Pose

PHASES = [k * math.pi / 12 for k in range(24)]


def dist(a: tuple[float, float], b: tuple[float, float]) -> float:
    return math.hypot(a[0] - b[0], a[1] - b[1])


@pytest.mark.parametrize("scale", [0.5, 1.0, 1.3])
def test_bones_keep_their_length_in_any_pose(scale: float) -> None:
    pose: Pose = dict(REST, lean=30, sh_n=70, el_n=95, hip_n=80, kn_n=-90, hip_f=-20, kn_f=-40)
    j = fk(pose, scale).joints

    assert dist(j["shoulder"], j["elbow_n"]) == pytest.approx(BONE["upper"] * scale)
    assert dist(j["elbow_n"], j["wrist_n"]) == pytest.approx(BONE["fore"] * scale)
    assert dist(j["hip_n"], j["knee_n"]) == pytest.approx(BONE["thigh"] * scale)
    assert dist(j["knee_f"], j["ankle_f"]) == pytest.approx(BONE["shin"] * scale)


def test_angles_point_down_at_zero_and_forward_at_ninety() -> None:
    j = fk(dict(REST, sh_n=0, el_n=0, hip_n=90, kn_n=0)).joints

    assert j["elbow_n"][0] == pytest.approx(j["shoulder"][0])  # straight down
    assert j["elbow_n"][1] > j["shoulder"][1]
    assert j["knee_n"][0] > j["hip_n"][0] + BONE["thigh"] * 0.99  # straight forward


def test_ik_puts_the_wrist_on_a_reachable_target() -> None:
    shoulder = (0.0, 0.0)
    for target in [(120.0, 160.0), (200.0, 40.0), (-60.0, 200.0), (150.0, -90.0)]:
        a1, el = ik_arm(shoulder, target, BONE["upper"], BONE["fore"])
        j = fk(dict(REST, sh_n=a1, el_n=el)).joints
        wrist = (j["wrist_n"][0] - j["shoulder"][0], j["wrist_n"][1] - j["shoulder"][1])

        assert dist(wrist, target) < 1.0
        assert el >= 0  # the elbow bends the natural way


def test_ik_reaches_as_far_as_it_can_toward_a_target_out_of_reach() -> None:
    a1, el = ik_arm((0.0, 0.0), (1000.0, 0.0), BONE["upper"], BONE["fore"])

    assert a1 == pytest.approx(90, abs=6)  # the arm points at it, nearly straight
    assert el < 12


@pytest.mark.parametrize("phase", PHASES)
def test_walking_feet_point_forward(phase: float) -> None:
    """Regression: the drawn foot once came out back to front (toes behind the heel)."""
    j = fk(walk_pose(phase, 1.0)).joints
    for side in ("n", "f"):
        ankle, toe = j[f"ankle_{side}"], j[f"toe_{side}"]
        outline = foot_outline(ankle, toe)
        heel_x = min(x for x, _ in outline)
        tip_x = max(x for x, _ in outline)

        assert toe[0] > ankle[0]
        assert heel_x < ankle[0] < tip_x
        assert tip_x - ankle[0] > ankle[0] - heel_x  # most of the foot is ahead


@pytest.mark.parametrize("phase", PHASES)
def test_walking_knees_only_bend_backwards(phase: float) -> None:
    pose = walk_pose(phase, 1.0)

    assert pose["kn_n"] < 0
    assert pose["kn_f"] < 0


def test_the_swinging_foot_passes_under_the_body() -> None:
    """Regression: the knee used to bend late and kick the swinging foot far behind."""
    stride = 2 * (BONE["thigh"] + BONE["shin"]) * math.sin(math.radians(17.5))
    for phase in PHASES:
        j = fk(walk_pose(phase, 1.0)).joints
        for side in ("n", "f"):
            assert abs(j[f"ankle_{side}"][0]) < stride * 0.75


def test_a_walk_with_no_amplitude_is_standing_still() -> None:
    a = walk_pose(0.3, 0.0)
    b = walk_pose(2.1, 0.0)

    assert a == pytest.approx(b)
    assert a["hip_n"] == pytest.approx(0) and a["hip_f"] == pytest.approx(0)
    assert bob(1.0, 0.0) == pytest.approx(0)


def test_the_hips_sit_apart_so_the_legs_never_cross_at_one_point() -> None:
    j = fk(REST).joints

    assert j["hip_n"] != j["hip_f"]


def test_standing_pelvis_puts_the_soles_on_the_floor() -> None:
    for s in (1.0, 1.04, 0.6):
        y = standing_pelvis(1478, s)
        j = fk(REST, s).joints
        soles = [
            y + py for side in "nf" for _, py in foot_outline(j[f"ankle_{side}"], j[f"toe_{side}"])
        ]
        assert max(soles) == pytest.approx(1478)
